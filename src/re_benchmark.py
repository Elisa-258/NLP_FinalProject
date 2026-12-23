import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

#Config

DATA_PATH = r"data\processed\dataset_clean.json"
MANIFEST_PATH = r"data\processed\split_manifest.json"
FEAT_DIR = "data/features"
NER_PRED_PATH = r"reports\ner_fold0_predictions.json"
NER_METRICS_PATH = r"reports\ner_fold0_metrics.json"

MODEL_DIR ="artifacts/re_models"
FIG_DIR = r"reports\figures"

SEED, N_SPLITS = 100, 5
N_COMPONENTS, MLP_EPOCHS, MLP_BATCH = 32, 60, 32
RE_LABELS = ["NO_RELATION", "WRITTEN_BY", "PUBLISHED_IN", "APPEARS_IN", "SET_IN"]
POS_LABELS = [1, 2, 3, 4]
N_CLASSES = len(RE_LABELS)
MODEL_NAMES = ["lr", "svm", "xgb", "mlp"]

EXPECTED_CLASS_COUNTS = np.array([150, 62, 31, 14, 11])
EXPECTED_FOLD_POS = [22, 23, 11, 16, 46]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Helpers

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_features(name):
    with np.load( f"{FEAT_DIR}/{name}.npz") as z:
        X_sem = z["X_sem"].astype(np.float32)
        X_struct = z["X_struct"].astype(np.float32)
        y = z["y"].astype(np.int64) if "y" in z.files else None
    rows = load_json(f"{FEAT_DIR}/{name}_meta.json")
    assert len(X_sem) == len(X_struct) == len(rows)
    if y is not None:
        assert len(y) == len(rows)
        assert np.isfinite(X_sem).all() and np.isfinite(X_struct).all()
    return X_sem, X_struct, y, rows

def make_preprocessor():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=N_COMPONENTS, random_state=SEED))
    ])

def make_ml_model(name, seed):
    if name == "lr":
        return LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)
    if name == "svm":
        return SVC(C=1.0, kernel="linear", class_weight="balanced", probability=True, random_state=seed)
    if name == "xgb":
        return XGBClassifier(
            objective="multi:softprob", num_class=N_CLASSES, eval_metric="mlogloss",
            max_depth=3, n_estimators=100, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, n_jobs=1
        )
    raise ValueError(f"Mô hình ML không hợp lệ: {name}")

class MLP(nn.Module):
    def __init__(self, d_in, hidden=32, n_classes=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden, n_classes)
        )

    def forward(self, x):
        return self.net(x)

def fit_mlp(X_train, y_train, seed):
    set_seed(seed)
    model = MLP(X_train.shape[1]).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 1541, f"Số tham số MLP không đúng: {n_params}"

    counts = np.bincount(y_train, minlength=N_CLASSES)
    assert np.all(counts > 0), f"MLP thiếu lớp trong train: {counts}"
    class_weights = len(y_train) / (N_CLASSES * counts)
    weights = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)
    batch_size = MLP_BATCH
    while len(y_train) % batch_size == 1:
        batch_size -= 1

    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    model.train()
    for _ in range(MLP_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    return model

@torch.no_grad()
def mlp_predict_proba(model, X):
    model.eval()
    x = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    return torch.softmax(model(x), dim=1).cpu().numpy()

def aligned_proba(model, X):
    raw = model.predict_proba(X)
    probs = np.zeros((len(X), N_CLASSES), dtype=np.float64)
    classes = np.asarray(model.classes_, dtype=int)
    probs[:, classes] = raw
    assert set(classes.tolist()) == set(range(N_CLASSES)), (
        f"Model không học đủ 5 lớp: {classes.tolist()}"
    )
    return probs

def fit_model(name, X_train, y_train, seed):
    set_seed(seed)
    if name == "mlp":
        return fit_mlp(X_train, y_train, seed)

    model = make_ml_model(name, seed)
    if name == "xgb":
        sample_weight = compute_sample_weight("balanced", y_train)
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train)
    return model

def predict_model(name, model, X):
    if name == "mlp":
        probs = mlp_predict_proba(model, X)
        preds = probs.argmax(axis=1)
    else:
        probs = aligned_proba(model, X)
        preds = model.predict(X).astype(int)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    return preds, probs

def positive_scores(y_true, y_pred):
    return {
        "pos_macro_f1": float(f1_score(y_true, y_pred, labels=POS_LABELS, average="macro", zero_division=0)),
        "pos_micro_f1": float(f1_score(y_true, y_pred, labels=POS_LABELS, average="micro", zero_division=0))
    }

def make_triple(sentence_id, head, tail, relation):
    return (
        str(sentence_id), int(head["start"]), int(head["end"]), str(head["label"]),
        int(tail["start"]), int(tail["end"]), str(tail["label"]), str(relation)
    )

#Load data and validate

X_sem, X_struct, y, gold_meta = load_features("re_gold_features")
X_pred_sem, X_pred_struct, _, pred_meta = load_features("re_fold0_pred_features")

assert y is not None and len(y) == 268, f"Gold RE phải có 268 mẫu, hiện có {len(y)}"
assert X_sem.shape == (268, 2304) and X_struct.shape == (268, 8)
assert len(X_pred_sem) == 67, f"Fold 0 prediction phải có 67 cặp, hiện có {len(X_pred_sem)}"
assert all(int(r["fold"]) == 0 for r in pred_meta), "Có cặp dự đoán không thuộc Fold 0"
assert X_pred_sem.shape[1] == 2304 and X_pred_struct.shape[1] == 8
assert np.array_equal(np.bincount(y, minlength=N_CLASSES), EXPECTED_CLASS_COUNTS), (
    f"Phân bố lớp không khớp: {np.bincount(y, minlength=N_CLASSES).tolist()}"
)

folds = np.asarray([int(r["fold"]) for r in gold_meta])
assert set(folds.tolist()) == set(range(N_SPLITS))

fold_pos_counts = [int(np.sum((folds == f) & (y > 0))) for f in range(N_SPLITS)]
print(f"GOLD FEATURES: {len(y)} cặp | Fold positive={fold_pos_counts}")
assert fold_pos_counts == EXPECTED_FOLD_POS, "Phân bố positive theo Fold không khớp"

#OOF and 5-folds

oof_preds = {name: np.full(len(y), -1, dtype=np.int64) for name in MODEL_NAMES}
oof_probs = {name: np.zeros((len(y), N_CLASSES), dtype=np.float64) for name in MODEL_NAMES}
fold_scores = {name: [] for name in MODEL_NAMES}
fold0_bundles = {}

for val_fold in range(N_SPLITS):
    train_idx = np.where(folds != val_fold)[0]
    val_idx = np.where(folds == val_fold)[0]
    y_train, y_val = y[train_idx], y[val_idx]

    counts = np.bincount(y_train, minlength=N_CLASSES)
    assert np.all(counts > 0), f"Fold {val_fold}: train thiếu lớp, counts={counts.tolist()}"
    assert len(train_idx) > N_COMPONENTS

    preprocessor = make_preprocessor()
    X_sem_train = preprocessor.fit_transform(X_sem[train_idx])
    X_sem_val = preprocessor.transform(X_sem[val_idx])
    X_train_final = np.concatenate([X_sem_train, X_struct[train_idx]], axis=1).astype(np.float32)
    X_val_final = np.concatenate([X_sem_val, X_struct[val_idx]], axis=1).astype(np.float32)

    print(f"\nFOLD {val_fold}: X_train={X_train_final.shape}, X_val={X_val_final.shape}")

    for name in MODEL_NAMES:
        model = fit_model(name, X_train_final, y_train, SEED + val_fold)

        pred, prob = predict_model(name, model, X_val_final)
        assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-5)

        oof_preds[name][val_idx] = pred
        oof_probs[name][val_idx] = prob
        fold_scores[name].append(positive_scores(y_val, pred))

        if val_fold == 0:
            fold0_bundles[name] = (preprocessor, model)

        score = fold_scores[name][-1]
        print(f"  {name.upper():4s} | Pos Macro-F1={score['pos_macro_f1']:.4f} | Pos Micro-F1={score['pos_micro_f1']:.4f}")

re_oof = {}
re_5fold = {}

for name in MODEL_NAMES:
    pred, prob = oof_preds[name], oof_probs[name]
    assert np.all(pred >= 0), f"{name}: còn mẫu chưa có OOF prediction"
    assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-5), f"{name}: OOF probabilities không chuẩn hóa"

    macro_scores = [x["pos_macro_f1"] for x in fold_scores[name]]
    micro_scores = [x["pos_micro_f1"] for x in fold_scores[name]]
    re_5fold[name] = {
        "folds": fold_scores[name],
        "pos_macro_f1_mean": float(np.mean(macro_scores)),
        "pos_macro_f1_std": float(np.std(macro_scores, ddof=1)),
        "pos_micro_f1_mean": float(np.mean(micro_scores)),
        "pos_micro_f1_std": float(np.std(micro_scores, ddof=1))
    }

    report = classification_report(
        y, pred, labels=POS_LABELS, target_names=RE_LABELS[1:],
        digits=4, zero_division=0, output_dict=True
    )
    report_text = classification_report(
        y, pred, labels=POS_LABELS, target_names=RE_LABELS[1:],
        digits=4, zero_division=0
    )
    re_oof[name] = {
        **positive_scores(y, pred),
        "classification_report": report,
        "classification_report_text": report_text,
        "confusion_matrix_5x5": confusion_matrix(y, pred, labels=np.arange(N_CLASSES)).tolist()
    }

best_model_name = max(MODEL_NAMES, key=lambda name: re_oof[name]["pos_macro_f1"])
print(f"\nBEST MODEL BY OOF POS MACRO-F1: {best_model_name.upper()}")

fold0_idx = np.where(folds == 0)[0]
gold_re_fold0 = {
    name: positive_scores(y[fold0_idx], oof_preds[name][fold0_idx])
    for name in MODEL_NAMES
}

data = load_json(DATA_PATH)
manifest = load_json(MANIFEST_PATH)
sentence_folds = {str(s["sentence_id"]): int(s["fold"]) for s in manifest["sentences"]}

gold_triples = set()
for sentence in data:
    sid = str(sentence["sentence_id"])
    if sentence_folds[sid] != 0:
        continue
    entities = sentence["entities"]
    for rel in sentence.get("relations", []):
        relation = rel["labels"][0]
        if relation == RE_LABELS[0]:
            continue
        if relation not in RE_LABELS:
            raise ValueError(f"Nhãn quan hệ không hợp lệ: {relation}")
        head = entities[rel["from_id"]]
        tail = entities[rel["to_id"]]
        gold_triples.add(make_triple(sid, head, tail, relation))

assert len(gold_triples) == 22, f"Gold Triples Fold 0 phải bằng 22, hiện có {len(gold_triples)}"

ner_predictions = load_json(NER_PRED_PATH)
assert all(sentence_folds[str(s["sentence_id"])] == 0 for s in ner_predictions)
pred_entities = {
    str(s["sentence_id"]): {str(e["id"]): e for e in s["entities"]}
    for s in ner_predictions
}

best_preprocessor, best_fold0_model = fold0_bundles[best_model_name]
X_pred_sem_fold0 = best_preprocessor.transform(X_pred_sem)
X_pred_final = np.concatenate([X_pred_sem_fold0, X_pred_struct], axis=1).astype(np.float32)
pred_rel_ids, _ = predict_model(best_model_name, best_fold0_model, X_pred_final)

pred_triples = set()
for row, rel_id in zip(pred_meta, pred_rel_ids):
    if int(rel_id) == 0:
        continue
    sid = str(row["sentence_id"])
    entities = pred_entities[sid]
    head = entities[str(row["head_id"])]
    tail = entities[str(row["tail_id"])]
    pred_triples.add(make_triple(sid, head, tail, RE_LABELS[int(rel_id)]))

tp = len(gold_triples & pred_triples)
e2e_precision = tp / len(pred_triples) if pred_triples else 0.0
e2e_recall = tp / len(gold_triples) if gold_triples else 0.0
e2e_f1 = 2 * e2e_precision * e2e_recall / (e2e_precision + e2e_recall) if e2e_precision + e2e_recall else 0.0

end_to_end = {
    "model": best_model_name,
    "gold_triples": len(gold_triples),
    "predicted_triples": len(pred_triples),
    "true_positives": tp,
    "strict_precision": e2e_precision,
    "strict_recall": e2e_recall,
    "strict_micro_f1": e2e_f1
}
gold_re_best_fold0 = gold_re_fold0[best_model_name]
end_to_end["gold_re_fold0_pos_micro_f1"] = gold_re_best_fold0["pos_micro_f1"]
end_to_end["micro_f1_drop_vs_gold_re"] = gold_re_best_fold0["pos_micro_f1"] - e2e_f1

print(f"\nFOLD 0 GOLD TRIPLES: {len(gold_triples)}")
print(f"FOLD 0 PRED TRIPLES: {len(pred_triples)} | TP={tp}")
print(f"END-TO-END: P={e2e_precision:.4f} R={e2e_recall:.4f} F1={e2e_f1:.4f}")

names = ["LR", "SVM", "XGBoost", "MLP"]
x = np.arange(len(MODEL_NAMES))
width = 0.34
macro_mean = [re_5fold[n]["pos_macro_f1_mean"] for n in MODEL_NAMES]
macro_std = [re_5fold[n]["pos_macro_f1_std"] for n in MODEL_NAMES]
micro_mean = [re_5fold[n]["pos_micro_f1_mean"] for n in MODEL_NAMES]
micro_std = [re_5fold[n]["pos_micro_f1_std"] for n in MODEL_NAMES]

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width / 2, macro_mean, width, yerr=macro_std, capsize=4, label="Pos Macro-F1")
ax.bar(x + width / 2, micro_mean, width, yerr=micro_std, capsize=4, label="Pos Micro-F1")
ax.set_xticks(x, names)
ax.set_ylim(0, 1)
ax.set_ylabel("Điểm F1")
ax.set_xlabel("Mô hình")
ax.set_title("So sánh hiệu năng RE qua 5-fold CV")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/re_model_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Dựng hình 
cm = np.asarray(re_oof[best_model_name]["confusion_matrix_5x5"])
fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(cm, cmap="Blues")
ax.set_xticks(np.arange(N_CLASSES), RE_LABELS, rotation=35, ha="right")
ax.set_yticks(np.arange(N_CLASSES), RE_LABELS)
ax.set_xlabel("Nhãn dự đoán")
ax.set_ylabel("Nhãn thực tế")
ax.set_title(f"Ma trận nhầm lẫn OOF - {best_model_name.upper()}")
for i in range(N_CLASSES):
    for j in range(N_CLASSES):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
fig.colorbar(image, ax=ax, label="Số lượng")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/re_confusion_matrix_oof.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Train for streamlit
full_preprocessor = make_preprocessor()
X_sem_full = full_preprocessor.fit_transform(X_sem)
X_full = np.concatenate([X_sem_full, X_struct], axis=1).astype(np.float32)
assert X_full.shape == (268, N_COMPONENTS + 8)

joblib.dump(full_preprocessor,f"{MODEL_DIR}preprocessor.joblib")

full_models = {}
for name in MODEL_NAMES:
    model = fit_model(name, X_full, y, SEED)
    full_models[name] = model

    if name == "mlp":
        torch.save({
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "input_dim": int(X_full.shape[1]),
            "hidden_dim": 32,
            "n_classes": N_CLASSES,
            "labels": RE_LABELS,
            "epochs": MLP_EPOCHS
        },  f"{MODEL_DIR}/mlp.pt")
    else:
        joblib.dump(model, f"{MODEL_DIR}/{name}.joblib")

# Save models and result
ner_fold0_metrics = load_json(NER_METRICS_PATH)

benchmark_metrics = {
    "ner_fold0": ner_fold0_metrics,
    "re_5fold": re_5fold,
    "re_oof": re_oof,
    "best_model_by_oof_pos_macro_f1": best_model_name,
    "gold_re_fold0": gold_re_fold0,
    "end_to_end_fold0": end_to_end
}

with open(f"reports/benchmark_metrics.json", "w", encoding="utf-8") as f:
    json.dump(benchmark_metrics, f, ensure_ascii=False, indent=2)

meta = {
    "seed": SEED,
    "n_samples": int(len(y)),
    "semantic_dim": 2304,
    "structural_dim": 8,
    "pca_components": N_COMPONENTS,
    "input_dim": int(X_full.shape[1]),
    "labels": RE_LABELS,
    "label2id": {label: i for i, label in enumerate(RE_LABELS)},
    "positive_labels": POS_LABELS,
    "model_names": MODEL_NAMES,
    "best_model_by_oof_pos_macro_f1": best_model_name,
    "mlp": {"hidden_dim": 32, "dropout": 0.4, "epochs": MLP_EPOCHS, "batch_size": MLP_BATCH},
    "models": {
        "lr": {"C": 0.5, "class_weight": "balanced", "max_iter": 1000},
        "svm": {"C": 1.0, "kernel": "linear", "class_weight": "balanced", "probability": True},
        "xgb": {
            "max_depth": 3, "n_estimators": 100, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0,
            "class_weighting": "compute_sample_weight('balanced')"
        }
    },
    "probability_class_order": RE_LABELS
}

with open(f"{MODEL_DIR}/meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("\nBENCHMARK COMPLETE")
print("Best model:", best_model_name.upper())
print("Models:", MODEL_DIR)
print("Metrics:", "reports/benchmark_metrics.json")
print("Figures:", FIG_DIR)