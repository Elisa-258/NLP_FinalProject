import json
import random
import numpy as np
import torch
import unicodedata

from pathlib import Path
from torch.utils.data import DataLoader
from google.colab import drive

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup
)

from seqeval.metrics import f1_score, classification_report
from seqeval.scheme import IOB2

# 1. CONFIGURATION
drive.mount("/content/drive")
SEED, MAX_LEN = 100, 256
N_SPLITS = 5
DATA_PATH = Path("/content/dataset_clean.json")
MANIFEST_PATH = Path("/content/split_manifest.json")

# Thay bằng thư mục dự án thực tế trên Google Drive.
PROJECT_DIR = Path("/content/drive/MyDrive/NLP_Final_Project")

BEST_DIR = PROJECT_DIR / "artifacts/ner_phobert/best_fold0_holdout"
REPORT_DIR = PROJECT_DIR / "reports"

BEST_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

assert DATA_PATH.is_file(), f"Không tìm thấy dataset: {DATA_PATH}"
assert MANIFEST_PATH.is_file(), f"Không tìm thấy manifest: {MANIFEST_PATH}"

# Các biến và hàm này phải được định nghĩa ở phần ner_alignment.py.
required_names = [
    "MODEL_NAME", "N_SENTENCES", "N_ENTITIES",
    "NER_LABELS", "LABEL_LIST", "LABEL2ID", "ID2LABEL",
    "encode_text", "add_labels", "first_subword_positions"
]

missing = [name for name in required_names if name not in globals()]
assert not missing, f"Chưa chạy phần ner_alignment.py: {missing}"

# 2. REPRODUCIBILITY
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()

# 3. LOAD DATA AND MANIFEST
with open(DATA_PATH, encoding="utf-8") as f:
    data = json.load(f)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)

assert len(data) == N_SENTENCES, (
    f"Số câu không khớp: {len(data)}, cần {N_SENTENCES}"
)

assert int(manifest["seed"]) == SEED
assert int(manifest["n_splits"]) == N_SPLITS


# 4. VALIDATE FOLD MANIFEST
document_folds = {
    str(doc_id): int(info["fold"])
    for doc_id, info in manifest["documents"].items()
}

fold_map = {}
sentence_doc_map = {}

for s in manifest["sentences"]:
    sid = str(s["sentence_id"])
    doc_id = str(s["doc_id"])
    fold = int(s["fold"])

    if sid in fold_map:
        raise ValueError(f"sentence_id xuất hiện nhiều lần: {sid}")

    if doc_id not in document_folds:
        raise ValueError(f"doc_id không tồn tại trong documents: {doc_id}")

    if fold not in range(N_SPLITS):
        raise ValueError(f"Fold không hợp lệ: {fold}")

    if fold != document_folds[doc_id]:
        raise ValueError(
            f"Fold không đồng nhất tại {sid}: "
            f"sentence fold={fold}, document fold={document_folds[doc_id]}"
        )

    fold_map[sid] = fold
    sentence_doc_map[sid] = doc_id


data_ids = {str(s["sentence_id"]) for s in data}

assert len(data_ids) == len(data), "Dataset có sentence_id trùng."
assert data_ids == set(fold_map), (
    "Dataset và manifest không khớp sentence_id."
)
assert set(fold_map.values()) == set(range(N_SPLITS)), (
    "Manifest phải có đủ 5 Fold."
)

# Kiểm tra không có doc_id xuất hiện ở nhiều Fold.
doc_to_folds = {}

for sid, doc_id in sentence_doc_map.items():
    doc_to_folds.setdefault(doc_id, set()).add(fold_map[sid])

leaks = {
    doc_id: folds
    for doc_id, folds in doc_to_folds.items()
    if len(folds) != 1
}

assert not leaks, f"Phát hiện rò rỉ doc_id giữa các Fold: {leaks}"

# 5. SPLIT TRAIN / VALIDATION / TEST
train_records = [
    s for s in data
    if fold_map[str(s["sentence_id"])] in {2, 3, 4}
]

val_records = [
    s for s in data
    if fold_map[str(s["sentence_id"])] == 1
]

test_records = [
    s for s in data
    if fold_map[str(s["sentence_id"])] == 0
]

print(
    f"Train: {len(train_records)} câu | "
    f"{sum(len(s['entities']) for s in train_records)} thực thể"
)

print(
    f"Val:   {len(val_records)} câu | "
    f"{sum(len(s['entities']) for s in val_records)} thực thể"
)

print(
    f"Test:  {len(test_records)} câu | "
    f"{sum(len(s['entities']) for s in test_records)} thực thể (LOCKED)"
)

# 6. TOKENIZER AND ENCODING

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

b_ids = {
    LABEL2ID[f"B-{label}"]
    for label in NER_LABELS
}


def encode_labeled(records, tokenizer, split_name):
    """
    Encode dữ liệu có nhãn vàng.
    Kiểm tra số B-tag sau encoding phải bằng số thực thể gốc.
    """
    pairs = []

    for s in records:
        encoding = encode_text(
            s["text"],
            tokenizer,
            MAX_LEN
        )

        labeled = add_labels(
            encoding,
            s["text"],
            s["entities"]
        )

        pairs.append((s, labeled))

    n_b = sum(
        x in b_ids
        for _, r in pairs
        for x in r["labels"]
    )

    n_gold = sum(
        len(s["entities"])
        for s, _ in pairs
    )

    print(
        f"{split_name.upper()} ALIGNMENT: "
        f"B-tag={n_b} | Gold entities={n_gold}"
    )

    assert n_b == n_gold, (
        f"{split_name} ALIGNMENT FAIL: "
        f"B-tag={n_b}, Gold entities={n_gold}"
    )

    return pairs


# Encode cả ba tập.
# Test chỉ được sử dụng ở bước đánh giá cuối cùng.
train_pairs = encode_labeled(train_records, tokenizer, "Train")
val_pairs = encode_labeled(val_records, tokenizer, "Validation")
test_pairs = encode_labeled(test_records, tokenizer, "Test")


def features_from_pairs(pairs):
    return [
        {
            k: r[k]
            for k in ("input_ids", "attention_mask", "labels")
        }
        for _, r in pairs
    ]


train_features = features_from_pairs(train_pairs)
val_features = features_from_pairs(val_pairs)
test_features = features_from_pairs(test_pairs)

# 7. SELECT 10 SANITY SENTENCES
sanity_pairs = [
    (s, r)
    for s, r in train_pairs
    if any(x in b_ids for x in r["labels"])
]

assert len(sanity_pairs) >= 10, (
    "Không đủ 10 câu Train có thực thể hợp lệ."
)

sanity_pairs = sanity_pairs[:10]
sanity_features = features_from_pairs(sanity_pairs)

print(
    "\nSANITY SENTENCE IDs:",
    [s["sentence_id"] for s, _ in sanity_pairs]
)


# 8. TRAINING HELPERS
def repair_bio(tags):
    fixed, prev = [], None

    for tag in tags:
        if tag == "O":
            fixed.append(tag)
            prev = None
            continue

        prefix, label = tag.split("-", 1)

        if prefix == "I" and prev != label:
            prefix = "B"

        fixed.append(f"{prefix}-{label}")
        prev = label

    return fixed


def make_loader(features, batch_size=2, shuffle=False):
    collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt"
    )

    return DataLoader(
        features,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator
    )


def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()

    loss_sum, token_sum = 0.0, 0

    for batch in loader:
        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)
        outputs.loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        n = (batch["labels"] != -100).sum().item()

        loss_sum += outputs.loss.item() * n
        token_sum += n

    assert token_sum > 0, "Training loader không có token được gán nhãn."

    return loss_sum / token_sum


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    y_true, y_pred = [], []
    loss_sum, token_sum = 0.0, 0

    for batch in loader:
        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        outputs = model(**batch)

        preds = outputs.logits.argmax(dim=-1)
        gold = batch["labels"]

        for pred, target in zip(preds, gold):
            mask = target != -100

            true_tags = [
                ID2LABEL[i]
                for i in target[mask].cpu().tolist()
            ]

            pred_tags = repair_bio([
                ID2LABEL[i]
                for i in pred[mask].cpu().tolist()
            ])

            y_true.append(true_tags)
            y_pred.append(pred_tags)

        n = (gold != -100).sum().item()

        loss_sum += outputs.loss.item() * n
        token_sum += n

    assert token_sum > 0, "Evaluation loader không có token được gán nhãn."

    loss = loss_sum / token_sum

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
        mode="strict",
        scheme=IOB2
    )

    micro_f1 = f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0,
        mode="strict",
        scheme=IOB2
    )

    report = classification_report(
        y_true,
        y_pred,
        digits=4,
        zero_division=0,
        mode="strict",
        scheme=IOB2
    )

    return loss, macro_f1, micro_f1, report

# 9. DECODE BIO TO JSON CONTRACT
def decode_bio_to_spans(text, word_spans, tags, token_scores):
    """
    Chuyển BIO thành entities theo JSON Contract.

    Mỗi entity gồm:
        id, start, end, text, label, score

    token_scores là xác suất của nhãn được chọn tại từng từ.
    """
    tags = repair_bio(tags)

    entities = []
    active, first = None, None

    def close(last):
        if active is not None:
            start = word_spans[first][0]
            end = word_spans[last][1]

            score = float(np.mean(token_scores[first:last + 1]))

            entities.append({
                "id": f"E{len(entities) + 1}",
                "start": start,
                "end": end,
                "text": text[start:end],
                "label": active,
                "score": round(score, 4)
            })

    for i, tag in enumerate(tags + ["O"]):
        if tag == "O":
            if active is not None:
                close(i - 1)
                active, first = None, None

            continue

        prefix, label = tag.split("-", 1)

        if prefix == "B" or active != label:
            if active is not None:
                close(i - 1)

            active, first = label, i

    return entities

# 10. FOLD 0 EVALUATION
@torch.no_grad()
def evaluate_fold0_once(
    model,
    records,
    tokenizer,
    device,
    batch_size=16
):
    """Đánh giá và xuất dự đoán Fold 0 trong cùng một lượt inference."""

    pairs = test_pairs

    loader = make_loader(
        features_from_pairs(pairs),
        batch_size=batch_size,
        shuffle=False
    )

    y_true, y_pred, predictions = [], [], []

    loss_sum, token_sum = 0.0, 0
    cursor = 0

    model.eval()

    for batch in loader:
        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        outputs = model(**batch)

        logits = outputs.logits
        gold = batch["labels"]
        pred_ids = logits.argmax(dim=-1)

        n = (gold != -100).sum().item()

        loss_sum += outputs.loss.item() * n
        token_sum += n

        current = pairs[cursor:cursor + len(gold)]

        for j, (s, enc) in enumerate(current):

            # Dùng word_idx_map để lấy vị trí subword đầu tiên.
            # Không phụ thuộc vào gold mask để giải mã dự đoán.
            positions = first_subword_positions(
                enc["word_idx_map"]
            )

            assert len(positions) > 0, (
                f"{s['sentence_id']}: không có từ hợp lệ sau encoding."
            )

            row_gold = gold[j, positions]

            assert torch.all(row_gold != -100), (
                f"{s['sentence_id']}: thiếu nhãn tại first-subword position."
            )

            true_tags = [
                ID2LABEL[int(x)]
                for x in row_gold.cpu().tolist()
            ]

            selected_ids = pred_ids[j, positions]

            pred_tags = repair_bio([
                ID2LABEL[int(x)]
                for x in selected_ids.cpu().tolist()
            ])

            # Xác suất của nhãn được model chọn tại từng từ.
            word_probs = torch.softmax(
                logits[j, positions, :],
                dim=-1
            )

            word_scores = word_probs.gather(
                1,
                selected_ids.unsqueeze(1)
            ).squeeze(1)

            word_scores = word_scores.detach().cpu().tolist()

            y_true.append(true_tags)
            y_pred.append(pred_tags)

            entities = decode_bio_to_spans(
                s["text"],
                enc["word_spans"],
                pred_tags,
                word_scores
            )

            predictions.append({
                "sentence_id": s["sentence_id"],
                "text": s["text"],
                "entities": entities
            })

        cursor += len(current)

    assert token_sum > 0, "Fold 0 không có token được gán nhãn."
    assert cursor == len(pairs), "Số câu dự đoán không khớp Fold 0."

    metrics = {
        "loss": loss_sum / token_sum,

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
            mode="strict",
            scheme=IOB2
        ),

        "micro_f1": f1_score(
            y_true,
            y_pred,
            average="micro",
            zero_division=0,
            mode="strict",
            scheme=IOB2
        )
    }

    report = classification_report(
        y_true,
        y_pred,
        digits=4,
        zero_division=0,
        mode="strict",
        scheme=IOB2
    )

    report_path = REPORT_DIR / "ner_fold0_classification_report.txt"
    prediction_path = REPORT_DIR / "ner_fold0_predictions.json"
    metrics_path = REPORT_DIR / "ner_fold0_metrics.json"

    report_path.write_text(report, encoding="utf-8")

    prediction_path.write_text(
        json.dumps(
            predictions,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\nFOLD 0 RESULTS")
    print(f"Loss:     {metrics['loss']:.5f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Micro F1: {metrics['micro_f1']:.4f}")

    print(report)
    print(f"Predictions: {prediction_path}")

    return metrics, predictions


# Cờ chỉ chuyển sang True sau khi đánh giá Fold 0 hoàn tất.
_FOLD0_EVALUATED = False

print("\nNER TRAIN SETUP: COMPLETE")
print("Best checkpoint:", BEST_DIR)
print("Reports:", REPORT_DIR)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

assert len(sanity_pairs) == 10, (
    f"Sanity cần đúng 10 câu, hiện có {len(sanity_pairs)}."
)

sanity_loader = make_loader(
    sanity_features,
    batch_size=2,
    shuffle=True
)

sanity_eval_loader = make_loader(
    sanity_features,
    batch_size=2,
    shuffle=False
)

# Khởi tạo model riêng cho sanity.
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABEL_LIST),
    id2label=ID2LABEL,
    label2id=LABEL2ID
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-5,
    weight_decay=0.0
)

print(f"\nDevice: {device}")
print("\nSTART SANITY TEST")

for epoch in range(1, 31):

    train_loss = train_one_epoch(
        model,
        sanity_loader,
        optimizer,
        scheduler=None,
        device=device
    )

    fit_loss, fit_macro, fit_micro, report = evaluate(
        model,
        sanity_eval_loader,
        device
    )

    print(
        f"Epoch {epoch:02d}/30 | "
        f"Train Loss: {train_loss:.5f} | "
        f"Fit Loss: {fit_loss:.5f} | "
        f"Macro F1: {fit_macro:.4f} | "
        f"Micro F1: {fit_micro:.4f}"
    )

sanity_pass = (
    fit_macro >= 0.99
    and fit_micro >= 0.99
    and fit_loss <= 0.05
)

print("\n", report)
print(
    "SANITY TEST:",
    "PASS" if sanity_pass else "FAIL"
)

# Giải phóng model sanity.
del model, optimizer
torch.cuda.empty_cache()

# =========================================================
# 1. PRE-TRAIN CHECKS
# =========================================================

assert sanity_pass, (
    "Sanity test chưa PASS. Không được train full."
)

if globals().get("_FOLD0_EVALUATED", False):
    raise RuntimeError(
        "Fold 0 đã được đánh giá trong kernel này."
    )

set_seed()

train_loader = make_loader(
    train_features,
    batch_size=16,
    shuffle=True
)

val_loader = make_loader(
    val_features,
    batch_size=16,
    shuffle=False
)


# =========================================================
# 2. INITIALIZE MODEL
# =========================================================

# Khởi tạo lại từ pretrained.
# Không sử dụng trọng số từ sanity test.

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABEL_LIST),
    id2label=ID2LABEL,
    label2id=LABEL2ID
).to(device)


# =========================================================
# 3. TRAINING CONFIGURATION
# =========================================================

EPOCHS, LR, PATIENCE = 15, 3e-5, 4

total_steps = EPOCHS * len(train_loader)
warmup_steps = int(0.1 * total_steps)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=0.01
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)


# =========================================================
# 4. TRAINING LOOP
# =========================================================

best_macro = -1.0
best_micro = -1.0
best_epoch = 0

patience_count = 0
history = []

print("\nSTART FULL TRAINING")

for epoch in range(1, EPOCHS + 1):

    train_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        scheduler,
        device
    )

    val_loss, val_macro, val_micro, val_report = evaluate(
        model,
        val_loader,
        device
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_macro_f1": val_macro,
        "val_micro_f1": val_micro
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.5f} | "
        f"Val Loss: {val_loss:.5f} | "
        f"Macro F1: {val_macro:.4f} | "
        f"Micro F1: {val_micro:.4f}"
    )

    # Ưu tiên Macro F1.
    # Nếu Macro F1 bằng nhau, dùng Micro F1 để phá hòa.
    # Không lưu checkpoint nếu Macro F1 bằng 0.

    if (
        val_macro > 0
        and (val_macro, val_micro) > (best_macro, best_micro)
    ):
        best_macro = val_macro
        best_micro = val_micro

        best_epoch = epoch
        patience_count = 0

        model.save_pretrained(BEST_DIR)
        tokenizer.save_pretrained(BEST_DIR)

        print("  -> Saved best checkpoint")

    else:
        patience_count += 1

    if patience_count >= PATIENCE:
        print(f"Early stopping tại epoch {epoch}.")
        break


assert best_epoch > 0, (
    "Không lưu được checkpoint tốt nhất. "
    "Val Macro F1 không đạt giá trị lớn hơn 0."
)


# =========================================================
# 5. SAVE TRAINING HISTORY
# =========================================================

history_path = REPORT_DIR / "ner_training_history.json"

with open(history_path, "w", encoding="utf-8") as f:
    json.dump(
        history,
        f,
        ensure_ascii=False,
        indent=2
    )

print(
    f"\nBEST EPOCH: {best_epoch} | "
    f"Val Macro F1: {best_macro:.4f} | "
    f"Val Micro F1: {best_micro:.4f}"
)


# =========================================================
# 6. LOAD BEST CHECKPOINT
# =========================================================

best_model = AutoModelForTokenClassification.from_pretrained(
    BEST_DIR
).to(device)


# =========================================================
# 7. EVALUATE FOLD 0 ONCE
# =========================================================

# Chỉ đánh dấu đã đánh giá sau khi hàm hoàn tất thành công.
test_metrics, fold0_predictions = evaluate_fold0_once(
    best_model,
    test_records,
    tokenizer,
    device
)

_FOLD0_EVALUATED = True

print("\nFOLD 0 EVALUATION: COMPLETE")
print("Checkpoint:", BEST_DIR)
print("Training history:", history_path)
print("Reports:", REPORT_DIR)
