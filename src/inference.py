import re
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

"""
try:
    from . import re_features
    from .ner_alignment import MODEL_NAME, encode_text, first_subword_positions, ID2LABEL
except ImportError:
    import re_features
    from ner_alignment import MODEL_NAME, encode_text, first_subword_positions, ID2LABEL
"""

ROOT = Path("/content/drive/MyDrive/NLP_Final_Project")
DEFAULT_NER_DIR = ROOT / "artifacts/ner_phobert/best_fold0_holdout"
DEFAULT_RE_DIR = ROOT / "artifacts/re_models"
MAX_LEN = 256
RE_LABELS = ["NO_RELATION", "WRITTEN_BY", "PUBLISHED_IN", "APPEARS_IN", "SET_IN"]

# Ánh xạ quan hệ dương theo loại thực thể head -> tail.
# CHAR->LOC và CHAR->TIME vẫn là cặp ứng viên trong re_features.py,
# nhưng chỉ được phép dự đoán NO_RELATION.
ALLOWED_SCHEMA = {
    ("WORK", "AUTHOR"): {"WRITTEN_BY"},
    ("WORK", "TIME"): {"PUBLISHED_IN"},
    ("CHAR", "WORK"): {"APPEARS_IN"},
    ("WORK", "LOC"): {"SET_IN"},
    ("CHAR", "LOC"): set(),
    ("CHAR", "TIME"): set(),
}

SENTENCE_BOUNDARY = re.compile(r"([.!?…]+[\"'”’»）)\]]*)(\s+)|(\r?\n)+")


class MLP(nn.Module):
    """Kiến trúc phải khớp tuyệt đối với MLP trong benchmark.py."""
    def __init__(self, d_in, hidden=32, n_classes=5):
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


def repair_bio(tags):
    fixed, previous = [], None
    for tag in tags:
        if tag == "O":
            fixed.append(tag)
            previous = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "I" and previous != label:
            prefix = "B"
        fixed.append(f"{prefix}-{label}")
        previous = label
    return fixed


def decode_bio_to_spans(text, word_spans, tags, token_scores):
    """Giải mã BIO, giữ tọa độ theo câu và score trung bình theo span."""
    tags = repair_bio(tags)
    entities, active, first = [], None, None

    def close(last):
        start, end = word_spans[first][0], word_spans[last][1]
        entities.append({
            "id": f"E{len(entities) + 1}",
            "start": start,
            "end": end,
            "text": text[start:end],
            "label": active,
            "score": round(float(np.mean(token_scores[first:last + 1])), 4)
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


def split_sentences_with_offsets(text):
    """Tách câu nhưng vẫn giữ offset chính xác trên raw_text ban đầu."""
    parts, cursor = [], 0

    def append_part(start, end):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            parts.append((text[start:end], start))

    for match in SENTENCE_BOUNDARY.finditer(text):
        cut = match.start(2) if match.group(2) else match.start(0)
        append_part(cursor, cut)
        cursor = match.end()

    append_part(cursor, len(text))
    return parts


def load_mlp_checkpoint(path, input_dim, n_classes, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    ckpt_dim = int(checkpoint.get("input_dim", input_dim))
    ckpt_hidden = int(checkpoint.get("hidden_dim", 32))
    ckpt_classes = int(checkpoint.get("n_classes", n_classes))
    if (ckpt_dim, ckpt_classes) != (input_dim, n_classes) or ckpt_hidden != 32:
        raise ValueError("MLP checkpoint không khớp metadata benchmark.")
    if checkpoint.get("labels", RE_LABELS) != RE_LABELS:
        raise ValueError("Thứ tự lớp trong MLP checkpoint không khớp RE_LABELS.")

    model = MLP(d_in=ckpt_dim, hidden=ckpt_hidden, n_classes=ckpt_classes)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


class LiteraryPipeline:
    def __init__(self, ner_dir=DEFAULT_NER_DIR, re_dir=DEFAULT_RE_DIR, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ner_dir, self.re_dir = Path(ner_dir), Path(re_dir)

        if not (self.ner_dir / "config.json").is_file():
            raise FileNotFoundError(f"Không tìm thấy NER checkpoint: {self.ner_dir}")

        required_re = ["preprocessor.joblib", "lr.joblib", "svm.joblib", "xgb.joblib", "mlp.pt", "meta.json"]
        missing = [name for name in required_re if not (self.re_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Thiếu RE artifacts trong {self.re_dir}: {missing}")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        self.ner_model = AutoModelForTokenClassification.from_pretrained(self.ner_dir).to(self.device).eval()
        self.re_encoder = AutoModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        self.re_encoder.requires_grad_(False)

        # re_features.py trong notebook hiện comment import encode_text.
        # Bind đúng hàm đã dùng để encode NER, tránh NameError khi trích RE features.
        re_features.encode_text = encode_text
        self.extract_sentence_pair_features = re_features.extract_sentence_pair_features
        self.valid_type_pairs = set(re_features.VALID_TYPE_PAIRS)
        if re_features.RE_LABELS != RE_LABELS:
            raise ValueError("RE_LABELS trong re_features.py không khớp benchmark.py.")

        self.preprocessor = joblib.load(self.re_dir / "preprocessor.joblib")
        self.meta = self._load_meta(self.re_dir / "meta.json")
        self.re_labels = self.meta["labels"]
        self.label2id = {label: i for i, label in enumerate(self.re_labels)}

        if self.re_labels != RE_LABELS:
            raise ValueError(f"RE label order không khớp benchmark: {self.re_labels}")
        if self.meta.get("probability_class_order", self.re_labels) != self.re_labels:
            raise ValueError("probability_class_order trong meta.json không khớp labels.")
        if self.meta["input_dim"] != self.meta["pca_components"] + self.meta["structural_dim"]:
            raise ValueError("RE input_dim không khớp PCA + structural features.")

        self.re_models = {}
        for name in ("lr", "svm", "xgb"):
            self.re_models[name] = joblib.load(self.re_dir / f"{name}.joblib")
        self.re_models["mlp"] = load_mlp_checkpoint(
            self.re_dir / "mlp.pt",
            input_dim=self.meta["input_dim"],
            n_classes=len(self.re_labels),
            device=self.device
        )

        if set(ALLOWED_SCHEMA) != self.valid_type_pairs:
            raise ValueError("ALLOWED_SCHEMA phải bao phủ chính xác VALID_TYPE_PAIRS.")
        for pair, labels in ALLOWED_SCHEMA.items():
            if not set(labels).issubset(self.label2id):
                raise ValueError(f"Schema chứa nhãn RE không tồn tại: {pair} -> {labels}")

        self.ner_id2label = {int(k): v for k, v in self.ner_model.config.id2label.items()}
        if len(self.ner_id2label) != self.ner_model.config.num_labels:
            raise ValueError("NER id2label không đầy đủ trong checkpoint.")
        expected_id2label = {int(k): v for k, v in ID2LABEL.items()}
        if self.ner_id2label != expected_id2label:
            raise ValueError("NER id2label trong checkpoint không khớp ner_alignment.py.")

    @staticmethod
    def _load_meta(path):
        import json
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _predict_ner(self, sent_text):
        enc = encode_text(sent_text, self.tokenizer, MAX_LEN)
        positions = first_subword_positions(enc["word_idx_map"])
        if not positions:
            return []

        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=self.device)
        attention_mask = torch.tensor([enc["attention_mask"]], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            logits = self.ner_model(input_ids=input_ids, attention_mask=attention_mask).logits[0]
            word_logits = logits[positions]
            selected_ids = word_logits.argmax(dim=-1)
            word_probs = torch.softmax(word_logits, dim=-1)
            token_scores = word_probs.gather(1, selected_ids.unsqueeze(1)).squeeze(1).cpu().tolist()

        tags = repair_bio([self.ner_id2label[int(i)] for i in selected_ids.cpu().tolist()])
        word_spans = enc["word_spans"][:len(tags)]
        return decode_bio_to_spans(sent_text, word_spans, tags, token_scores)

    def _predict_re_proba(self, model_name, X):
        model = self.re_models[model_name]
        if model_name == "mlp":
            with torch.inference_mode():
                x = torch.tensor(X, dtype=torch.float32, device=self.device)
                probs = torch.softmax(model(x), dim=1).cpu().numpy()
        else:
            raw = model.predict_proba(X)
            probs = np.zeros((len(X), len(self.re_labels)), dtype=np.float64)
            classes = np.asarray(model.classes_, dtype=int)
            if set(classes.tolist()) != set(range(len(self.re_labels))):
                raise ValueError(f"{model_name}: model không có đủ 5 lớp: {classes.tolist()}")
            probs[:, classes] = raw

        if probs.shape != (len(X), len(self.re_labels)):
            raise ValueError(f"RE probability shape không hợp lệ: {probs.shape}")
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError(f"{model_name}: xác suất RE không hợp lệ hoặc chưa chuẩn hóa.")
        return probs

    def _apply_schema(self, probs, pair_rows):
        masked = np.zeros_like(probs, dtype=np.float64)
        no_relation = self.label2id["NO_RELATION"]

        for i, row in enumerate(pair_rows):
            pair_type = (row["head_label"], row["tail_label"])
            allowed = ALLOWED_SCHEMA.get(pair_type, set())
            allowed_ids = [no_relation] + [self.label2id[label] for label in allowed]
            masked[i, allowed_ids] = probs[i, allowed_ids]
            total = masked[i].sum()
            if total <= 1e-12:
                masked[i, no_relation] = 1.0
            else:
                masked[i] /= total

        if not np.allclose(masked.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("Schema masking tạo ra hàng xác suất không chuẩn hóa.")
        return masked

    def predict(self, raw_text, model_name="mlp", conf_threshold=0.5):
        model_name = str(model_name).lower()
        if model_name not in self.re_models:
            raise ValueError(f"model_name phải thuộc {list(self.re_models)}, nhận được {model_name!r}")
        conf_threshold = float(conf_threshold)
        if not np.isfinite(conf_threshold) or not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold phải nằm trong [0, 1].")
        if not isinstance(raw_text, str):
            raise TypeError("raw_text phải là chuỗi.")

        all_entities, all_relations = [], []
        next_entity_id = 1

        for sent_index, (sent_text, sent_offset) in enumerate(split_sentences_with_offsets(raw_text), start=1):
            sentence_id = f"INPUT_{sent_index:04d}"
            sentence_entities = self._predict_ner(sent_text)
            if not sentence_entities:
                continue

            local_entities, absolute_by_id = [], {}
            for entity in sentence_entities:
                entity_id = f"E{next_entity_id}"
                next_entity_id += 1
                local = {**entity, "id": entity_id}
                local_entities.append(local)
                absolute_by_id[entity_id] = {
                    **local,
                    "sentence_id": sentence_id,
                    "start": local["start"] + sent_offset,
                    "end": local["end"] + sent_offset
                }

            all_entities.extend(absolute_by_id[e["id"]] for e in local_entities)
            if len(local_entities) < 2:
                continue

            X_sem, X_struct, _, pair_rows = self.extract_sentence_pair_features(
                sent_text, local_entities, self.re_encoder, self.tokenizer,
                self.device, relations_map=None, meta={"sentence_id": sentence_id}
            )
            if not pair_rows:
                continue

            X_sem = np.asarray(X_sem, dtype=np.float32)
            X_struct = np.asarray(X_struct, dtype=np.float32)
            if X_sem.shape != (len(pair_rows), self.meta["semantic_dim"]):
                raise ValueError(f"RE semantic feature shape sai: {X_sem.shape}")
            if X_struct.shape != (len(pair_rows), self.meta["structural_dim"]):
                raise ValueError(f"RE structural feature shape sai: {X_struct.shape}")

            X_sem_pca = self.preprocessor.transform(X_sem)
            X_final = np.concatenate([X_sem_pca, X_struct], axis=1).astype(np.float32)
            if X_final.shape[1] != self.meta["input_dim"]:
                raise ValueError(f"RE input dimension sai: {X_final.shape[1]}")

            probs = self._predict_re_proba(model_name, X_final)
            probs = self._apply_schema(probs, pair_rows)
            pred_ids = probs.argmax(axis=1)

            for row, pred_id, prob in zip(pair_rows, pred_ids, probs):
                if int(pred_id) == self.label2id["NO_RELATION"]:
                    continue
                score = float(prob[int(pred_id)])
                if score < conf_threshold:
                    continue

                head = absolute_by_id[str(row["head_id"])]
                tail = absolute_by_id[str(row["tail_id"])]
                all_relations.append({
                    "sentence_id": sentence_id,
                    "head_id": str(row["head_id"]),
                    "tail_id": str(row["tail_id"]),
                    "head_text": head["text"],
                    "tail_text": tail["text"],
                    "head_label": head["label"],
                    "tail_label": tail["label"],
                    "head_start": head["start"],
                    "head_end": head["end"],
                    "tail_start": tail["start"],
                    "tail_end": tail["end"],
                    "label": self.re_labels[int(pred_id)],
                    "score": round(score, 4)
                })

        return {"text": raw_text, "entities": all_entities, "relations": all_relations}


def load_pipeline(ner_dir=DEFAULT_NER_DIR, re_dir=DEFAULT_RE_DIR, device=None):
    """Factory để Streamlit bọc bằng @st.cache_resource."""
    return LiteraryPipeline(ner_dir=ner_dir, re_dir=re_dir, device=device)


def smoke_test_pipeline(pipeline, examples, conf_threshold=0.5):
    """Chạy 4 ca nghiệm thu qua cả 4 RE models và kiểm tra JSON Contract."""
    required = {"ove_multi_relation", "stoner_ambiguity", "long_sentence", "LIT_0552"}
    missing = required - set(examples)
    if missing:
        raise ValueError(f"Thiếu câu mẫu nghiệm thu: {sorted(missing)}")

    results = {}
    for case_name in sorted(required):
        text = examples[case_name]
        for model_name in ("lr", "svm", "xgb", "mlp"):
            result = pipeline.predict(text, model_name=model_name, conf_threshold=conf_threshold)
            entity_map = {e["id"]: e for e in result["entities"]}
            if len(entity_map) != len(result["entities"]):
                raise AssertionError(f"{case_name}/{model_name}: entity ID bị trùng.")
            for entity in result["entities"]:
                if not (0 <= entity["start"] < entity["end"] <= len(text)):
                    raise AssertionError(f"{case_name}/{model_name}: entity offset không hợp lệ: {entity}")
                if text[entity["start"]:entity["end"]] != entity["text"]:
                    raise AssertionError(f"{case_name}/{model_name}: entity text lệch raw_text: {entity}")
                if not 0.0 <= entity["score"] <= 1.0:
                    raise AssertionError(f"{case_name}/{model_name}: NER score ngoài [0, 1].")
            for relation in result["relations"]:
                if relation["head_id"] not in entity_map or relation["tail_id"] not in entity_map:
                    raise AssertionError(f"{case_name}/{model_name}: relation trỏ tới entity không tồn tại.")
                pair = (relation["head_label"], relation["tail_label"])
                if relation["label"] not in ALLOWED_SCHEMA.get(pair, set()):
                    raise AssertionError(f"{case_name}/{model_name}: vi phạm schema {pair} -> {relation['label']}.")
                if not 0.0 <= relation["score"] <= 1.0:
                    raise AssertionError(f"{case_name}/{model_name}: RE score ngoài [0, 1].")
            results[(case_name, model_name)] = result
            print(f"PASS: {case_name:20s} | {model_name.upper():4s} | E={len(result['entities']):2d} | R={len(result['relations']):2d}")
    return results

