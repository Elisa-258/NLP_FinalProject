import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

#from ner_alignment import encode_text  # chạy: python src/re_features.py

ROOT = Path("/content/drive/MyDrive/NLP_Final_Project")
DATA_PATH = ROOT / "data/processed/dataset_clean.json"
MANIFEST_PATH = ROOT / "data/processed/split_manifest.json"  # đổi nếu bạn lưu chỗ khác
PRED_PATH = ROOT / "reports/ner_fold0_predictions.json"
FEAT_DIR = ROOT / "data/features"
MODEL_NAME = "vinai/phobert-base"  # bản gốc, KHÔNG dùng checkpoint NER để tránh rò rỉ

RE_LABELS = ["NO_RELATION", "WRITTEN_BY", "PUBLISHED_IN", "APPEARS_IN", "SET_IN"]
RE_LABEL2ID = {l: i for i, l in enumerate(RE_LABELS)}
VALID_TYPE_PAIRS = [  # thứ tự cố định vì dùng làm one-hot
    ("WORK", "AUTHOR"), ("CHAR", "WORK"), ("WORK", "TIME"),
    ("WORK", "LOC"), ("CHAR", "LOC"), ("CHAR", "TIME"),
]
EXPECTED_POS = {"WRITTEN_BY": 62, "PUBLISHED_IN": 31, "APPEARS_IN": 14, "SET_IN": 11}
EXPECTED_FOLD_POS = [22, 23, 11, 16, 46]  # ma trận RE của SEED = 100


def word_idxs(e, word_spans):
    """Chỉ số các từ giao với thực thể."""
    return [i for i, (s, t) in enumerate(word_spans) if t > e["start"] and s < e["end"]]


def between(a, b):
    """(lo, hi): các chỉ số nằm kẹp giữa hai thực thể là lo..hi-1, rỗng nếu lo >= hi."""
    return min(max(a), max(b)) + 1, max(min(a), min(b))


def extract_sentence_pair_features(text, entities, encoder, tokenizer, device, relations_map=None, meta=None):
    """Dùng chung cho Gold, Fold 0 dự đoán và Demo. Trả về (x_sem, x_struct, y, rows)."""
    pairs = [
        (a, b) for a in entities for b in entities
        if a["id"] != b["id"] and (a["label"], b["label"]) in VALID_TYPE_PAIRS
    ]
    if not pairs:  # không cần chạy PhoBERT
        return [], [], [], []

    enc = encode_text(text, tokenizer)
    ids = torch.tensor([enc["input_ids"]], device=device)
    mask = torch.tensor([enc["attention_mask"]], device=device)
    with torch.no_grad():  # chạy đúng 1 lần, mọi cặp trong câu dùng chung H
        H = encoder(input_ids=ids, attention_mask=mask).last_hidden_state[0].cpu().numpy()

    # thực thể -> (chỉ số từ, chỉ số subword); word_idx_map đã gắn từ cho MỌI subword
    where = {}
    for e in {x["id"]: x for p in pairs for x in p}.values():
        w = word_idxs(e, enc["word_spans"])
        sub = [k for k, wi in enumerate(enc["word_idx_map"]) if wi in w]
        if not sub:
            raise ValueError(f"thực thể không có subword (bị cắt hoặc lệch biên): {e}")
        where[e["id"]] = (w, sub)

    out = ([], [], [], [])
    for a, b in pairs:
        (w1, s1), (w2, s2) = where[a["id"]], where[b["id"]]
        lo, hi = between(s1, s2)
        v_ctx = H[lo:hi].mean(0) if lo < hi else H[0]  # hai thực thể sát nhau -> dùng <s>, tránh NaN
        x_sem = np.concatenate([H[s1].mean(0), H[s2].mean(0), v_ctx]).astype(np.float32)

        lo_w, hi_w = between(w1, w2)
        x_struct = np.zeros(8, np.float32)
        x_struct[VALID_TYPE_PAIRS.index((a["label"], b["label"]))] = 1.0
        x_struct[6] = float(a["start"] < b["start"])
        x_struct[7] = max(hi_w - lo_w, 0) / max(len(enc["words"]), 1)

        out[0].append(x_sem)
        out[1].append(x_struct)
        if relations_map is not None:
            out[2].append(RE_LABEL2ID[relations_map.get((a["id"], b["id"]), "NO_RELATION")])
        out[3].append({
            **(meta or {}),
            "head_id": a["id"], "tail_id": b["id"],
            "head_text": a["text"], "tail_text": b["text"],
            "head_label": a["label"], "tail_label": b["label"],
        })
    return out


def run_pass(items, encoder, tokenizer, device):
    """items: (text, entities, relations_map, meta). Gom lỗi hết rồi mới dừng."""
    sem, struct, y, rows, errors = [], [], [], [], []
    for text, entities, rel, meta in items:
        try:
            r = extract_sentence_pair_features(text, entities, encoder, tokenizer, device, rel, meta)
        except (ValueError, KeyError) as e:
            errors.append(f"{meta['sentence_id']}: {e}")
            continue
        for acc, part in zip((sem, struct, y, rows), r):
            acc.extend(part)
    assert not errors, "\n".join(errors)
    return np.stack(sem), np.stack(struct), np.array(y) if y else None, rows


def gate_arrays(name, X_sem, X_struct):
    """Cổng 1: kích thước và NaN/Inf."""
    n = len(X_sem)
    finite = bool(np.isfinite(X_sem).all() and np.isfinite(X_struct).all())
    print(f"CỔNG 1 [{name}]: X_sem{X_sem.shape}, X_struct{X_struct.shape}, hữu hạn={finite}")
    assert X_sem.shape == (n, 2304) and X_struct.shape == (n, 8) and finite, "CỔNG 1 FAIL"


def save(name, X_sem, X_struct, y, rows):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {"X_sem": X_sem, "X_struct": X_struct}  # tách sẵn, PCA chỉ áp lên X_sem
    if y is not None:
        arrays["y"] = y
    np.savez_compressed(FEAT_DIR / f"{name}.npz", **arrays)
    with open(FEAT_DIR / f"{name}_meta.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    encoder = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        info = {s["sentence_id"]: s for s in json.load(f)["sentences"]}

    # Lượt 1: thực thể vàng trên toàn bộ câu
    items, gold = [], set()
    for s in data:
        rel = {(r["from_id"], r["to_id"]): r["labels"][0] for r in s["relations"]}
        gold |= {(s["sentence_id"], *k) for k in rel}
        ents = [{"id": k, **v} for k, v in s["entities"].items()]
        meta = {"sentence_id": s["sentence_id"], **{k: info[s["sentence_id"]][k] for k in ("doc_id", "fold")}}
        items.append((s["text"], ents, rel, meta))
    X_sem, X_struct, y, rows = run_pass(items, encoder, tokenizer, device)

    gate_arrays("gold", X_sem, X_struct)

    # Cổng 2: quan hệ vàng không được rơi mất (sai hướng hoặc cặp loại không hợp lệ)
    got = {(r["sentence_id"], r["head_id"], r["tail_id"]) for r in rows}
    assert not gold - got, f"Quan hệ vàng không thành cặp ứng viên: {sorted(gold - got)}"
    pos = Counter(RE_LABELS[v] for v in y if v)
    n_neg = int((y == 0).sum())
    print(f"CỔNG 2: dương={dict(pos)} (tổng {sum(pos.values())}), NO_RELATION={n_neg} (kỳ vọng 150)")
    assert dict(pos) == {k: v for k, v in EXPECTED_POS.items() if v}, "CỔNG 2 FAIL"

    # Cổng 3: số cặp dương theo fold
    folds = np.array([r["fold"] for r in rows])
    by_fold = np.bincount(folds[y > 0], minlength=5).tolist()
    print(f"CỔNG 3: cặp dương theo fold={by_fold}, kỳ vọng={EXPECTED_FOLD_POS}")
    assert by_fold == EXPECTED_FOLD_POS, "CỔNG 3 FAIL"
    save("re_gold_features", X_sem, X_struct, y, rows)

    # Lượt 2: thực thể do NER dự đoán trên Fold 0
    with open(PRED_PATH, encoding="utf-8") as f:
        preds = json.load(f)
    assert all(info[p["sentence_id"]]["fold"] == 0 for p in preds), "Có câu không thuộc Fold 0"
    items = [
        (p["text"], p["entities"], None,
         {"sentence_id": p["sentence_id"], **{k: info[p["sentence_id"]][k] for k in ("doc_id", "fold")}})
        for p in preds
    ]
    X_sem, X_struct, y, rows = run_pass(items, encoder, tokenizer, device)
    gate_arrays("fold0_pred", X_sem, X_struct)
    save("re_fold0_pred_features", X_sem, X_struct, y, rows)


if __name__ == "__main__":
    main()
