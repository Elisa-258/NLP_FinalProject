#!pip install -q transformers pyvi
from huggingface_hub import login

login()
import json
from pathlib import Path
from pyvi import ViTokenizer
from transformers import AutoTokenizer

DATA_PATH = Path("/content/drive/MyDrive/NLP_Final_Project/data/processed/dataset_clean.json")  # chạy từ thư mục gốc dự án
MODEL_NAME = "vinai/phobert-base"
N_SENTENCES, N_ENTITIES = 1003, 958

# Khóa cứng để ID không đổi theo dữ liệu (sau này chuyển sang src/config.py)
NER_LABELS = ["AUTHOR", "CHAR", "LOC", "TIME", "WORK"]
LABEL_LIST = ["O"] + [f"{p}-{l}" for l in NER_LABELS for p in "BI"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = dict(enumerate(LABEL_LIST))


def get_word_spans(text, seg_tokens):
    """Tìm (start, end) của từng từ pyvi trên câu GỐC."""
    spans, cursor = [], 0
    for tok in seg_tokens:
        start = None
        for ch in tok.replace("_", ""):  # "_" chỉ bỏ khi dò tọa độ
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if text[cursor : cursor + 1] != ch:
                raise ValueError(f"lệch ký tự ở tok={tok!r}, vị trí {cursor}: {text[cursor:cursor+10]!r}")
            start = cursor if start is None else start
            cursor += 1
        if start is None:  # token chỉ gồm "_"
            raise ValueError(f"token rỗng sau khi bỏ '_': {tok!r}")
        spans.append((start, cursor))
    return spans


def encode_text(text, tokenizer, max_len=256):
    """Mã hóa văn bản thuần, dùng chung cho train và inference."""
    raw_words = ViTokenizer.tokenize(text).split()

    # Tách dấu câu dính ở cuối token
    words = []
    for token in raw_words:
        end = len(token)

        while end > 0 and token[end - 1] in ".,?":
            end -= 1

        if 0 < end < len(token):
            words.extend([token[:end], token[end:]])
        else:
            words.append(token)

    word_spans = get_word_spans(text, words)

    input_ids, word_idx_map = [tokenizer.bos_token_id], [-1]
    for i, word in enumerate(words):
        subwords = tokenizer.tokenize(word)  # giữ nguyên "_"
        sub_ids = tokenizer.convert_tokens_to_ids(subwords) if subwords else [tokenizer.unk_token_id]

        if len(input_ids) + len(sub_ids) > max_len - 1:
            break

        input_ids += sub_ids
        word_idx_map += [i] * len(sub_ids)

    input_ids.append(tokenizer.eos_token_id)
    word_idx_map.append(-1)

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "words": words,
        "word_spans": word_spans,
        "word_idx_map": word_idx_map,
    }


def first_subword_positions(word_idx_map):
    """Vị trí subword đầu của mỗi từ (dùng khi gán nhãn và khi giải mã NER)."""
    return [k for k, w in enumerate(word_idx_map) if w >= 0 and w != word_idx_map[k - 1]]


def add_labels(encoding, text, entities):
    """Chỉ dùng khi có nhãn vàng: thêm labels và boundary_issues."""
    word_spans = encoding["word_spans"]
    word_labels = ["O"] * len(word_spans)
    boundary_issues = []
    for e in sorted(entities.values(), key=lambda e: e["start"]):
        if e["label"] not in NER_LABELS:
            raise ValueError(f"nhãn lạ: {e}")
        idx = [i for i, (s, t) in enumerate(word_spans) if t > e["start"] and s < e["end"]]
        if not idx:
            raise ValueError(f"thực thể không khớp từ nào: {e}")
        # BIO phẳng: hai thực thể chung một từ sẽ ghi đè nhau -> báo lỗi
        if any(word_labels[i] != "O" for i in idx):
            raise ValueError(f"thực thể chồng/chung token: {e}")
        for n, i in enumerate(idx):
            word_labels[i] = ("B-" if n == 0 else "I-") + e["label"]
        # Biên thực thể cắt giữa một từ pyvi: nhãn bị nới rộng
        span = (word_spans[idx[0]][0], word_spans[idx[-1]][1])
        if span != (e["start"], e["end"]):
            boundary_issues.append((e["text"], text[span[0] : span[1]]))

    word_idx_map = encoding["word_idx_map"]
    labels = [-100] * len(word_idx_map)
    for k in first_subword_positions(word_idx_map):
        labels[k] = LABEL2ID[word_labels[word_idx_map[k]]]
    return {**encoding, "labels": labels, "boundary_issues": boundary_issues}


def pick_hard_sentences(data, n=5):
    """Mỗi loại ca khó lấy 1 câu, sau đó lấp cho đủ n."""
    def ents(s):
        return list(s["entities"].values())

    def has_stoner(s, label):
        return any("Stoner" in e["text"] and e["label"] == label for e in ents(s))

    rules = [
        lambda s: any("'" in e["text"] or "’" in e["text"] for e in ents(s)),
        lambda s: any(e["label"] == "WORK" and "," in e["text"] for e in ents(s)),
        lambda s: has_stoner(s, "WORK"),
        lambda s: has_stoner(s, "CHAR"),
    ]
    picked = {}
    for rule in rules:
        match = next((s for s in data if rule(s) and s["sentence_id"] not in picked), None)
        if match:
            picked[match["sentence_id"]] = match
        else:
            print("Cảnh báo: không tìm thấy câu cho một loại ca khó")
    for s in data:
        if len(picked) >= n:
            break
        if any(rule(s) for rule in rules):
            picked[s["sentence_id"]] = s
    return list(picked.values())


def main():
    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) == N_SENTENCES, f"Có {len(data)} câu, cần {N_SENTENCES}"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

    # Cổng 1: quét toàn bộ, gom hết lỗi rồi mới dừng
    results, errors = {}, []
    for s in data:
        try:
            encoding = encode_text(s["text"], tokenizer)
            results[s["sentence_id"]] = add_labels(encoding, s["text"], s["entities"])
        except ValueError as e:
            errors.append(f"{s['sentence_id']}: {e}")
    print(f"CỔNG 1: {len(results)}/{len(data)} câu khớp, {len(errors)} lỗi")
    assert not errors, "\n".join(errors)

    # Assertion 1: độ dài đồng nhất, mỗi từ không bị cắt có đúng 1 nhãn
    n_cut = 0
    for sid, r in results.items():
        lengths = {len(r[k]) for k in ("input_ids", "attention_mask", "labels", "word_idx_map")}
        assert len(lengths) == 1, f"{sid}: lệch độ dài {lengths}"
        kept = len(set(r["word_idx_map"]) - {-1})
        assert sum(x != -100 for x in r["labels"]) == kept, f"{sid}: số nhãn khác số từ"
        n_cut += len(r["words"]) - kept
    print(f"ASSERTION 1: PASS (số từ bị cắt do max_len: {n_cut})")

    # Cổng 2: đếm B- trên labels cuối cùng (bắt được cả thực thể bị cắt do max_len)
    b_ids = {i for l, i in LABEL2ID.items() if l.startswith("B-")}
    n_b = sum(x in b_ids for r in results.values() for x in r["labels"])
    n_gold = sum(len(s["entities"]) for s in data)
    print(f"\nCỔNG 2: B- = {n_b}, thực thể gốc = {n_gold}, EDA = {N_ENTITIES}")
    issues = [(sid, *x) for sid, r in results.items() for x in r["boundary_issues"]]
    print(f"Thực thể lệch biên token: {len(issues)}")
    for sid, gold, got in issues:
        print(f"  {sid}: gốc={gold!r} | theo token={got!r}")
    assert n_b == n_gold == N_ENTITIES, "CỔNG 2 FAIL"
    print("CỔNG 2: PASS")

    # Cổng 3: soi mắt
    print("\nCỔNG 3: seg_token | text[start:end] | bio_tag | subwords")
    for s in pick_hard_sentences(data):
        r = results[s["sentence_id"]]
        tags = {r["word_idx_map"][k]: ID2LABEL[r["labels"][k]] for k in first_subword_positions(r["word_idx_map"])}
        print(f"\n--- {s['sentence_id']}: {s['text']}")
        for i, (tok, (a, b)) in enumerate(zip(r["words"], r["word_spans"])):
            print(f"{tok:<22} | {s['text'][a:b]:<22} | {tags.get(i, '(bị cắt)'):<8} | {tokenizer.tokenize(tok)}")


if __name__ == "__main__":
    main()