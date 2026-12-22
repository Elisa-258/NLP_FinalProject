import json
import unicodedata
import warnings
from collections import Counter
from itertools import combinations

import pandas as pd
from sklearn.model_selection import StratifiedKFold

RE_LABELS = ["SET_IN", "APPEARS_IN", "PUBLISHED_IN", "WRITTEN_BY"]
PRIORITY =  ["NONE"] # Sắp xếp từ hiếm tới phổ biến
SEEDS, N_SPLITS = range(200), 5
TOL = 0.10  # khoảng 10%
# Nhãn đại diện hiếm (< 5 bài) là bình thường, tắt cảnh báo để không trôi kết quả
warnings.filterwarnings("ignore", message="The least populated class")


def normalize(title):
    return " ".join(unicodedata.normalize("NFC", title).lower().split())


with open("dataset_clean.json", encoding="utf-8") as f:
    data = json.load(f)

# doc_id
titles = [normalize(s["article_title"]) for s in data]
doc_of = {t: f"DOC_{i:03d}" for i, t in enumerate(sorted(set(titles)), 1)}
assert len(doc_of) == 22, f"Có {len(doc_of)} bài, cần 22:\n" + "\n".join(map(repr, doc_of))
doc_ids = [doc_of[t] for t in titles]
docs = sorted(doc_of.values())

# Đếm nhãn theo từng bài (định dạng: entities là dict, mỗi relation có list "labels")
re_count = {d: Counter() for d in docs}
ner_count = {d: Counter() for d in docs}
for d, s in zip(doc_ids, data):
    re_count[d].update(l for r in s["relations"] for l in r["labels"])
    ner_count[d].update(e["label"] for e in s["entities"].values())

re_df = pd.DataFrame.from_dict(re_count, orient="index").fillna(0).astype(int)
ner_df = pd.DataFrame.from_dict(ner_count, orient="index").fillna(0).astype(int)
assert set(re_df) == set(RE_LABELS), f"Nhãn RE không khớp: {list(re_df)}"
assert ner_df.shape[1] == 5, f"Cần 5 nhãn NER, có: {list(ner_df)}"
counts = pd.concat([re_df[RE_LABELS], ner_df], axis=1).loc[docs]

# Nhãn phân tầng cấp bài
doc_label = [next((l for l in RE_LABELS if re_count[d][l]), "NONE") for d in docs]

# Nhãn nằm trong >= 5 bài thì bắt buộc có mặt ở cả 5 fold
required = counts.columns[(counts > 0).sum() >= N_SPLITS]


def split(seed):
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    fold = pd.Series(0, index=docs)
    for k, (_, test) in enumerate(skf.split(docs, doc_label)):
        fold.iloc[test] = k
    return fold


def score(seed):
    # Ưu tiên: ít ô bằng 0 -> Fold 0 gần 20% -> toàn bảng đều
    table = counts.groupby(split(seed)).sum()
    dev = (table / table.sum() - 1 / N_SPLITS).abs()
    return (table[required] == 0).sum().sum(), dev.loc[0].max(), dev.sum().sum()


seed = min(SEEDS, key=score)
doc_fold = split(seed).to_dict()

manifest = {
    "seed": seed,
    "n_splits": N_SPLITS,
    "documents": {
        d: {"title": t, "label": doc_label[docs.index(d)], "fold": doc_fold[d]}
        for t, d in doc_of.items()
    },
    "sentences": [
        {"sentence_id": s["sentence_id"], "doc_id": d, "fold": doc_fold[d]}
        for s, d in zip(data, doc_ids)
    ],
}
with open("split_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

table = counts.groupby(pd.Series(doc_fold)).sum().rename_axis("fold")
print(f"SEED được chọn: {seed}")

# Kiểm tra trên chính manifest xuất ra - có doc_id nằm qua nhiều fold không
fold_docs = [{s["doc_id"] for s in manifest["sentences"] if s["fold"] == k} for k in range(N_SPLITS)]
leaks = [(a, b) for a, b in combinations(range(N_SPLITS), 2) if fold_docs[a] & fold_docs[b]]
assert not leaks, f"Có rò rỉ giữa các fold: {leaks}"
print("\nKhông trùng doc_id giữa các fold")
print("Số bài mỗi fold:", [len(x) for x in fold_docs])

# Cổng 2: ma trận fold x nhãn
print("\nMa trận RE")
print(table[RE_LABELS].to_string())
print("\nMa trận NER")
print(table[ner_df.columns].to_string())
zeros = [(k, l) for l in required for k in table.index if table.at[k, l] == 0]
print("Kết quả:", f"FAIL, ô bằng 0: {zeros}" if zeros else "PASS")
exempt = list(counts.columns.difference(required))
if exempt:
    print(exempt)

# Fold 0 làm tập Test cố định
share = table.loc[0] / table.sum()
ok = (table.loc[0] > 0) & ((share - 1 / N_SPLITS).abs() <= TOL + 1e-9)
report = pd.DataFrame({
    "Fold 0": table.loc[0],
    "tổng": table.sum(),
    "tỷ lệ %": (share * 100).round(1),
    "đạt": ok.map({True: "PASS", False: "FAIL"}),
})
print("\nFold 0")
print(report.to_string())
print("Kết quả:", "PASS" if ok.all() else "FAIL")
