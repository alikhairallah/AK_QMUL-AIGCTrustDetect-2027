# ensemble.py : the submitted labels = the class with the highest mean probability over the two models
# Input:  python ensemble.py      (CPU; after aigc_task1.py has scored data/testp2.json with both models)
# Output: prediction.json (one {"id", "label"} per test text, in the order of the test file)
# Steps: 1- macro-F1 of each model and of their mean on the validation texts  2- mean of the test probabilities, highest class
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

MODELS = ["gemma-4-31B_words1", "Qwen3.8-27B_words1"]    # folders in outputs/
P = ["p0", "p1", "p2"]                                   # HWT, LGT, HLT


def read(model, name):
    return pd.read_csv(f"outputs/{model}/{name}_probs.csv", dtype={"id": str}, keep_default_na=False, na_values=[""]).set_index("id")


# 1- the validation texts
y = read(MODELS[0], "val_clean").label
p = [read(m, "val_clean").loc[y.index, P].to_numpy(float) for m in MODELS]
f1 = [100 * f1_score(y, x.argmax(1), average="macro") for x in (p[0], p[1], np.mean(p, 0))]
print(f"validation: macro-F1 {MODELS[0]} {f1[0]:.2f} | {MODELS[1]} {f1[1]:.2f} | mean {f1[2]:.2f} "
      f"({int((np.mean(p, 0).argmax(1) != y).sum())} of {len(y):,} texts wrong)")

# 2- the test texts
with open("data/testp2.json", encoding="utf-8") as f:
    ids = [r["id"] for r in json.load(f)]
p = np.mean([read(m, "testp2").loc[[str(i) for i in ids], P].to_numpy(float) for m in MODELS], 0)
assert len(p) == len(ids) == len(set(ids)) and np.isfinite(p).all(), "duplicate ids, or missing or non-finite probabilities"
labels = p.argmax(1)
with open("prediction.json", "w", encoding="utf-8") as f:
    json.dump([{"id": i, "label": int(l)} for i, l in zip(ids, labels)], f, ensure_ascii=False)
print(f"prediction.json: {len(ids):,} labels, HWT {(labels == 0).sum()}, LGT {(labels == 1).sum()}, HLT {(labels == 2).sum()}")
