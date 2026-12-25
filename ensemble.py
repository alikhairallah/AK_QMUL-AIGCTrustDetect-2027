# ensemble.py : the submitted labels = the class with the highest mean probability over the two models
# Input:  python ensemble.py testp2      (CPU; after aigc_task1.py has scored data/testp2.json with both models)
# Output: prediction.json (one {"id", "label"} per test text, in the order of the test file)
# Steps: 1- macro-F1 of each model and of their mean on the validation versions  2- mean of the test probabilities, highest class
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

MODELS = ["gemma-4-31B_words1", "Qwen3.8-27B_words1"]    # folders in outputs/
P = ["p0", "p1", "p2"]                                   # HWT, LGT, HLT


def read(model, name):
    return pd.read_csv(f"outputs/{model}/{name}_probs.csv", dtype={"id": str}, keep_default_na=False, na_values=[""]).set_index("id")


# 1- the validation versions that both models have scored
for v in ("val_clean", "val_cleaned", "val_attack", "val_shift"):
    if all(os.path.exists(f"outputs/{m}/{v}_probs.csv") for m in MODELS):
        y = read(MODELS[0], v).label
        p = [read(m, v).loc[y.index, P].to_numpy(float) for m in MODELS]
        f1 = [100 * f1_score(y, x.argmax(1), average="macro") for x in (p[0], p[1], np.mean(p, 0))]
        print(f"{v}: macro-F1 {MODELS[0]} {f1[0]:.2f} | {MODELS[1]} {f1[1]:.2f} | mean {f1[2]:.2f} "
              f"({int((np.mean(p, 0).argmax(1) != y).sum())} of {len(y):,} texts wrong)")

# 2- the test file
test = sys.argv[1]
with open(f"data/{test}.json", encoding="utf-8") as f:
    ids = [r["id"] for r in json.load(f)]
p = np.mean([read(m, test).loc[[str(i) for i in ids], P].to_numpy(float) for m in MODELS], 0)
assert len(p) == len(ids) == len(set(ids)) and np.isfinite(p).all(), "duplicate ids, or missing or non-finite probabilities"
labels = p.argmax(1)
with open("prediction.json", "w", encoding="utf-8") as f:
    json.dump([{"id": i, "label": int(l)} for i, l in zip(ids, labels)], f, ensure_ascii=False)
print(f"prediction.json: {len(ids):,} labels, HWT {(labels == 0).sum()}, LGT {(labels == 1).sum()}, HLT {(labels == 2).sum()}")
