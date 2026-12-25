# make_data.py : Task 1 splits, training copies against the training set's shortcuts and for likely shifts in new texts,
#                and four validation versions
# Input:  python make_data.py [lid.176.bin]      (from the task folder; lid.176.bin only while data/group_lang.csv is missing)
# Output: data/group_lang.csv (each group's language); data/splits/train.csv (90% of each language's groups + copies),
#         val_clean.csv (the other 10%), val_cleaned.csv (endings completed, ** and source noise removed), val_attack.csv
#         (DetectRL-X character attacks), val_shift.csv (opening-sentence crops; LGT paraphrased where data/paraphrases.csv has one)
# Steps: 1- texts, labels, languages  2- validation groups  3- edit buckets  4- a copy of 20% of training rows against the
#        label's shortcut  5- paraphrased LGT (data/paraphrases.csv, if present)  6- the HWT sources' noise in LGT and HLT copies,
#        as often as in HWT  7- crops and character attacks, the same share of every language and label  8- validation versions
import bisect, json, os, random, re, sys, unicodedata
from collections import Counter
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from transformers import AutoTokenizer

TRAIN, LANG, PARA, OUT = "data/train.json", "data/group_lang.csv", "data/paraphrases.csv", "data/splits"
SEED, VAL_SHARE, P_COPY, P_CROP, P_ATTACK, CROPS = 42, 0.10, 0.20, 0.20, 0.15, (64, 128, 256, 512)
FIELDS = {"human_written_text": 0, "llm_generated_text": 1, "llm_refined_text": 2}
END = re.compile(r"[.!?。！？؟…][\"”’»)\]]*$")
STOP = re.compile(r"[.!?。！？؟][\"”’»)\]]*(?=\s|$)")
BOUND = re.compile(r"[.!?؟][\"”’»)\]]*(?=\s)|[。！？][”’」』)\]]*")   # sentence ends inside a text (Chinese ones need no space)
MOJI = {"é": "Ã©", "è": "Ã¨", "ê": "Ãª", "à": "Ã\xa0", "â": "Ã¢", "ç": "Ã§", "ô": "Ã´", "ü": "Ã¼", "ö": "Ã¶", "ä": "Ã¤", "ß": "Ã\x9f",
        "ã": "Ã£", "õ": "Ãµ", "í": "Ã\xad", "ó": "Ã³", "ú": "Ãº", "á": "Ã¡", "î": "Ã®", "û": "Ã»", "ñ": "Ã±"}
LIG = {"fi": "ﬁ", "fl": "ﬂ", "ff": "ﬀ"}
AR = {"على": "عىل", "إلا": "إال", "الإ": "اإل", "الأ": "األ", "الا": "اال", "هذا": "ىذا", "هذه": "ىذه"}   # PDF lam-alef and ha breaks
NOISE, ENT = {"ar": AR, "moji": MOJI, "lig": LIG}, re.compile(r"&(?:nbsp|ensp|amp);")      # the HWT sources' noise kinds
SEEN = {**{k: "|".join(map(re.escape, p.values())) for k, p in NOISE.items()}, "ent": ENT.pattern}
HOMO = {**dict(zip("aceiopxyABCEHKMOPTX", "асеіорхуАВСЕНКМОРТХ")),                         # Latin -> Cyrillic look-alikes
        **{unicodedata.normalize("NFKC", chr(c)): chr(c) for c in range(0x2F00, 0x2FD6)},    # Chinese -> Kangxi radicals
        "ي": "ی", "ك": "ک", "ه": "ھ", **dict(zip("已未土人日天", "巳末士入曰夭"))}              # Arabic and Chinese look-alikes
ZW = ("​", "‌", "‍", "⁠")
rng = random.Random(SEED)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")


def complete_end(t):                                     # cut an unfinished last sentence back to the last full stop
    if END.search(t):
        return None
    cuts = [m.end() for m in STOP.finditer(t) if m.end() >= 0.5 * len(t)]
    return t[:cuts[-1]].rstrip() if cuts else None


def cut_mid(t, lang):                                    # leave a complete text unfinished, at 60–90% of its length
    k = int(len(t) * rng.uniform(0.6, 0.9))
    if lang != "zh":
        k = t.rfind(" ", 0, k)
    s = t[:k].rstrip()
    while s and (END.search(s) or s[-1] in ",،，、;；"):
        s = s[:-1].rstrip()
    return s if len(s) > 0.5 * len(t) else None


def strip_bold(t):
    return t.replace("**", "") if "**" in t else None


def unmoji(t):                                           # a whole-text mojibake (UTF-8 read as Latin-1) undone, or None
    try:
        s = t.replace("Ã ", "Ã\xa0").encode("latin-1").decode("utf-8")
        return s if s != t else None
    except UnicodeError:
        return None


def add_noise(t, src):                                   # the noise of a noisy HWT text src: its whole-text mojibake, then each
    s = t                                                #   pair it breaks at its own share of that pair's sites (broken Arabic
    if unmoji(src):                                      #   also merges 2% of words), then its entities
        s = s.encode("utf-8").decode("latin-1")
        s = s if "\xa0" in src else s.replace("\xa0", " ")
    for a, b in {**AR, **MOJI, **LIG}.items():
        if src.count(b):
            lv = src.count(b) / (src.count(a) + src.count(b))
            s = re.sub(a, lambda m: b if rng.random() < lv else m.group(0), s)
    if re.search(SEEN["ar"], src) and s != t:
        s = re.sub(" ", lambda m: "" if rng.random() < 0.02 else " ", s)
    for e in ENT.findall(src):                           # each after a random space
        i = rng.choice([m.end() for m in re.finditer(" ", s)] or [rng.randrange(len(s))])
        s = s[:i] + e + " " + s[i:]
    return s if s != t else None


def clean(t):                                            # the same noise taken out
    s = unmoji(t) or t
    for a, b in {**MOJI, **LIG, **AR}.items():
        s = s.replace(b, a)
    s = re.sub(r"\s*&(?:nbsp|ensp|amp);\s*", " ", s)
    return s if s != t else None


def perturb(t, lang):                                    # one DetectRL-X character attack on 15% of words (Chinese: characters)
    op = rng.choice(("insert", "homoglyph", "delete", "zero_width"))
    toks = list(t) if lang == "zh" else t.split(" ")
    for i, w in enumerate(toks):
        if not w or rng.random() >= 0.15:
            continue
        j = rng.randrange(len(w))
        if op == "insert":
            toks[i] = w[:j] + rng.choice(w) + w[j:]
        elif op == "homoglyph" and any(ch in HOMO for ch in w):
            j = rng.choice([n for n, ch in enumerate(w) if ch in HOMO])
            toks[i] = w[:j] + HOMO[w[j]] + w[j + 1:]
        elif op == "delete" and (len(w) > 1 or lang == "zh"):
            toks[i] = w[:j] + w[j + 1:]
        elif op == "zero_width":
            toks[i] = w[:j + 1] + rng.choice(ZW) + w[j + 1:]
    s = ("" if lang == "zh" else " ").join(toks)
    return s if s != t else None


def crop(t, n):                                          # the text's opening whole sentences, n/2 to n Qwen tokens
    ends = [m.end() for m in BOUND.finditer(t) if m.end() < len(t)]
    if not ends:
        return None
    tok_ends = [b for a, b in tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
    fit = [e for e in ends if n // 2 <= bisect.bisect_right(tok_ends, e) <= n]
    return t[:fit[-1]].rstrip() if fit else None


def shorten(t):                                          # a crop at a random DetectRL-X length (the next length up if none fits)
    n = rng.choice(CROPS)
    for m in CROPS[CROPS.index(n):]:
        s = crop(t, m)
        if s:
            return s
    return None


def row(r, **kw):
    return {**{k: v for k, v in r._asdict().items() if k != "Index"}, **kw}


def fill(g, fn, n, aug):                                 # n copies made by fn from random rows of g (rows it cannot change skipped)
    out = []
    for r in g.sample(frac=1, random_state=rng.randrange(2 ** 32)).itertuples():
        if len(out) < n and (s := fn(r)):
            out.append(row(r, id=f"{r.id}-{aug}", text=s, aug=aug))
    return out


# 1- texts, labels and each group's language (fastText lid.176, majority of its three texts, ties to the human text; saved)
recs = json.load(open(TRAIN, encoding="utf-8"))
if not os.path.exists(LANG):
    import fasttext
    lid = fasttext.load_model(sys.argv[1])
    langs = [Counter(l[0].replace("__label__", "") for l in lid.predict([re.sub(r"\s+", " ", r[f]) for f in FIELDS])[0]).most_common(1)[0][0]
             for r in recs]
    pd.DataFrame({"group_id": [r["group_id"] for r in recs], "lang": langs}).to_csv(LANG, index=False)
glang = pd.read_csv(LANG).set_index("group_id").lang
d = pd.DataFrame([{"id": f"{r['group_id']}-{y}", "group_id": r["group_id"], "lang": glang[r["group_id"]], "label": y, "text": r[f],
                   "aug": "none"} for r in recs for f, y in FIELDS.items()])

# 2- 10% of each language's groups for validation (seed 42)
val_groups = set()
for lang, g in d.drop_duplicates("group_id").groupby("lang"):
    ids = sorted(g.group_id)
    random.Random(SEED).shuffle(ids)
    val_groups |= set(ids[:round(VAL_SHARE * len(ids))])

# 3- edit buckets (targets of Qwen3.5-9B-Base in aigc_task1.py, not used for the submission): HWT 0, HLT 1 or 2 (character
#    similarity to its own HWT at or above, or below, its language's median over the training groups), LGT 3; copies, crops and
#    paraphrases keep their source's bucket
sim = d.group_id.map({r["group_id"]: Levenshtein.normalized_similarity(r["human_written_text"], r["llm_refined_text"]) for r in recs})
med = sim[~d.group_id.isin(val_groups)].groupby(d.lang).median()
d.insert(4, "bucket", np.select([d.label == 0, d.label == 1, sim >= d.lang.map(med)], [0, 3, 1], 2))
val, train = d[d.group_id.isin(val_groups)], d[~d.group_id.isin(val_groups)]

# 4- one changed copy for 20% of the training rows, against the label's shortcut
CHOICES = {0: (complete_end, clean), 1: (cut_mid,), 2: (complete_end, strip_bold)}
copies = []
for r in train.itertuples():
    if rng.random() >= P_COPY:
        continue
    fns = list(CHOICES[r.label])
    rng.shuffle(fns)
    for fn in fns:
        s = fn(r.text) if fn in (complete_end, strip_bold, clean) else fn(r.text, r.lang)
        if s:
            copies.append(row(r, id=f"{r.id}-{fn.__name__}", text=s, aug=fn.__name__))
            break

# 5- paraphrases of LGT texts of train.json (data/paraphrases.csv), if present: training groups' ones as copies (we took them out
#    again before training, see README.md), the others for val_shift
para = pd.read_csv(PARA, keep_default_na=False) if os.path.exists(PARA) else pd.DataFrame(columns=["id", "group_id", "lang", "text"])
pt = para[~para.group_id.isin(val_groups)]
paras = pt.assign(id=pt.id + "-paraphrase", label=1, bucket=3, aug="paraphrase")[list(d.columns)]
train = pd.concat([train, pd.DataFrame(copies), paras], ignore_index=True)

# 6- the HWT sources' noise (broken Arabic, mojibake, ligatures, entities) in copies of LGT and HLT originals, until each language's
#    LGT and HLT texts are noisy as often as its HWT texts; each copy carries the noise of a random noisy HWT text of that language
ANY = "|".join(SEEN.values())
noisy = []
for (lang, y), g in train[train.label > 0].groupby(["lang", "label"]):
    hw = train[(train.lang == lang) & (train.label == 0)].text
    has = list(hw[hw.str.contains(ANY)])
    h = len(has) / len(hw)
    n = round(max(0, h - g.text.str.contains(ANY).mean()) * len(g) / (1 - h))
    noisy += fill(g[g.aug == "none"], lambda r: add_noise(r.text, rng.choice(has)), n, "noise")
train = pd.concat([train, pd.DataFrame(noisy)], ignore_index=True)

# 7- copies of random texts, the same share of every language's and label's texts: opening-sentence crops, a quarter at each
#    DetectRL-X length (64, 128, 256, 512 Qwen tokens), and one DetectRL-X character attack
extra = []
for (lang, y), g in train.groupby(["lang", "label"]):
    for n in CROPS:
        extra += fill(g, lambda r: crop(r.text, n), round(P_CROP * len(g) / len(CROPS)), f"crop{n}")
    extra += fill(g, lambda r: perturb(r.text, r.lang), round(P_ATTACK * len(g)), "perturb")
train = pd.concat([train, pd.DataFrame(extra)], ignore_index=True)

# 8- four versions of the validation texts
cleaned = [clean(t) or t for t in (strip_bold(t) or t for t in (complete_end(t) or t for t in val.text))]
attack = [perturb(t, l) or t for t, l in zip(val.text, val.lang)]
pv = dict(zip(para.id, para.text))
shift = [(pv[i], "paraphrase") if i in pv else ((s, "crop") if (s := shorten(t)) else (t, "none")) for i, t in zip(val.id, val.text)]
os.makedirs(OUT, exist_ok=True)
train.to_csv(f"{OUT}/train.csv", index=False)
val.to_csv(f"{OUT}/val_clean.csv", index=False)
val.assign(text=cleaned, aug="cleaned").to_csv(f"{OUT}/val_cleaned.csv", index=False)
val.assign(text=attack, aug="attack").to_csv(f"{OUT}/val_attack.csv", index=False)
val.assign(text=[s for s, a in shift], aug=[a for s, a in shift]).to_csv(f"{OUT}/val_shift.csv", index=False)

print(f"groups: train {train.group_id.nunique():,}, val {val.group_id.nunique():,} | texts: train {len(train):,} (copies {len(copies):,}, "
      f"paraphrases {len(paras):,}, noise {len(noisy):,}, crops and attacks {len(extra):,}), val {len(val):,} per version")
print("train texts by label and change:", train.groupby(["label", "aug"]).size().to_dict())
print("edit-bucket similarity medians:", med.round(3).to_dict(), "| train texts by bucket:", train.bucket.value_counts().sort_index().to_dict())
print("val languages:", val.drop_duplicates("group_id").lang.value_counts().to_dict())
print("val texts changed: cleaned", int((pd.Series(cleaned) != val.text.to_numpy()).sum()), "| attack", int((pd.Series(attack) != val.text.to_numpy()).sum()),
      "| shift", Counter(a for s, a in shift))
