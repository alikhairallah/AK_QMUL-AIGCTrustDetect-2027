# make_data.py : the Task 1 training texts, with altered copies against the training set's shortcuts and for likely shifts in new
#                texts, and the validation texts
# Input:  python make_data.py [lid.176.bin]      (from the task folder; lid.176.bin only while data/group_lang.csv is missing)
# Output: data/group_lang.csv (each group's language); data/splits/train.csv (the 85,329 texts we trained on: 90% of each
#         language's groups + copies), val_clean.csv (the other 10%)
# Steps: 1- texts, labels, languages  2- validation groups  3- a copy of up to 20% of the training texts against the label's
#        shortcut  4- the copies listed in copies.csv: the HWT sources' noise, crops, character attacks  5- files
import bisect, json, os, random, re, sys, unicodedata
from collections import Counter
import pandas as pd
from transformers import AutoTokenizer

TRAIN, LANG, COPIES, OUT = "data/train.json", "data/group_lang.csv", "copies.csv", "data/splits"
SEED, VAL_SHARE, P_COPY = 42, 0.10, 0.20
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
    return s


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
    return ("" if lang == "zh" else " ").join(toks)


def crop(t, n):                                          # the text's opening whole sentences, n/2 to n Qwen tokens
    ends = [m.end() for m in BOUND.finditer(t) if m.end() < len(t)]
    tok_ends = [b for a, b in tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
    fit = [e for e in ends if n // 2 <= bisect.bisect_right(tok_ends, e) <= n]
    return t[:fit[-1]].rstrip()


def row(r, **kw):
    return {**{k: v for k, v in r._asdict().items() if k != "Index"}, **kw}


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
val, train = d[d.group_id.isin(val_groups)], d[~d.group_id.isin(val_groups)]

# 3- one changed copy for up to 20% of the training texts (20% are drawn; a text that no change fits gets none), against the label's
#    shortcut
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

# 4- the copies listed in copies.csv, in its order. We chose their texts at random. noise: broken Arabic, mojibake, ligatures and
#    entities as in a random noisy HWT text of the same language, until its LGT and HLT texts have them about as often as its HWT texts.
#    crop64 to crop512: the opening sentences, up to that many Qwen tokens, for about 20% of every language's and label's texts (a
#    quarter at each length). perturb: one DetectRL-X character attack, for about 15% of them. skip: how many random numbers our run
#    drew before this copy, to choose the texts and for copies that we did not use
rows = {r["id"]: r for r in pd.concat([train, pd.DataFrame(copies)]).to_dict("records")}
ANY, noisy = "|".join(SEEN.values()), {}                 # language -> its noisy HWT texts
for r in rows.values():
    if r["label"] == 0 and re.search(ANY, r["text"]):
        noisy.setdefault(r["lang"], []).append(r["text"])
for c in pd.read_csv(COPIES).itertuples():
    src, aug = c.id.rsplit("-", 1)
    r = rows[src]
    rng.getrandbits(32 * c.skip)
    if aug == "noise":
        s = add_noise(r["text"], rng.choice(noisy[r["lang"]]))
    elif aug == "perturb":
        s = perturb(r["text"], r["lang"])
    else:
        s = crop(r["text"], int(aug[4:]))
    rows[c.id] = {**r, "id": c.id, "text": s, "aug": aug}
train = pd.DataFrame(list(rows.values()))

# 5- files
os.makedirs(OUT, exist_ok=True)
train.to_csv(f"{OUT}/train.csv", index=False)
val.to_csv(f"{OUT}/val_clean.csv", index=False)
print(f"groups: train {train.group_id.nunique():,}, val {val.group_id.nunique():,} | texts: train {len(train):,} "
      f"({(train.aug == 'none').sum():,} official, {(train.aug != 'none').sum():,} copies), val {len(val):,}")
print("train texts by label and change:", train.groupby(["label", "aug"]).size().to_dict())
