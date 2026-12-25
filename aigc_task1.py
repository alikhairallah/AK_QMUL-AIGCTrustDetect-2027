# =====================================================================================
# aigc_task1.py : AIGCTrustDetect Task 1 (0 HWT, 1 LGT, 2 HLT), one 16-bit LoRA-fine-tuned decoder with a linear head on the
#                 last token, optionally a second head on every token that learns which words an LLM wrote
# Input:  python aigc_task1.py --model Qwen/Qwen3.8-27B | google/gemma-4-31B | Qwen/Qwen3.5-9B-Base
#                              [--epochs N] [--words W] [--originals] [--leave pt,ar] [--seed S] [--polished S]
#         (the same line again resumes a lost session; after a test file is put in data/, it scores it with the saved model)
# Output: outputs/<model>[_options]/ log.txt, final/ (saved model), ckpt.pt (while training), val_<version>_probs.csv,
#         <test>_probs.csv, heldout_probs.csv (with --leave); with N > 1 also <file>_ep<e>_probs.csv after each earlier epoch
# Steps: 1- data  2- model: the saved one, or a new one trained for N epochs  3- probabilities of the validation versions, the
#        left-out languages and the released test files (p0 HWT, p1 LGT, p2 HLT; with --words also the share of LLM words)
# =====================================================================================

# ==== LIBRARIES
import argparse, json, logging, math, os, re, sys, time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model

# ==== ARGUMENTS
MODELS = {"Qwen/Qwen3.8-27B": 3, "google/gemma-4-31B": 3, "Qwen/Qwen3.5-9B-Base": 4}   # head outputs; 4 = HWT | HLT light edit | HLT heavy edit | LGT
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MODELS))
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--words", type=float, default=0, help="weight of the word loss (0 = no word head)")
ap.add_argument("--originals", action="store_true", help="train on the original texts only, without the altered copies")
ap.add_argument("--leave", default="", help="languages kept out of training, scored on all their texts (e.g. pt,ar)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--polished", type=float, help="add the kept polish.py texts with similarity to their human text of at least this (0 = all)")
args = ap.parse_args()

# ==== CONFIGURATIONS
MODEL, NOUT, EPOCHS, WORDS, LEAVE = args.model, MODELS[args.model], args.epochs, args.words, [l for l in args.leave.split(",") if l]
SEED, BATCH, LR, WARMUP, MAX_LEN = args.seed, 8, 1e-4, 0.05, 2048
TOKENS = 16384 if torch.cuda.get_device_properties(0).total_memory > 90e9 else 8192   # padded tokens per pass; longer batches are split
EVAL_BATCH, SAVE_EVERY = 16, 1000
VERSIONS, TESTS, SPANS, POLISHED = ["clean", "cleaned", "attack", "shift"], ["testp1", "testp2"], "data/splits/changed.csv", "data/splits/polished.csv"
NAME = MODEL.split("/")[-1] + (f"_{EPOCHS}ep" if EPOCHS != 1 else "") + (f"_words{WORDS:g}" if WORDS else "") \
       + ("_originals" if args.originals else "") + (f"_without_{'_'.join(LEAVE)}" if LEAVE else "") + (f"_seed{SEED}" if SEED != 42 else "") \
       + (f"_polished{args.polished:g}" if args.polished is not None else "")
OUT = Path("outputs") / NAME
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(OUT / "log.txt", encoding="utf-8"), logging.StreamHandler(sys.stdout)])
torch.backends.cuda.enable_cudnn_sdp(False)              # cuDNN attention gives NaN gradients on the H100 in torch 2.14 (#196861)
WORD = re.compile(r"[\u3400-\u9fff\u0e00-\u0e7f]|\w+|\s+|[^\w\s]")   # words, spaces and marks; Chinese and Thai by character


def ver(p):
    try:
        return version(p)
    except Exception:
        return "none"


def changed(human, refined):
    """Character spans of the refined text that the LLM wrote (changed or added words); a kept stretch of one or two words
    between changes counts as changed."""
    from rapidfuzz.distance import Levenshtein
    a, b = WORD.findall(human), WORD.findall(refined)
    ends = np.cumsum([0] + [len(w) for w in b]); m = np.ones(len(refined), np.int8)
    for o in Levenshtein.opcodes(a, b):
        if o.tag == "equal" and (o.dest_end - o.dest_start > 4 or o.dest_start == 0 or o.dest_end == len(b)):
            m[ends[o.dest_start]:ends[o.dest_end]] = 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], m, [0]])))
    return " ".join(f"{s}-{e}" for s, e in zip(edges[::2], edges[1::2]))


def spans():
    """id -> LLM-written character spans of every HLT training text, from data/splits/changed.csv (made here if missing, from
    each group's original HWT; the noise and attack copies get none: their changes are ours, not the LLM's)."""
    if not os.path.exists(SPANS):
        df = pd.read_csv("data/splits/train.csv", keep_default_na=False)
        hw = df[(df.label == 0) & (df.aug == "none")].set_index("group_id").text
        r = df[(df.label == 2) & ~df.aug.isin(["noise", "perturb"])]
        pd.DataFrame({"id": r.id, "spans": [changed(hw[g], t) for g, t in zip(r.group_id, r.text)]}).to_csv(SPANS, index=False)
    sp = dict(pd.read_csv(SPANS, keep_default_na=False).values)
    if os.path.exists(POLISHED):                        # polish.py's texts carry their own spans
        p = pd.read_csv(POLISHED, keep_default_na=False); sp.update(zip(p.id, p.spans))
    return sp


def build(saved=None):
    """Backbone + LoRA on its text model (new, or the saved final model) + linear head on the last real token (+ word head)."""
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    full, info = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
                                           output_loading_info=True)   # FA2 rejects Gemma's head_dim 512
    text = getattr(full, "language_model", full)             # text model only: the vision tower is unused
    missing = [k for k in info["missing_keys"] if text is full or "language_model" in k]
    assert not missing, f"language weights NOT loaded (would train on random weights): {missing[:5]}"
    full.requires_grad_(False)
    full.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    hidden = full.config.get_text_config().hidden_size
    if saved is None:
        text = get_peft_model(text, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                               task_type="FEATURE_EXTRACTION", target_modules="all-linear"))
    else:
        text = PeftModel.from_pretrained(text, saved / "lora")   # peft only WARNS on unmatched keys -> check
        assert all(p.abs().sum() > 0 for n, p in text.named_parameters() if "lora_B" in n), "saved LoRA NOT loaded"

    class Clf(nn.Module):
        def __init__(s, text):
            super().__init__(); s.text = text
            s.head = nn.Linear(hidden, NOUT).float().cuda()
            s.words = nn.Linear(hidden, 1).float().cuda() if WORDS else None
        def forward(s, ii, am):
            with torch.autocast("cuda", dtype=torch.bfloat16):   # no attention mask: in a causal model a real token never sees the
                h = s.text(input_ids=ii, use_cache=False).last_hidden_state   # right padding, and unmasked calls can use flash attention
            doc = s.head(h[torch.arange(len(ii), device=ii.device), am.sum(1) - 1].float())
            return (doc, s.words(h.float()).squeeze(-1)) if WORDS else (doc, None)
    model = Clf(text)
    if saved is not None:
        model.head.load_state_dict(torch.load(saved / "head.pt"))
        if WORDS:
            model.words.load_state_dict(torch.load(saved / "words.pt"))
    return model, tok


def loader(tok, df, y, batches, sp=None):
    """DataLoader over df rows, one batch per list of row positions, right padding; with sp (id -> LLM spans of HLT texts) also
    each token's target: 1 = written by an LLM (every LGT token, the changed words of an HLT text), 0 = human, -100 = none."""
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(df)
        def __getitem__(self, i):
            r = df.iloc[i]
            e = tok(str(r["text"]), truncation=True, max_length=MAX_LEN, return_offsets_mapping=sp is not None)
            w = []
            if sp is not None:
                if r["label"] < 2 or r["id"] in sp:
                    m = np.zeros(len(r["text"]) + 1, np.int64)
                    for s in (sp.get(r["id"], "").split() if r["label"] == 2 else []):
                        a, b = map(int, s.split("-")); m[a:b] = 1
                    cum = np.concatenate([[0], np.cumsum(m)])
                    w = [-100 if a == b else int(r["label"] == 1 or cum[b] > cum[a]) for a, b in e["offset_mapping"]]
                else:
                    w = [-100] * len(e["input_ids"])
            return dict(ii=e["input_ids"], am=e["attention_mask"], y=(int(y[i]) if y is not None else -1), w=w)
    def collate(b):
        L = max(len(x["ii"]) for x in b); pad = tok.pad_token_id
        ii = torch.tensor([x["ii"] + [pad] * (L - len(x["ii"])) for x in b])
        am = torch.tensor([x["am"] + [0] * (L - len(x["am"])) for x in b])
        w = torch.tensor([x["w"] + [-100] * (L - len(x["w"])) for x in b]) if sp is not None else None
        return dict(ii=ii, am=am, y=torch.tensor([x["y"] for x in b]), w=w)
    return torch.utils.data.DataLoader(DS(), batch_sampler=batches, collate_fn=collate)


def lengths(tok, df):
    return np.array([len(x) for x in tok(df["text"].astype(str).tolist(), truncation=True, max_length=MAX_LEN)["input_ids"]])


def train(model, tok, df, todo):
    """N epochs: batches of 8, length-sorted inside chunks of 64 batches, batch order shuffled each epoch; class-weighted
    cross-entropy (+ WORDS x the word loss); a non-finite step is skipped; checkpoint every SAVE_EVERY steps, and a lost session
    resumes from it; after each epoch but the last, the files in todo (but val_cleaned) are scored as <file>_ep<e>."""
    y = (df["bucket"] if NOUT == 4 else df["label"]).to_numpy()
    n3 = np.bincount(df["label"], minlength=3); w3 = n3.sum() / (3 * n3)           # inverse class frequency
    W = torch.tensor(w3[[0, 2, 2, 1]] if NOUT == 4 else w3, dtype=torch.float32).cuda()
    lens = lengths(tok, df); C = BATCH * 64
    rng = np.random.default_rng(SEED); batches = []
    for ep in range(EPOCHS):
        idx = rng.permutation(len(df))
        bs = [c[j:j + BATCH] for c in (idx[i:i + C][np.argsort(lens[idx[i:i + C]], kind="stable")]
                                       for i in range(0, len(idx), C)) for j in range(0, len(c), BATCH)]
        batches += [bs[k] for k in rng.permutation(len(bs))]
    batches.insert(0, batches.pop(max(range(len(batches)), key=lambda k: lens[batches[k]].max())))   # longest first: memory shows at once
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP * len(batches)), len(batches))
    epoch_end = {len(batches) * e // EPOCHS: e for e in range(1, EPOCHS)}            # last step of each earlier epoch
    ck, start, skipped = OUT / "ckpt.pt", 0, 0
    if ck.exists():
        c = torch.load(ck)
        res = model.load_state_dict(c["params"], strict=False)
        assert not res.unexpected_keys and len(c["params"]) == len(params), "ckpt.pt does not match this model"
        opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); start, skipped = c["step"], c["skipped"]
        logging.info(f"resumed from ckpt.pt at step {start:,}")
    sp = spans() if WORDS else None
    logging.info(f"train {len(df):,} texts, labels {n3.tolist()}, targets {np.bincount(y).tolist()}, weights {W.tolist()} | "
                 f"{EPOCHS} epoch(s), {len(batches):,} steps, up to {TOKENS:,} padded tokens per pass"
                 + (f" | word loss x{WORDS:g}, LLM spans for {len(sp):,} HLT texts" if WORDS else ""))
    model.train(); t0, losses = time.time(), []
    for n, b in enumerate(loader(tok, df, y, batches[start:], sp), start + 1):
        ii, am, yb = b["ii"].cuda(), b["am"].cuda(), b["y"].cuda()
        wb = b["w"].cuda() if WORDS else None
        nw = max(1, int((wb >= 0).sum())) if WORDS else 1
        step_loss = 0.0
        for part in torch.arange(len(ii)).chunk(math.ceil(ii.numel() / TOKENS)):   # each pass cut to its own longest text
            L = int(am[part].sum(1).max())
            doc, wl = model(ii[part, :L], am[part, :L])
            loss = F.cross_entropy(doc, yb[part], weight=W, reduction="sum") / W[yb].sum()
            if WORDS:
                t, ok = wb[part, :L], wb[part, :L] >= 0
                loss = loss + WORDS * F.binary_cross_entropy_with_logits(wl[ok], t[ok].float(), reduction="sum") / nw
            loss.backward(); step_loss += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(norm):
            opt.step()
        else:
            skipped += 1
            assert skipped <= max(10, 0.005 * n), f"{skipped} non-finite steps in {n}: stopped (rerun on torch >= 2.15)"
        sch.step(); opt.zero_grad(set_to_none=True); losses.append(step_loss)
        if n % 500 == 0 or n == len(batches):
            h = (time.time() - t0) / 3600
            logging.info(f"step {n:,}/{len(batches):,} loss {np.nanmean(losses[-500:]):.4f} | {h:.1f} h, about "
                         f"{h / (n - start) * (len(batches) - n):.1f} h left | skipped {skipped}")
        if n in epoch_end:
            score(model, tok, {k: d for k, d in todo.items() if k != "val_cleaned"}, f"_ep{epoch_end[n]}"); model.train()
        if n % SAVE_EVERY == 0 and n < len(batches):
            torch.save({"params": {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                        "opt": opt.state_dict(), "sch": sch.state_dict(), "step": n, "skipped": skipped}, OUT / "ckpt.tmp")
            os.replace(OUT / "ckpt.tmp", ck)
    (OUT / "final").mkdir(exist_ok=True)
    model.text.save_pretrained(OUT / "final" / "lora"); torch.save(model.head.state_dict(), OUT / "final" / "head.pt")
    if WORDS:
        torch.save(model.words.state_dict(), OUT / "final" / "words.pt")
    ck.unlink(missing_ok=True)
    logging.info(f"trained in {(time.time() - t0) / 3600:.1f} h, {skipped} steps skipped -> {OUT / 'final'}")


def probs(model, tok, df):
    """HWT, LGT, HLT probabilities for every row of df (in df order), and with the word head the share of its tokens an LLM wrote
    (probability above one half); a row that comes out non-finite is scored again alone."""
    model.eval(); order = np.argsort(lengths(tok, df), kind="stable")
    batches = [order[i:i + EVAL_BATCH] for i in range(0, len(order), EVAL_BATCH)]
    P, S = np.zeros((len(df), NOUT), np.float32), np.full(len(df), np.nan, np.float32)

    def run(b, rows):
        doc, wl = model(b["ii"].cuda(), b["am"].cuda())
        P[rows] = torch.softmax(doc.float(), -1).cpu().numpy()
        if WORDS:
            S[rows] = (((wl > 0) & (b["am"].cuda() > 0)).sum(1) / b["am"].cuda().sum(1)).cpu().numpy()
    with torch.no_grad():
        for b, rows in zip(loader(tok, df, None, batches), batches):
            run(b, rows)
        bad = np.flatnonzero(~np.isfinite(P).all(1))
        for r, b in zip(bad, loader(tok, df, None, [[r] for r in bad])):
            run(b, [r])
    if len(bad):
        logging.info(f"  {len(bad)} rows scored again alone, still non-finite: {int((~np.isfinite(P).all(1)).sum())}")
    return (np.stack([P[:, 0], P[:, 3], P[:, 1] + P[:, 2]], 1) if NOUT == 4 else P), S


def save_probs(df, P, S, name):
    d = df.drop(columns=["text"]).assign(p0=P[:, 0], p1=P[:, 1], p2=P[:, 2])
    (d.assign(llm_words=S) if WORDS else d).to_csv(OUT / f"{name}_probs.csv", index=False)


def score(model, tok, todo, tag=""):
    """Probabilities of every file in todo, saved as <file><tag>_probs.csv; macro-F1 by language and confusion where labels exist."""
    for k, d in todo.items():
        t0 = time.time(); P, S = probs(model, tok, d); save_probs(d, P, S, k + tag)
        if "label" in d:
            y, yhat, lang = d["label"].to_numpy(), P.argmax(1), d["lang"].to_numpy()
            by_lang = {l: round(100 * f1_score(y[lang == l], yhat[lang == l], average="macro"), 2) for l in sorted(set(lang))}
            logging.info(f"{k}{tag}: macro-F1 {100 * f1_score(y, yhat, average='macro'):.2f} | {by_lang} | confusion {confusion_matrix(y, yhat).tolist()}"
                         + (f" | accuracy by change {d.assign(c=y == yhat).groupby('aug').c.mean().round(4).to_dict()}" if k == "val_shift" else "")
                         + (f" | median share of LLM words by label {pd.Series(S).groupby(y).median().round(3).to_dict()}" if WORDS else "")
                         + f" ({time.time() - t0:.0f} s)")
        else:
            logging.info(f"{k}{tag}: {len(d):,} texts scored, predicted labels {np.bincount(P.argmax(1), minlength=3).tolist()} ({time.time() - t0:.0f} s)")


# ==== RUN
# 1- data: training rows (all, or the originals only; without the left-out languages; with polish.py's texts), the validation versions, the left-out
#    languages' training texts, and released test files not yet scored
logging.info(f"=== {MODEL} ({NOUT} outputs) -> {OUT} | torch {torch.__version__}, transformers {ver('transformers')}, peft {ver('peft')}, "
             f"flash-linear-attention {ver('flash-linear-attention')} | GPU {torch.cuda.get_device_name(0)}")
df = pd.read_csv("data/splits/train.csv", keep_default_na=False)
held = df[df.lang.isin(LEAVE) & (df.aug == "none")]
df = df[~df.lang.isin(LEAVE) & ((df.aug == "none") | (not args.originals))].reset_index(drop=True)
if args.polished is not None:
    p = pd.read_csv(POLISHED, keep_default_na=False)
    df = pd.concat([df, p[p.kept & (p.sim >= args.polished) & ~p.lang.isin(LEAVE)][df.columns]], ignore_index=True)
todo = {f"val_{v}": pd.read_csv(f"data/splits/val_{v}.csv", keep_default_na=False) for v in VERSIONS if not (OUT / f"val_{v}_probs.csv").exists()}
if LEAVE and not (OUT / "heldout_probs.csv").exists():
    todo["heldout"] = held.reset_index(drop=True)
todo.update({t: pd.DataFrame(json.load(open(f"data/{t}.json", encoding="utf-8"))) for t in TESTS
             if os.path.exists(f"data/{t}.json") and not (OUT / f"{t}_probs.csv").exists()})

# 2- model: the saved final one (reload check: the first 256 validation rows must keep their labels), or a new one trained
if (OUT / "final" / "head.pt").exists():
    if not todo:
        logging.info("trained, and every validation version and released test file is scored: nothing to do")
        sys.exit()
    model, tok = build(OUT / "final")
    if (OUT / "val_clean_probs.csv").exists():
        d = pd.read_csv("data/splits/val_clean.csv", keep_default_na=False).head(256)
        same = (probs(model, tok, d)[0].argmax(1) == pd.read_csv(OUT / "val_clean_probs.csv").head(256)[["p0", "p1", "p2"]].to_numpy().argmax(1)).mean()
        logging.info(f"reload check: {same:.1%} of 256 validation labels as after training")
        assert same >= 0.99, "the reloaded model does not give its training-time labels"
else:
    model, tok = build()
    train(model, tok, df, todo)

# 3- probabilities; macro-F1 for the validation versions and the left-out languages
score(model, tok, todo)
