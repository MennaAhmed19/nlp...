"""Multilingual (EN+AR) neural dialogue generation.
Model 1: GRU seq2seq + Bahdanau attention | Model 2: Transformer from scratch | Model 3: fine-tuned mT5-small.
Usage:  python dialogue.py            (full run)      python dialogue.py --quick   (smoke test, minutes)
"""
import os, re, json, math, time, glob, random, shutil, argparse, unicodedata
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

CFG = dict(langs=["en", "ar"], n_per_lang=40000, max_words=50, ctx_words=60, max_len=128, vocab=8000, bs=64, epochs=15, patience=3,
           d=256, heads=4, layers=3, ff=1024, seed=42, seeds=[42, 43], oasst=True, out="outputs", mt5="google/mt5-small",
           mt5_epochs=4, mt5_bs=16, n_eval=500, rep_pen=1.2, label_smoothing=0.1)
QUICK = dict(n_per_lang=1500, epochs=2, mt5_epochs=1, n_eval=100, seeds=[42, 43])   # smoke test settings
EMB = "paraphrase-multilingual-MiniLM-L12-v2"
NAME = {"gru": "GRU+Attention", "transformer": "Transformer (scratch)", "mt5": "mT5-small (fine-tuned)"}
PAD, UNK, BOS, EOS = 0, 1, 2, 3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = CFG["out"]
AR = re.compile(r"[\u0600-\u06FF]")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- data
def clean(t):
    """Light normalisation only: NFKC, drop tatweel, collapse whitespace. Punctuation/diacritics are kept."""
    t = unicodedata.normalize("NFKC", str(t or "")).replace("\u0640", "")
    return re.sub(r"\s+", " ", t).strip()


def short(t, n):
    """Keep whole sentences of t while the total stays within n words (empty string if even the first sentence is longer)."""
    t = clean(t)
    if len(t.split()) <= n: return t
    out = []
    for s in re.split(r"(?<=[.!?\u061f\u06d4])\s+", t):
        if len(" ".join(out + [s]).split()) > n: break
        out.append(s)
    return " ".join(out)


def load_oasst(c):
    """Multi-turn pairs (up to 3 previous messages -> best-ranked assistant reply) from OpenAssistant oasst1."""
    from datasets import load_dataset
    d = load_dataset("OpenAssistant/oasst1", split="train").to_pandas()
    d = d[(~d.deleted) & d.lang.isin(c["langs"])]; by = d.set_index("message_id"); rows = []
    for _, r in d[(d.role == "assistant") & (d["rank"] == 0)].iterrows():
        hist, pid = [], r.parent_id
        while isinstance(pid, str) and pid in by.index and len(hist) < 3:
            p = by.loc[pid]; hist.append(p.text); pid = p.parent_id
        resp = short(r.text, c["max_words"])      # oasst answers are long: keep the leading sentences that fit the length limit
        if hist and resp: rows.append(dict(ctx=" <sep> ".join(reversed(hist)), resp=resp, lang=r.lang, turns=len(hist)))
    o = pd.DataFrame(rows).sample(frac=1, random_state=c["seed"])
    return o.groupby("lang").head(c["n_per_lang"] // 3)


def load_raw(c):
    """Bactrian-X: instruction->response pairs in 52 languages (Q&A dialogue domain)."""
    from datasets import load_dataset
    dfs = []
    for l in c["langs"]:
        try: ds = load_dataset("MBZUAI/Bactrian-X", l, split="train", trust_remote_code=True)
        except Exception as e:
            print(f"Bactrian-X script loading failed ({type(e).__name__}); trying the parquet mirror"); ds = load_dataset("MBZUAI/Bactrian-X", l, split="train", revision="refs/convert/parquet")
        ds = ds.shuffle(seed=c["seed"]).select(range(min(len(ds), 4 * c["n_per_lang"])))
        dfs.append(pd.DataFrame({"ctx": [f"{a or ''} {b or ''}".strip() for a, b in zip(ds["instruction"], ds["input"])],
                                 "resp": ds["output"], "lang": l, "turns": 1}))
    if c["oasst"]:
        try: dfs.append(load_oasst(c))
        except Exception as e: print("WARNING: oasst1 (multi-turn) unavailable, continuing single-turn only:", e)
    return pd.concat(dfs, ignore_index=True)


def prepare(c):
    os.makedirs(OUT, exist_ok=True)
    raw = load_raw(c); wc = lambda s: s.fillna("").astype(str).str.split().str.len()
    stats = {}
    for l, g in raw.groupby("lang"):   # data-quality report on the RAW sample
        stats[l] = dict(raw=len(g), missing=int(((g.ctx.fillna("").str.strip() == "") | (g.resp.fillna("").str.strip() == "")).sum()),
                        dup_pairs=int(g.duplicated(["ctx", "resp"]).sum()), dup_ctx=int(g.duplicated("ctx").sum()),
                        malformed=int((wc(g.resp) < 2).sum()), ctx_words=float(wc(g.ctx).mean()), resp_words=float(wc(g.resp).mean()))
    df = raw.assign(ctx=raw.ctx.map(clean), resp=raw.resp.map(clean))
    mt = df.turns > 1       # multi-turn histories keep their most recent words; single-turn prompts that are too long are dropped
    df.loc[mt, "ctx"] = df.loc[mt, "ctx"].map(lambda t: " ".join(t.split()[-c["ctx_words"]:]))
    df = df[(df.ctx != "") & (wc(df.resp) >= 2)].drop_duplicates(["ctx", "resp"]).drop_duplicates("ctx")
    df = df[(wc(df.ctx) <= c["ctx_words"]) & (wc(df.resp) <= c["max_words"])]
    df = pd.concat([g.sample(min(len(g), c["n_per_lang"]), random_state=c["seed"]) for _, g in df.groupby("lang")])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    for l, g in df.groupby("lang"):
        ax[0].hist(wc(g.ctx), bins=30, alpha=.6, label=l); ax[1].hist(wc(g.resp), bins=30, alpha=.6, label=l)
        stats[l].update(clean=len(g), multi=int((g.turns > 1).sum()))
    ax[0].set_title("Context length (words)"); ax[1].set_title("Response length (words)"); ax[0].legend()
    ks = ["missing", "dup_pairs", "malformed"]; w = .35
    for i, l in enumerate(c["langs"]): ax[2].bar(np.arange(3) + i * w, [stats[l][k] for k in ks], w, label=l)
    ax[2].set_xticks(np.arange(3) + w / 2); ax[2].set_xticklabels(ks); ax[2].set_title("Raw-data issues (count)")
    plt.tight_layout(); plt.savefig(f"{OUT}/eda.png", dpi=150); plt.close()
    df["ctx"] = "<" + df.lang + "> " + df.ctx          # language tag steers the reply language
    parts = {"train": [], "val": [], "test": []}
    for _, g in df.groupby("lang"):
        g = g.sample(frac=1, random_state=c["seed"]); a, b = int(.9 * len(g)), int(.95 * len(g))
        parts["train"].append(g[:a]); parts["val"].append(g[a:b]); parts["test"].append(g[b:])
    return {k: pd.concat(v).sample(frac=1, random_state=c["seed"]).reset_index(drop=True) for k, v in parts.items()}, stats


def train_sp(train, c):
    import sentencepiece as spm
    with open(f"{OUT}/sp.txt", "w", encoding="utf-8") as f: f.write("\n".join(train.ctx.tolist() + train.resp.tolist()))
    spm.SentencePieceTrainer.train(input=f"{OUT}/sp.txt", model_prefix=f"{OUT}/sp", vocab_size=c["vocab"], model_type="bpe",
                                   character_coverage=1.0, pad_id=0, unk_id=1, bos_id=2, eos_id=3, hard_vocab_limit=False,
                                   user_defined_symbols=[f"<{l}>" for l in c["langs"]] + ["<sep>"], minloglevel=2)
    return spm.SentencePieceProcessor(model_file=f"{OUT}/sp.model")


def fertility(sp, tok, df):
    """Average sub-word tokens per word for our BPE vs the mT5 tokenizer."""
    r = {}
    for l, g in df.groupby("lang"):
        t = [x.split(" ", 1)[1] for x in g.ctx.head(500)]; w = sum(len(x.split()) for x in t)
        r[l] = dict(bpe=sum(len(sp.encode(x)) for x in t) / w, mt5=sum(len(tok.tokenize(x)) for x in t) / w)
    return r


def pad(seqs):
    m = max(map(len, seqs)); return torch.tensor([x + [PAD] * (m - len(x)) for x in seqs])


def coll_scratch(sp, L):
    """Records {ctx, resp} -> padded tensors. The language tag is always kept; only the oldest history tokens are cut."""
    def f(b):
        src = []
        for x in b:
            tag, rest = x["ctx"].split(" ", 1)
            src.append([sp.piece_to_id(tag)] + sp.encode(rest)[-(L - 2):] + [EOS])
        tgt = [sp.encode(x["resp"])[:L - 1] for x in b]
        return dict(src=pad(src), tin=pad([[BOS] + t for t in tgt]), tout=pad([t + [EOS] for t in tgt]))
    return f


def coll_mt5(tok, L):
    def f(b):
        e = tok([x["ctx"] for x in b], max_length=L, truncation=True, padding=True, return_tensors="pt")
        y = tok(text_target=[x["resp"] for x in b], max_length=L, truncation=True, padding=True, return_tensors="pt").input_ids
        e["labels"] = y.masked_fill(y == tok.pad_token_id, -100); return dict(e)
    return f


# ----------------------------------------------------------------------------- generation helpers
def pick(lg, sample, prev=None, pen=1.0, k=10, temp=0.8):
    """Next token: repetition penalty on already generated ids, then greedy or temperature + top-k sampling."""
    if prev is not None and pen != 1.0 and prev.numel():
        sc = lg.gather(1, prev); lg = lg.scatter(1, prev, torch.where(sc > 0, sc / pen, sc * pen))
    if not sample: return lg.argmax(-1)
    v, i = lg.topk(k, -1); return i.gather(1, torch.multinomial(F.softmax(v / temp, -1), 1)).squeeze(1)


# ----------------------------------------------------------------------------- Model 1: GRU + attention
class Seq2SeqGRU(nn.Module):
    def __init__(s, V, d, p):
        super().__init__()
        s.emb = nn.Embedding(V, d, padding_idx=PAD); s.enc = nn.GRU(d, d, batch_first=True, bidirectional=True)
        s.bridge = nn.Linear(2 * d, d); s.Wq = nn.Linear(d, d); s.Wk = nn.Linear(2 * d, d); s.v = nn.Linear(d, 1, bias=False)
        s.cell = nn.GRUCell(d + 2 * d, d); s.out = nn.Linear(d + 2 * d, V); s.dr = nn.Dropout(p)

    def encode(s, src):
        o, h = s.enc(s.dr(s.emb(src)))
        return o, src != PAD, torch.tanh(s.bridge(torch.cat([h[0], h[1]], -1)))

    def step(s, y, h, o, m):
        sc = s.v(torch.tanh(s.Wq(h).unsqueeze(1) + s.Wk(o))).squeeze(-1).masked_fill(~m, -1e9)   # Bahdanau attention
        ctx = (F.softmax(sc, -1).unsqueeze(-1) * o).sum(1)
        h = s.cell(torch.cat([s.dr(s.emb(y)), ctx], -1), h)
        return s.out(s.dr(torch.cat([h, ctx], -1))), h

    def forward(s, src, tin):
        o, m, h = s.encode(src); lg = []
        for t in range(tin.size(1)):
            l, h = s.step(tin[:, t], h, o, m); lg.append(l)
        return torch.stack(lg, 1)

    @torch.no_grad()
    def generate(s, src, max_len, sample=False, pen=1.0):
        o, m, h = s.encode(src); y = torch.full((src.size(0),), BOS, device=src.device); out = []
        for _ in range(max_len):
            l, h = s.step(y, h, o, m); y = pick(l, sample, torch.stack(out, 1) if out else None, pen); out.append(y)
            if (torch.stack(out, 1) == EOS).any(1).all(): break
        return torch.stack(out, 1)


# ----------------------------------------------------------------------------- Model 2: Transformer from scratch
def sinus(n, d):
    a = torch.arange(n)[:, None] / 10000 ** (torch.arange(0, d, 2)[None] / d)
    pe = torch.zeros(n, d); pe[:, 0::2], pe[:, 1::2] = a.sin(), a.cos(); return pe


class MHA(nn.Module):
    """Multi-head scaled dot-product attention (no nn.MultiheadAttention). mask: bool, True = may attend."""
    def __init__(s, d, h, p):
        super().__init__(); s.h, s.dk = h, d // h
        s.q, s.k, s.v, s.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d); s.dr = nn.Dropout(p)

    def forward(s, q, k, v, mask):
        B = q.size(0); sp = lambda x: x.view(B, -1, s.h, s.dk).transpose(1, 2)      # (B,h,T,dk)
        q, k, v = sp(s.q(q)), sp(s.k(k)), sp(s.v(v))
        a = s.dr(F.softmax((q @ k.transpose(-2, -1) / math.sqrt(s.dk)).masked_fill(~mask, -1e9), -1))
        return s.o((a @ v).transpose(1, 2).reshape(B, -1, s.h * s.dk))


def ffn(d, ff, p): return nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(p), nn.Linear(ff, d))


class EncLayer(nn.Module):
    def __init__(s, d, h, ff, p):
        super().__init__(); s.att, s.ff = MHA(d, h, p), ffn(d, ff, p)
        s.n1, s.n2, s.dr = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

    def forward(s, x, m):
        y = s.n1(x); x = x + s.dr(s.att(y, y, y, m)); return x + s.dr(s.ff(s.n2(x)))


class DecLayer(nn.Module):
    def __init__(s, d, h, ff, p):
        super().__init__(); s.sa, s.ca, s.ff = MHA(d, h, p), MHA(d, h, p), ffn(d, ff, p)
        s.n1, s.n2, s.n3, s.dr = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

    def forward(s, x, mem, sm, tm):
        y = s.n1(x); x = x + s.dr(s.sa(y, y, y, tm))                  # masked self-attention
        x = x + s.dr(s.ca(s.n2(x), mem, mem, sm))                     # encoder-decoder attention
        return x + s.dr(s.ff(s.n3(x)))


class Transformer(nn.Module):
    def __init__(s, V, d, h, ff, L, p):
        super().__init__(); s.d = d
        s.emb = nn.Embedding(V, d, padding_idx=PAD); nn.init.normal_(s.emb.weight, 0, d ** -.5)
        s.register_buffer("pe", sinus(512, d))
        s.enc = nn.ModuleList(EncLayer(d, h, ff, p) for _ in range(L)); s.dec = nn.ModuleList(DecLayer(d, h, ff, p) for _ in range(L))
        s.ne, s.nd, s.dr = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)
        s.out = nn.Linear(d, V, bias=False); s.out.weight = s.emb.weight          # tied embeddings

    def embed(s, x): return s.dr(s.emb(x) * math.sqrt(s.d) + s.pe[:x.size(1)])

    def encode(s, src):
        m = (src != PAD)[:, None, None, :]; x = s.embed(src)                      # padding mask
        for l in s.enc: x = l(x, m)
        return s.ne(x), m

    def decode(s, tin, mem, sm):
        T = tin.size(1)                                                          # padding mask AND causal mask
        tm = (tin != PAD)[:, None, None, :] & torch.tril(torch.ones(T, T, dtype=torch.bool, device=tin.device))
        x = s.embed(tin)
        for l in s.dec: x = l(x, mem, sm, tm)
        return s.out(s.nd(x))

    def forward(s, src, tin):
        mem, sm = s.encode(src); return s.decode(tin, mem, sm)

    @torch.no_grad()
    def generate(s, src, max_len, sample=False, pen=1.0):
        mem, sm = s.encode(src); ys = torch.full((src.size(0), 1), BOS, device=src.device)
        for _ in range(max_len):
            ys = torch.cat([ys, pick(s.decode(ys, mem, sm)[:, -1], sample, ys, pen)[:, None]], 1)
            if (ys == EOS).any(1).all(): break
        return ys[:, 1:]


def builders(V, c):
    return {"gru": lambda p: Seq2SeqGRU(V, c["d"], p),
            "transformer": lambda p: Transformer(V, c["d"], c["heads"], c["ff"], c["layers"], p)}


# ----------------------------------------------------------------------------- training
to_dev = lambda b: {k: v.to(DEV) for k, v in b.items()}


def loss_scratch(m, b):
    """Cross-entropy; label smoothing only while training, so validation/test loss stays a true cross-entropy."""
    lg = m(b["src"], b["tin"])
    return F.cross_entropy(lg.flatten(0, 1), b["tout"].flatten(), ignore_index=PAD, label_smoothing=CFG["label_smoothing"] if m.training else 0.0)


loss_mt5 = lambda m, b: m(**b).loss


def fit(name, model, loss_fn, tr, va, lr, epochs, patience, warm=200):
    """AdamW + linear warm-up/decay + grad clipping + early stopping; best weights saved to outputs/<name>.pt."""
    model.to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(tr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 1 - s / total))
    best, bad, hist, t0 = 1e9, 0, [], time.time()
    for ep in range(epochs):
        model.train(); tl = []
        for b in tr:
            loss = loss_fn(model, to_dev(b)); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); tl.append(loss.item())
        vl = eval_loss(model, loss_fn, va); hist.append((float(np.mean(tl)), vl))
        print(f"[{name}] epoch {ep + 1}: train {hist[-1][0]:.3f}  val {vl:.3f}", flush=True)
        if vl < best: best, bad = vl, 0; torch.save(model.state_dict(), f"{OUT}/{name}.pt")
        else:
            bad += 1
            if bad >= patience: print(f"[{name}] early stop"); break
    model.load_state_dict(torch.load(f"{OUT}/{name}.pt", map_location=DEV))
    return dict(hist=hist, time=time.time() - t0, params=sum(p.numel() for p in model.parameters()), best_val=best)


@torch.no_grad()
def eval_loss(model, loss_fn, loader):
    model.eval(); return float(np.mean([loss_fn(model, to_dev(b)).item() for b in loader]))


def tune(name, build, loss_fn, coll, data, c, lrs, n, bs, epochs):
    """Small grid over lr x dropout on a training subset; returns the best (lr, dropout) and the full table."""
    tr = DataLoader(data["train"].head(n).to_dict("records"), bs, shuffle=True, collate_fn=coll)
    va = DataLoader(data["val"].head(2000).to_dict("records"), bs, collate_fn=coll); rows = []
    for lr in lrs:
        for p in (0.1, 0.3):
            seed_all(c["seed"]); h = fit(f"{name}_tune", build(p), loss_fn, tr, va, lr, epochs, 2, warm=50)
            rows.append(dict(lr=lr, dropout=p, val=h["best_val"]))
    return min(rows, key=lambda r: r["val"]), rows


def load_cache(name, c):
    """Result of an earlier (possibly interrupted) run, reused only if it was produced with the same config."""
    try: j = json.load(open(f"{OUT}/{name}.json"))
    except (OSError, ValueError): return None
    return j["data"] if j["cfg"] == json.loads(json.dumps(c)) else None


def save_cache(name, c, data): json.dump(dict(cfg=c, data=data), open(f"{OUT}/{name}.json", "w"))


def agg(ds, f=np.mean):
    """Aggregate a list of identically-shaped nested dicts of numbers (mean or std over seeds)."""
    return {k: agg([d[k] for d in ds], f) if isinstance(ds[0][k], dict) else float(f([d[k] for d in ds])) for k in ds[0]}


# ----------------------------------------------------------------------------- generation + metrics
def ids2txt(sp, ids):
    out = []
    for r in ids.tolist():
        r = r[:r.index(EOS)] if EOS in r else r; out.append(sp.decode([i for i in r if i not in (PAD, BOS)]))
    return out


def generate(kind, model, recs, sample, sp, tok, c):
    """recs: dicts with 'ctx' (tagged context) and 'resp' (ignored at inference)."""
    model.eval(); hyp = []; coll = coll_mt5(tok, c["max_len"]) if kind == "mt5" else coll_scratch(sp, c["max_len"])
    for i in range(0, len(recs), 64):
        b = to_dev(coll(recs[i:i + 64]))
        if kind == "mt5":
            kw = dict(max_new_tokens=c["max_len"], no_repeat_ngram_size=3, repetition_penalty=c["rep_pen"])
            if sample: kw.update(do_sample=True, top_k=10, temperature=0.8)
            with torch.no_grad(): out = model.generate(input_ids=b["input_ids"], attention_mask=b["attention_mask"], **kw)
            hyp += tok.batch_decode(out, skip_special_tokens=True)
        else: hyp += ids2txt(sp, model.generate(b["src"], c["max_len"], sample, c["rep_pen"]))
    return hyp


def script_ok(t, l):
    n = len(re.findall(r"\w", t)) or 1; return (len(AR.findall(t)) / n > .5) == (l == "ar")


def ngrams(h, n): w = h.split(); return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def metrics(hyp, ref, ctx, lang, emb, c):
    import sacrebleu
    r = {}
    for l in c["langs"] + ["all"]:
        ix = [i for i, x in enumerate(lang) if l == "all" or x == l]
        h, g, q = [hyp[i] for i in ix], [ref[i] for i in ix], [ctx[i] for i in ix]
        E = emb.encode(h + g + q, normalize_embeddings=True); n = len(h)
        dist = lambda k: len(set(x for t in h for x in ngrams(t, k))) / max(sum(len(ngrams(t, k)) for t in h), 1)
        rep = np.mean([1 - len(set(ngrams(t, 3))) / max(len(ngrams(t, 3)), 1) for t in h])    # repeated-trigram rate
        r[l] = dict(BLEU=sacrebleu.corpus_bleu(h, [g]).score, chrF=sacrebleu.corpus_chrf(h, [g]).score,
                    dist1=dist(1), dist2=dist(2), rep=float(rep), sim=float((E[:n] * E[n:2 * n]).sum(1).mean()),
                    ctx_sim=float((E[:n] * E[2 * n:]).sum(1).mean()), lang_acc=float(np.mean([script_ok(t, l if l != "all" else lang[ix[j]]) for j, t in enumerate(h)])),
                    len=float(np.mean([len(t.split()) for t in h])))
    return r


# ----------------------------------------------------------------------------- deployment helper (used by app.py)
class Bot:
    def __init__(s):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import sentencepiece as spm
        R = json.load(open(f"{OUT}/results.json")); s.c = R["cfg"]; s.sp = spm.SentencePieceProcessor(model_file=f"{OUT}/sp.model")
        V = s.sp.get_piece_size(); s.m = {}
        for n, b in builders(V, s.c).items():
            s.m[n] = b(R["models"][n]["hp"]["dropout"]); s.m[n].load_state_dict(torch.load(f"{OUT}/{n}.pt", map_location=DEV))
        s.tok = AutoTokenizer.from_pretrained(s.c["mt5"]); s.m["mt5"] = AutoModelForSeq2SeqLM.from_pretrained(s.c["mt5"])
        s.m["mt5"].load_state_dict(torch.load(f"{OUT}/mt5.pt", map_location=DEV))
        for m in s.m.values(): m.to(DEV).eval()

    def reply(s, kind, text, sample=False, history=()):
        """history = previous turns (alternating user/bot strings); the last 4 are used as dialogue context."""
        lang = "ar" if AR.search(text) else "en"
        ctx = " ".join(" <sep> ".join(clean(t) for t in [*history[-4:], text]).split()[-s.c["ctx_words"]:])
        return generate(kind, s.m[kind], [dict(ctx=f"<{lang}> {ctx}", resp="")], sample, s.sp, s.tok, s.c)[0]


# ----------------------------------------------------------------------------- main
def main(quick=False):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from sentence_transformers import SentenceTransformer
    c = dict(CFG)
    if quick: c.update(QUICK)
    CFG.update(label_smoothing=c["label_smoothing"]); os.makedirs(OUT, exist_ok=True); seed_all(c["seed"])
    D, stats = prepare(c); sp = train_sp(D["train"], c); V = sp.get_piece_size()
    tok = AutoTokenizer.from_pretrained(c["mt5"])
    R = dict(cfg=c, data=stats, tok=fertility(sp, tok, D["train"]), tune={}, hp={})
    cs, cm = coll_scratch(sp, c["max_len"]), coll_mt5(tok, c["max_len"])
    dl = lambda df, co, bs, sh=False: DataLoader(df.to_dict("records"), bs, shuffle=sh, collate_fn=co)
    B = builders(V, c); B["mt5"] = lambda p: AutoModelForSeq2SeqLM.from_pretrained(c["mt5"], dropout_rate=p)
    LF = {"gru": (loss_scratch, cs, c["bs"]), "transformer": (loss_scratch, cs, c["bs"]), "mt5": (loss_mt5, cm, c["mt5_bs"])}
    hpc = load_cache("hp", c)                                            # hyper-parameter search (once, first seed)
    if hpc: R["hp"], R["tune"] = hpc["hp"], hpc["tune"]; print("reusing cached hyper-parameter search")
    else:
        for n in B:
            mt = n == "mt5"; lf, co, bs = LF[n]
            R["hp"][n], R["tune"][n] = tune(n, B[n], lf, co, D, c, (3e-4, 1e-4) if mt else (1e-3, 5e-4, 2e-4), 3000 if mt else 10000, bs, 1 if mt else 2)
        save_cache("hp", c, dict(hp=R["hp"], tune=R["tune"]))

    te = D["test"].head(c["n_eval"]); recs = te.to_dict("records"); ref, lang = te.resp.tolist(), te.lang.tolist()
    ctx = [x.split(" ", 1)[1].replace("<sep>", " ") for x in te.ctx]; emb = SentenceTransformer(EMB)
    qual = pd.DataFrame(dict(lang=lang, ctx=[x.split(" ", 1)[1] for x in te.ctx], ref=ref)); runs = []
    for si, sd in enumerate(c["seeds"]):                                 # final training: every model, every seed
        run = load_cache(f"run_s{sd}", c)
        if run: print(f"seed {sd}: reusing finished run"); runs.append(run); continue
        run = dict(models={}, metrics={}, hist={})
        for n in B:
            lf, co, bs = LF[n]; hp = R["hp"][n]; mt = n == "mt5"; seed_all(sd); m = B[n](hp["dropout"])
            info = fit(f"{n}_s{sd}", m, lf, dl(D["train"], co, bs, True), dl(D["val"], co, bs), hp["lr"],
                       c["mt5_epochs"] if mt else c["epochs"], 2 if mt else c["patience"], 100 if mt else 200)
            tl = eval_loss(m, lf, dl(D["test"], co, bs)); info.update(test_loss=tl, ppl=math.exp(tl)); run["metrics"][n] = {}
            for strat, samp in (("greedy", False), ("sample", True)):
                seed_all(sd); t0 = time.time(); hyp = generate(n, m, recs, samp, sp, tok, c)
                if strat == "greedy":
                    info["ms_per_sample"] = (time.time() - t0) / len(recs) * 1000
                    if si == 0: qual[n] = hyp
                run["metrics"][n][strat] = metrics(hyp, ref, ctx, lang, emb, c)
            info["epochs"] = len(info["hist"]); run["hist"][n] = info.pop("hist"); run["models"][n] = info
            if si == 0: shutil.copy(f"{OUT}/{n}_s{sd}.pt", f"{OUT}/{n}.pt")   # seed-0 checkpoint is used by the app
            os.remove(f"{OUT}/{n}_s{sd}.pt"); del m; torch.cuda.empty_cache()
        if si == 0: qual.to_csv(f"{OUT}/qualitative.csv", index=False)
        save_cache(f"run_s{sd}", c, run); runs.append(run)
    for f in glob.glob(f"{OUT}/*_tune.pt"): os.remove(f)
    R["models"] = agg([r["models"] for r in runs]); R["model_std"] = agg([r["models"] for r in runs], np.std)
    R["metrics"] = agg([r["metrics"] for r in runs]); R["std"] = agg([r["metrics"] for r in runs], np.std); R["n_seeds"] = len(runs)
    for n in B: R["models"][n].update(hp=R["hp"][n], hist=runs[0]["hist"][n])

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))                      # loss curves (seed 0)
    for a, n in zip(ax, B):
        h = np.array(R["models"][n]["hist"]); a.plot(h[:, 0], "o-", label="train"); a.plot(h[:, 1], "s-", label="validation")
        a.set_title(NAME[n]); a.set_xlabel("epoch"); a.set_ylabel("cross-entropy"); a.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/loss_curves.png", dpi=150); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))                      # comparison, error bars = std over seeds
    for a, k in zip(ax, ["chrF", "dist2", "sim"]):
        for j, s_ in enumerate(("greedy", "sample")):
            a.bar(np.arange(3) + j * .38, [R["metrics"][n][s_]["all"][k] for n in B], .38, yerr=[R["std"][n][s_]["all"][k] for n in B], label=s_, capsize=3)
        a.set_xticks(np.arange(3) + .19); a.set_xticklabels(list(B)); a.set_title(k)
    ax[0].legend(); plt.tight_layout(); plt.savefig(f"{OUT}/comparison.png", dpi=150); plt.close()
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1); print("Done. Now run: python report.py && python slides.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); main(ap.parse_args().quick)
