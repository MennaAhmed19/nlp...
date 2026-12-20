"""Builds outputs/report.pdf (course report) and outputs/paper.pdf (two-column, ACL-style) from outputs/results.json.
Usage: python report.py --authors "Name1, Name2, Name3, Name4"
"""
import os, re, json, argparse
import pandas as pd, matplotlib
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, NextPageTemplate, Paragraph, Spacer, Image, Table, TableStyle)
import arabic_reshaper
import diagrams
from bidi.algorithm import get_display

O = "outputs"; R = json.load(open(f"{O}/results.json")); C = R["cfg"]; LANGS = C["langs"]; M = list(R["metrics"])
NAME = {"gru": "GRU+Attention", "transformer": "Transformer (scratch)", "mt5": "mT5-small (fine-tuned)"}
fd = os.path.join(matplotlib.get_data_path(), "fonts/ttf")
pdfmetrics.registerFont(TTFont("DJ", f"{fd}/DejaVuSans.ttf")); pdfmetrics.registerFont(TTFont("DJB", f"{fd}/DejaVuSans-Bold.ttf"))
AR = re.compile(r"[\u0600-\u06FF]")
S = dict(b=ParagraphStyle("b", fontName="DJ", fontSize=9, leading=12.5, alignment=4, spaceAfter=4),
         h=ParagraphStyle("h", fontName="DJB", fontSize=12, spaceBefore=8, spaceAfter=4),
         t=ParagraphStyle("t", fontName="DJB", fontSize=17, leading=21, alignment=1, spaceAfter=4),
         a=ParagraphStyle("a", fontName="DJ", fontSize=10, alignment=1, spaceAfter=8),
         c=ParagraphStyle("c", fontName="DJ", fontSize=6.5, leading=8), r=ParagraphStyle("r", fontName="DJ", fontSize=8, leading=10, leftIndent=10, firstLineIndent=-10))


def fx(t):
    t = escape(str(t)); return get_display(arabic_reshaper.reshape(t)) if AR.search(t) else t


P = lambda t, s="b": Paragraph(fx(t), S[s])


def tab(rows, W, widths=None):
    widths = widths or [W / len(rows[0])] * len(rows[0])
    t = Table([[Paragraph(fx(x), S["c"]) for x in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")])); return [t, Spacer(1, 6)]


def img(p, W, cap):
    if W < 10 * cm: return []          # wide figures are unreadable in a single column; the paper omits them
    iw, ih = ImageReader(p).getSize(); return [Image(p, W, W * ih / iw), P(cap, "c"), Spacer(1, 6)]


def sections(W, paper):
    m = R["metrics"]; g = lambda n, s="greedy", l="all": m[n][s][l]
    bm = max(M, key=lambda n: g(n)["chrF"]); bs = max(M, key=lambda n: g(n, "sample")["dist2"]); ft = min(M, key=lambda n: R["models"][n]["time"])
    ns = R["n_seeds"]; lrs = lambda n: ", ".join(str(x) for x in sorted({r["lr"] for r in R["tune"][n]}, reverse=True)); mp = lambda n: R["models"][n]["params"] / 1e6
    d = {}
    d["abs"] = [P(f"We build a multilingual (English and Arabic) neural dialogue generator and compare three approaches: a GRU encoder-decoder with "
                  f"attention, a Transformer implemented from scratch in PyTorch, and a fine-tuned mT5-small. On {C['n_eval']} held-out test pairs, "
                  f"{NAME[bm]} obtains the best chrF ({g(bm)['chrF']:.2f}) under greedy decoding. We analyse relevance, diversity, language "
                  f"consistency and compute cost, and release code, a demo app and a documentation-grounded RAG assistant.")]
    d["intro"] = [P("This work studies conversational sequence-to-sequence modelling in two languages. Given a user message, the system produces a reply "
                    "in the same language, learned from data rather than rules. We compare a recurrent baseline, a Transformer whose attention, "
                    "multi-head attention, encoder, decoder and masks are implemented by us, and a pretrained multilingual Transformer fine-tuned on the same data.")]
    d["rw"] = [P("Sequence-to-sequence learning (Sutskever et al., 2014) and attention (Bahdanau et al., 2015) established neural response generation; the "
                 "Transformer (Vaswani et al., 2017) replaced recurrence with self-attention. Pretrained text-to-text models such as T5 (Raffel et al., 2020) "
                 "and its multilingual version mT5 (Xue et al., 2021) are fine-tuned for generation. Decoding strategies include greedy search and top-k "
                 "sampling (Fan et al., 2018). Diversity is measured by distinct-n (Li et al., 2016).")]
    st = R["data"]; rows = [["Lang", "Raw", "Missing", "Dup. pairs", "Dup. contexts", "Malformed (<2 words)", "Kept", "of which multi-turn", "Avg ctx words", "Avg resp words"]]
    rows += [[l, st[l]["raw"], st[l]["missing"], st[l]["dup_pairs"], st[l]["dup_ctx"], st[l]["malformed"], st[l]["clean"], st[l].get("multi", 0),
              f"{st[l]['ctx_words']:.1f}", f"{st[l]['resp_words']:.1f}"] for l in LANGS]
    mt = sum(st[l].get("multi", 0) for l in LANGS); tot = sum(st[l]["clean"] for l in LANGS)
    d["data"] = [P(f"We use Bactrian-X (Li et al., 2023), instruction-response pairs in 52 languages, with the English (en) and Arabic (ar) portions; the domain is "
                   f"question-and-answer dialogue generation. To model dialogue context we add multi-turn pairs reconstructed from OpenAssistant oasst1 (Kopf et al., 2023): "
                   f"the previous messages (up to 3, most recent {C['ctx_words']} words kept) are joined with a <sep> token and the next assistant reply (shortened to whole sentences within {C['max_words']} words) is the target "
                   f"({mt} of {tot} kept pairs are multi-turn). "
                   f"We sample up to {C['n_per_lang']} cleaned pairs per language and split 90/5/5 (train/validation/test) per language. Table 1 reports data-quality checks."),
                 *([] if paper else tab(rows, W)), *img(f"{O}/eda.png", W, "Figure 1: Length distributions and raw-data issues."),
                 P("Limitations and biases: only a minority of pairs are multi-turn and oasst1 has far fewer Arabic dialogues than English; responses in Bactrian-X were machine-generated (LLM) and instructions "
                   "of non-English languages are machine-translated, so style is more formal and assistant-like than natural chit-chat; we keep only pairs with responses of at most "
                   f"{C['max_words']} words and single-turn contexts of at most {C['ctx_words']} words, which biases towards shorter answers; topics follow the source instruction sets.")]
    d["prep"] = [P("Preprocessing is deliberately light: Unicode NFKC normalisation, removal of Arabic tatweel, whitespace collapsing, removal of empty, malformed and "
                   "duplicate pairs. Punctuation and Arabic diacritics are kept because they carry meaning. A language tag (<en>/<ar>) is prepended to the "
                   "context so the model replies in the input language; dialogue turns are separated by <sep>, and when the history exceeds the maximum length the oldest tokens are cut (the language tag is always kept). Tokenization: the scratch models use a joint SentencePiece BPE vocabulary "
                   f"({C['vocab']} pieces, trained on the training split, with pad/unk/bos/eos ids and language-tag symbols); mT5 uses its own 250k-piece "
                   "SentencePiece vocabulary. Unknown pieces map to <unk> and batches are padded with <pad>.")]
    fr = [["Language", "Our BPE (tokens/word)", "mT5 tokenizer (tokens/word)"]] + [[l, f"{R['tok'][l]['bpe']:.2f}", f"{R['tok'][l]['mt5']:.2f}"] for l in LANGS]
    d["prep"] += tab(fr, W) + [P("Table 2: Tokenizer fertility. A joint small vocabulary is compact but fragments rarer words; the large multilingual vocabulary "
                                 "covers both scripts with fewer pieces per word.", "c")]
    d["arch"] = [P(f"Model 1 (GRU+Attention): a bidirectional GRU encoder, a GRU decoder initialised from the encoder summary and Bahdanau additive attention over "
                   f"encoder states, trained with teacher forcing (embedding/hidden size {C['d']}). Model 2 (Transformer, from scratch): {C['layers']} encoder and "
                   f"{C['layers']} decoder layers, {C['heads']} heads, d_model {C['d']}, feed-forward {C['ff']}, sinusoidal positions, pre-layer-norm residual blocks, "
                   "tied embeddings. Scaled dot-product attention, multi-head attention, padding masks and the causal mask are written by hand; torch.nn.Transformer "
                   "and nn.MultiheadAttention are not used. Self-attention lets every position access all others in one step, whereas the GRU compresses history "
                   "sequentially; cross-attention lets the decoder look up relevant context tokens. Model 3 (mT5-small): the pretrained encoder-decoder "
                   f"{C['mt5']} loaded with Hugging Face Transformers, its own tokenizer, input = tagged context, target = response, fine-tuned end-to-end with "
                   "cross-entropy. No architectural modification is made."), *img(f"{O}/arch.png", W, "Figure 2: Architecture diagrams of the three models.")]
    mr = [["Model", "Params (M)", "Train time (min)", "Epochs", "Best val loss", "Test loss", "Test PPL*", "ms/sample (greedy)"]]
    mr += [[NAME[n], f"{R['models'][n]['params'] / 1e6:.1f}", f"{R['models'][n]['time'] / 60:.1f}", len(R["models"][n]["hist"]), f"{R['models'][n]['best_val']:.3f}",
            f"{R['models'][n]['test_loss']:.3f}", f"{R['models'][n]['ppl']:.1f}", f"{R['models'][n]['ms_per_sample']:.0f}"] for n in M]
    if paper: mr = [[r[0], r[1], r[2], r[7]] for r in mr]
    tr = [["Model", "lr", "dropout", "val loss"]] + [[NAME[n], r["lr"], r["dropout"], f"{r['val']:.3f}"] for n in R["tune"] for r in R["tune"][n]]
    d["train"] = [P(f"All models use AdamW (weight decay 0.01), linear warm-up followed by linear decay, gradient clipping at 1.0, batch size {C['bs']} (mT5: {C['mt5_bs']}), dropout as regularisation and "
                    f"early stopping on validation loss (patience {C['patience']}; mT5 patience 2, at most {C['mt5_epochs']} epochs); the best checkpoint is saved. The scratch models additionally use "
                    f"label smoothing {C['label_smoothing']} while training (validation and test loss are plain cross-entropy). Learning rate and dropout were selected by a small grid search on a training subset (Table 3): "
                    f"lr in {{{lrs('gru')}}} for the scratch models and {{{lrs('mt5')}}} for mT5, dropout in {{0.1, 0.3}}. The final "
                    f"models are trained with {ns} random seeds ({', '.join(map(str, C['seeds']))}); all results are mean +- std over seeds."), *tab(tr, W), *img(f"{O}/loss_curves.png", W, "Figure 3: Training and validation loss (seed 0)."),
                  *tab(mr, W), P("Table 4: Cost. *Perplexities use different tokenizers and are not directly comparable across models.", "c")]
    cols = [("BLEU", "BLEU"), ("chrF", "chrF"), ("dist1", "Dist-1"), ("dist2", "Dist-2"), ("rep", "Rep3"), ("sim", "Sim-ref"), ("ctx_sim", "Sim-ctx"), ("lang_acc", "Lang-OK")]
    if paper: cols = [c_ for c_ in cols if c_[0] in ("BLEU", "chrF", "dist2", "sim")]

    def rt(s):
        rr = [["Model"] + ([] if paper else ["Lang"]) + [c_[1] for c_ in cols]]
        for n in M:
            for l in (["all"] if paper else LANGS + ["all"]):
                rr.append([NAME[n]] + ([] if paper else [l]) + [f"{m[n][s][l][k]:.2f}\u00b1{R['std'][n][s][l][k]:.2f}" for k, _ in cols])
        k_ = len(cols); w_ = [W * .36] + ([] if paper else [W * .07]) + [(W * .64 - (0 if paper else W * .07)) / k_] * k_
        return tab(rr, W, w_)
    d["eval"] = [P(f"Metrics on {C['n_eval']} test pairs: BLEU and chrF against the reference (n-gram overlap); Dist-1/2 (distinct n-gram ratio, diversity); Rep3 (repeated "
                   "trigram rate within a response, a coherence/degeneration proxy); Sim-ref and Sim-ctx (cosine similarity of multilingual MiniLM sentence embeddings "
                   "between the response and the reference/context, a relevance proxy); Lang-OK (reply script matches input language). Overlap metrics are low for open-ended "
                   f"generation and should be read together with the embedding-based and diversity scores. All models decode with a repetition penalty of {C['rep_pen']} (mT5 additionally blocks repeated trigrams)."),
                 P("Greedy decoding:"), *rt("greedy"), P("Top-k sampling (k=10, T=0.8):"), *rt("sample"),
                 *img(f"{O}/comparison.png", W, "Figure 4: Metric comparison, error bars = std over seeds.")]
    q = pd.read_csv(f"{O}/qualitative.csv"); qr = [["Lang", "Context", "Reference"] + [NAME[n] for n in M]]
    for l in LANGS:
        for _, r in q[q.lang == l].head(3).iterrows(): qr.append([l] + [str(r[k])[:110] for k in ["ctx", "ref"] + M])
    d["eval"] += [P("Qualitative examples (greedy, first test items, truncated):")] + ([] if paper else tab(qr, W))
    bd = max(LANGS, key=lambda l: g(bm, l=l)["chrF"])
    fnd = findings(); d["cmp_obs"] = [P("Observations measured in our runs: " + " ".join(fnd))]
    d["cmp"] = [P(f"Best overall: {NAME[bm]} has the highest greedy chrF ({g(bm)['chrF']:.2f}); the most diverse sampled output (Dist-2) comes from {NAME[bs]} "
                  f"({g(bs, 'sample')['dist2']:.3f}). The fastest to train was {NAME[ft]} ({R['models'][ft]['time'] / 60:.1f} min). Per-language results are in the tables above "
                  f"(strongest language for {NAME[bm]}: {bd})."),
                P(f"Traditional vs Transformer: the GRU ({mp('gru'):.1f}M parameters) and the from-scratch Transformer ({mp('transformer'):.1f}M) share data and "
                  f"vocabulary, so their difference isolates the architecture; greedy chrF is {g('gru')['chrF']:.2f} vs {g('transformer')['chrF']:.2f} and training takes "
                  f"{R['models']['gru']['time'] / 60:.1f} vs {R['models']['transformer']['time'] / 60:.1f} min (Tables 4-5). Pretrained vs scratch: mT5-small has {mp('mt5'):.0f}M parameters and "
                  f"starts with multilingual language knowledge that the scratch models cannot acquire from the available pairs; its greedy chrF is {g('mt5')['chrF']:.2f} and it needs "
                  f"{R['models']['mt5']['ms_per_sample']:.0f} ms per reply (GRU {R['models']['gru']['ms_per_sample']:.0f} ms, Transformer {R['models']['transformer']['ms_per_sample']:.0f} ms). "
                  "Limitations: mostly LLM-generated data, few seeds, automatic metrics only, no human evaluation.")]
    d["cmp"] += d["cmp_obs"] + notes()
    d["lim"] = [P("Ethics and limitations: responses are learned from synthetic, assistant-style data and may contain factual errors or biases of the source models; the systems "
                  f"are research prototypes and must not be used for advice. Results are averaged over {ns} seeds and rely on automatic metrics only.")]
    d["concl"] = [P(f"We implemented and compared three dialogue generators for English and Arabic. {NAME[bm]} performed best on chrF, while the models differ clearly in cost and diversity. "
                    "Future work: larger multi-turn corpora in more languages, more seeds, human evaluation, beam search and nucleus sampling.")]
    d["app"] = [P("A Gradio application (app.py) loads the three trained checkpoints. The user types a message or uploads a .txt file (one message per line), the language is "
                  "detected automatically, and one model or 'Compare all' is selected; top-k sampling is optional. The app keeps the conversation history per model and feeds the "
                  "last turns to the model as dialogue context. Replies are generated live by the trained models.")]
    rp = f"{O}/rag_examples.json"; ex = json.load(open(rp)) if os.path.exists(rp) else []
    d["rag"] = [P("A retrieval-augmented assistant (Lewis et al., 2020) answers questions about the application. The knowledge base is the documentation (docs/APP_DOCS.md), a section "
                  "auto-generated from results.json, and any file uploaded by the user. Chunks are embedded with a multilingual sentence encoder and the top chunks are retrieved by "
                  "cosine similarity. A small instruction-tuned LLM (Qwen2.5-0.5B-Instruct) then generates the answer, instructed to use only the retrieved context and to say so "
                  "when the answer is absent; retrieved sources and scores are displayed. If the LLM cannot be loaded, the system falls back to extractive answers.")]
    if ex: d["rag"] += tab([["Question", "Grounded answer", "Retrieved sections"]] + [[e["q"], e["a"][:300], "; ".join(e["src"])] for e in ex], W)
    d["ai"] = [P("AI-tool declaration: this code and report template were drafted with the assistance of an AI assistant (Claude, Anthropic). The authors reviewed, ran and are "
                 "responsible for all submitted content.")]
    d["refs"] = [P(x, "r") for x in [
        "Sutskever, I., Vinyals, O., Le, Q. (2014). Sequence to sequence learning with neural networks. NeurIPS.",
        "Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR.",
        "Vaswani, A. et al. (2017). Attention is all you need. NeurIPS.",
        "Raffel, C. et al. (2020). Exploring the limits of transfer learning with a unified text-to-text Transformer. JMLR.",
        "Xue, L. et al. (2021). mT5: A massively multilingual pre-trained text-to-text Transformer. NAACL.",
        "Li, H. et al. (2023). Bactrian-X: Multilingual replicable instruction-following models with low-rank adaptation. arXiv:2305.15011.",
        "Li, J., Galley, M., Brockett, C., Gao, J., Dolan, B. (2016). A diversity-promoting objective function for neural conversation models. NAACL.",
        "Fan, A., Lewis, M., Dauphin, Y. (2018). Hierarchical neural story generation. ACL.",
        "Papineni, K. et al. (2002). BLEU: a method for automatic evaluation of machine translation. ACL.",
        "Popovic, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. WMT.",
        "Reimers, N., Gurevych, I. (2019). Sentence-BERT. EMNLP.",
        "Kudo, T., Richardson, J. (2018). SentencePiece. EMNLP (System Demonstrations).",
        "Kopf, A. et al. (2023). OpenAssistant Conversations - democratizing large language model alignment. NeurIPS Datasets and Benchmarks.",
        "Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.",
        "Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115."]]
    return d


def findings():
    """Data-driven statements computed from results.json (no hand-written claims about numbers)."""
    ms, m, out = R["models"], R["metrics"], []
    for n in M:
        h = ms[n]["hist"]; b = min(range(len(h)), key=lambda i: h[i][1]); tr_, va_ = h[b]; mx = C["mt5_epochs"] if n == "mt5" else C["epochs"]
        out.append(f"{NAME[n]}: best validation epoch {b + 1} of {len(h)} (train {tr_:.3f}, val {va_:.3f}; gap {va_ - tr_:+.3f}, "
                   f"{'noticeable overfitting' if va_ - tr_ > .3 else 'small generalisation gap'}); ran {ms[n]['epochs']:.1f} epochs on average out of at most {mx}.")
        t = [r["val"] for r in R["tune"][n]]; out.append(f"Tuning moved validation loss between {min(t):.3f} and {max(t):.3f} (best lr={ms[n]['hp']['lr']}, dropout={ms[n]['hp']['dropout']}).")
        g, sa = m[n]["greedy"]["all"], m[n]["sample"]["all"]
        out.append(f"Sampling changes Dist-2 by {sa['dist2'] - g['dist2']:+.3f}, repeated-trigram rate by {sa['rep'] - g['rep']:+.3f} and chrF by {sa['chrF'] - g['chrF']:+.2f}.")
        out.append(f"Seed stability (chrF std / mean): {R['std'][n]['greedy']['all']['chrF'] / max(g['chrF'], 1e-9) * 100:.1f}%.")
        low = min(C["langs"], key=lambda l: m[n]["greedy"][l]["lang_acc"]); out.append(f"Lowest language-consistency: {m[n]['greedy'][low]['lang_acc']:.2f} ({low}).")
    return out


def notes():
    """Team-written observations from notes.md (included only once every TODO has been replaced)."""
    if not os.path.exists("notes.md"): return []
    t = open("notes.md", encoding="utf-8").read()
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    if "TODO" in t: print("WARNING: notes.md still contains TODO - your own observations are NOT in the PDFs yet."); return []
    ps = [" ".join(l for l in p.splitlines() if l.strip() and not l.startswith("#")) for p in re.split(r"\n\s*\n", t)]
    return [P("Team observations: " + p) for p in ps if p.strip()]


def build(path, paper, authors):
    W = 7.9 * cm if paper else 16.5 * cm; S["b"].alignment = 0 if paper else 4; d = sections(W, paper)
    order = ([("Abstract", "abs"), ("1 Introduction", "intro"), ("2 Background and Related Work", "rw+data"), ("3 System Description", "prep+arch"),
              ("4 Experimental Setup", "train"), ("5 Results", "eval"), ("6 Analysis and Discussion", "cmp"), ("7 Conclusion and Future Work", "concl"),
              ("Ethics and Limitations", "lim+ai"), ("References", "refs")] if paper else
             [("1. Introduction", "intro"), ("2. Dataset Description", "data"), ("3. Data Preprocessing", "prep"), ("4. Model Architectures", "arch"),
              ("5. Model Training", "train"), ("6. Model Evaluation", "eval"), ("7. Model Comparison", "cmp"), ("8. Conclusion", "concl"),
              ("9. Interactive Application (Bonus)", "app"), ("10. RAG Documentation Chatbot (Bonus)", "rag"), ("AI-Tool Declaration", "ai"), ("References", "refs")])
    title = "Multilingual Neural Dialogue Generation: GRU, Scratch Transformer and Fine-tuned mT5"
    story = [P(title, "t"), P(authors, "a")]
    if paper: story.append(NextPageTemplate("later"))
    else: story.append(P("Final Project Report - NLP (Option 2)", "a"))
    for h, keys in order:
        story.append(P(h, "h")); [story.extend(d[k]) for k in keys.split("+")]
    doc = BaseDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm, title=title)
    if paper:
        m, gap = 1.5 * cm, .6 * cm; fw = (A4[0] - 2 * m - gap) / 2; H = A4[1] - 2 * m; top = 3.2 * cm
        fr = lambda x, h, i: Frame(x, m, fw, h, id=i, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        doc.addPageTemplates([PageTemplate(id="first", frames=[Frame(m, A4[1] - m - top, A4[0] - 2 * m, top, id="t", leftPadding=0, rightPadding=0),
                                                              fr(m, H - top, "l1"), fr(m + fw + gap, H - top, "r1")]),
                              PageTemplate(id="later", frames=[fr(m, H, "l2"), fr(m + fw + gap, H, "r2")])])
    else: doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(2 * cm, 2 * cm, A4[0] - 4 * cm, A4[1] - 4 * cm, id="f")])])
    doc.build(story); print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--authors", default="Rana Walid Bishr (2305288), Amaal Hussein Riad (2305296), Mennatallah Ahmed Mahmoud (2305518), Amira Mohammed Hassan (2305241)"); a = ap.parse_args()
    diagrams.draw(f"{O}/arch.png", C["d"], C["layers"], C["heads"]); build(f"{O}/report.pdf", False, a.authors); build(f"{O}/paper.pdf", True, a.authors)
