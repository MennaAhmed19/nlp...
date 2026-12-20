"""Builds outputs/slides.pptx (8 slides, ~6 minutes) from outputs/results.json, figures and qualitative.csv.
Usage: python slides.py --authors "A, B, C, D"
"""
import os, json, argparse, pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
import diagrams

O = "outputs"; R = json.load(open(f"{O}/results.json")); C = R["cfg"]; LANGS = C["langs"]; M = list(R["metrics"])
NAME = {"gru": "GRU+Attention", "transformer": "Transformer (scratch)", "mt5": "mT5-small (fine-tuned)"}
DARK, ACC, LIGHT, GREY = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x2E, 0x86, 0xC1), RGBColor(0xF4, 0xF7, 0xFB), RGBColor(0x55, 0x5B, 0x66)
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
if not os.path.exists(f"{O}/arch.png"): diagrams.draw(f"{O}/arch.png", C["d"], C["layers"], C["heads"])


def text(s, x, y, w, h, lines, size=18, color=DARK, bold=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, t in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = t; p.space_after = Pt(8)
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
    return tb


def slide(title, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6]); bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.0))
    bar.fill.solid(); bar.fill.fore_color.rgb = DARK; bar.line.fill.background()
    text(s, .6, .18, 12, .7, title, 30, RGBColor(255, 255, 255), True); s.notes_slide.notes_text_frame.text = notes; return s


def pic(s, p, x, y, w):
    iw, ih = PILImage.open(p).size; s.shapes.add_picture(p, Inches(x), Inches(y), Inches(w), Inches(w * ih / iw))


def table(s, rows, x, y, w, size=12, colw=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(.4 * len(rows))).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v); p = c.text_frame.paragraphs[0]; p.font.size = Pt(size); p.font.bold = i == 0
            c.fill.solid(); c.fill.fore_color.rgb = ACC if i == 0 else (LIGHT if i % 2 else RGBColor(255, 255, 255))
            p.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else DARK
    if colw:
        for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)


def main(authors):
    m, ms = R["metrics"], R["models"]; g = lambda n, k, s="greedy", l="all": f"{m[n][s][l][k]:.2f} \u00b1 {R['std'][n][s][l][k]:.2f}"
    bm = max(M, key=lambda n: m[n]["greedy"]["all"]["chrF"]); bd = max(M, key=lambda n: m[n]["sample"]["all"]["dist2"])
    st = R["data"]; tot = sum(st[l]["clean"] for l in LANGS); mt = sum(st[l].get("multi", 0) for l in LANGS)

    s = prs.slides.add_slide(prs.slide_layouts[6]); bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = DARK; bg.line.fill.background()
    text(s, .8, 2.3, 11.7, 1.6, "Multilingual Neural Dialogue Generation", 44, RGBColor(255, 255, 255), True)
    text(s, .8, 3.7, 11.7, 1, "GRU + attention  vs.  Transformer from scratch  vs.  fine-tuned mT5  |  English + Arabic", 22, RGBColor(0xBF, 0xD7, 0xEA))
    text(s, .8, 5.6, 11.7, .6, f"NLP Final Project, Option 2  -  {authors}", 18, RGBColor(0xBF, 0xD7, 0xEA))

    s = slide("Task and data", "Explain the task, the two languages, the datasets, and the cleaning decisions.")
    text(s, .6, 1.3, 6.2, 5.6, ["Task: generate a reply in the same language as the user's message (EN / AR), using the dialogue history.",
                                f"Data: Bactrian-X Q&A pairs + oasst1 multi-turn pairs; {tot} cleaned pairs, {mt} multi-turn.",
                                "Cleaning: NFKC, tatweel removal, duplicates / empty / malformed removed; punctuation and diacritics kept.",
                                "Language tag <en>/<ar> in the input; turns joined with <sep>.",
                                "Split 90/5/5 per language."], 17)
    pic(s, f"{O}/eda.png", 6.9, 1.6, w=6.1)

    s = slide("Three models", "Walk through the diagram: recurrent baseline, our own Transformer (attention, MHA, masks), pretrained mT5.")
    pic(s, f"{O}/arch.png", .5, 1.25, w=12.3)
    text(s, .6, 6.2, 12.2, 1, f"Scratch models share one {C['vocab']}-piece BPE vocabulary; mT5 uses its own 250k SentencePiece vocabulary. "
                              f"Params: " + ", ".join(f"{NAME[n]} {ms[n]['params'] / 1e6:.0f}M" for n in M), 14, GREY)

    s = slide("Training", "Mention AdamW, warm-up + decay, label smoothing, early stopping, the grid search and the number of seeds.")
    text(s, .6, 1.3, 4.6, 5.6, ["AdamW, warm-up + linear decay, grad-clip 1.0, dropout", "Label smoothing 0.1 (scratch models)", "Early stopping on validation loss",
                                "Grid search: lr x dropout (all 3 models)", f"{R['n_seeds']} seeds: mean \u00b1 std reported",
                                "Best checkpoint saved per model"] + [f"{NAME[n]}: {ms[n]['time'] / 60:.0f} min, {ms[n]['epochs']:.0f} epochs" for n in M], 15)
    pic(s, f"{O}/loss_curves.png", 5.2, 1.7, w=7.9)

    s = slide("Results (greedy decoding, all languages)", f"{NAME[bm]} is best on chrF; discuss relevance (Sim-ref), diversity (Dist-2) and language consistency.")
    rows = [["Model", "BLEU", "chrF", "Dist-2", "Sim-ref", "Sim-ctx", "Lang-OK"]] + [[NAME[n]] + [g(n, k) for k in ("BLEU", "chrF", "dist2", "sim", "ctx_sim", "lang_acc")] for n in M]
    table(s, rows, .6, 1.5, 12.1, 14, [3.1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
    text(s, .6, 4.0, 12.1, 3, [f"Best chrF: {NAME[bm]}.  Most diverse sampled output: {NAME[bd]}.",
                               "BLEU/chrF are low for open-ended dialogue: read them together with embedding similarity and diversity.",
                               f"Mean \u00b1 std over {R['n_seeds']} seeds, {C['n_eval']} test pairs."], 16)

    s = slide("Model comparison", "Quality vs cost vs diversity; greedy vs top-k sampling.")
    pic(s, f"{O}/comparison.png", .5, 1.3, w=7.6)
    rows = [["Model", "Train min", "ms/sample", "Test loss"]] + [[NAME[n], f"{ms[n]['time'] / 60:.1f}", f"{ms[n]['ms_per_sample']:.0f}", f"{ms[n]['test_loss']:.2f}"] for n in M]
    table(s, rows, 8.3, 1.5, 4.7, 12, [1.9, .9, 1.0, .9])
    text(s, 8.3, 3.9, 4.7, 3, ["Pretrained knowledge vs tiny scratch models", "Sampling trades precision for diversity",
                               "Transformer vs GRU isolates the architecture"], 15)

    s = slide("Qualitative examples", "Show one good and one bad example per language; point out repetition, wrong language, ignoring history.")
    q = pd.read_csv(f"{O}/qualitative.csv"); rows = [["Lang", "Context", "Reference"] + [NAME[n].split(" ")[0] for n in M]]
    for l in LANGS:
        for _, r in q[q.lang == l].head(2).iterrows(): rows.append([l] + [str(r[k])[:70] for k in ["ctx", "ref"] + M])
    table(s, rows, .4, 1.4, 12.5, 10, [.6, 2.6, 2.6, 2.2, 2.2, 2.3])

    s = slide("Bonus and live demo", "Run the Gradio app live: Compare all, then ask the RAG assistant a question.")
    text(s, .6, 1.3, 12.1, 5.6, ["Interactive app (Gradio): type or upload text, pick one model or compare all three, optional sampling, keeps the dialogue history.",
                                 "RAG assistant: multilingual retrieval over the app docs + results + uploaded files; a small LLM answers only from retrieved context and shows sources.",
                                 "", f"Take-aways: {NAME[bm]} was best on chrF; scratch models are cheap and instructive but limited by data size.",
                                 "Limitations: mostly synthetic (LLM) data, few multi-turn Arabic dialogues, automatic metrics only."], 18)
    prs.save(f"{O}/slides.pptx"); print("wrote", f"{O}/slides.pptx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--authors", default="Rana Walid Bishr (2305288), Amaal Hussein Riad (2305296), Mennatallah Ahmed Mahmoud (2305518), Amira Mohammed Hassan (2305241)"); main(ap.parse_args().authors)
