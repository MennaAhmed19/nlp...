"""Bonus: interactive Gradio app (3 trained models, history, file upload) + generative RAG assistant over the docs.
   python app.py            launch the app        python app.py --rag-demo    save example Q&A for the report
"""
import os, re, sys, json
import numpy as np, torch
from dialogue import NAME, EMB, OUT, DEV

DOC = "docs/APP_DOCS.md" if os.path.exists("docs/APP_DOCS.md") else "APP_DOCS.md"
LLM = "Qwen/Qwen2.5-0.5B-Instruct"


def results_doc():
    """Turn results.json into a documentation section, so the assistant can answer questions about the experiments."""
    try: R = json.load(open(f"{OUT}/results.json"))
    except OSError: return ""
    m, L = R["metrics"], ["## Experimental results", f"Results are the mean over {R['n_seeds']} seeds on {R['cfg']['n_eval']} test pairs with greedy decoding."]
    for n in m:
        g = m[n]["greedy"]["all"]; r = R["models"][n]
        L.append(f"{NAME[n]} reaches chrF {g['chrF']:.2f}, BLEU {g['BLEU']:.2f} and Dist-2 {g['dist2']:.2f}; it trains in {r['time'] / 60:.1f} minutes and answers in {r['ms_per_sample']:.0f} ms per reply.")
    L.append(f"The best model by chrF is {NAME[max(m, key=lambda n: m[n]['greedy']['all']['chrF'])]}."); return "\n".join(L)


def split(text):
    """Chunk by '## ' headings when present, otherwise by paragraphs of about 120 words."""
    sec = [x for x in re.split(r"\n(?=## )", text.strip()) if x.startswith("## ")]
    if sec: return [(x.split("\n")[0].strip("# "), x.split("\n", 1)[-1]) for x in sec]
    out, cur = [], []
    for p in re.split(r"\n\s*\n", text):
        cur.append(p.strip())
        if sum(len(x.split()) for x in cur) > 120: out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return [(f"part {i + 1}", x) for i, x in enumerate(out) if x.strip()]


class RAG:
    """Multilingual dense retrieval over docs + results + uploaded files; a small instruction-tuned LLM answers from the retrieved context only."""
    def __init__(s):
        from sentence_transformers import SentenceTransformer
        s.m, s.ch, s.E, s.llm = SentenceTransformer(EMB), [], np.zeros((0, 384)), None
        s.add(open(DOC, encoding="utf-8").read(), "docs"); s.add(results_doc(), "results")

    def add(s, text, src):
        new = [(t, b, src) for t, b in split(text)]
        if new: s.ch += new; s.E = np.vstack([s.E, s.m.encode([t + ". " + b for t, b, _ in new], normalize_embeddings=True)])
        return len(new)

    def extractive(s, qv, top):
        pool = [x.strip(" -") for j in top for x in re.split(r"(?<=[.!?])\s+|\n", s.ch[j][1]) if len(x.strip(" -")) > 20]
        ss = s.m.encode(pool, normalize_embeddings=True) @ qv; return " ".join(pool[i] for i in sorted(np.argsort(-ss)[:3]))

    def generate(s, q, ctx):
        try:
            if s.llm is None:
                from transformers import AutoTokenizer, AutoModelForCausalLM
                s.tk = AutoTokenizer.from_pretrained(LLM); s.llm = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype="auto").to(DEV).eval()
            msg = [{"role": "system", "content": "Answer the question using ONLY the context. If the answer is not in the context, say you do not know. Reply in the language of the question, concisely."},
                   {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}]
            ids = s.tk(s.tk.apply_chat_template(msg, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(DEV)
            with torch.no_grad(): out = s.llm.generate(**ids, max_new_tokens=200, do_sample=False)
            return s.tk.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except Exception as e: print("LLM unavailable, using extractive answer:", e); s.llm = False; return None

    def ask(s, q, k=3):
        qv = s.m.encode([q], normalize_embeddings=True)[0]; sc = s.E @ qv; top = np.argsort(-sc)[:k]
        ans = (s.generate(q, "\n\n".join(f"[{i + 1}] {s.ch[j][1]}" for i, j in enumerate(top))) if s.llm is not False else None) or s.extractive(qv, top)
        return ans, [f"{s.ch[j][2]}/{s.ch[j][0]} ({sc[j]:.2f})" for j in top]


QS = ["Which models can I choose in the app?", "What does the sampling option do?", "How do I retrain the models?", "Which languages are supported?",
      "Does the chatbot remember previous messages?", "Which model has the best chrF?", "كيف أقارن بين النماذج؟"]

if "--rag-demo" in sys.argv:
    r = RAG(); out = [dict(q=q, a=a, src=s) for q in QS for a, s in [r.ask(q)]]
    json.dump(out, open(f"{OUT}/rag_examples.json", "w"), ensure_ascii=False, indent=1)
    for e in out: print(e["q"], "->", e["a"], e["src"], "\n")
    sys.exit()

import html
import gradio as gr
from dialogue import Bot

bot, rag = Bot(), RAG(); CH = {NAME[k]: k for k in bot.m}; NEW = lambda: {"hist": {}, "log": []}

CSS = """
.gradio-container{background:linear-gradient(135deg,#ffe9f3 0%,#fff6fa 50%,#ffdfee 100%)!important;max-width:980px!important;margin:auto!important}
#hero{text-align:center;padding:20px 10px 14px;background:#fff;border-radius:30px;border:2px dashed #ffb3d1;box-shadow:0 8px 24px rgba(255,126,182,.25);margin-bottom:14px}
#hero h1{color:#d6317f;margin:4px 0;font-size:1.9rem} #hero p{color:#b0587f;margin:0}
.bow{display:inline-block;font-size:2.2rem;animation:sway 3s ease-in-out infinite} @keyframes sway{0%,100%{transform:rotate(-9deg)}50%{transform:rotate(9deg)}}
.chat{display:flex;flex-direction:column;gap:12px;padding:16px;min-height:260px;max-height:470px;overflow-y:auto;background:#fff;border-radius:24px;border:2px solid #ffd0e3}
.msg{max-width:82%;padding:10px 15px;border-radius:20px;line-height:1.6;font-size:15px;position:relative;color:#4a2037;white-space:pre-wrap}
.me{align-self:flex-end;background:linear-gradient(135deg,#ff8fc3,#ff6aa9);color:#fff;border-bottom-right-radius:6px}
.me::after{content:"💗";position:absolute;bottom:-8px;right:-6px;font-size:14px}
.bot{align-self:flex-start;background:#fff0f7;border:1.5px solid #ffc2db;border-bottom-left-radius:6px}
.bot::before{content:"🎀";position:absolute;top:-11px;left:-7px;font-size:18px}
.tag{display:inline-block;font-size:11px;font-weight:700;padding:2px 10px;border-radius:99px;margin-bottom:5px;color:#fff}
.gru .tag{background:#ff8fb8}.transformer .tag{background:#c58af9}.mt5 .tag{background:#ff6f91}
.empty{text-align:center;color:#c06a93;padding:70px 10px;font-size:15px}
.card{background:#fff;border:2px solid #ffd0e3;border-radius:22px;padding:14px 18px;margin-bottom:12px;color:#4a2037;line-height:1.65}
.chip{display:inline-block;background:#ffe3ef;color:#c2457f;border-radius:99px;padding:2px 11px;margin:5px 5px 0 0;font-size:12px}
button.primary{background:linear-gradient(135deg,#ff8fc3,#ff5fa2)!important;border:none!important;color:#fff!important;border-radius:99px!important;font-weight:700!important;box-shadow:0 4px 12px rgba(255,95,162,.35)!important}
button.secondary{background:#fff!important;color:#d6317f!important;border:2px solid #ffb3d1!important;border-radius:99px!important;font-weight:600!important}
.tab-nav button{font-weight:700!important;color:#b0587f!important} .tab-nav button.selected{color:#d6317f!important;border-color:#ff6aa9!important}
textarea,input[type=text]{border-radius:16px!important;border:2px solid #ffd0e3!important}
#foot{text-align:center;color:#c06a93;font-size:13px;margin-top:14px}
"""
HERO = ('<div id="hero"><span class="bow">🎀</span><h1>Multilingual Dialogue Generator</h1>'
        '<p>English &nbsp;💕&nbsp; العربية &nbsp;·&nbsp; GRU · Transformer · mT5</p></div>')
EMPTY = '<div class="chat"><div class="empty">🎀 Say hi in English or العربية 💌</div></div>'


def bubble(kind, text, label="", cls=""):
    tag = f'<div class="tag">{html.escape(label)}</div><br>' if label else ""
    return f'<div class="msg {kind} {cls}" dir="auto">{tag}{html.escape(text) or "…"}</div>'


def render(log): return '<div class="chat">' + "".join(bubble(*x) for x in log) + "</div>" if log else EMPTY


def chat(msg, model, sample, st):
    msg = (msg or "").strip()
    if msg:
        st["log"].append(("me", msg))
        for k in (list(bot.m) if model == "Compare all" else [CH[model]]):
            h = st["hist"].setdefault(k, []); r = bot.reply(k, msg, sample, h); h += [msg, r]; st["log"].append(("bot", r, NAME[k], k))
    return render(st["log"][-14:]), st, ""


def batch(f, model, sample):
    if f is None: return '<div class="card">Upload a .txt file with one message per line 💌</div>'
    path = f if isinstance(f, str) else f.name; ks = list(bot.m) if model == "Compare all" else [CH[model]]
    lines = [x.strip() for x in open(path, encoding="utf-8").read().splitlines() if x.strip()][:20]
    return "".join('<div class="chat" style="min-height:0;margin-bottom:12px">' + bubble("me", l)
                   + "".join(bubble("bot", bot.reply(k, l, sample), NAME[k], k) for k in ks) + "</div>" for l in lines)


def docs(q):
    if not (q or "").strip(): return '<div class="card">Ask me something about the app 🌸</div>'
    a, s = rag.ask(q); chips = "".join(f'<span class="chip">{html.escape(x)}</span>' for x in s)
    return f'<div class="card" dir="auto">{html.escape(a).replace(chr(10), "<br>")}<br><br><b>Sources</b><br>{chips}</div>'


def upload(f):
    if f is None: return "No file."
    p = f if isinstance(f, str) else f.name
    if p.lower().endswith(".pdf"):
        from pypdf import PdfReader; t = "\n\n".join(pg.extract_text() or "" for pg in PdfReader(p).pages)
    else: t = open(p, encoding="utf-8").read()
    return f"✨ Added {rag.add(t, os.path.basename(p))} chunks from **{os.path.basename(p)}** to the knowledge base."


theme = gr.themes.Soft(primary_hue=gr.themes.colors.pink, secondary_hue=gr.themes.colors.rose, neutral_hue=gr.themes.colors.rose,
                       radius_size=gr.themes.sizes.radius_lg, font=[gr.themes.GoogleFont("Quicksand"), gr.themes.GoogleFont("Tajawal"), "sans-serif"])
with gr.Blocks(title="Multilingual Dialogue Generator", theme=theme, css=CSS, js="() => document.body.classList.remove('dark')") as demo:
    gr.HTML(HERO)
    with gr.Row():
        m = gr.Dropdown(["Compare all"] + list(CH), value="Compare all", label="🎀 Model", scale=3)
        sm = gr.Checkbox(label="🌸 Top-k sampling (more diverse)", scale=2)
    with gr.Tab("💬 Chat"):
        st = gr.State(NEW()); o = gr.HTML(EMPTY)
        t = gr.Textbox(label="Your message", placeholder="What do you usually do on weekends? / ما هي عاصمة مصر؟", lines=2)
        with gr.Row():
            b = gr.Button("Send 💌", variant="primary"); c = gr.Button("Clear 🧸", variant="secondary")
        gr.Examples(["What do you usually do on weekends?", "Tell me about your favourite food.", "ما هي عاصمة مصر؟", "كيف أتعلم لغة جديدة؟"], inputs=t, label="Try one ✨")
        b.click(chat, [t, m, sm, st], [o, st, t]); t.submit(chat, [t, m, sm, st], [o, st, t]); c.click(lambda: (EMPTY, NEW()), None, [o, st])
    with gr.Tab("💌 Upload messages"):
        f = gr.File(label="Text file (.txt, one message per line, max 20)", file_types=[".txt"]); o2 = gr.HTML()
        gr.Button("Generate replies ✨", variant="primary").click(batch, [f, m, sm], o2)
    with gr.Tab("🌸 Ask the docs (RAG)"):
        q = gr.Textbox(label="Question about the app", placeholder="Which model has the best chrF? / كيف أقارن بين النماذج؟"); a = gr.HTML()
        gr.Button("Ask 🎀", variant="primary").click(docs, q, a); q.submit(docs, q, a)
        up = gr.File(label="Add your own document to the knowledge base (.txt, .md, .pdf)", file_types=[".txt", ".md", ".pdf"]); msg = gr.Markdown()
        up.upload(upload, up, msg)
    gr.HTML('<div id="foot">made with 💖 · NLP Final Project · replies are generated live by the trained models</div>')
demo.launch(share=bool(os.environ.get("COLAB_RELEASE_TAG")), show_error=True)
