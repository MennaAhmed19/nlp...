"""Architecture diagrams of the three models -> outputs/arch.png (drawn with matplotlib)."""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(a, x, y, w, h, t, c="#dbe9f6", fs=7.5):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#345", lw=1)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)


def arrow(a, x1, y1, x2, y2): a.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#345"))


def stack(a, x, w, items, y0=.5, gap=.5, h=1.3):
    """Vertical stack of boxes joined by arrows; returns the top y."""
    y = y0
    for i, (t, c) in enumerate(items):
        box(a, x, y, w, h, t, c)
        if i < len(items) - 1: arrow(a, x + w / 2, y + h + .05, x + w / 2, y + h + gap - .05)
        y += h + gap
    return y - gap


def draw(path, d=256, layers=3, heads=4):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6)); E, D, G, O = "#dbe9f6", "#fde6c8", "#e3f2d9", "#f6d6d6"
    for a in ax: a.set_xlim(0, 10); a.set_ylim(0, 12); a.axis("off")
    a = ax[0]; a.set_title("Model 1: GRU + Bahdanau attention", fontsize=10, weight="bold")
    stack(a, .2, 3.2, [("<lang> history tokens\n(BPE ids)", G), (f"Embedding ({d})", E), ("Bi-GRU encoder", E), ("Encoder states h1..hn", E)])
    stack(a, 6.6, 3.2, [("previous token y(t-1)", G), (f"Embedding ({d})", D), ("GRU cell (state s)", D), ("Linear + softmax -> y(t)", O)])
    box(a, 3.7, 5.2, 2.6, 2.0, "Additive attention\nscore = vT tanh(Wq s + Wk h)\ncontext c = sum(a_i h_i)", "#fff3b0", 6.5)
    arrow(a, 3.4, 6.6, 3.7, 6.6); arrow(a, 6.3, 5.8, 6.6, 5.0)
    a.text(5, 10, "teacher forcing during training;\ngreedy / top-k at inference", ha="center", fontsize=7.5)
    a = ax[1]; a.set_title("Model 2: Transformer (from scratch)", fontsize=10, weight="bold")
    stack(a, .2, 4.1, [("Input ids + sinusoidal pos.", G), ("Multi-head self-attention\n(padding mask)", E), ("Add & LayerNorm", E), ("Feed-forward (ReLU)", E), ("Add & LayerNorm  (x%d layers)" % layers, E)], gap=.45, h=1.25)
    stack(a, 5.7, 4.1, [("Shifted target ids + pos.", G), ("Masked self-attention\n(causal + padding mask)", D), ("Cross-attention\n(Q: decoder, K,V: encoder)", D), ("Feed-forward + Add & Norm\n(x%d layers)" % layers, D), ("Linear (tied emb.) + softmax", O)], gap=.45, h=1.25)
    arrow(a, 4.3, 8.0, 5.7, 4.6); a.text(5, 11.4, f"d_model={d}, heads={heads}, scaled dot-product attention", ha="center", fontsize=7.5)
    a = ax[2]; a.set_title("Model 3: mT5-small (fine-tuned)", fontsize=10, weight="bold")
    stack(a, .2, 4.1, [("<lang> history text", G), ("mT5 SentencePiece (250k)", E), ("Pretrained mT5 encoder", E)], gap=.9, h=1.5)
    stack(a, 5.7, 4.1, [("response text (labels)", G), ("mT5 SentencePiece (250k)", D), ("Pretrained mT5 decoder\n+ cross-attention", D), ("LM head -> response", O)], gap=.9, h=1.5)
    arrow(a, 4.3, 6.0, 5.7, 6.0); a.text(5, 10.8, "all weights fine-tuned end-to-end\n(cross-entropy, AdamW)", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


if __name__ == "__main__": draw("outputs/arch.png")
