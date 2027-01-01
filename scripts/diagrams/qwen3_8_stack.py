#!/usr/bin/env python3
"""Draw the Qwen3.8-27B architecture figures as inline SVG.

One-off: what it writes is committed into docs/models/qwen3-8.md, so the site
takes on no diagram toolchain. Re-run it to change the figures.

Shapes come from Qwen/Qwen3.8-27B's config.json, read 2027-01-01, and every
box is an op the TileOPs implementation actually calls — see
`tileops/models/_components/{hybrid_decoder,gated_attention,gated_delta_net}.py`.
Qwen3.6-27B and Qwen3.5-27B carry identical configs, so the figures hold for
all three.
"""

W = 700

# One colour per kind of work, so the same kind reads the same across figures.
KIND = {
    "proj":  ("var(--tf-chart-s1)", "var(--tf-diagram-wash-1)"),   # matrix products
    "norm":  ("var(--tf-chart-s3)", "var(--tf-diagram-wash-3)"),   # normalisation, RoPE
    "mix":   ("var(--tf-chart-s2)", "var(--tf-diagram-wash-2)"),   # attention, recurrence
    "point": ("var(--tf-chart-s4)", "var(--tf-diagram-wash-4)"),   # elementwise, gates
    "plain": ("var(--tf-diagram-rule)", "var(--tf-diagram-fill)"),
}
INK = "var(--tf-diagram-ink)"
RULE = "var(--tf-diagram-rule)"
EDGE = "var(--tf-diagram-edge)"
FILL = "var(--tf-diagram-fill)"


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# SVG text does not wrap, so a box has to be wide enough for its longest line
# before it is drawn. These advance widths were measured with
# getComputedTextLength on the built page, not estimated: Material sets the
# root at 125%, so a 0.55rem glyph is 11px and a guess from 16px is a quarter
# too narrow.
LABEL_EM = 7.1   # Hanken Grotesk at 0.64rem semibold, widest common letters
OP_EM = 6.75     # Space Mono at 0.55rem, monospaced so this is exact


def fits(title, op, pad=36):
    """The width a box needs for its two lines."""
    return max(len(title) * LABEL_EM, len(op or "") * OP_EM) + pad


class Fig:
    def __init__(self, width=W):
        self.w = width
        self.o = []

    def box(self, x, y, w, h, title, op=None, *, kind="plain"):
        """A node: what it computes, and under it the op that computes it."""
        accent, wash = KIND[kind]
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{wash}" '
                      f'stroke="{accent}" stroke-width="1"/>')
        self.o.append(f'<rect x="{x}" y="{y}" width="3.5" height="{h}" rx="1.75" fill="{accent}"/>')
        if op:
            self.o.append(f'<text x="{x + 15}" y="{y + h / 2 - 3}" class="dg-label" '
                          f'fill="{INK}">{esc(title)}</text>')
            self.o.append(f'<text x="{x + 15}" y="{y + h / 2 + 12}" class="dg-op" '
                          f'fill="{accent}">{esc(op)}</text>')
        else:
            self.o.append(f'<text x="{x + 15}" y="{y + h / 2 + 4}" class="dg-label" '
                          f'fill="{INK}">{esc(title)}</text>')

    def state(self, x, y, label, shape):
        """A decoding state a step reads and writes, on one line under its notes."""
        self.o.append(f'<rect x="{x}" y="{y - 7}" width="7" height="7" rx="1.5" fill="none" '
                      f'stroke="{RULE}" stroke-width="1" stroke-dasharray="2.5 2"/>')
        self.o.append(f'<text x="{x + 12}" y="{y}" class="dg-note" fill="{INK}">'
                      f'{esc(label)}</text>')
        self.o.append(f'<text x="{x + 14 + len(label) * 5.2}" y="{y}" class="dg-sub" '
                      f'fill="{INK}">{esc(shape)}</text>')

    def arrow(self, x1, y1, x2, y2, *, dash=False, colour=None):
        d = ' stroke-dasharray="3 3"' if dash else ""
        self.o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                      f'stroke="{colour or EDGE}" stroke-width="2.1" stroke-linecap="round"'
                      f'{d} marker-end="url(#dg-arrow)"/>')

    def path(self, d, *, dash=False, head=True, colour=None):
        da = ' stroke-dasharray="3 3"' if dash else ""
        mk = ' marker-end="url(#dg-arrow)"' if head else ""
        self.o.append(f'<path d="{d}" fill="none" stroke="{colour or EDGE}" '
                      f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"'
                      f'{da}{mk}/>')

    def text(self, x, y, s, cls="dg-note", anchor="start", colour=None):
        self.o.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" '
                      f'fill="{colour or INK}">{esc(s)}</text>')

    def render(self, height, label):
        return "\n".join([
            f'<svg viewBox="0 0 {self.w} {height}" width="{self.w}" height="{height}" '
            f'role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">',
            '<defs><marker id="dg-arrow" viewBox="0 0 12 12" refX="9.4" refY="6" '
            'markerWidth="4.6" markerHeight="4.6" orient="auto" markerUnits="strokeWidth">'
            f'<path d="M1 1.2 L10.5 6 L1 10.8 Q3.6 6 1 1.2 Z" fill="{EDGE}"/></marker></defs>',
            *self.o, "</svg>",
        ])


def flow(f, x, w, start, steps, *, gap=22):
    """A column of boxes joined top to bottom, all as wide as the widest needs.

    Returns each box's (y, height) and the column's bottom.
    """
    w = max([w] + [fits(t, o) for t, o, _, _ in steps])
    y, placed = start, []
    for title, op, kind, h in steps:
        f.box(x, y, w, h, title, op, kind=kind)
        placed.append((y, h))
        y += h + gap
        if (title, op, kind, h) != steps[-1]:
            f.arrow(x + w / 2, y - gap, x + w / 2, y - 3)
    return placed, y - gap, w


# === Figure 1: the stack ====================================================

def figure_stack():
    f = Fig()
    LX = 0
    stack_boxes = [
        ("Embedding", "x = W_embed[ids] · 248,320 × 5,120"),
        ("Fused add + RMSNorm", "h = rmsnorm(residual + x) * (1 + w)"),
        ("LM head", "logits = h · W_head → fp32"),
        ("Gated DeltaNet layer", "linear_attention"),
    ]
    LW = max(fits(t, o) for t, o in stack_boxes) + 20
    f.text(LX, 11, "Decoder stack", "dg-head")

    y = 34
    f.box(LX, y, LW, 40, "Embedding", "x = W_embed[ids] · 248,320 × 5,120",
          kind="proj")
    f.arrow(LX + LW / 2, y + 40, LX + LW / 2, y + 58)
    y += 58

    block_top = y
    rows = [("Gated DeltaNet layer", "linear_attention", "mix")] * 3 + \
           [("Gated attention layer", "full_attention", "point")]
    for i, (name, kind_name, kind) in enumerate(rows):
        accent, wash = KIND[kind]
        f.box(LX + 12, y, LW - 24, 34, name, kind_name, kind=kind)
        if i < len(rows) - 1:
            f.arrow(LX + LW / 2, y + 34, LX + LW / 2, y + 45)
        y += 45
    block_bottom = y - 11
    f.o.append(f'<rect x="{LX}" y="{block_top - 10}" width="{LW}" '
               f'height="{block_bottom - block_top + 20}" rx="6" fill="none" stroke="{RULE}" '
               f'stroke-width="1" stroke-dasharray="5 3"/>')
    mid = (block_top + block_bottom) / 2
    f.text(LX + LW + 10, mid + 4, "× 16", "dg-mult")

    f.arrow(LX + LW / 2, block_bottom + 10, LX + LW / 2, block_bottom + 28)
    y = block_bottom + 28
    f.box(LX, y, LW, 40, "Fused add + RMSNorm",
          "h = rmsnorm(residual + x) * (1 + w)", kind="norm")
    f.arrow(LX + LW / 2, y + 40, LX + LW / 2, y + 58)
    y += 58
    f.box(LX, y, LW, 40, "LM head", "logits = h · W_head → fp32", kind="proj")
    f.text(LX + LW / 2, y + 56, "logits of the last token", "dg-note", anchor="middle")
    stack_bottom = y + 62

    # --- one layer, right ---
    RX = LW + 58
    f.text(RX, 11, "Inside one layer", "dg-head")
    bw = 0
    steps = [
        ("Fused add + RMSNorm", "residual += x · h = rmsnorm(residual) * (1 + w)",
         "norm", 40),
        ("Token mixer", "Gated DeltaNet (Fig. 3) or gated attention (Fig. 2)", "mix", 40),
        ("Fused add + RMSNorm", "residual += mixer_out · h = rmsnorm(residual) * (1 + w)",
         "norm", 40),
        ("SwiGLU MLP", "h = silu(h · W_gate) * (h · W_up) · out = h · W_down",
         "proj", 42),
    ]
    placed, bottom, bw = flow(f, RX + 30, bw, 46, steps, gap=26)

    # The residual line down the left of the column: each fused norm adds into
    # it and reads it back, which is why they are add-and-norm and not norms.
    rx = RX + 12
    f.path(f"M{rx} 38 V{placed[2][0] + placed[2][1] / 2}", head=False)
    for (by, bh) in (placed[0], placed[2]):
        f.path(f"M{rx} {by + bh / 2} H{RX + 26}")
    f.text(RX + 30, bottom + 20, "x to the layer above; the line on the left is the "
           "residual, carried in and out", "dg-note")

    f.w = max(W, RX + 26 + bw)
    height = max(stack_bottom, bottom + 28) + 6
    return f.render(height, "Qwen3.8-27B decoder: embedding, 16 repeats of three Gated "
                            "DeltaNet layers and one gated attention layer, a final fused "
                            "add and norm, and the LM head; beside it the four steps inside "
                            "one layer and the residual they add into")


# === Figure 2: the gated attention layer ====================================

def figure_attention():
    f = Fig()
    X, BW = 0, 330
    f.text(X, 11, "Gated attention layer", "dg-head")
    f.text(X, 29, "x [T, 5,120]", "dg-sub")

    steps = [
        ("Project q, k, v and the gate", "GEMMFwdOp · 5,120 → 14,336", "proj", 40),
        ("RMSNorm q and k, then MRoPE", "FusedQKNormRoPEFwdOp · in place", "norm", 40),
        ("Write k and v to the cache", "PagedKVCacheWriteFwdOp", "mix", 40),
        ("Causal grouped-query attention", "GQAPagedFwdOp · 24 q heads over 4 kv heads", "mix", 40),
        ("Gate the output", "SigmoidFwdOp, then MulFwdOp", "point", 40),
        ("Project back", "GEMMFwdOp · 6,144 → 5,120", "proj", 40),
    ]
    placed, bottom, BW = flow(f, X, BW, 44, steps, gap=22)
    f.text(X, bottom + 20, "out [T, 5,120], into the layer's second add and norm", "dg-sub")

    # Right-hand annotations, one per step.
    AX = BW + 22
    notes = [
        ["one product, split into",
         "q 6,144 · k 1,024 · v 1,024 · gate 6,144"],
        ["zero-centred RMSNorm per head, then",
         "interleaved MRoPE over the first 64 of 256 dims"],
        ["pages of 64 rows; serving one request,",
         "a token's row is its position"],
        ["q reads every cached row up to its own",
         "position, 6 query heads per kv head"],
        ["o × sigmoid(gate); the gate rows are the",
         "second half of each head's q_proj rows"],
        [],
    ]
    for (by, _bh), lines in zip(placed, notes, strict=False):
        for i, line in enumerate(lines):
            f.text(AX, by + 14 + i * 13, line, "dg-note")
    # The cache is written by one step and read by the next, so it is marked on
    # both rather than drawn as a box the two have to be routed around.
    f.state(AX, placed[2][0] + 44, "writes the cache", "bf16 [pages, 64, 4, 256]")
    f.state(AX, placed[3][0] + 44, "reads the cache", "grows with the sequence")

    return f.render(bottom + 30,
                    "Gated attention layer: one projection producing q, k, v and a gate, "
                    "q and k normalised and rotated, k and v written to a paged cache, "
                    "causal grouped-query attention, a sigmoid gate on the output, and a "
                    "projection back to the model width")


# === Figure 3: the Gated DeltaNet layer =====================================

def figure_gdn():
    f = Fig()
    X, BW = 0, 330
    f.text(X, 11, "Gated DeltaNet layer", "dg-head")
    f.text(X, 29, "x [T, 5,120]", "dg-sub")

    steps = [
        ("Project the mixer's inputs", "GEMMFwdOp · 5,120 → 16,480", "proj", 40),
        ("Causal depthwise convolution", "CausalConv1dFwdOp · width 4, SiLU", "mix", 40),
        ("Gated delta rule over the state", "GDNFwdOp · 16 key heads, 48 value heads", "mix", 40),
        ("Gated RMSNorm per value head", "RMSNormGatedFwdOp · norm, then SiLU gate", "norm", 40),
        ("Project back", "GEMMFwdOp · 6,144 → 5,120", "proj", 40),
    ]
    placed, bottom, BW = flow(f, X, BW, 44, steps, gap=22)
    f.text(X, bottom + 20, "out [T, 5,120], into the layer's second add and norm", "dg-sub")

    AX = BW + 22
    notes = [
        ["one product, split into",
         "conv input 10,240 · z 6,144 · b 48 · a 48"],
        ["over the conv input only, then split into",
         "q 2,048 · k 2,048 · v 6,144"],
        ["L2-normalises q and k and takes sigmoid(b)",
         "in the kernel; A_log and dt_bias are fp32"],
        ["z is the gate, carried from the projection",
         "and applied after the norm"],
        [],
    ]
    for (by, _bh), lines in zip(placed, notes, strict=False):
        for i, line in enumerate(lines):
            f.text(AX, by + 14 + i * 13, line, "dg-note")
    f.state(AX, placed[1][0] + 44, "carries the conv state", "bf16 [slots, 10,240, 3]")
    f.state(AX, placed[2][0] + 44, "carries the recurrent state", "fp32 [slots, 48, 128, 128]")

    return f.render(bottom + 30,
                    "Gated DeltaNet layer: one projection producing the convolution input "
                    "and three gates, a causal depthwise convolution, the gated delta rule "
                    "over a recurrent state, a gated RMSNorm, and a projection back to the "
                    "model width")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "stack"
    print({"stack": figure_stack, "attention": figure_attention, "gdn": figure_gdn}[which]())
