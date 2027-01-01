#!/usr/bin/env python3
"""Dataflow figures for the Qwen3.8-27B layers, as inline SVG.

One-off: what it prints is committed into docs/models/qwen3-8.md, so the site
takes on no diagram toolchain.

Each node is one op the implementation calls, labelled with what it computes
rather than only with its name, and a node that fuses several steps says which
— the fusion boundary is the thing worth seeing. Edges carry tensors, named
and shaped. Shapes are per token, from Qwen/Qwen3.8-27B's config.json read
2027-01-01; Qwen3.6-27B and Qwen3.5-27B carry identical configs.

Sources: tileops/models/_components/{gated_attention,gated_delta_net}.py,
tileops/_ops/linear_attention/gdn.py.
"""

import re

KIND = {
    "proj":  ("var(--tf-chart-s1)", "var(--tf-diagram-wash-1)"),
    "mix":   ("var(--tf-chart-s2)", "var(--tf-diagram-wash-2)"),
    "norm":  ("var(--tf-chart-s3)", "var(--tf-diagram-wash-3)"),
    "point": ("var(--tf-chart-s4)", "var(--tf-diagram-wash-4)"),
}
INK = "var(--tf-diagram-ink)"
RULE = "var(--tf-diagram-rule)"
EDGE = "var(--tf-diagram-edge)"

# Measured with getComputedTextLength on the built page.
OP_EM = 6.75     # dg-op, Space Mono 0.55rem, monospaced
MATH_EM = 6.8    # dg-math, Space Mono 0.55rem
EDGE_EM = 5.6    # dg-edge, Space Mono 0.5rem
FUSED_EM = 5.9   # dg-fused, Space Mono 0.48rem italic
LABEL_EM = 7.1   # dg-label, Hanken Grotesk 0.64rem semibold


# Room inside a node: the gutter its text starts at, the baseline of the title
# line, the first expression's baseline, the leading between expressions, and
# the space kept under the last line.
PAD_X, TITLE_Y, BODY_Y, LEADING, PAD_B = 18, 21, 44, 19, 16


def node_height(lines, fused):
    """The height a node needs for its title, its expressions and its fusion line."""
    body = BODY_Y + max(0, len(lines) - 1) * LEADING
    return body + (LEADING + 2 if fused else 0) + PAD_B


def node_width(name, op, lines, fused):
    """The width a node needs. SVG text does not wrap and the op name is set
    flush right, so a node narrower than its own contents overprints them."""
    head = len(name) * LABEL_EM + len(op) * OP_EM + 2 * PAD_X + 26
    body = max([len(ln) * MATH_EM for ln in lines] or [0])
    tail = (len("one kernel: " + " · ".join(fused)) * FUSED_EM) if fused else 0
    return max(head, body + 2 * PAD_X, tail + 2 * PAD_X)


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Flow:
    def __init__(self, width):
        self.w, self.o = width, []
        # Every run of text, so the figure can be checked rather than squinted
        # at: (x, baseline, width, the node it belongs in).
        self.runs = []
        self.boxes = []   # node rectangles, so edges can be checked against them
        self.lines = []   # vertical edge segments: (x, y1, y2)
        self.hlines = []  # horizontal ends: (y, x) where an edge turns in

    def _ink(self, x, baseline, width, box_x=None, box_w=None):
        self.runs.append((x, baseline, width, box_x, box_w))

    def check(self, name):
        """Fail the render on text that leaves its node or lands on other text."""
        bad = []
        for x, yb, w, bx, bw in self.runs:
            if bx is not None and (x < bx + 2 or x + w > bx + bw - 2):
                bad.append(f"{name}: text at ({x:.0f},{yb:.0f}) leaves its node")
        lines = {}
        for run in self.runs:
            lines.setdefault(round(run[1] / 14), []).append(run)
        for row in lines.values():
            row.sort(key=lambda r: r[0])
            for a, b in zip(row, row[1:], strict=False):
                if a[0] + a[2] > b[0] - 6:
                    bad.append(f"{name}: text at ({a[0]:.0f},{a[1]:.0f}) overlaps "
                               f"({b[0]:.0f},{b[1]:.0f})")
        for x, y1, y2 in self.lines:
            for bx, by, bw, bh, bname in self.boxes:
                if bx + 2 < x < bx + bw - 2 and y1 < by + bh - 2 and y2 > by + 2:
                    bad.append(f"{name}: an edge at x={x:.0f} runs through "
                               f"'{bname}' ({by:.0f}..{by + bh:.0f})")
        for hy, hx in self.hlines:
            for bx, by, bw, bh, bname in self.boxes:
                if bx + 2 < hx < bx + bw - 2 and by + 2 < hy < by + bh - 2:
                    bad.append(f"{name}: an edge turns in at ({hx:.0f},{hy:.0f}), "
                               f"inside '{bname}'")
        if bad:
            raise SystemExit("\n".join(dict.fromkeys(bad)))

    # --- nodes --------------------------------------------------------------

    def node(self, x, y, w, h, name, op, lines, *, kind="proj", fused=None):
        """An op: its name, the op that runs it, and what it computes.

        `fused` names the steps the one kernel does, drawn as a bracket under
        the node — where a reader asks what a fusion pass would have to prove.
        The node widens to whatever its own contents need.
        """
        w = max(w, node_width(name, op, lines, fused))
        h = max(h, node_height(lines, fused))
        self.boxes.append((x, y, w, h, name))
        accent, wash = KIND[kind]
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{wash}" '
                      f'stroke="{accent}" stroke-width="1.2"/>')
        self.o.append(f'<rect x="{x}" y="{y}" width="4" height="{h}" rx="2" fill="{accent}"/>')
        self.o.append(f'<text x="{x + PAD_X}" y="{y + TITLE_Y}" class="dg-label" '
                      f'fill="{INK}">{esc(name)}</text>')
        self.o.append(f'<text x="{x + w - PAD_X}" y="{y + TITLE_Y}" class="dg-op" '
                      f'text-anchor="end" fill="{accent}">{esc(op)}</text>')
        self._ink(x + PAD_X, y + TITLE_Y, len(name) * LABEL_EM, x, w)
        self._ink(x + w - PAD_X - len(op) * OP_EM, y + TITLE_Y, len(op) * OP_EM, x, w)
        for i, line in enumerate(lines):
            by = y + BODY_Y + i * LEADING
            self.o.append(f'<text x="{x + PAD_X}" y="{by}" class="dg-math" '
                          f'fill="{INK}">{esc(line)}</text>')
            self._ink(x + PAD_X, by, len(line) * MATH_EM, x, w)
        if fused:
            ty = y + h - PAD_B + 3
            self._ink(x + PAD_X, ty, len("one kernel: " + " · ".join(fused)) * FUSED_EM, x, w)
            self.o.append(f'<text x="{x + 14}" y="{ty}" class="dg-fused" fill="{accent}">'
                          f'{esc("one kernel: " + " · ".join(fused))}</text>')
        return h

    def state(self, x, y, w, h, name, shape):
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" '
                      f'stroke="{RULE}" stroke-width="1.6" stroke-dasharray="6 4"/>')
        self.o.append(f'<text x="{x + w / 2}" y="{y + 16}" class="dg-label" '
                      f'text-anchor="middle" fill="{INK}">{esc(name)}</text>')
        self.o.append(f'<text x="{x + w / 2}" y="{y + 30}" class="dg-edge" '
                      f'text-anchor="middle" fill="{INK}">{esc(shape)}</text>')

    # --- edges --------------------------------------------------------------

    _VSEG = None

    def edge(self, d, label=None, at=None, *, dash=False, head=True, anchor="start"):
        for m in re.finditer(r"M([\d.]+) ([\d.]+) V([\d.]+)", d):
            x, y1, y2 = (float(g) for g in m.groups())
            self.lines.append((x, min(y1, y2), max(y1, y2)))
        for m in re.finditer(r"V([\d.]+) H([\d.]+)", d):
            self.hlines.append((float(m.group(1)), float(m.group(2))))
        da = ' stroke-dasharray="4 3"' if dash else ""
        mk = ' marker-end="url(#fl-arrow)"' if head else ""
        self.o.append(f'<path d="{d}" fill="none" stroke="{EDGE}" stroke-width="2.1" '
                      f'stroke-linecap="round" stroke-linejoin="round"{da}{mk}/>')
        if label:
            x, y = at
            w = len(label) * EDGE_EM
            lx = x - w / 2 - 3 if anchor == "middle" else x - 3
            self.o.append(f'<rect x="{lx}" y="{y - 8}" width="{w + 6}" height="11" rx="2" '
                          f'fill="var(--tf-diagram-fill)" opacity="0.92"/>')
            self.o.append(f'<text x="{x}" y="{y}" class="dg-edge" text-anchor="{anchor}" '
                          f'fill="{INK}">{esc(label)}</text>')

    def down(self, x, y1, y2, label=None):
        self.edge(f"M{x} {y1} V{y2}", label, (x + 6, (y1 + y2) / 2 + 4))

    EM = {"dg-note": 5.04, "dg-edge": EDGE_EM, "dg-head": 6.6}

    def text(self, x, y, s, cls="dg-note", anchor="start", colour=None):
        self.o.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" '
                      f'fill="{colour or INK}">{esc(s)}</text>')
        self._ink(x, y, len(s) * self.EM.get(cls, 5.5))

    def render(self, height, label):
        return "\n".join([
            f'<svg viewBox="0 0 {self.w} {height}" width="{self.w}" height="{height}" '
            f'role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">',
            '<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.4" refY="6" '
            'markerWidth="4.6" markerHeight="4.6" orient="auto" markerUnits="strokeWidth">'
            f'<path d="M1 1.2 L10.5 6 L1 10.8 Q3.6 6 1 1.2 Z" fill="{EDGE}"/></marker></defs>',
            *self.o, "</svg>",
        ])


# === the gated attention layer ==============================================

def attention():
    f = Flow(700)
    L, R = 0, 470          # the flow column
    VX, GATE = 472, 494    # v and the gate bypass the nodes to their right
    SX, SW = 518, 182      # the cache, further right again

    f.text(L, 12, "Gated attention layer · 16 of the 64", "dg-head")
    f.text(L, 32, "x  [T, 5,120] bf16", "dg-edge")

    y = 46
    gemm_b = y + f.node(L, y, R, 0, "Project", "GEMMFwdOp",
                        ["qkvg = x · W_qkvg                  W: [5120, 14336]"], kind="proj")

    # The four columns the projection splits into.
    cq, ck, cv, cg = 60, 206, VX, GATE
    split_y = gemm_b + 34
    f.edge(f"M{140} {gemm_b} V{split_y - 12}", head=False)
    f.edge(f"M{cq} {split_y - 12} H{cg}", head=False)
    for i, (cx, name) in enumerate(((cq, "q  6,144"), (ck, "k  1,024"),
                                    (cv, "v  1,024"), (cg, "gate  6,144"))):
        f.edge(f"M{cx} {split_y - 12} V{split_y + 8}")
        f.text(cx + 8, split_y + 6 + (0 if i < 2 else (i - 1) * 16), name, "dg-edge")

    y = split_y + 22
    norm_b = y + f.node(L, y, 0, 0, "Norm and rotate q, k", "FusedQKNormRoPEFwdOp",
                        ["q = mrope(rmsnorm(q) * (1 + w_q), pos)",
                         "k = mrope(rmsnorm(k) * (1 + w_k), pos)   dims 0:64 of 256"],
                        kind="norm", fused=["RMSNorm q, k", "MRoPE", "written in place"])

    y = norm_b + 40
    write_t = y
    write_b = y + f.node(176, y, 0, 0, "Write k, v", "PagedKVCacheWriteFwdOp",
                         ["cache.k[slot], cache.v[slot] = k, v"], kind="mix")

    # q bypasses the cache write; k and v feed it.
    f.edge(f"M{cq} {norm_b} V{write_b + 26}", "q  [24, 256]", (cq + 8, norm_b + 30))
    f.edge(f"M{ck} {norm_b} V{write_t}", "k", (ck + 8, norm_b + 20))
    f.edge(f"M{cv} {split_y + 8} V{write_t - 16} H{300} V{write_t}", None)
    f.edge(f"M{cg} {split_y + 8} V{write_b + 150}", None, head=False)

    y = write_b + 36
    attn_b = y + f.node(L, y, 0, 0, "Causal grouped-query attention", "GQAPagedFwdOp",
                        ["o = softmax(q · cache.k.T * 256**-0.5 + causal) · cache.v",
                         "24 query heads over 4 kv heads, pages of 64 rows"], kind="mix")
    attn_right = f.boxes[-1][0] + f.boxes[-1][2]

    f.state(SX, write_t - 4, SW, 48, "KV cache", "bf16 [pages, 64, 4, 256]")
    f.edge(f"M{452} {write_t + 20} H{SX}")
    f.edge(f"M{SX + SW / 2} {write_t + 48} V{y + 31} H{attn_right}", dash=True)

    y = attn_b + 36
    gate_t = y
    gate_b = y + f.node(L, y, R, 0, "Gate the output", "SigmoidFwdOp, MulFwdOp",
                        ["o = o * sigmoid(gate)               elementwise, 6144 wide"],
                        kind="point")
    f.edge(f"M{140} {attn_b} V{gate_t}", "o  [T, 6,144]", (148, attn_b + 22))
    f.edge(f"M{cg} {write_b + 150} V{gate_t - 20} H{R - 60} V{gate_t}", "gate",
           (cg + 8, write_b + 130))

    y = gate_b + 36
    last = f.node(L, y, R, 0, "Project back", "GEMMFwdOp",
                  ["out = o · W_o                      W: [6144, 5120]"], kind="proj")
    f.down(140, gate_b, y)
    f.text(L, y + last + 22, "out  [T, 5,120] bf16 → the layer's second add-and-norm",
           "dg-edge")

    f.check("attention")
    return f.render(y + last + 34,
                    "Gated attention layer as a dataflow: one projection splitting into q, k, "
                    "v and a gate; q and k normalised and rotated in one fused kernel; k and v "
                    "written to the paged cache the attention reads; the attention output "
                    "multiplied by the sigmoid of the gate; and a projection back")


# === the Gated DeltaNet layer ===============================================

def gdn():
    """The recurrence is the gated delta rule as GDNFwdOp documents its flags:
    beta from a sigmoid, the decay from A_log and dt_bias, q and k L2-normalised
    and the query scaled by K**-0.5, all inside the one kernel."""
    f = Flow(700)
    L, R = 0, 470
    ZX, BX, AX_ = 492, 512, 532   # z, b and a bypass the nodes between
    SX, SW = 556, 144

    f.text(L, 12, "Gated DeltaNet layer · 48 of the 64", "dg-head")
    f.text(L, 32, "x  [T, 5,120] bf16", "dg-edge")

    y = 46
    proj_b = y + f.node(L, y, R, 0, "Project", "GEMMFwdOp",
                        ["proj = x · W_in                    W: [5120, 16480]"], kind="proj")

    cm, cz, cb, ca = 60, ZX, BX, AX_
    split_y = proj_b + 34
    f.edge(f"M{140} {proj_b} V{split_y - 12}", head=False)
    f.edge(f"M{cm} {split_y - 12} H{ca}", head=False)
    # The three gate channels are 20px apart, so their labels step down rather
    # than sitting on one line and colliding.
    for i, (cx, name) in enumerate(((cm, "conv in  10,240"), (cz, "z  6,144"),
                                    (cb, "b  48"), (ca, "a  48"))):
        f.edge(f"M{cx} {split_y - 12} V{split_y + 8}")
        f.text(cx + 8, split_y + 6 + (0 if i == 0 else (i - 1) * 16), name, "dg-edge")

    y = split_y + 22
    conv_b = y + f.node(L, y, 0, 0, "Causal depthwise convolution", "CausalConv1dFwdOp",
                        ["conv_in = silu(conv1d(conv_in, w, conv_state))   width 4"],
                        kind="mix", fused=["conv", "SiLU", "conv state advanced"])

    y = conv_b + 44
    f.text(L + 10, y - 14, "q  2,048      k  2,048      v  6,144", "dg-edge")
    f.edge(f"M{cm} {conv_b} V{y}")
    # b and a skip the convolution: they come straight from the projection.
    for cx in (cb, ca):
        f.edge(f"M{cx} {split_y + 8} V{y + 26} H{R}", head=True)
    rule_b = y + f.node(L, y, R, 0, "Gated delta rule", "GDNFwdOp",
                        ["beta  = sigmoid(b)",
                         "alpha = exp(-exp(A_log) * softplus(a + dt_bias))",
                         "S     = alpha * S * (I - beta * outer(k,k)) + beta * outer(v,k)",
                         "o     = S · q * 128**-0.5"],
                        kind="mix",
                        fused=["l2norm q, k", "sigmoid b", "decay", "delta rule",
                               "state written"])
    f.state(SX, y + 62, SW, 48, "Recurrent state", "fp32 [48, 128, 128]")
    f.edge(f"M{R} {y + 86} H{SX}")

    y = rule_b + 36
    norm_b = y + f.node(L, y, R, 0, "Gated RMSNorm", "RMSNormGatedFwdOp",
                        ["o = rmsnorm(o) * silu(z)           per value head, 128 wide"],
                        kind="norm", fused=["RMSNorm", "SiLU gate", "norm before gate"])
    f.edge(f"M{140} {rule_b} V{y}", "o  [T, 6,144]", (148, rule_b + 24))
    f.edge(f"M{cz} {split_y + 8} V{y + 28} H{R}")

    y = norm_b + 36
    last = f.node(L, y, R, 0, "Project back", "GEMMFwdOp",
                  ["out = o · W_out                    W: [6144, 5120]"], kind="proj")
    f.down(140, norm_b, y)
    f.text(L, y + last + 22, "out  [T, 5,120] bf16 → the layer's second add-and-norm",
           "dg-edge")

    f.check("gdn")
    return f.render(y + last + 34,
                    "Gated DeltaNet layer as a dataflow: one projection splitting into the "
                    "convolution input and the gates b, a and z; a causal depthwise "
                    "convolution advancing a convolution state; the gated delta rule over a "
                    "fixed-size recurrent state; a gated RMSNorm; and a projection back")


if __name__ == "__main__":
    import sys
    print({"attention": attention, "gdn": gdn}[sys.argv[1] if len(sys.argv) > 1
                                               else "attention"]())
