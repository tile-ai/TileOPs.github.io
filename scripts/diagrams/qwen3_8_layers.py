#!/usr/bin/env python3
"""Dataflow figures for the Qwen3.8-27B layers, as inline SVG.

One-off: what it prints is committed into docs/models/qwen3-8.md, so the site
takes on no diagram toolchain.

Each node is one op the implementation calls, labelled with the expression it
evaluates rather than only with its name, and a node that fuses several steps
says which — that boundary is what a fusion pass has to reproduce. Edges carry
tensors, named and shaped.

Edges are drawn between node ports, never to hand-written coordinates: an
endpoint is a point on a node's border by construction, so a line cannot stop
short of a box or run past the corner it turns at. `check()` then verifies
what the ports cannot: that no text leaves its node, no two runs of text share
a line, and no edge crosses a node it does not end on.

Shapes are per token, from Qwen/Qwen3.8-27B's config.json read 2027-01-01;
Qwen3.6-27B and Qwen3.5-27B carry identical configs. Sources:
tileops/models/_components/{gated_attention,gated_delta_net}.py and
tileops/_ops/linear_attention/gdn.py.

Usage: python scripts/diagrams/qwen3_8_layers.py {attention|gdn}
"""
from __future__ import annotations

import sys

KIND = {
    "proj":  ("var(--tf-chart-s1)", "var(--tf-diagram-wash-1)"),
    "mix":   ("var(--tf-chart-s2)", "var(--tf-diagram-wash-2)"),
    "norm":  ("var(--tf-chart-s3)", "var(--tf-diagram-wash-3)"),
    "point": ("var(--tf-chart-s4)", "var(--tf-diagram-wash-4)"),
}
INK = "var(--tf-diagram-ink)"
RULE = "var(--tf-diagram-rule)"
EDGE = "var(--tf-diagram-edge)"

# Advance widths measured with getComputedTextLength on the built page.
LABEL_EM = 7.6    # dg-label, Hanken Grotesk 0.68rem semibold
OP_EM = 7.1       # dg-op, Space Mono 0.58rem
MATH_EM = 7.4     # dg-math, Space Mono 0.6rem
EDGE_EM = 6.3     # dg-edge, Space Mono 0.56rem
FUSED_EM = 6.4    # dg-fused, Space Mono 0.54rem
NOTE_EM = 5.6     # dg-note

# Room inside a node.
PAD_X, TITLE_Y, BODY_Y, LEADING, PAD_B = 20, 24, 50, 21, 18
FUSED_PREFIX = "fused: "


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# A stroke 2.2 wide with a round cap sits half on the border it starts from.
# Starting it just outside leaves the border its own line.
GAP = 3


def leave(p, q):
    """`p`, nudged off the border it lies on, in the direction of `q`."""
    (x1, y1), (x2, y2) = p, q
    if abs(y2 - y1) >= abs(x2 - x1):
        return (x1, y1 + (GAP if y2 > y1 else -GAP))
    return (x1 + (GAP if x2 > x1 else -GAP), y1)


class Node:
    """A drawn node, and the ports an edge may start or end on."""

    def __init__(self, x, y, w, h, name):
        self.x, self.y, self.w, self.h, self.name = x, y, w, h, name

    @property
    def bottom_y(self):
        return self.y + self.h

    @property
    def right_x(self):
        return self.x + self.w

    def top(self, at=0.5):
        return (self.x + self.w * at, self.y)

    def bottom(self, at=0.5):
        return (self.x + self.w * at, self.y + self.h)

    def left(self, at=0.5):
        return (self.x, self.y + self.h * at)

    def right(self, at=0.5):
        return (self.x + self.w, self.y + self.h * at)

    def port_x(self, x):
        """The point on this node's top edge directly under `x`, clamped inside it."""
        return (min(max(x, self.x + 14), self.x + self.w - 14), self.y)


def node_height(lines, fused):
    body = BODY_Y + max(0, len(lines) - 1) * LEADING
    return body + (LEADING + 2 if fused else 0) + PAD_B


def node_width(name, op, lines, fused):
    head = len(name) * LABEL_EM + len(op) * OP_EM + 2 * PAD_X + 28
    body = max([len(ln) * MATH_EM for ln in lines] or [0])
    tail = len(FUSED_PREFIX + " · ".join(fused)) * FUSED_EM if fused else 0
    return max(head, body + 2 * PAD_X, tail + 2 * PAD_X)


class Flow:
    def __init__(self, width):
        self.w, self.o = width, []
        self.runs = []        # (x, baseline, width, node or None)
        self.nodes = []       # every Node, for the crossing check
        self.segments = []    # ('v'|'h', fixed, lo, hi, endpoints)

    # --- text bookkeeping ---------------------------------------------------

    def _ink(self, x, baseline, width, node=None):
        self.runs.append((x, baseline, width, node))

    # --- nodes --------------------------------------------------------------

    def node(self, x, y, name, op, lines, *, kind="proj", fused=None, min_w=0):
        w = max(min_w, node_width(name, op, lines, fused))
        h = node_height(lines, fused)
        n = Node(x, y, w, h, name)
        self.nodes.append(n)
        accent, wash = KIND[kind]
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{wash}" '
                      f'stroke="{accent}" stroke-width="1.4"/>')
        self.o.append(f'<rect x="{x}" y="{y}" width="4.5" height="{h}" rx="2.25" '
                      f'fill="{accent}"/>')
        self.o.append(f'<text x="{x + PAD_X}" y="{y + TITLE_Y}" class="dg-label" '
                      f'fill="{INK}">{esc(name)}</text>')
        self.o.append(f'<text x="{x + w - PAD_X}" y="{y + TITLE_Y}" class="dg-op" '
                      f'text-anchor="end" fill="{accent}">{esc(op)}</text>')
        self._ink(x + PAD_X, y + TITLE_Y, len(name) * LABEL_EM, n)
        self._ink(x + w - PAD_X - len(op) * OP_EM, y + TITLE_Y, len(op) * OP_EM, n)
        for i, line in enumerate(lines):
            by = y + BODY_Y + i * LEADING
            self.o.append(f'<text x="{x + PAD_X}" y="{by}" class="dg-math" '
                          f'fill="{INK}">{esc(line)}</text>')
            self._ink(x + PAD_X, by, len(line) * MATH_EM, n)
        if fused:
            text = FUSED_PREFIX + " · ".join(fused)
            ty = y + h - PAD_B + 4
            self.o.append(f'<text x="{x + PAD_X}" y="{ty}" class="dg-fused" fill="{accent}">'
                          f'{esc(text)}</text>')
            self._ink(x + PAD_X, ty, len(text) * FUSED_EM, n)
        return n

    def state(self, x, y, w, name, shape):
        h = 54
        n = Node(x, y, w, h, name)
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="none" '
                      f'stroke="{RULE}" stroke-width="1.6" stroke-dasharray="6 4"/>')
        self.o.append(f'<text x="{x + w / 2}" y="{y + 22}" class="dg-label" '
                      f'text-anchor="middle" fill="{INK}">{esc(name)}</text>')
        self.o.append(f'<text x="{x + w / 2}" y="{y + 39}" class="dg-edge" '
                      f'text-anchor="middle" fill="{INK}">{esc(shape)}</text>')
        self._ink(x + w / 2 - len(name) * LABEL_EM / 2, y + 22, len(name) * LABEL_EM)
        self._ink(x + w / 2 - len(shape) * EDGE_EM / 2, y + 39, len(shape) * EDGE_EM)
        return n

    # --- edges, between ports only ------------------------------------------

    def _draw(self, d, *, dash, head):
        da = ' stroke-dasharray="5 4"' if dash else ""
        mk = ' marker-end="url(#fl-arrow)"' if head else ""
        self.o.append(f'<path d="{d}" fill="none" stroke="{EDGE}" stroke-width="2.2" '
                      f'stroke-linecap="round" stroke-linejoin="round"{da}{mk}/>')

    def line(self, p, q, label=None, *, dash=False, head=True, side=8):
        """A straight edge between two ports, leaving the border it starts on."""
        (x1, y1), (x2, y2) = leave(p, q), q
        self._draw(f"M{x1} {y1} L{x2} {y2}", dash=dash, head=head)
        if x1 == x2:
            self.segments.append(("v", x1, min(y1, y2), max(y1, y2), (p, q)))
        if label:
            self._label(x1 + side, (y1 + y2) / 2 + 4, label)

    def elbow(self, p, q, via, label=None, *, axis="v", dash=False, head=True,
              label_at=None):
        """Two corners between two ports, turning at `via`.

        `axis="v"` leaves `p` vertically, crosses at the y `via`, and enters
        `q` vertically; `axis="h"` is the mirror, with `via` an x. The axis is
        given rather than inferred: when the two ports are about as far apart
        across as down, guessing picks the wrong one.
        """
        (x1, y1), (x2, y2) = leave(p, q), q
        if axis == "v":
            d = f"M{x1} {y1} V{via} H{x2} V{y2}"
            self.segments += [("v", x1, min(y1, via), max(y1, via), (p, None)),
                              ("v", x2, min(via, y2), max(via, y2), (None, q))]
        else:
            d = f"M{x1} {y1} H{via} V{y2} H{x2}"
            self.segments.append(("v", via, min(y1, y2), max(y1, y2), (None, None)))
        self._draw(d, dash=dash, head=head)
        if label:
            lx, ly = label_at or (x1 + 8, (y1 + via) / 2 + 4)
            self._label(lx, ly, label)

    def _label(self, x, y, text):
        w = len(text) * EDGE_EM
        self.o.append(f'<rect x="{x - 4}" y="{y - 11}" width="{w + 8}" height="15" rx="3" '
                      f'fill="var(--tf-diagram-fill)" opacity="0.95"/>')
        self.o.append(f'<text x="{x}" y="{y}" class="dg-edge" fill="{INK}">{esc(text)}</text>')
        self._ink(x, y, w)

    def text(self, x, y, s, cls="dg-note", anchor="start"):
        em = {"dg-note": NOTE_EM, "dg-edge": EDGE_EM, "dg-head": 7.2}.get(cls, NOTE_EM)
        self.o.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" '
                      f'fill="{INK}">{esc(s)}</text>')
        self._ink(x, y, len(s) * em)

    # --- the check ----------------------------------------------------------

    def check(self, name):
        bad = []
        for x, yb, w, n in self.runs:
            if n is not None and (x < n.x + 2 or x + w > n.x + n.w - 2):
                bad.append(f"{name}: text at ({x:.0f},{yb:.0f}) leaves '{n.name}'")
        lines = {}
        for run in self.runs:
            lines.setdefault(round(run[1] / 15), []).append(run)
        for row in lines.values():
            row.sort(key=lambda r: r[0])
            for a, b in zip(row, row[1:], strict=False):
                if a[0] + a[2] > b[0] - 6:
                    bad.append(f"{name}: text at ({a[0]:.0f},{a[1]:.0f}) overlaps "
                               f"({b[0]:.0f},{b[1]:.0f})")
        for kind, fixed, lo, hi, ends in self.segments:
            if kind != "v":
                continue
            for n in self.nodes:
                if not (n.x + 3 < fixed < n.right_x - 3):
                    continue
                # Touching a node it starts or ends on is the point; passing
                # through its middle is not.
                if lo < n.bottom_y - 3 and hi > n.y + 3:
                    touches = any(p and abs(p[1] - n.y) < 2 or p and abs(p[1] - n.bottom_y) < 2
                                  for p in ends)
                    if not touches:
                        bad.append(f"{name}: an edge at x={fixed:.0f} crosses '{n.name}'")
        if bad:
            raise SystemExit("\n".join(dict.fromkeys(bad)))

    def render(self, height, label):
        return "\n".join([
            f'<svg viewBox="0 0 {self.w} {height}" width="{self.w}" height="{height}" '
            f'role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">',
            '<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.6" refY="6" '
            'markerWidth="4.4" markerHeight="4.4" orient="auto" markerUnits="strokeWidth">'
            f'<path d="M1 1.2 L10.6 6 L1 10.8 Q3.7 6 1 1.2 Z" fill="{EDGE}"/></marker></defs>',
            *self.o, "</svg>",
        ])


def enter(f, node, label, top=16):
    """An arrow into `node` from above, with the tensor named over it."""
    x = node.x + node.w * 0.28
    f._draw(f"M{x} {top} V{node.y}", dash=False, head=True)
    f.text(x + 10, top + 4, label, "dg-edge")


def fan_out(f, source, channels, y):
    """Split `source`'s output into the named channels, each on its own x.

    Returns the point each channel continues from.
    """
    xs = [x for x, _ in channels]
    bus = y
    f.line(source.bottom(0.28), (source.bottom(0.28)[0], bus - 14), head=False)
    f._draw(f"M{min(xs)} {bus - 14} H{max(xs)}", dash=False, head=False)
    f._draw(f"M{source.bottom(0.28)[0]} {bus - 14} L{source.bottom(0.28)[0]} {bus - 14}",
            dash=False, head=False)
    out = []
    for i, (x, label) in enumerate(channels):
        f._draw(f"M{x} {bus - 14} V{bus}", dash=False, head=False)
        f._label(x + 9, bus - 2 + (0 if i == 0 else i * 17), label)
        out.append((x, bus))
    return out


# === the gated attention layer ==============================================

def attention():
    f = Flow(744)
    L = 0
    VX, GATE = 486, 520           # channels that bypass the nodes to their left
    SX, SW = 556, 188

    f.text(L, 14, "GATED ATTENTION LAYER · 16 OF THE 64", "dg-head")

    proj = f.node(L, 62, "Project", "GEMMFwdOp",
                  ["qkvg = x · W_qkvg                   W: [5120, 14336]"],
                  kind="proj", min_w=470)
    enter(f, proj, "x  [T, 5,120] bf16", top=30)
    (qx, qy), (kx, ky), (vx, vy), (gx, gy) = fan_out(
        f, proj, [(58, "q  6,144"), (208, "k  1,024"), (VX, "v  1,024"),
                  (GATE, "gate  6,144")], proj.bottom_y + 62)

    norm = f.node(L, gy + 46, "Norm and rotate q, k", "FusedQKNormRoPEFwdOp",
                  ["q = mrope(rmsnorm(q) * (1 + w_q), pos)",
                   "k = mrope(rmsnorm(k) * (1 + w_k), pos)    dims 0:64 of 256"],
                  kind="norm", fused=["rmsnorm q, k", "mrope", "written in place"])
    f.line((qx, qy), norm.port_x(qx))
    f.line((kx, ky), norm.port_x(kx))

    write = f.node(196, norm.bottom_y + 54, "Write k, v", "PagedKVCacheWriteFwdOp",
                   ["cache.k[slot], cache.v[slot] = k, v"], kind="mix")
    f.line(norm.bottom(0.52), write.port_x(norm.bottom(0.52)[0]), "k")
    f.elbow((vx, vy), write.port_x(write.right_x - 40), via=write.y - 26)

    attn = f.node(L, write.bottom_y + 54, "Causal grouped-query attention", "GQAPagedFwdOp",
                  ["o = softmax(q · cache.k.T * 256**-0.5 + causal) · cache.v",
                   "24 query heads over 4 kv heads, pages of 64 rows"], kind="mix")
    f.elbow(norm.bottom(0.12), attn.port_x(58), via=write.y - 26, label="q  [24, 256]",
            label_at=(70, norm.bottom_y + 26))

    cache = f.state(SX, write.y + write.h / 2 - 27, SW, "KV cache",
                    "bf16 [pages, 64, 4, 256]")
    f.line(write.right(), cache.left())
    f.elbow(cache.bottom(), attn.right(0.5), via=cache.bottom()[0], axis="v",
            dash=True)

    gate = f.node(L, attn.bottom_y + 54, "Gate the output", "SigmoidFwdOp, MulFwdOp",
                  ["o = o * sigmoid(gate)                elementwise, 6144 wide"],
                  kind="point", min_w=470)
    f.line(attn.bottom(0.3), gate.port_x(attn.bottom(0.3)[0]), "o  [T, 6,144]")
    f.elbow((gx, gy), gate.port_x(gate.right_x - 60), via=gate.y - 28)

    out = f.node(L, gate.bottom_y + 54, "Project back", "GEMMFwdOp",
                 ["out = o · W_o                        W: [6144, 5120]"],
                 kind="proj", min_w=470)
    f.line(gate.bottom(0.3), out.port_x(gate.bottom(0.3)[0]))
    f.text(L, out.bottom_y + 26, "out  [T, 5,120] bf16 → the layer's second add-and-norm",
           "dg-edge")

    f.check("attention")
    return f.render(out.bottom_y + 38,
                    "Gated attention layer as a dataflow: one projection splitting into q, k, "
                    "v and a gate; q and k normalised and rotated in one fused kernel; k and "
                    "v written to the paged cache the attention reads; the attention output "
                    "multiplied by the sigmoid of the gate; and a projection back")


# === the Gated DeltaNet layer ===============================================

def gdn():
    f = Flow(744)
    L = 0
    ZX, BX, AX = 494, 520, 546
    SX, SW = 578, 166

    f.text(L, 14, "GATED DELTANET LAYER · 48 OF THE 64", "dg-head")

    proj = f.node(L, 62, "Project", "GEMMFwdOp",
                  ["proj = x · W_in                     W: [5120, 16480]"],
                  kind="proj", min_w=470)
    enter(f, proj, "x  [T, 5,120] bf16", top=30)
    (mx, my), (zx, zy), (bx, by_), (ax, ay) = fan_out(
        f, proj, [(58, "conv in  10,240"), (ZX, "z  6,144"), (BX, "b  48"), (AX, "a  48")],
        proj.bottom_y + 62)

    conv = f.node(L, my + 52, "Causal depthwise convolution", "CausalConv1dFwdOp",
                  ["conv_in = silu(conv1d(conv_in, w, conv_state))    width 4"],
                  kind="mix", fused=["conv", "silu", "conv state advanced"])
    f.line((mx, my), conv.port_x(mx))

    rule = f.node(L, conv.bottom_y + 58, "Gated delta rule", "GDNFwdOp",
                  ["beta  = sigmoid(b)",
                   "alpha = exp(-exp(A_log) * softplus(a + dt_bias))",
                   "S     = alpha * S * (I - beta * outer(k,k))",
                   "              + beta * outer(v,k)",
                   "o     = S · q * 128**-0.5"],
                  kind="mix", min_w=470,
                  fused=["l2norm q,k", "sigmoid b", "decay", "delta rule", "state"])
    f.line(conv.bottom(0.14), rule.port_x(conv.bottom(0.14)[0]),
           "q 2,048 · k 2,048 · v 6,144")
    for cx, port in ((bx, rule.right_x - 150), (ax, rule.right_x - 80)):
        f.elbow((cx, by_ if cx == bx else ay), rule.port_x(port), via=rule.y - 26)

    state = f.state(SX, rule.y + 30, SW, "Recurrent state", "fp32 [48, 128, 128]")
    f.line(rule.right(0.4), state.left())

    norm = f.node(L, rule.bottom_y + 54, "Gated RMSNorm", "RMSNormGatedFwdOp",
                  ["o = rmsnorm(o) * silu(z)             per value head, 128 wide"],
                  kind="norm", fused=["rmsnorm", "silu gate", "norm before gate"],
                  min_w=470)
    f.line(rule.bottom(0.28), norm.port_x(rule.bottom(0.28)[0]), "o  [T, 6,144]")
    f.elbow((zx, zy), norm.port_x(norm.right_x - 60), via=norm.y - 28)

    out = f.node(L, norm.bottom_y + 54, "Project back", "GEMMFwdOp",
                 ["out = o · W_out                      W: [6144, 5120]"],
                 kind="proj", min_w=470)
    f.line(norm.bottom(0.28), out.port_x(norm.bottom(0.28)[0]))
    f.text(L, out.bottom_y + 26, "out  [T, 5,120] bf16 → the layer's second add-and-norm",
           "dg-edge")

    f.check("gdn")
    return f.render(out.bottom_y + 38,
                    "Gated DeltaNet layer as a dataflow: one projection splitting into the "
                    "convolution input and the gates b, a and z; a causal depthwise "
                    "convolution advancing a convolution state; the gated delta rule over a "
                    "fixed-size recurrent state; a gated RMSNorm; and a projection back")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "attention"
    print({"attention": attention, "gdn": gdn}[which]())
