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

Usage: python scripts/diagrams/qwen3_8_layers.py {stack|layer|attention|gdn}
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
EDGE_EM = 6.3     # dg-edge, Space Mono 0.56rem
NOTE_EM = 5.6     # dg-note

# Room inside a node.
PAD_X = 20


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

    def port_bottom(self, x):
        """The same on its bottom edge, so a column of nodes joins up straight."""
        return (min(max(x, self.x + 14), self.x + self.w - 14), self.y + self.h)


NODE_H = 46


def node_width(name, op):
    return len(name) * LABEL_EM + len(op) * OP_EM + 2 * PAD_X + 30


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

    def node(self, x, y, name, op, *, kind="proj", min_w=0):
        w = max(min_w, node_width(name, op))
        h = NODE_H
        n = Node(x, y, w, h, name)
        self.nodes.append(n)
        accent, wash = KIND[kind]
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{wash}" '
                      f'stroke="{accent}" stroke-width="1.4"/>')
        self.o.append(f'<rect x="{x}" y="{y}" width="4.5" height="{h}" rx="2.25" '
                      f'fill="{accent}"/>')
        mid = y + h / 2 + 5
        self.o.append(f'<text x="{x + PAD_X}" y="{mid}" class="dg-label" '
                      f'fill="{INK}">{esc(name)}</text>')
        self.o.append(f'<text x="{x + w - PAD_X}" y="{mid}" class="dg-op" '
                      f'text-anchor="end" fill="{accent}">{esc(op)}</text>')
        self._ink(x + PAD_X, mid, len(name) * LABEL_EM, n)
        self._ink(x + w - PAD_X - len(op) * OP_EM, mid, len(op) * OP_EM, n)
        return n

    def group(self, nodes, label, sub, *, pad=12):
        """A dashed frame around a run of nodes, with a multiplier beside it."""
        x = min(n.x for n in nodes) - pad
        y = min(n.y for n in nodes) - pad
        w = max(n.right_x for n in nodes) - x + pad
        h = max(n.bottom_y for n in nodes) - y + pad
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" '
                      f'stroke="{RULE}" stroke-width="1.4" stroke-dasharray="6 4"/>')
        self.o.append(f'<text x="{x + w + 14}" y="{y + h / 2 - 2}" class="dg-mult" '
                      f'fill="{INK}">{esc(label)}</text>')
        self.o.append(f'<text x="{x + w + 14}" y="{y + h / 2 + 14}" class="dg-note" '
                      f'fill="{INK}">{esc(sub)}</text>')
        self._ink(x + w + 14, y + h / 2 - 2, len(label) * 8)
        self._ink(x + w + 14, y + h / 2 + 14, len(sub) * NOTE_EM)
        return Node(x, y, w, h, label)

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

    def line(self, p, q, label=None, *, dash=False, head=True, side=0, at=0.5):
        """A straight edge between two ports, leaving the border it starts on.

        `at` is where the label sits along the run: 0 at the start, 1 at the
        end. A long run wants its label near the top, where the eye is still
        on the node it came from.
        """
        (x1, y1), (x2, y2) = leave(p, q), q
        self._draw(f"M{x1} {y1} L{x2} {y2}", dash=dash, head=head)
        if x1 == x2:
            self.segments.append(("v", x1, min(y1, y2), max(y1, y2), (p, q)))
        if label:
            self._label(x1 + side - len(label) * EDGE_EM / 2,
                        y1 + (y2 - y1) * at + 4, label)

    def corner(self, p, q, label=None, *, first="v", dash=False, head=True, at=0.5):
        """One corner between two ports: along `first`, then the other way.

        The shortest route when the ports face different axes — a cache on the
        right read back into a node below it, say.
        """
        (x1, y1), (x2, y2) = leave(p, q), q
        if first == "v":
            self._draw(f"M{x1} {y1} V{y2} H{x2}", dash=dash, head=head)
            self.segments.append(("v", x1, min(y1, y2), max(y1, y2), (p, None)))
        else:
            self._draw(f"M{x1} {y1} H{x2} V{y2}", dash=dash, head=head)
            self.segments.append(("v", x2, min(y1, y2), max(y1, y2), (None, q)))
        if label:
            # On the long leg, not the short one: a label centred on a 30px
            # turn overhangs the node the turn arrives at.
            lx = x1 - len(label) * EDGE_EM / 2
            self._label(lx, y1 + (y2 - y1) * at + 4, label)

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
            lx, ly = label_at or ((x1 + x2) / 2 - len(label) * EDGE_EM / 2, via - 9)
            self._label(lx, ly, label)

    def _label(self, x, y, text):
        if not text:
            return
        w = len(text) * EDGE_EM
        self.o.append(f'<rect x="{x - 4}" y="{y - 11}" width="{w + 8}" height="15" rx="3" '
                      f'fill="var(--tf-diagram-fill)" opacity="0.95"/>')
        self.o.append(f'<text x="{x}" y="{y}" class="dg-edge" fill="{INK}">{esc(text)}</text>')
        self._ink(x, y, w)

    def text(self, x, y, s, cls="dg-note", anchor="start"):
        if not s:
            return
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
        # The drawing's width is given in rem so the whole figure grows with
        # the reader's font size; the type inside it is in px, locked to the
        # same user units as the boxes. See the diagram section of extra.css.
        return "\n".join([
            f'<svg viewBox="0 0 {self.w} {height}" width="{self.w}" height="{height}" '
            f'style="--drawing-width: {self.w / 20:g}rem" '
            f'role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">',
            '<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" '
            'markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth">'
            f'<path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="{EDGE}"/>'
            '</marker></defs>',
            *self.o, "</svg>",
        ])


IN_AT = 0.3      # where an edge enters and leaves a figure, across the node
LEAD = 44        # where the entering arrow starts, below its label


def enter(f, node, label, at=IN_AT):
    """An arrow into `node` from above, with the tensor named over it."""
    x = node.x + node.w * at
    f._draw(f"M{x} {LEAD} V{node.y}", dash=False, head=True)
    f.text(x - len(label) * EDGE_EM / 2, LEAD - 10, label, "dg-edge")


def leaves(f, node, label, at=IN_AT, drop=34):
    """The mirror of `enter`: an arrow out of `node`, named under it."""
    x = node.x + node.w * at
    f._draw(f"M{x} {node.bottom_y + GAP} V{node.bottom_y + drop}", dash=False, head=True)
    f.text(x - len(label) * EDGE_EM / 2, node.bottom_y + drop + 16, label, "dg-edge")
    return node.bottom_y + drop + 20


def fan_out(f, source, channels, y):
    """Split `source`'s output into the named channels, each on its own x.

    Returns the point each channel continues from.
    """
    xs = [x for x, _ in channels]
    bus = y
    f.line(source.bottom(IN_AT), (source.bottom(IN_AT)[0], bus - 14), head=False)
    f._draw(f"M{min(xs)} {bus - 14} H{max(xs)}", dash=False, head=False)

    out = []
    for i, (x, label) in enumerate(channels):
        f._draw(f"M{x} {bus - 14} V{bus}", dash=False, head=False)
        f._label(x + 9, bus - 2 + (0 if i == 0 else i * 17), label)
        # The edge that continues from here is nudged off its start by `leave`,
        # which on a line already in progress reads as a break. Hand back a
        # point a gap short of where the stub ends, so the two meet.
        out.append((x, bus - GAP))
    return out



# === the stack ==============================================================

def stack():
    f = Flow(560)
    # Every node is the same width and the spine runs down one column, so the
    # edges between them are vertical rather than leaning between centres. The
    # repeat frame is that width too, with its layers inset inside it.
    L, MAIN = 0, 396
    COL = L + MAIN / 2

    f.text(L, 14, "DECODER STACK", "dg-head")

    emb = f.node(L, 64, "Embedding", "EmbeddingFwdOp", kind="proj", min_w=MAIN)
    enter(f, emb, "token ids  [T]", at=0.5)

    y = emb.bottom_y + 42
    layers = []
    for name, op, kind in ([("Gated DeltaNet layer", "linear_attention", "mix")] * 3
                           + [("Gated attention layer", "full_attention", "point")]):
        n = f.node(L + 14, y, name, op, kind=kind, min_w=MAIN - 28)
        if layers:
            f.line(layers[-1].port_bottom(COL), n.port_x(COL))
        layers.append(n)
        y = n.bottom_y + 30
    f.line(emb.port_bottom(COL), layers[0].port_x(COL))
    block = f.group(layers, "× 16", "64 layers", pad=14)

    final = f.node(L, block.bottom_y + 40, "Fused add + RMSNorm", "FusedAddRMSNormFwdOp",
                   kind="norm", min_w=MAIN)
    f.line(layers[-1].port_bottom(COL), final.port_x(COL))

    head = f.node(L, final.bottom_y + 60, "LM head", "GEMMFwdOp", kind="proj",
                  min_w=MAIN)
    f.line(final.port_bottom(COL), head.port_x(COL), "h[-1:]  [1, 5,120]")
    bottom = leaves(f, head, "logits  [1, 248,320] fp32", at=0.5)

    f.check("stack")
    return f.render(bottom + 16,
                    "The Qwen3.8-27B decoder: an embedding, 16 repeats of three Gated "
                    "DeltaNet layers and one gated attention layer, a final fused add and "
                    "norm, and the LM head")


# === one layer ==============================================================

def layer():
    f = Flow(560)
    L, MAIN = 56, 396
    RES = 34     # the residual runs down this gutter

    f.text(0, 14, "INSIDE ONE LAYER", "dg-head")

    first = f.node(L, 64, "Fused add + RMSNorm", "FusedAddRMSNormFwdOp", kind="norm",
                   min_w=MAIN)
    enter(f, first, "x from the layer below")

    mixer = f.node(L, first.bottom_y + 44, "Token mixer", "Gated DeltaNet or gated attention",
                   kind="mix", min_w=MAIN)
    f.line(first.bottom(IN_AT), mixer.port_x(first.bottom(IN_AT)[0]), "h")

    second = f.node(L, mixer.bottom_y + 44, "Fused add + RMSNorm", "FusedAddRMSNormFwdOp",
                    kind="norm", min_w=MAIN)
    f.line(mixer.bottom(IN_AT), second.port_x(mixer.bottom(IN_AT)[0]), "mixer out")

    # The MLP is two products, so it is two nodes: the fused gate-and-up
    # projection, then the projection back.
    up = f.node(L, second.bottom_y + 44, "Gate and up projection",
                "GEMMFwdOp(silu_and_mul)", kind="proj", min_w=MAIN)
    f.line(second.bottom(IN_AT), up.port_x(second.bottom(IN_AT)[0]), "h")
    mlp = f.node(L, up.bottom_y + 44, "Down projection", "GEMMFwdOp", kind="proj",
                 min_w=MAIN)
    f.line(up.bottom(IN_AT), mlp.port_x(up.bottom(IN_AT)[0]), "[T, 17,408]")
    # A layer returns a pair, so the figure leaves by two edges: the MLP's
    # output and the residual the norms have been adding into.
    bottom = leaves(f, mlp, "x")

    # The residual runs the whole height of the layer and on to the next one:
    # each norm adds its input into it and reads it back, which is why they are
    # add-and-norm rather than norms. The first layer of the stack has no
    # residual to add into yet and starts with a plain RMSNorm instead.
    f._draw(f"M{RES} {LEAD + 12} V{bottom - 20}", dash=False, head=True)
    for n in (first, second):
        f.line((RES, n.y + n.h / 2), n.left())
    for y in (LEAD + 2, bottom - 4):
        f.text(RES - len("residual") * EDGE_EM / 2, y, "residual", "dg-edge")

    f.check("layer")
    return f.render(bottom + 16,
                    "Inside one layer: a fused add and norm, the token mixer, a second "
                    "fused add and norm, and the SwiGLU MLP as its two projections, with "
                    "the residual carried down the left and added into by both norms")


# === the gated attention layer ==============================================

def attention():
    f = Flow(700)
    # The column is as wide as the widest node in it needs, so every node in
    # the spine is that width and none is padded out past its neighbours.
    L, MAIN = 0, 364
    VX, GATE = 396, 472           # channels that bypass the nodes to their left
    SX, SW = 508, 192

    f.text(L, 14, "GATED ATTENTION LAYER · 16 OF THE 64", "dg-head")

    proj = f.node(L, 64, "Project q, k, v, gate", "GEMMFwdOp", kind="proj", min_w=MAIN)
    enter(f, proj, "x  [T, 5,120] bf16")
    (qx, qy), (kx, ky), (vx, vy), (gx, gy) = fan_out(
        f, proj, [(MAIN * IN_AT, "q  6,144"), (232, "k  1,024"), (VX, ""), (GATE, "")],
        proj.bottom_y + 60)

    norm = f.node(L, gy + 46, "Norm and rotate q, k", "FusedQKNormRoPEFwdOp",
                  kind="norm", min_w=MAIN)
    f.line((qx, qy), norm.port_x(qx))
    f.line((kx, ky), norm.port_x(kx))

    write = f.node(150, norm.bottom_y + 52, "Write k, v", "PagedKVCacheWriteFwdOp",
                   kind="mix")
    f.line(norm.bottom(0.62), write.port_x(norm.bottom(0.62)[0]), "k  [4, 256]")
    f.line((vx, vy), write.port_x(vx), "v  1,024", at=0.62)

    attn = f.node(L, write.bottom_y + 52, "Causal grouped-query attention", "GQAPagedFwdOp",
                  kind="mix", min_w=MAIN)
    f.line(norm.bottom(IN_AT), attn.port_x(norm.bottom(IN_AT)[0]))

    # Level with the node it serves, so the edge between them is flat; and the
    # read-back drops down the cache's own column and turns once.
    cache = f.state(SX, write.y + write.h / 2 - 27, SW, "KV cache",
                    "bf16 [pages, 64, 4, 256]")
    f.line(write.right(), cache.left())
    f.corner(cache.bottom(), attn.right(0.5), first="v", dash=True)

    gate = f.node(L, attn.bottom_y + 52, "Gate the output", "SigmoidFwdOp, MulFwdOp",
                  kind="point", min_w=MAIN)
    f.line(attn.bottom(IN_AT), gate.port_x(attn.bottom(IN_AT)[0]), "o  [T, 6,144]")
    f.corner((gx, gy), gate.right(0.5), "gate  6,144", first="v", at=0.14)

    out = f.node(L, gate.bottom_y + 52, "Project back", "GEMMFwdOp", kind="proj", min_w=MAIN)
    f.line(gate.bottom(IN_AT), out.port_x(gate.bottom(IN_AT)[0]))
    bottom = leaves(f, out, "out  [T, 5,120] bf16")

    f.check("attention")
    return f.render(bottom + 16,
                    "Gated attention layer as a dataflow: one projection splitting into q, k, "
                    "v and a gate; q and k normalised and rotated in one fused kernel; k and "
                    "v written to the paged cache the attention reads; the attention output "
                    "multiplied by the sigmoid of the gate; and a projection back")


# === the Gated DeltaNet layer ===============================================

def gdn():
    f = Flow(700)
    L, MAIN = 0, 400
    BX, AX, ZX = 422, 472, 522
    SX, SW = 556, 144

    f.text(L, 14, "GATED DELTANET LAYER · 48 OF THE 64", "dg-head")

    proj = f.node(L, 64, "Project the mixer's inputs", "GEMMFwdOp", kind="proj",
                  min_w=MAIN)
    enter(f, proj, "x  [T, 5,120] bf16")
    (mx, my), (bx, by_), (ax, ay), (zx, zy) = fan_out(
        f, proj, [(MAIN * IN_AT, "conv in  10,240"), (BX, ""), (AX, ""), (ZX, "")],
        proj.bottom_y + 60)

    conv = f.node(L, my + 50, "Causal depthwise convolution", "CausalConv1dFwdOp",
                  kind="mix", min_w=MAIN)
    f.line((mx, my), conv.port_x(mx))

    rule = f.node(L, conv.bottom_y + 84, "Gated delta rule", "GDNFwdOp", kind="mix",
                  min_w=MAIN)
    f.line(conv.bottom(IN_AT), rule.port_x(conv.bottom(IN_AT)[0]),
           "q 2,048 · k 2,048 · v 6,144", at=0.42)
    # One corner each, arriving on the right border at different heights.
    f.corner((bx, by_), rule.right(0.3), "b  48", first="v", at=0.2)
    f.corner((ax, ay), rule.right(0.68), "a  48", first="v", at=0.26)

    state = f.state(SX, rule.bottom_y + 16, SW, "Recurrent state",
                    "fp32 [48, 128, 128]")
    f.corner(rule.bottom(0.78), state.left(), "read, then written", first="v",
             at=0.4)

    norm = f.node(L, rule.bottom_y + 52, "Gated RMSNorm", "RMSNormGatedFwdOp", kind="norm",
                  min_w=MAIN)
    f.line(rule.bottom(IN_AT), norm.port_x(rule.bottom(IN_AT)[0]), "o  [T, 6,144]")
    f.corner((zx, zy), norm.right(0.5), "z  6,144", first="v", at=0.16)

    out = f.node(L, norm.bottom_y + 52, "Project back", "GEMMFwdOp", kind="proj", min_w=MAIN)
    f.line(norm.bottom(IN_AT), out.port_x(norm.bottom(IN_AT)[0]))
    bottom = leaves(f, out, "out  [T, 5,120] bf16")

    f.check("gdn")
    return f.render(bottom + 16,
                    "Gated DeltaNet layer as a dataflow: one projection splitting into the "
                    "convolution input and the gates b, a and z; a causal depthwise "
                    "convolution advancing a convolution state; the gated delta rule over a "
                    "fixed-size recurrent state; a gated RMSNorm; and a projection back")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "attention"
    print({"stack": stack, "layer": layer, "attention": attention,
           "gdn": gdn}[which]())
