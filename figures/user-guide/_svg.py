"""Primitives the user-guide figures are drawn with, and the checks they must pass.

A figure is a Python script: it places every box and every bend itself and writes the
SVG. Nothing here measures a font or shells out, so a figure renders the same bytes on
any machine — which is the whole reason the figures moved off an auto-layout renderer.

A script builds one ``Drawing``, calls ``class_box``/``box``/``edge``, then ``render``.
``render`` runs ``check`` first: text wider than the box holding it, two boxes that
overlap, and an edge that crosses a box it neither starts nor ends on all raise
``SystemExit``. A failed render writes nothing, so generate to a temporary file and move
it on success.

Widths come from ``text_width``, which is an estimate: a CJK glyph is one em, an ASCII
one is 0.56 em (0.60 bold). The estimate is deliberately generous, and ``check`` compares
against it, so a box that passes has room to spare in any of the font stack's faces.
"""

from __future__ import annotations

import sys

FONT = "'Noto Sans SC','PingFang SC','Microsoft YaHei',sans-serif"

# One palette for every figure: ink, the boxes' fills, and the lines between them.
INK = "#1E293B"
TITLE_INK = "#0F172A"
SUB = "#475569"
LINE = "#64748B"
ACCENT = "#6B5FA0"
GENERATED = "#2563EB"
ABSTRACT = "#DC2626"

# A box's fill names what kind of thing it is; the border is the fill two steps darker.
# The first four are the class figures'; the last three say who wrote the thing drawn,
# and the component figures share them with manifest/overview.py.
OP = "#E9EAF0"
PLAN = "#E7EEF6"
DATA = "#F7EEDC"
KERNEL = "#EEF2E6"
DEV = "#EFE9FA"       # written by a TileOPs developer
SYS = "#E2F6F8"       # provided by the system
EXT = "#E8F6EA"       # provided by a backend, or published
BORDER = {OP: "#64748B", PLAN: "#7C92AE", DATA: "#C89B55", KERNEL: "#8AA06A",
          DEV: "#8E6CCF", SYS: "#3AA9B8", EXT: "#6DBA7A"}
GROUP_FILL = "#FBFAFE"
GROUP_LINE = "#CFC6E6"
GROUP_INK = "#4A2C8F"

ROW = 19          # a line of text inside a box
PAD_X = 12        # from a box's border to its text
HEAD = 27         # the title row of a box
SECTION = 24      # a section heading row inside a box


def text_width(s: str, size: float, bold: bool = False) -> float:
    """An upper bound on the width of `s`, in user units."""
    per_ascii = size * (0.60 if bold else 0.56)
    return sum(size if ord(c) > 0x2E7F else per_ascii for c in s)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Row:
    """One line inside a box: its text, and how it is set."""

    def __init__(self, text, *, italic=False, bold=False, fill=None, rule=False):
        self.text = text
        self.italic = italic
        self.bold = bold
        self.fill = fill
        self.rule = rule          # draw a separator above this row instead of text


def rule() -> Row:
    return Row("", rule=True)


def heading(text: str) -> Row:
    """A section heading inside a box, on its own band."""
    return Row(text, bold=True, rule=True)


class Box:
    def __init__(self, key, x, y, w, h):
        self.key, self.x, self.y, self.w, self.h = key, x, y, w, h

    @property
    def x2(self):
        return self.x + self.w

    @property
    def y2(self):
        return self.y + self.h


class Drawing:
    def __init__(self, width: int, lang: str = "en") -> None:
        self.width = width
        self.lang = lang
        self.parts: list[str] = []
        self.boxes: dict[str, Box] = {}
        self.edges: list[list[tuple[float, float]]] = []
        self.texts: list[tuple[float, float, float, str | None]] = []

    # --- text ---------------------------------------------------------------

    def L(self, zh: str, en: str) -> str:
        return zh if self.lang == "zh" else en

    def text(self, x, y, s, *, size=13, weight="normal", style="normal",
             fill=INK, anchor="start", owner=None):
        if not s:
            return
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'font-style="{style}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>'
        )
        w = text_width(s, size, weight == "bold")
        left = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
        self.texts.append((left, left + w, y, owner))

    def title(self, s, y=30, size=20):
        self.text(self.width / 2, y, s, size=size, weight="bold",
                  fill=TITLE_INK, anchor="middle")

    # --- boxes --------------------------------------------------------------

    def box_width(self, title: str, rows, title_size=15, row_size=13) -> float:
        """The width the box needs, which a caller may round up to align columns."""
        widest = text_width(title, title_size, bold=True)
        for r in rows:
            if r.text:
                widest = max(widest, text_width(r.text, row_size, r.bold))
        return widest + 2 * PAD_X

    def class_box(self, key, x, y, title, rows=(), *, fill=OP, w=None,
                  stereotype=None, title_size=15, row_size=13):
        """A titled box over a rule, then one row per entry. Returns the Box."""
        rows = list(rows)
        w = w or self.box_width(title, rows, title_size, row_size)
        h = HEAD + sum(SECTION if r.rule and r.text else ROW for r in rows) + 10
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" '
            f'fill="{fill}" stroke="{BORDER[fill]}" stroke-width="1.5"/>'
        )
        box = Box(key, x, y, w, h)
        self.boxes[key] = box

        label = f"{title}  «{stereotype}»" if stereotype else title
        self.text(x + w / 2, y + 19, label, size=title_size, weight="bold",
                  fill=TITLE_INK, anchor="middle", owner=key)
        ty = y + HEAD
        for r in rows:
            if r.rule and not r.text:
                self.parts.append(
                    f'<line x1="{x:.1f}" y1="{ty + 8:.1f}" x2="{x + w:.1f}" y2="{ty + 8:.1f}" '
                    f'stroke="{BORDER[fill]}" stroke-width="1"/>'
                )
                ty += ROW
                continue
            if r.rule:
                self.parts.append(
                    f'<rect x="{x + 1:.1f}" y="{ty + 2:.1f}" width="{w - 2:.1f}" height="19" '
                    f'fill="#CBD5E6" fill-opacity="0.55"/>'
                )
                self.text(x + PAD_X, ty + 16, r.text, size=row_size, weight="bold",
                          fill=TITLE_INK, owner=key)
                ty += SECTION
                continue
            self.text(x + PAD_X, ty + 14, r.text, size=row_size,
                      style="italic" if r.italic else "normal",
                      weight="bold" if r.bold else "normal",
                      fill=r.fill or SUB, owner=key)
            ty += ROW
        return box

    def node(self, key, x, y, w, lines, *, fill=SYS, size=13, pad=14,
             bold_first=False, align="middle"):
        """A rounded box of text lines. Its height follows the line count."""
        lines = [ln for ln in lines if ln]
        h = 2 * pad + ROW * len(lines) - 4
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" '
            f'fill="{fill}" stroke="{BORDER[fill]}" stroke-width="1.3"/>'
        )
        self.boxes[key] = Box(key, x, y, w, h)
        tx = x + w / 2 if align == "middle" else x + PAD_X
        for i, ln in enumerate(lines):
            self.text(tx, y + pad + 10 + ROW * i, ln, size=size,
                      weight="bold" if (bold_first and i == 0) else "normal",
                      fill=INK, anchor=align, owner=key)
        return self.boxes[key]

    def terminal(self, x, y, *, stop=False, r=11):
        """The filled dot an activity figure starts at, ringed where it ends."""
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 4}" fill="{INK}"/>'
        )
        if stop:
            self.parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="none" '
                f'stroke="{INK}" stroke-width="1.6"/>'
            )

    def decision(self, key, x, y, w, h, label, *, size=12):
        """A diamond, with its question inside."""
        cx, cy = x + w / 2, y + h / 2
        self.parts.append(
            f'<path d="M{cx:.1f},{y:.1f} L{x + w:.1f},{cy:.1f} L{cx:.1f},{y + h:.1f} '
            f'L{x:.1f},{cy:.1f} Z" fill="{GROUP_FILL}" stroke="{GROUP_LINE}" '
            f'stroke-width="1.3"/>'
        )
        self.boxes[key] = Box(key, x, y, w, h)
        self.text(cx, cy + 4, label, size=size, fill=INK, anchor="middle")
        return self.boxes[key]

    def group(self, x, y, w, h, label_lines, *, size=12):
        """A labelled area behind the boxes it contains. Drawn before them."""
        lines = [ln for ln in label_lines if ln]
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" '
            f'fill="{GROUP_FILL}" stroke="{GROUP_LINE}" stroke-width="1.2"/>'
        )
        for i, ln in enumerate(lines):
            self.text(x + 12, y + 18 + 16 * i, ln, size=size, weight="bold",
                      fill=GROUP_INK)
        return y + 18 + 16 * len(lines)     # where the group's contents may start

    def legend(self, x, y, entries, *, size=12):
        """One swatch and one line each, bottom left of a component figure."""
        for i, (fill, name) in enumerate(entries):
            yy = y + 18 * i
            self.parts.append(
                f'<rect x="{x:.1f}" y="{yy - 9:.1f}" width="16" height="12" rx="2" '
                f'fill="{fill}" stroke="{BORDER[fill]}" stroke-width="1"/>'
            )
            self.text(x + 24, yy + 1, name, size=size, fill=SUB)

    # --- anchors ------------------------------------------------------------

    def top(self, k, f=0.5):
        b = self.boxes[k]
        return (b.x + b.w * f, b.y)

    def bottom(self, k, f=0.5):
        b = self.boxes[k]
        return (b.x + b.w * f, b.y2)

    def left(self, k, f=0.5):
        b = self.boxes[k]
        return (b.x, b.y + b.h * f)

    def right(self, k, f=0.5):
        b = self.boxes[k]
        return (b.x2, b.y + b.h * f)

    # --- edges --------------------------------------------------------------

    def edge(self, points, *, kind="plain", label=None, at=0, dx=6, dy=-4,
             anchor="start", size=13):
        """A polyline through `points`, its head set by `kind`.

        plain — an arrow; inherit — a hollow triangle; hold — a hollow diamond at the
        tail; depend — dashed with an arrow.
        """
        pts = [(float(x), float(y)) for x, y in points]
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6,4"' if kind == "depend" else ""
        head = {"plain": "arrow", "inherit": "triangle", "hold": "arrow",
                "depend": "open"}[kind]
        tail = ' marker-start="url(#diamond)"' if kind == "hold" else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.3"{dash} '
            f'marker-end="url(#{head})"{tail}/>'
        )
        self.edges.append(pts)
        if label:
            (x1, y1), (x2, y2) = pts[at], pts[at + 1]
            mx, my = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
            lines = label.split("\n")
            w = max(text_width(ln, size) for ln in lines)
            bx = mx if anchor == "start" else mx - w / 2 if anchor == "middle" else mx - w
            self.parts.append(
                f'<rect x="{bx - 3:.1f}" y="{my - 12:.1f}" width="{w + 6:.1f}" '
                f'height="{16 * len(lines):.1f}" fill="#FFFFFF" fill-opacity="0.9"/>'
            )
            for i, ln in enumerate(lines):
                self.text(mx, my + 16 * i, ln, size=size, fill=SUB, anchor=anchor)

    # --- checks -------------------------------------------------------------

    def check(self) -> None:
        bad = []
        for left, right, y, owner in self.texts:
            if owner is None:
                # Not inside a box, so the drawing's own edge is the only bound.
                if left < -2 or right > self.width + 2:
                    bad.append(f"text at y={y:.0f} leaves the drawing "
                               f"({left:.0f}..{right:.0f} vs 0..{self.width})")
                continue
            b = self.boxes[owner]
            if left < b.x + 2 or right > b.x2 - 2:
                bad.append(f"text at y={y:.0f} leaves box {owner!r} "
                           f"({left:.0f}..{right:.0f} vs {b.x:.0f}..{b.x2:.0f})")

        keys = list(self.boxes)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                p, q = self.boxes[a], self.boxes[b]
                if p.x < q.x2 and q.x < p.x2 and p.y < q.y2 and q.y < p.y2:
                    bad.append(f"boxes {a!r} and {b!r} overlap")

        for pts in self.edges:
            ends = [pts[0], pts[-1]]
            for key, b in self.boxes.items():
                if any(_on_border(p, b) for p in ends):
                    continue
                for p, q in zip(pts, pts[1:], strict=False):
                    if _segment_enters(p, q, b):
                        bad.append(f"an edge from {pts[0]} crosses box {key!r}")
                        break

        if bad:
            print("\n".join(f"figure check: {m}" for m in sorted(set(bad))), file=sys.stderr)
            raise SystemExit(1)

    # --- output -------------------------------------------------------------

    def render(self, height: float) -> str:
        self.check()
        defs = (
            '<defs>'
            f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
            f'markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{LINE}"/></marker>'
            f'<marker id="open" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" '
            f'markerHeight="9" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10" '
            f'fill="none" stroke="{LINE}" stroke-width="1.3"/></marker>'
            f'<marker id="triangle" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="11" '
            f'markerHeight="11" orient="auto-start-reverse"><path d="M0,0 L12,6 L0,12 z" '
            f'fill="#FFFFFF" stroke="{LINE}" stroke-width="1.3"/></marker>'
            f'<marker id="diamond" viewBox="0 0 14 10" refX="1" refY="5" markerWidth="12" '
            f'markerHeight="9" orient="auto-start-reverse"><path d="M0,5 L7,0 L14,5 L7,10 z" '
            f'fill="#FFFFFF" stroke="{LINE}" stroke-width="1.3"/></marker>'
            '</defs>'
        )
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {height:g}" '
            f'width="{self.width}" height="{height:g}" font-family="{FONT}">'
            f'{defs}<rect width="{self.width}" height="{height:g}" fill="#FFFFFF"/>'
        )
        return head + "".join(self.parts) + "</svg>\n"


def _on_border(p, b: Box, tol: float = 1.5) -> bool:
    x, y = p
    within_x = b.x - tol <= x <= b.x2 + tol
    within_y = b.y - tol <= y <= b.y2 + tol
    return (within_x and within_y and
            (abs(x - b.x) <= tol or abs(x - b.x2) <= tol or
             abs(y - b.y) <= tol or abs(y - b.y2) <= tol))


def _segment_enters(p, q, b: Box, tol: float = 1.0) -> bool:
    """Whether the axis-aligned segment p-q passes through the inside of `b`."""
    (x1, y1), (x2, y2) = p, q
    lo_x, hi_x = sorted((x1, x2))
    lo_y, hi_y = sorted((y1, y2))
    return (lo_x < b.x2 - tol and hi_x > b.x + tol and
            lo_y < b.y2 - tol and hi_y > b.y + tol)


def main(draw, argv) -> None:
    """``<script> <zh|en> <out.svg>``, as render.sh calls it."""
    from pathlib import Path
    lang, out = argv[1], argv[2]
    Path(out).write_text(draw(lang), encoding="utf-8")
