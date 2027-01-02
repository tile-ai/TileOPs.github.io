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
USED = "#B4232C"      # a member a benchmark file names directly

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
API = "#EEF1FC"       # the public benchmark API
INTERNAL = "#F5F7FB"  # a framework-internal type
DOMAIN = "#F2FAFB"    # a TileOPs op
BORDER = {OP: "#64748B", PLAN: "#7C92AE", DATA: "#C89B55", KERNEL: "#8AA06A",
          DEV: "#8E6CCF", SYS: "#3AA9B8", EXT: "#6DBA7A",
          API: "#7C8AC4", INTERNAL: "#7381A6", DOMAIN: "#4D8793"}
GROUP_FILL = "#FBFAFE"
GROUP_LINE = "#CFC6E6"
GROUP_INK = "#4A2C8F"

ROW = 18          # a line of text inside a box
PAD_X = 12        # from a box's border to its text
HEAD = 27         # the title row of a box
SECTION = 23      # a section heading row inside a box
MIN_SEGMENT = 16  # the shortest run an edge may have at either end


def text_width(s: str, size: float, bold: bool = False) -> float:
    """An upper bound on the width of `s`, in user units."""
    per_ascii = size * (0.60 if bold else 0.56)
    return sum(size if ord(c) > 0x2E7F else per_ascii for c in s)


def wrap(text: str, max_width: float, size: float = 13) -> list[str]:
    """Break `text` into lines no wider than `max_width`.

    A script gives a sentence and a width; the lines are worked out here, so text
    that grows or is translated re-wraps instead of needing its breaks re-typed.
    Latin text breaks at spaces, CJK between characters, and a run of either inside
    the other breaks at the boundary between them.
    """
    if not text:
        return []
    lines, cur = [], ""
    for token in _tokens(text):
        candidate = cur + token
        if cur and text_width(candidate.strip(), size) > max_width:
            lines.append(cur.strip())
            cur = token.lstrip()
        else:
            cur = candidate
    if cur.strip():
        lines.append(cur.strip())
    return lines


def _tokens(text: str):
    """The pieces `wrap` may start a line with: words, and single CJK characters."""
    token = ""
    for ch in text:
        if ord(ch) > 0x2E7F:          # a CJK character stands alone
            if token:
                yield token
                token = ""
            yield ch
        elif ch == " ":
            token += ch
            yield token
            token = ""
        else:
            token += ch
    if token:
        yield token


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
        """A titled box over a rule, then one row per entry. Returns the Box.

        With `w` given, a row too wide for it wraps onto further rows, so narrowing
        a column re-flows its text instead of overflowing.
        """
        rows = list(rows)
        if w:
            flowed = []
            for r in rows:
                parts = wrap(r.text, w - 2 * PAD_X, row_size) if r.text else [r.text]
                for j, part in enumerate(parts):
                    flowed.append(r if j == 0 and part == r.text else
                                  Row(part, italic=r.italic, bold=r.bold,
                                      fill=r.fill, rule=r.rule and j == 0))
            rows = flowed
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
        """A rounded box of text. A string is wrapped to the box; a list is taken
        as the lines themselves. Its height follows the line count."""
        if isinstance(lines, str):
            lines = wrap(lines, w - 2 * PAD_X, size)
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
        # A hollow diamond is centred on the point it is drawn at. The path starts
        # half a diamond along its own direction, which is away from the box the
        # whole sits in, so the diamond lands outside that border rather than over
        # the box's title. The edge is still recorded as ending on the border.
        drawn = list(pts)
        if kind == "hold" and len(pts) >= 2:
            dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
            n = (dx * dx + dy * dy) ** 0.5
            if n:
                drawn[0] = (pts[0][0] + dx / n * 7, pts[0][1] + dy / n * 7)
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in drawn)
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

        # An arrowhead is about 9 units long. A final segment shorter than that puts
        # the head back inside the bend before it, and the two read as one smear.
        for pts in self.edges:
            if len(pts) >= 2:
                (x1, y1), (x2, y2) = pts[-2], pts[-1]
                if abs(x2 - x1) + abs(y2 - y1) < MIN_SEGMENT:
                    bad.append(f"the arrow of the edge ending at {pts[-1]} has only "
                               f"{abs(x2 - x1) + abs(y2 - y1):.0f} units to itself")
                (x1, y1), (x2, y2) = pts[0], pts[1]
                if abs(x2 - x1) + abs(y2 - y1) < MIN_SEGMENT:
                    bad.append(f"the edge from {pts[0]} turns after "
                               f"{abs(x2 - x1) + abs(y2 - y1):.0f} units")

        # An endpoint belongs on a box's border. Inside one, the box paints over the
        # arrowhead; a few units short of one, the arrow stops in mid-air and the
        # gap reads as a mistake rather than as a choice.
        for pts in self.edges:
            for p in (pts[0], pts[-1]):
                for key, b in self.boxes.items():
                    if b.x + 2 < p[0] < b.x2 - 2 and b.y + 2 < p[1] < b.y2 - 2:
                        bad.append(f"an edge ends at {p}, inside box {key!r}")
                        continue
                    if _on_border(p, b):
                        continue
                    near = _border_gap(p, b)
                    if near is not None and near < 9:
                        bad.append(f"an edge ends at {p}, {near:.0f} units short of "
                                   f"box {key!r}")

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


MSG_ROW = 17        # a line of message text in a sequence figure
MSG_GAP = 11        # between one message and the next
SELF_W = 34         # how far a self-message loops out to the right
ACT_W = 10          # an activation bar's width, centred on the lifeline
HEAD_H = 46         # a participant's head
SEQ_TOP = 74        # where the heads sit, below the title


class Seq:
    """A sequence figure: participant columns, messages down the page, frames.

    ``cols`` is ``(key, x, fill, lines)`` per participant, already in the language
    being drawn. Everything a figure places is in page order, so a script reads like
    the exchange it draws; the heads, the frames and the activation bars are collected
    and put behind the messages by ``finish``.
    """

    def __init__(self, d: Drawing, cols, *, top=SEQ_TOP, cap=320):
        self.d = d
        # The widest a message's text may be set before it wraps. Holding it down
        # keeps the columns close together, which is what keeps the figure narrow.
        self.cap = cap
        self.cols = list(cols)
        self.x = {key: x for key, x, _, _ in self.cols}
        self.top = top
        self.y = top + HEAD_H + 26
        self.frames: list[str] = []
        self.frame_labels: list[str] = []
        self.bands: list[str] = []
        self.acts: list[str] = []
        self.stack: list[dict] = []
        self.active: dict[str, float] = {}

    # --- messages -----------------------------------------------------------

    def msg(self, a, b, lines=(), *, dashed=False):
        x1, x2 = self.x[a], self.x[b]
        half = ACT_W / 2
        if a in self.active:
            x1 += half if x2 > x1 else -half
        if b in self.active:
            x2 += -half if x2 > x1 else half
        if isinstance(lines, str):
            # The text starts at the left end of the arrow and may run past its
            # right end; the drawing's edge is the bound.
            lines = wrap(lines, min(self.cap, self.d.width - min(x1, x2) - 26), 13)
        lines = [ln for ln in lines if ln]
        self.y += MSG_ROW * len(lines)
        for i, ln in enumerate(lines):
            ty = self.y - MSG_ROW * (len(lines) - i) + 4
            # Masked, like a self-message's: the text crosses the lifelines and the
            # activation bars of every column between the two ends.
            self.d.parts.append(
                f'<rect x="{min(x1, x2) + 7:.1f}" y="{ty - 13:.1f}" '
                f'width="{text_width(ln, 13) * 0.88 + 6:.1f}" height="17" '
                f'fill="#FFFFFF" fill-opacity="0.92"/>'
            )
            self.d.text(min(x1, x2) + 10, ty, ln, size=13, fill=SUB)
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.d.parts.append(
            f'<path d="M{x1:.1f},{self.y + 8:.1f} L{x2:.1f},{self.y + 8:.1f}" '
            f'stroke="{LINE}" stroke-width="1.3"{dash} marker-end="url(#arrow)"/>'
        )
        self.y += MSG_GAP + 8

    def self_msg(self, a, lines):
        """A message an object sends itself: a small loop, text to its right."""
        x = self.x[a]
        if isinstance(lines, str):
            lines = wrap(lines,
                         min(self.cap, self.d.width - (x + SELF_W + 10) - 16), 13)
        lines = [ln for ln in lines if ln]
        top = self.y + 4
        bottom = top + max(16, MSG_ROW * len(lines) - 4)
        # Both ends of the loop sit on the same vertical: the right edge of the
        # activation bar while one is open, the lifeline otherwise. Starting on the
        # lifeline instead would run the loop down the bar's own border.
        edge = x + (ACT_W / 2 if a in self.active else 0)
        self.d.parts.append(
            f'<path d="M{edge:.1f},{top:.1f} L{x + SELF_W:.1f},{top:.1f} '
            f'L{x + SELF_W:.1f},{bottom:.1f} L{edge:.1f},{bottom:.1f}" fill="none" '
            f'stroke="{LINE}" stroke-width="1.3" marker-end="url(#arrow)"/>'
        )
        for i, ln in enumerate(lines):
            tx = x + SELF_W + 10
            # The mask hides the lifelines the text crosses. text_width is an upper
            # bound, so it is taken in a little; a few pixels of dotted line showing
            # beats a white bar stretching past the words on a frame's grey.
            w = text_width(ln, 13) * 0.88
            self.d.parts.append(
                f'<rect x="{tx - 3:.1f}" y="{top + MSG_ROW * i - 9:.1f}" '
                f'width="{w + 6:.1f}" height="17" fill="#FFFFFF" fill-opacity="0.92"/>'
            )
            self.d.text(tx, top + MSG_ROW * i + 4, ln, size=13, fill=SUB)
        self.y = max(bottom, top + MSG_ROW * len(lines)) + MSG_GAP

    def enter(self, b, lines=(), *, leave=False):
        """A message from outside the figure, or back out to it."""
        lines = [ln for ln in lines if ln]
        x2 = self.x[b]
        x1 = x2 - 90 if not leave else x2
        if leave:
            x1, x2 = x2, x2 + 90
        self.y += MSG_ROW * len(lines)
        for i, ln in enumerate(lines):
            self.d.text(min(x1, x2) + 8, self.y - MSG_ROW * (len(lines) - i) + 4, ln,
                        size=13, fill=SUB)
        dash = ' stroke-dasharray="6,4"' if leave else ""
        self.d.parts.append(
            f'<path d="M{x1:.1f},{self.y + 8:.1f} L{x2:.1f},{self.y + 8:.1f}" '
            f'stroke="{LINE}" stroke-width="1.3"{dash} marker-end="url(#arrow)"/>'
            f'<line x1="{(x1 if not leave else x2):.1f}" y1="{self.y:.1f}" '
            f'x2="{(x1 if not leave else x2):.1f}" y2="{self.y + 16:.1f}" '
            f'stroke="{LINE}" stroke-width="1.6"/>'
        )
        self.y += MSG_GAP + 8

    def note(self, a, lines, *, width=360):
        """A note pinned beside a participant."""
        x = self.x[a] + 16
        if isinstance(lines, str):
            lines = wrap(lines, width, 12)
        w = max(text_width(ln, 12) for ln in lines) + 20
        h = MSG_ROW * len(lines) + 12
        self.d.parts.append(
            f'<path d="M{x:.1f},{self.y:.1f} h{w - 10:.1f} l10,10 v{h - 10:.1f} '
            f'H{x:.1f} Z" fill="#FFFDF2" stroke="#D9C68A" stroke-width="1.1"/>'
        )
        for i, ln in enumerate(lines):
            self.d.text(x + 10, self.y + 17 + MSG_ROW * i, ln, size=12, fill=SUB)
        self.y += h + MSG_GAP

    def note_over(self, a, b, lines):
        """A note spanning from one participant to another."""
        x1, x2 = self.x[a] - 60, self.x[b] + 60
        if isinstance(lines, str):
            lines = wrap(lines, x2 - x1 - 28, 12)
        h = MSG_ROW * len(lines) + 14
        self.d.parts.append(
            f'<path d="M{x1:.1f},{self.y:.1f} h{x2 - x1 - 12:.1f} l12,12 '
            f'v{h - 12:.1f} H{x1:.1f} Z" fill="#FBFAFE" stroke="#94A3B8" '
            f'stroke-width="1.1"/>'
        )
        for i, ln in enumerate(lines):
            self.d.text(x1 + 14, self.y + 18 + MSG_ROW * i, ln, size=12, fill=SUB)
        self.y += h + MSG_GAP

    def divider(self, label):
        self.y += 10
        w = text_width(label, 16, bold=True) + 40
        x = (self.d.width - w) / 2
        self.d.parts.append(
            f'<line x1="30" y1="{self.y + 12:.1f}" x2="{self.d.width - 30}" '
            f'y2="{self.y + 12:.1f}" stroke="{LINE}" stroke-width="1.2"/>'
            f'<rect x="{x:.1f}" y="{self.y:.1f}" width="{w:.1f}" height="26" rx="4" '
            f'fill="#CBD5E6" stroke="{LINE}" stroke-width="1.2"/>'
        )
        self.d.text(self.d.width / 2, self.y + 18, label, size=15, weight="bold",
                    fill=TITLE_INK, anchor="middle")
        self.y += 26 + 14

    # --- activation ---------------------------------------------------------

    def activate(self, key):
        self.active[key] = self.y

    def deactivate(self, key):
        top = self.active.pop(key, None)
        if top is None:
            return
        x = self.x[key]
        self.acts.append(
            f'<rect x="{x - ACT_W / 2:.1f}" y="{top:.1f}" width="{ACT_W}" '
            f'height="{self.y - top:.1f}" fill="#FFFFFF" stroke="{LINE}" '
            f'stroke-width="1.2"/>'
        )

    # --- frames -------------------------------------------------------------

    def open(self, kind, label, left=None, right=None):
        self.y += 4
        self.stack.append({"kind": kind, "label": label, "top": self.y,
                           "left": left, "right": right, "else_ys": []})
        self.y += 21

    def alt_else(self, label):
        f = self.stack[-1]
        self.y += 4
        f["else_ys"].append((self.y, label))
        self.y += 20

    def close(self):
        f = self.stack.pop()
        self.y += 9
        x1 = self.x.get(f["left"], 0) - 40 if f["left"] else 40
        x2 = self.x.get(f["right"], 0) + 40 if f["right"] else self.d.width - 40
        top, bottom = f["top"], self.y
        tab_w = text_width(f["label"], 12) + text_width(f["kind"], 12, True) + 30
        self.frames.append(
            f'<rect x="{x1:.1f}" y="{top:.1f}" width="{x2 - x1:.1f}" '
            f'height="{bottom - top:.1f}" rx="3" fill="#F1F5F9" fill-opacity="0.55" '
            f'stroke="#94A3B8" stroke-width="1.1"/>'
        )
        # The tab and the conditions go over the activation bars, which are opaque.
        self.frame_labels.append(
            f'<path d="M{x1:.1f},{top:.1f} h{tab_w:.1f} l8,16 v2 H{x1:.1f} Z" '
            f'fill="#E2E8F0" stroke="#94A3B8" stroke-width="1.1"/>'
            f'<text x="{x1 + 9:.1f}" y="{top + 14:.1f}" font-size="12" '
            f'font-weight="bold" fill="{TITLE_INK}">{esc(f["kind"])}</text>'
            f'<text x="{x1 + 13 + text_width(f["kind"], 12, True):.1f}" '
            f'y="{top + 14:.1f}" font-size="12" fill="{SUB}">{esc(f["label"])}</text>'
        )
        for ey, elabel in f["else_ys"]:
            self.frames.append(
                f'<line x1="{x1:.1f}" y1="{ey:.1f}" x2="{x2:.1f}" y2="{ey:.1f}" '
                f'stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="5,4"/>'
            )
            self.frame_labels.append(
                f'<rect x="{x1 + 4:.1f}" y="{ey + 3:.1f}" '
                f'width="{text_width(elabel, 12) + 14:.1f}" height="17" rx="2" '
                f'fill="#E2E8F0" stroke="#94A3B8" stroke-width="1"/>'
                f'<text x="{x1 + 11:.1f}" y="{ey + 16:.1f}" font-size="12" '
                f'fill="{SUB}">{esc(elabel)}</text>'
            )
        self.y += 4

    # --- the heads, and the finished drawing --------------------------------

    def head_width(self, key) -> float:
        """The width the head of `key` is drawn at."""
        lines = next(ln for k, _, _, ln in self.cols if k == key)
        return max(text_width(t, 14, bold=True) for t in lines) + 32

    def band(self, keys, label, *, fill=GROUP_FILL):
        """A band over the heads of `keys`, naming what they have in common.

        It reaches just past the heads it covers rather than a fixed distance, so
        two bands on neighbouring columns cannot grow into each other.
        """
        edges = [(self.x[k] - self.head_width(k) / 2,
                  self.x[k] + self.head_width(k) / 2) for k in keys]
        x1 = min(e[0] for e in edges) - 9
        x2 = max(e[1] for e in edges) + 9
        self.bands.append(
            f'<rect x="{x1:.1f}" y="{self.top - 26:.1f}" width="{x2 - x1:.1f}" '
            f'height="{HEAD_H + 34:.1f}" rx="6" fill="{fill}" stroke="{GROUP_LINE}" '
            f'stroke-width="1.2"/>'
            f'<text x="{(x1 + x2) / 2:.1f}" y="{self.top - 11:.1f}" font-size="12" '
            f'font-weight="bold" fill="{GROUP_INK}" text-anchor="middle">'
            f'{esc(label)}</text>'
        )

    def finish(self, pad=40) -> str:
        height = self.y + pad
        heads = []
        for _key, x, fill, lines in self.cols:
            w = max(text_width(ln, 14, bold=True) for ln in lines) + 32
            heads.append(
                f'<line x1="{x}" y1="{self.top + HEAD_H}" x2="{x}" '
                f'y2="{height - 24:.0f}" stroke="#94A3B8" stroke-width="1.1" '
                f'stroke-dasharray="4,5"/>'
                f'<rect x="{x - w / 2:.1f}" y="{self.top}" width="{w:.1f}" '
                f'height="{HEAD_H}" rx="4" fill="{fill or "#FFFFFF"}" '
                f'stroke="#64748B" stroke-width="1.4"/>'
            )
            for i, ln in enumerate(lines):
                ty = self.top + (28 if len(lines) == 1 else 20 + 17 * i)
                heads.append(
                    f'<text x="{x}" y="{ty}" font-size="14" font-weight="bold" '
                    f'fill="{TITLE_INK}" text-anchor="middle">{esc(ln)}</text>'
                )
        # Bottom to top: the bands behind the heads, the heads and their lifelines,
        # the frames, the activation bars, the frames' labels — which would otherwise
        # be painted over by a bar — then the messages already in parts.
        self.d.parts[:0] = self.frame_labels
        self.d.parts[:0] = self.acts
        self.d.parts[:0] = self.frames
        self.d.parts[:0] = heads
        self.d.parts[:0] = self.bands
        return self.d.render(height)


def _on_border(p, b: Box, tol: float = 1.5) -> bool:
    x, y = p
    within_x = b.x - tol <= x <= b.x2 + tol
    within_y = b.y - tol <= y <= b.y2 + tol
    return (within_x and within_y and
            (abs(x - b.x) <= tol or abs(x - b.x2) <= tol or
             abs(y - b.y) <= tol or abs(y - b.y2) <= tol))


def _border_gap(p, b: Box):
    """How far `p` is from `b`'s border, when it sits just off one of its sides."""
    x, y = p
    if b.x - 2 <= x <= b.x2 + 2:
        gaps = [abs(y - b.y), abs(y - b.y2)]
        if y < b.y or y > b.y2:
            return min(gaps)
    if b.y - 2 <= y <= b.y2 + 2:
        gaps = [abs(x - b.x), abs(x - b.x2)]
        if x < b.x or x > b.x2:
            return min(gaps)
    return None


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
