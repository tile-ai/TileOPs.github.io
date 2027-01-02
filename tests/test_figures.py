"""A figure must be shown at the size it was drawn at.

The width a page declares and the width the drawing was laid out at are written in
two places, and when they drift the browser scales the figure: a 820-unit drawing
declared at 1560 is painted at nearly twice its size, type and all. These tests hold
the two together.
"""
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")

# A drawing's user units against the rem it is shown at: Material's root is 20px.
UNITS_PER_REM = 20

# A Markdown image with an attr_list, as the user-guide pages write a figure.
GUIDE_FIGURE = re.compile(
    r'!\[[^\]]*\]\(img/([\w-]+)\.svg\)\{ style="--drawing-width: ([\d.]+)rem" \}')

# An inline SVG with its width beside it, as the model pages write a figure.
INLINE_FIGURE = re.compile(
    r'<svg viewBox="0 0 (\d+) \d+"[^>]*style="--drawing-width: ([\d.]+)rem"')


def _pages(*parts):
    root = os.path.join(DOCS, *parts)
    for dirpath, _, names in os.walk(root):
        for name in sorted(names):
            if name.endswith(".md"):
                yield os.path.join(dirpath, name)


def test_a_guide_figure_is_shown_at_the_width_it_was_drawn_at():
    checked = 0
    for page in _pages("user-guide"):
        with open(page, encoding="utf-8") as f:
            text = f.read()
        for name, rem in GUIDE_FIGURE.findall(text):
            svg = os.path.join(os.path.dirname(page), "img", f"{name}.svg")
            with open(svg, encoding="utf-8") as f:
                width = int(re.search(r'width="(\d+)"', f.read()).group(1))
            assert abs(width / UNITS_PER_REM - float(rem)) < 0.01, (
                f"{os.path.relpath(page, REPO)} shows {name}.svg at {rem}rem "
                f"({float(rem) * UNITS_PER_REM:.0f} units), but it is {width} wide. "
                f"Re-run figures/user-guide/render.sh, then correct the style.")
            checked += 1
    assert checked >= 18, f"only {checked} guide figures found; the pattern has drifted"


def test_an_inline_figure_is_shown_at_the_width_it_was_drawn_at():
    checked = 0
    for page in _pages("models"):
        with open(page, encoding="utf-8") as f:
            text = f.read()
        for width, rem in INLINE_FIGURE.findall(text):
            assert abs(int(width) / UNITS_PER_REM - float(rem)) < 0.01, (
                f"{os.path.relpath(page, REPO)} shows a {width}-unit drawing at "
                f"{rem}rem ({float(rem) * UNITS_PER_REM:.0f} units)")
            checked += 1
    assert checked >= 4, f"only {checked} inline figures found; the pattern has drifted"


def test_a_guide_figure_fits_a_column_or_is_one_of_the_two_that_cannot():
    """A figure wider than the prose column makes the reader pan it sideways.

    Two are unavoidably wide — the op sequence and the op class structure — and they
    are named here so that a third cannot appear without a decision.
    """
    column = 900
    wide = {"lifecycle", "structure"}
    for page in _pages("user-guide"):
        with open(page, encoding="utf-8") as f:
            text = f.read()
        for name, _ in GUIDE_FIGURE.findall(text):
            svg = os.path.join(os.path.dirname(page), "img", f"{name}.svg")
            with open(svg, encoding="utf-8") as f:
                width = int(re.search(r'width="(\d+)"', f.read()).group(1))
            if name in wide:
                continue
            assert width <= column, (
                f"{name}.svg is {width} wide and will not fit the {column}-unit "
                f"column; narrow it, or add it to the list in this test")
