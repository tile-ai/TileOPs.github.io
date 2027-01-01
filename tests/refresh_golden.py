#!/usr/bin/env python3
"""Rewrite tests/golden/ and tests/golden-serving/ from the fixture snapshots.

Run after a deliberate change to what the pages say, and read the diff: it is
the change, stated in the product rather than in the code.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from test_renderer import GOLDEN, PROSE, render  # noqa: E402
from test_serving import GOLDEN as GOLDEN_SERVING  # noqa: E402
from test_serving import render as render_serving  # noqa: E402


def refresh(golden, render_fn, skip=()):
    """Replace `golden` with what `render_fn` writes, and say how much that was."""
    tmp = os.path.join(os.path.dirname(golden), ".golden-tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    pages, _ = render_fn(tmp)
    shutil.rmtree(golden, ignore_errors=True)
    os.makedirs(golden)
    written = 0
    for name, text in pages.items():
        if name in skip:
            continue
        with open(os.path.join(golden, name), "w", encoding="utf-8") as f:
            f.write(text)
        written += 1
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {written} pages to {golden}")


if __name__ == "__main__":
    refresh(GOLDEN, render, skip=PROSE)
    refresh(GOLDEN_SERVING, render_serving)
