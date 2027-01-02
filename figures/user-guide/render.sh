#!/usr/bin/env bash
# Render the user-guide figures into docs/user-guide/<guide>/img/.
#
#   figures/user-guide/render.sh
#
# <guide>/<name>.py draws both languages with the primitives in _svg.py: it writes
# img/<name>.svg for the English page and img/<name>.zh.svg for the Chinese one. The
# scripts need nothing but python3 and place every box themselves, so a figure renders
# the same bytes on any machine.
set -euo pipefail
cd "$(dirname "$0")"

DOCS=../../docs/user-guide

for src in */*.py; do
  guide="$(dirname "$src")"
  name="$(basename "$src" .py)"
  python3 "$src" en "$DOCS/$guide/img/$name.svg"
  python3 "$src" zh "$DOCS/$guide/img/$name.zh.svg"
  echo "$DOCS/$guide/img/$name.{zh.,}svg"
done
