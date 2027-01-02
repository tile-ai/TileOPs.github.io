#!/usr/bin/env bash
# Render the user-guide figures into docs/user-guide/<guide>/img/.
#
#   figures/user-guide/render.sh
#
# <guide>/<name>.py draws both languages with the primitives in _svg.py: it writes
# img/<name>.svg for the English page and img/<name>.zh.svg for the Chinese one, and
# needs nothing but python3 — the same bytes on any machine.
#
# <guide>/<name>.zh.puml and <name>.en.puml are the figures PlantUML still draws. They
# need the pinned release, graphviz and Noto Sans SC; without them this script renders
# the Python figures and says which ones it skipped.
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

VERSION="1.2026.6"
JAR="${PLANTUML_JAR:-$HOME/.local/lib/plantuml.jar}"
if ! java -jar "$JAR" -version 2>/dev/null | grep -q "PlantUML version ${VERSION}"; then
  echo "PlantUML ${VERSION} not found at ${JAR}; set PLANTUML_JAR to render these:" >&2
  ls -- */*.puml >&2
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

for src in */*.puml; do
  guide="$(dirname "$src")"
  base="$(basename "$src" .puml)"   # <name>.zh or <name>.en
  name="${base%.*}"
  lang="${base##*.}"
  suffix=""
  if [ "$lang" = zh ]; then suffix=".zh"; fi
  out="$DOCS/$guide/img/$name$suffix.svg"
  rm -rf "$tmp/out" && mkdir -p "$tmp/out"
  java -jar "$JAR" -tsvg -failfast2 -o "$tmp/out" "$src"
  # PlantUML writes one font-family and no trailing newline.
  sed "s/font-family=\"'Noto Sans SC'\"/font-family=\"'Noto Sans SC','PingFang SC','Microsoft YaHei',sans-serif\"/g" \
    "$tmp"/out/*.svg >"$out"
  if [[ -n "$(tail -c1 "$out")" ]]; then printf '\n' >>"$out"; fi
  echo "$out"
done
