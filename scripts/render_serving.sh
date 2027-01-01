#!/usr/bin/env bash
# Fetch the newest serving snapshot from tile-ai/TileOPs-nightly and regenerate
# the serving fragments of the Models section into ./_serving.
#
# The fragments are build artifacts, not source: hooks.py substitutes each into
# the page carrying its marker, and a page with no fragment keeps the line that
# says no run has published. Both deploy.yml and render-benchmarks.yml call this
# before `mkdocs gh-deploy`.
#
# `gh-deploy --force` republishes the whole site, so a bad render must not
# overwrite the live pages: nothing published yet renders the no-run line and
# succeeds, anything else aborts the deploy.
set -euo pipefail

snapshots="https://github.com/tile-ai/TileOPs-nightly"
base="https://raw.githubusercontent.com/tile-ai/TileOPs-nightly/snapshots"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

code="$(curl -sS -L --retry 3 --retry-delay 2 --retry-all-errors \
  -o "$work/serving_results.json" -w '%{http_code}' "$base/serving_results.json" 2>/dev/null \
  || echo 000)"

# 404 means the serving workflow has published nothing yet, and is the one
# status that may render the no-run line and succeed.
if [ "$code" = "404" ]; then
  echo "::warning::${snapshots} has published no serving snapshot yet; the model pages will say so"
  echo '{"schema_version": 1, "results": [], "missing": []}' > "$work/serving_results.json"
elif [ "$code" != "200" ]; then
  echo "::error::fetching serving_results.json answered ${code}; aborting so the live model pages are not overwritten"
  exit 1
fi

python3 scripts/gen_serving_pages.py --results "$work/serving_results.json"
