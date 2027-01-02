#!/usr/bin/env bash
# Fetch the newest serving snapshot from tile-ai/TileOPs-nightly and regenerate
# the fragments of Benchmarks > Models into ./_serving.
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

# curl's own exit code and the HTTP status are separate answers and are kept
# separate: appending `|| echo 000` to the substitution concatenates the two, so
# a transfer that failed after a 200 reports the status `200000`, which is no
# status at all.
set +e
code="$(curl -sS -L --retry 3 --retry-delay 2 --retry-all-errors \
  -o "$work/serving_results.json" -w '%{http_code}' \
  "$base/serving_results.json" 2> "$work/curl.err")"
curl_status=$?
set -e

if [ "$curl_status" -ne 0 ]; then
  echo "::error::fetching serving_results.json failed (curl exit ${curl_status}): $(cat "$work/curl.err")"
  exit 1
fi

# 404 means the serving workflow has published nothing, and is the one status
# that may render the no-run line and succeed.
if [ "$code" = "404" ]; then
  echo "::warning::${snapshots} serves no serving snapshot; the model benchmark pages will say there are no results"
  echo '{"schema_version": 1, "results": [], "missing": []}' > "$work/serving_results.json"
elif [ "$code" != "200" ]; then
  echo "::error::fetching serving_results.json answered ${code}; aborting so the live benchmark pages are not overwritten"
  exit 1
fi

# A file that is not the snapshot is a failed fetch, whatever the status said.
if ! python3 -c 'import json,sys; json.load(open(sys.argv[1]))' \
     "$work/serving_results.json" 2>/dev/null; then
  echo "::error::serving_results.json is not valid JSON; aborting so the live benchmark pages are not overwritten"
  exit 1
fi

python3 scripts/gen_serving_pages.py --results "$work/serving_results.json"
