# TileOPs Documentation

The documentation site for [TileOPs](https://github.com/tile-ai/TileOPs) — spec-driven
LLM operators across backends, built on TileLang.

**Live site**: [tile-ai.github.io/TileOPs.github.io](https://tile-ai.github.io/TileOPs.github.io/)

MkDocs + Material. Every push to `main` deploys to `gh-pages`; a nightly workflow
re-renders the Benchmarks pages, the models' serving results and the Live Rounds page.

## Local development

```bash
bash scripts/dev.sh serve     # serve on 127.0.0.1:8000
bash scripts/dev.sh build     # mkdocs build; any warning not from griffe fails
bash scripts/dev.sh bench     # real numbers on the Benchmarks pages
bash scripts/dev.sh rounds    # the published traces on the Live Rounds page
```

The first run creates `.venv`, installs `requirements-docs.txt` and clones TileOPs to
`./TileOPs`. Later runs reuse both; `--update` pulls the checkout, which CI does every
run. `--no-venv` uses the interpreter on `PATH`, `--port` moves the server.

By hand: install `requirements-docs.txt`, clone TileOPs to `./TileOPs` (a symlink to a
clone works; the path is gitignored), then `mkdocs serve`.

Two things that catch the first run:

- **The URL carries a subpath.** The site lives at `/TileOPs.github.io/`, not `/`.
- **The checkout is not optional.** Without it mkdocstrings cannot import `tileops`,
  and the build aborts rather than warns.

## What is written and what is generated

Pages live under `docs/`; `mkdocs.yml` holds the nav, theme and plugins.

| Path | Written by hand | Generated |
| --- | --- | --- |
| `docs/api/` | the introductions, `index.md`, the pages under `models/` | each op entry, from TileOPs docstrings by mkdocstrings |
| `docs/design/` | — | mirrored from TileOPs' `docs/design/` at build time |
| `docs/benchmarks/` | the pages under `models/` | the op pages, from the nightly snapshot at deploy time |
| `docs/live/` | `index.html`, a page outside the theme | `rounds.json`, collected from the `traces` branch |

An op benchmark page is written in whole by the renderer — change
`scripts/gen_bench_pages.py`, never the page. A model benchmark page is committed prose
holding a marker; `scripts/gen_serving_pages.py` writes the fragment the marker takes
into `_serving/`.

`hooks.py` ties the three together: it rewrites the repo-relative paths mirrored content
arrives with, expands the Benchmarks nav entry once the renderer has run, and substitutes
each serving fragment into the page carrying its marker.

## Checks

`.github/workflows/checks.yml` runs these on every push and pull request:

```bash
pip install -r requirements-dev.txt
ruff check scripts hooks.py tests
pytest -rs                              # the renderers, and the golden pages byte for byte
python scripts/check_api_pages.py       # every op the API pages name is exported
shellcheck scripts/*.sh figures/user-guide/render.sh
npx stylelint "docs/assets/**/*.css"
bash scripts/dev.sh build
```

`tests/golden/` and `tests/golden-serving/` hold what the fixtures in `tests/fixtures/`
must render to. After an intended change, review the diff, then run
`python tests/refresh_golden.py`.

## Bilingual pages

English at the site root, Chinese under `/zh/`. A Chinese page is `<name>.zh.md` beside
`<name>.md`, written as prose, not as an include shell; the two are kept in step by hand.
A page with no translation falls back to English at the same URL, with a notice `hooks.py`
prepends.

A figure with text has one SVG per language, `img/<name>.svg` and `img/<name>.zh.svg`.
The user-guide figures are drawn by the scripts under `figures/user-guide/`; edit the
script, then run `figures/user-guide/render.sh`.
