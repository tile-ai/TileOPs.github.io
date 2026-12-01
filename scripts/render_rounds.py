"""Collect the rounds that the Live Rounds page draws into docs/live/rounds.json.

The rounds are on this repository's `traces` branch: one published trace of topa for each
round, as `rounds/<round>-<base commit, 9 characters>.json`. To add a round is to push one
file there. This script puts every trace into the one file that the page reads; deploy.yml
and render-benchmarks.yml run it before `mkdocs gh-deploy`. rounds.json is a build artifact,
not source: it is not committed.

A trace that does not fit topa's schema, or whose file name is not its own, is left out with
a warning, so one bad file does not hide the others. A branch or a schema that cannot be
read aborts the deploy: `gh-deploy --force` republishes the whole site, and a deploy without
rounds.json would empty the live page.

    python scripts/render_rounds.py                              # as the deploy runs it
    python scripts/render_rounds.py --rounds DIR --schema FILE   # from files on this machine
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "live" / "rounds.json"
BRANCH = ("https://github.com/tile-ai/TileOPs.github.io", "traces")
# The format is topa's, so the schema is read from topa and this repository keeps no copy.
SCHEMA = "https://raw.githubusercontent.com/tile-ai/topa/main/src/topa/schemas/published-trace.v2.schema.json"


def problem(path: Path, schema: Draft202012Validator) -> tuple[dict | None, str]:
    """The trace in *path*, or None and why the page cannot take it."""
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        return None, f"not JSON: {error}"
    # The most specific error: for an entry, the field that does not fit, not the whole entry.
    error = best_match(schema.iter_errors(trace))
    if error:
        return None, f"{'.'.join(map(str, error.absolute_path)) or '.'}: {error.message[:200]}"
    if not trace["base_commit"]:
        return None, "the trace has no base commit"
    name = f"{trace['round']}-{trace['base_commit'][:9]}.json"
    return (trace, "") if path.name == name else (None, f"the file's name is not {name}")


def collect(rounds: Path, schema: dict) -> tuple[list[dict], list[tuple[str, str]]]:
    """The traces under *rounds* that fit *schema*, by file name, and each file left out with its reason."""
    check, traces, left_out = Draft202012Validator(schema), [], []
    for path in sorted(rounds.glob("*.json")):
        trace, why = problem(path, check)
        if trace is None:
            left_out.append((path.name, why))
        else:
            traces.append(trace)
    return traces, left_out


def fetched_schema() -> dict:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(SCHEMA, timeout=30) as response:
                return json.load(response)
        except (OSError, ValueError) as error:
            last = error
            time.sleep(2 * attempt)
    sys.exit(f"::error::reading topa's schema failed ({last}); aborting so the live rounds are not emptied")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=Path, help="a folder of traces, in place of the traces branch")
    parser.add_argument("--schema", type=Path, help="a schema file, in place of topa's main")
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8")) if args.schema else fetched_schema()
    with tempfile.TemporaryDirectory() as work:
        rounds = args.rounds
        if rounds is None:
            url, branch = BRANCH
            done = subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", branch, url, work],
                                  capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"::error::reading the {branch} branch failed ({done.stderr.strip()}); "
                         "aborting so the live rounds are not emptied")
            rounds = Path(work) / "rounds"
        traces, left_out = collect(rounds, schema)
    for name, why in left_out:
        print(f"::warning::rounds/{name} is left out: {why}")
    OUT.write_text(json.dumps(traces, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(traces)} rounds in {OUT.relative_to(REPO)}, {len(left_out)} left out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
