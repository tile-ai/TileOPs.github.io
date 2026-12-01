"""index.py <schema>: write index.json, the trace files under rounds/ that fit topa's published trace schema
and have their own name.

The Live Rounds page of the site reads index.json, then each file it lists. A file that does not fit is
left out of the index and reported, so one bad file does not break the page.
"""

import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

ROOT = Path(__file__).parent


def problems(path: Path, schema: Draft202012Validator) -> list[str]:
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        return [f"not JSON: {error}"]
    # The most specific error: for an entry, the field that does not fit, not the whole entry.
    error = best_match(schema.iter_errors(trace))
    if error:
        return [f"{'.'.join(map(str, error.absolute_path)) or '.'}: {error.message[:200]}"]
    if not trace["base_commit"]:
        return ["the trace has no base commit"]
    name = f"{trace['round']}-{trace['base_commit'][:9]}.json"
    return [] if path.name == name else [f"the file's name is not {name}"]


def main() -> int:
    schema = Draft202012Validator(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    names, bad = [], 0
    for path in sorted((ROOT / "rounds").glob("*.json")):
        found = problems(path, schema)
        if found:
            bad += 1
            print(f"::error file={path.relative_to(ROOT)}::" + "; ".join(found))
        else:
            names.append(path.relative_to(ROOT).as_posix())
    (ROOT / "index.json").write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")
    print(f"{len(names)} rounds in the index, {bad} left out")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
