"""The one rule of render_rounds that the page does not show: a trace the page cannot take is
left out with its reason, and the others stay."""
import json

import render_rounds as r

# Enough of a schema to tell a trace from another JSON file; the deploy reads topa's own.
SCHEMA = {"type": "object", "required": ["round", "base_commit", "entries"],
          "properties": {"entries": {"type": "array"}}}


def test_a_trace_that_does_not_fit_is_left_out_and_the_others_stay(tmp_path):
    good = {"round": "sumfwd-r2", "base_commit": "cba1671de0123", "entries": []}
    files = {
        "sumfwd-r2-cba1671de.json": json.dumps(good),
        "anyfwd-r1-cba1671de.json": json.dumps(good | {"round": "anyfwd-r1"}),
        "renamed.json": json.dumps(good),
        "no-entries-cba1671de.json": json.dumps({"round": "no-entries", "base_commit": "cba1671de0123"}),
        "no-base-.json": json.dumps(good | {"round": "no-base", "base_commit": None}),
        "broken-cba1671de.json": "{",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")

    traces, left_out = r.collect(tmp_path, SCHEMA)

    assert [t["round"] for t in traces] == ["anyfwd-r1", "sumfwd-r2"]
    why = dict(left_out)
    assert sorted(why) == ["broken-cba1671de.json", "no-base-.json", "no-entries-cba1671de.json", "renamed.json"]
    assert why["renamed.json"] == "the file's name is not sumfwd-r2-cba1671de.json"
    assert why["no-base-.json"] == "the trace has no base commit"
    assert why["broken-cba1671de.json"].startswith("not JSON")
    assert "entries" in why["no-entries-cba1671de.json"]
