"""What a fixed serving snapshot must render to.

Same shape as the benchmark renderer's tests: one fixed snapshot in, the
committed fragments out, byte for byte. A unit test earns its place only where
the behaviour is a rule the fragments do not show.
"""
import json
import os
import subprocess
import sys

import gen_serving_pages as g
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(REPO, "tests", "fixtures", "serving_results.json")
GOLDEN = os.path.join(REPO, "tests", "golden-serving")


def render(out_dir, results=FIXTURE):
    """Run the renderer as the deploy runs it, and return what it wrote."""
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "scripts", "gen_serving_pages.py"),
         "--results", results, "--out-dir", out_dir],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return {n: open(os.path.join(out_dir, n), encoding="utf-8").read()
            for n in sorted(os.listdir(out_dir))}, proc.stderr


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    return render(str(tmp_path_factory.mktemp("serving")))


# --- The fragments ----------------------------------------------------------

def test_fragments_match_the_committed_output(rendered):
    pages = rendered[0]
    assert sorted(pages) == sorted(os.listdir(GOLDEN))
    for name, text in pages.items():
        expected = open(os.path.join(GOLDEN, name), encoding="utf-8").read()
        assert text == expected, (
            f"{name} changed. Read the diff — it is the change, stated in the "
            f"product — then run: python tests/refresh_golden.py")


def test_rendering_is_deterministic(tmp_path):
    assert render(str(tmp_path / "a"))[0] == render(str(tmp_path / "b"))[0]


def test_a_run_reports_what_it_could_not_place(rendered):
    # The fixture's snapshot names a target it published nothing for.
    assert "vllm-qwen3.8-27b" in rendered[1]


# --- Rules the fragments do not show ---------------------------------------

def test_every_model_page_has_a_fragment(rendered):
    # A page with no fragment would render the "renderer has not run" line on a
    # deployed site, so the registry and the pages must not drift apart.
    pages = {p[:-3] for p in os.listdir(os.path.join(REPO, "docs", "models"))
             if p.endswith(".md") and not p.endswith(".zh.md")}
    pages -= {"index", "serving"}
    assert {m["slug"] for m in g.MODELS} == pages


def test_a_model_with_no_run_says_so(rendered):
    assert "No serving run has published results for GLM-5.3-Flash" \
        in rendered[0]["glm5-next.md"]


def test_an_empty_snapshot_still_renders_every_page(tmp_path):
    # What the deploy does when the serving workflow has published nothing.
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"schema_version": 1, "results": [], "missing": []}))
    pages, _ = render(str(tmp_path / "out"), results=str(empty))
    assert len(pages) == len(g.MODELS) + 1
    assert all("No serving run has published" in t
               for n, t in pages.items() if n != "summary.md")


def test_a_checkpoint_no_page_claims_is_reported(tmp_path):
    snapshot = json.load(open(FIXTURE, encoding="utf-8"))
    snapshot["results"][0]["target"]["model"] = "Some-Model-9B"
    path = tmp_path / "unclaimed.json"
    path.write_text(json.dumps(snapshot))
    _, stderr = render(str(tmp_path / "out"), results=str(path))
    assert "Some-Model-9B" in stderr


def test_an_ineligible_scenario_is_named_with_its_reason(rendered):
    page = rendered[0]["qwen3-8.md"]
    assert "fewer than three valid requests" in page
    # And its times are not in the table: a rejected measurement is not a row.
    assert "9,853" not in page


def test_a_failing_check_is_marked(rendered):
    # One attribute carrying both classes: a second `class` would be dropped by
    # the parser, and the failing row would look like every passing one.
    assert '<td class="colsep-l check-fail">fail</td>' in rendered[0]["qwen3-8.md"]
    assert '<td class="colsep-l">pass</td>' in rendered[0]["qwen3-8.md"]


def test_the_speedup_is_the_snapshots_own(rendered):
    # 1751.456 and 1961.543 divide to 1.1200; the snapshot recorded 1.1199, and
    # that is what the page must show.
    assert "1.12×" in rendered[0]["qwen3-8.md"]
