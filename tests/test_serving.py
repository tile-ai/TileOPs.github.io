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


# --- What a snapshot must not be able to do --------------------------------

def hostile(tmp_path, mutate):
    """Render the fixture with `mutate` applied, and return the fragments."""
    snapshot = json.load(open(FIXTURE, encoding="utf-8"))
    mutate(snapshot["results"][0])
    path = tmp_path / "hostile.json"
    path.write_text(json.dumps(snapshot))
    return render(str(tmp_path / "out"), results=str(path))[0]


def test_a_scenario_id_cannot_carry_markup_into_a_cell(tmp_path):
    def mutate(r):
        r["scenarios"][0]["id"] = "<img src=x onerror=alert(1)>"
        for p in r["summary"]["perf"]:
            if p["scenario"] == "chat-short":
                p["scenario"] = "<img src=x onerror=alert(1)>"
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    assert "<img src=x" not in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page


def test_snapshot_strings_cannot_become_markdown(tmp_path):
    def mutate(r):
        r["target"]["dtype"] = "[click me](https://evil.example)"
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    assert "](https://evil.example)" not in page
    assert r"\[click me\]" in page


def test_a_url_is_built_only_from_a_value_shaped_like_one(tmp_path):
    def mutate(r):
        r["run"]["commit"] = "../../evil"
        r["run"]["run_id"] = "1 OR 1=1"
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    assert "/commit/../../evil" not in page
    assert "/actions/runs/1 OR" not in page
    assert "Workflow run" not in page


def test_a_generated_answer_stays_one_line_of_markdown(tmp_path):
    # Markdown ends a raw HTML block at a blank line. An answer with a fenced
    # block in it has blank lines, and left literal the fence is rendered.
    def mutate(r):
        for c in r["cases"]:
            if c["id"] == "code-fib":
                c["output_text"] = "Here:\n\n```python\nprint(1)\n```\n\nDone."
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    card = page[page.index('<div class="gen-cases">'):]
    assert "\n\n" not in card.rstrip("\n")
    assert "&#10;```python&#10;" in card


# --- What the numbers must not claim ---------------------------------------

def test_a_rejected_native_measurement_is_not_shown(tmp_path):
    # The run judges each implementation separately. Ours stands, theirs does
    # not, so their column, their bar and the ratio against them all go.
    def mutate(r):
        for p in r["summary"]["perf"]:
            if p["impl"] == "native" and p["scenario"] == "chat-short":
                p["eligible"] = False
                p["invalid_reasons"] = ["fewer than three valid requests"]
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    assert "1,962" not in page          # their median
    assert "1.12×" not in page          # the ratio against it
    assert "1,751" in page              # ours still stands


def test_the_index_range_covers_only_the_pairs_on_the_page(tmp_path):
    def mutate(r):
        r["summary"]["speedup"].append({"scenario": "never-ran", "e2e": 18.0})
    summary = hostile(tmp_path, mutate)["summary.md"]
    assert "18.00×" not in summary


def test_the_accuracy_row_shows_the_score_that_decided_it(tmp_path):
    # A scenario with several outputs has a score each; the verdict comes from
    # the worst, so the row must not show whichever was written last.
    def mutate(r):
        r["scores"].append({"case": None, "scenario": "chat-long", "index": 1,
                            "not_top1": 0, "max_gap": 0.0, "status": "pass"})
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    accuracy = page[page.index("#### Accuracy"):]
    row = accuracy[accuracy.index("<code>chat-long</code>"):]
    row = row[:row.index("</tr>")]
    assert "0.410" in row
    assert ">fail</td>" in row


# --- What a malformed snapshot must not do ---------------------------------

def test_one_unrenderable_run_does_not_take_the_others(tmp_path):
    def mutate(r):
        r["environment"] = {"packages": {"torch": {"not": "a string"}}}
        r["summary"]["perf"][0]["e2e_ms"] = "not a measurement"
    pages = hostile(tmp_path, mutate)
    # Every page is still written, and the rest of the site still builds.
    assert len(pages) == len(g.MODELS) + 1
    assert all(isinstance(t, str) and t for t in pages.values())


def test_a_missing_metric_renders_the_marker_not_a_crash(tmp_path):
    def mutate(r):
        for p in r["summary"]["perf"]:
            p.pop("ttft_ms", None)
    page = hostile(tmp_path, mutate)["qwen3-8.md"]
    assert g.EMPTY in page
    assert "5,101" in page  # the metrics that are there still render


def test_a_null_environment_does_not_crash(tmp_path):
    pages = hostile(tmp_path, lambda r: r.update(environment=None))
    assert "CUDA" in pages["qwen3-8.md"]


def test_an_unknown_schema_is_reported_not_refused(tmp_path):
    snapshot = json.load(open(FIXTURE, encoding="utf-8"))
    snapshot["schema_version"] = 99
    path = tmp_path / "v99.json"
    path.write_text(json.dumps(snapshot))
    pages, stderr = render(str(tmp_path / "out"), results=str(path))
    assert "schema 99" in stderr
    assert "1,751" in pages["qwen3-8.md"]


# --- The pages the fragments land on ----------------------------------------

def _bench_model_pages():
    return sorted(f for f in os.listdir(os.path.join(REPO, "docs", "benchmarks", "models"))
                  if f.endswith(".md"))


def test_every_model_in_the_registry_has_a_benchmark_page():
    """A fragment with no page is rendered and never read."""
    assert _bench_model_pages() == sorted([f"{m['slug']}.md" for m in g.MODELS] + ["index.md"])


def test_each_page_carries_the_marker_its_fragment_needs():
    for name in _bench_model_pages():
        text = open(os.path.join(REPO, "docs", "benchmarks", "models", name),
                    encoding="utf-8").read()
        marker = "<!-- serving-summary -->" if name == "index.md" else "<!-- serving-results -->"
        assert marker in text, f"{name} carries no {marker}"


class _Page:
    """What on_page_markdown reads off a page: its source path and its locale."""

    def __init__(self, src):
        self.file = type("F", (), {"src_path": src, "locale": None})()


def _render_page(hooks, src, markdown):
    return hooks.on_page_markdown(markdown, _Page(src), {}, [])


def test_the_hook_substitutes_each_fragment_into_its_page(tmp_path, monkeypatch):
    """The fragments reach the pages: the renderer and the hook, end to end.

    Through on_page_markdown, not the substitution alone, so the path it tests
    for is tested too — a hook that stopped matching these pages fails here.
    """
    sys.path.insert(0, REPO)
    import hooks
    render(str(tmp_path))
    monkeypatch.setattr(hooks, "_SERVING_DIR", str(tmp_path))

    for name in _bench_model_pages():
        src = f"benchmarks/models/{name}"
        page = open(os.path.join(REPO, "docs", "benchmarks", "models", name),
                    encoding="utf-8").read()
        out = _render_page(hooks, src, page)
        assert "<!-- serving-" not in out, f"{src} kept its marker"
        assert hooks._NO_SERVING not in out, f"{src} fell back to the no-run line"
        fragment = "summary" if name == "index.md" else name.removesuffix(".md")
        expected = open(os.path.join(tmp_path, f"{fragment}.md"), encoding="utf-8").read()
        assert expected.strip() in out, f"{src} did not take {fragment}.md"

    # Only the pages under benchmarks/models/ take a fragment. A marker written
    # anywhere else survives verbatim, so a predicate that widened fails here.
    marked = "# A page\n\n<!-- serving-results -->\n<!-- serving-summary -->\n"
    for elsewhere in ("models/qwen3-8.md", "benchmarks/gemm.md", "index.md"):
        assert _render_page(hooks, elsewhere, marked) == marked, elsewhere


def test_a_page_with_no_fragment_says_so(tmp_path, monkeypatch):
    sys.path.insert(0, REPO)
    import hooks
    monkeypatch.setattr(hooks, "_SERVING_DIR", str(tmp_path))
    out = _render_page(hooks, "benchmarks/models/qwen3-8.md",
                       "# Qwen3.8\n\n<!-- serving-results -->\n")
    assert hooks._NO_SERVING in out


def test_the_nav_lists_the_models_in_the_registry_order():
    """hooks.py names the pages; this keeps its list and the registry together."""
    sys.path.insert(0, REPO)
    import hooks
    assert hooks._BENCH_MODELS == ["index.md"] + [f"{m['slug']}.md" for m in g.MODELS]
