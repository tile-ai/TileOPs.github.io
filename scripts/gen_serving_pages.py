#!/usr/bin/env python3
"""Render the serving fragments of the Models section from a nightly snapshot.

Output is one fragment per model page plus `summary.md`, written to a directory
outside `docs/`. `hooks.py` substitutes each fragment into the page that carries
the matching marker, so a page's prose stays in git and its numbers do not.

Rules this renderer follows:

  * A page is written for every model in `MODELS`, whether or not the snapshot
    covers it. A model with no published run says so; it never renders an empty
    table or silently disappears from the summary.
  * A run reaches a page through `target.model`, matched against that model's
    checkpoints. A checkpoint the registry does not know is reported on stderr
    and left out, rather than guessing which page it belongs on.
  * Both implementations of a scenario are shown side by side, ours and the
    engine's own. The speedup column is the engine's request time divided by
    ours, as the snapshot recorded it — never recomputed from the medians, which
    would disagree with the run's own verdict at the last digit.
  * A scenario the run marked ineligible is listed with its reason instead of
    its times. A metric the snapshot does not carry renders as the empty marker.
  * Correctness counts the cases and the scenarios together, which is what the
    run's `cases_passed` / `cases_total` count.

Usage:
    python scripts/gen_serving_pages.py --results <serving_results.json> \
        [--out-dir <dir>]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
_GH = "https://github.com/tile-ai/TileOPs"
_HF = "https://huggingface.co"

EMPTY = "·"

# One entry per page under docs/models/. `checkpoints` maps the checkpoint name
# a run reports in `target.model` to the Hugging Face repository it came from;
# the first entry is the model's own name on the page.
MODELS = [
    {
        "slug": "qwen3-8",
        "title": "Qwen3.8",
        "checkpoints": OrderedDict([
            ("Qwen3.8-27B", "Qwen/Qwen3.8-27B"),
            ("Qwen3.6-27B", "Qwen/Qwen3.6-27B"),
            ("Qwen3.5-27B", "Qwen/Qwen3.5-27B"),
        ]),
    },
    {
        "slug": "qwen3-8-flash-next",
        "title": "Qwen3.8-Flash-Next",
        "checkpoints": OrderedDict([
            ("Qwen3.8-Flash-Next", "Qwen/Qwen3.8-Flash-Next"),
        ]),
    },
    {
        "slug": "qwen3-5-moe",
        "title": "Qwen3.6-35B-A3B",
        "checkpoints": OrderedDict([
            ("Qwen3.6-35B-A3B", "Qwen/Qwen3.6-35B-A3B"),
            ("Qwen3.5-35B-A3B", "Qwen/Qwen3.5-35B-A3B"),
        ]),
    },
    {
        "slug": "deepseek-v4-flash",
        "title": "DeepSeek-V4-Flash",
        "checkpoints": OrderedDict([
            ("DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4-Flash"),
        ]),
    },
    {
        "slug": "glm5-next",
        "title": "GLM-5.3-Flash",
        "checkpoints": OrderedDict([
            ("GLM-5.3-Flash", "zai-org/GLM-5.3-Flash"),
        ]),
    },
]

# The engine's name as it writes it, against the name it is published under.
ENGINES = {"sglang": "SGLang", "vllm": "vLLM"}
ENGINE_LINKS = {
    "sglang": "https://github.com/sgl-project/sglang",
    "vllm": "https://github.com/vllm-project/vllm",
}


# --- formatting -------------------------------------------------------------

def num(value, digits=1):
    """`value` with `digits` decimals and thousands separators, or the marker."""
    if value is None:
        return EMPTY
    return f"{value:,.{digits}f}"


def ms(value):
    """A duration in ms: three significant-ish figures, so 87.2 and 6,421 read alike."""
    if value is None:
        return EMPTY
    return num(value, 1 if value < 100 else 0)


def count(value):
    return EMPTY if value is None else f"{value:,}"


def commit_link(sha):
    return f"[`{sha[:8]}`]({_GH}/commit/{sha})" if sha else EMPTY


def engine_name(target):
    engine = target.get("engine", "")
    name = ENGINES.get(engine, engine)
    version = target.get("engine_version")
    return f"{name} {version}" if version else name


def engine_link(target):
    """The engine's name, linked to its repository when the renderer knows it."""
    url = ENGINE_LINKS.get(target.get("engine", ""))
    name = engine_name(target)
    return f"[{name}]({url})" if url else name


def checkpoint_link(name):
    """`name`, linked to its Hugging Face repository when the registry has one."""
    for model in MODELS:
        repo = model["checkpoints"].get(name)
        if repo:
            return f"[{name}]({_HF}/{repo})"
    return name


# The palette is defined in docs/assets/extra.css, one variable per series, so
# the chart's colours are edited where the site's other colours are. A fourth
# engine takes the next variable rather than a colour invented here.
_INK = "var(--tf-chart-ink)"
_SERIES = ["var(--tf-chart-s1)", "var(--tf-chart-s2)", "var(--tf-chart-s3)",
           "var(--tf-chart-s4)"]


def _esc(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def grouped_bars(title, groups, series, *, label_width=104, bar_width=420):
    """A horizontal grouped bar chart as inline SVG.

    `groups` is a list of `(name, [(value, label, badge), ...])`, one bar per
    series. Bars are scaled within their group, not across the chart: request
    times span an order of magnitude between the short and the long scenario,
    and one shared scale leaves the short one a stub where the comparison that
    matters — the bars of one scenario against each other — cannot be read.
    A bar's `badge` is drawn inside it, at its end.
    """
    if not any(v is not None for _, bars in groups for v, _, _ in bars):
        return ""

    bar_h, gap, group_gap = 14, 4, 16
    top = 38  # the title's line, then the legend's
    group_h = len(series) * (bar_h + gap) - gap + group_gap
    height = top + len(groups) * group_h + 4
    width = label_width + bar_width + 90
    x0 = label_width

    out = ['<figure class="perf-chart">',
           f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
           f'role="img" aria-label="{_esc(title)}" xmlns="http://www.w3.org/2000/svg">',
           f'<text x="0" y="10" class="perf-chart-title" fill="{_INK}">{_esc(title)}</text>']

    # The legend gets its own line under the title: a title long enough to be
    # worth reading is long enough to run into a legend beside it.
    lx = 0
    for i, name in enumerate(series):
        out.append(f'<rect x="{lx}" y="17" width="8" height="8" rx="2" '
                   f'fill="{_SERIES[i % len(_SERIES)]}"/>')
        out.append(f'<text x="{lx + 12}" y="25" class="perf-chart-legend" '
                   f'fill="{_INK}">{_esc(name)}</text>')
        lx += 21 + 6.4 * len(name)

    y = top
    for name, bars in groups:
        values = [v for v, _, _ in bars if v is not None]
        scale = max(values) if values else 1.0
        out.append(f'<text x="0" y="{y + bar_h - 3}" class="perf-chart-label" '
                   f'fill="{_INK}">{_esc(name)}</text>')
        for i, (value, label, badge) in enumerate(bars):
            row = y + i * (bar_h + gap)
            if value is None:
                out.append(f'<text x="{x0 + 4}" y="{row + bar_h - 3}" class="perf-chart-value" '
                           f'fill="{_INK}">{EMPTY}</text>')
                continue
            w = max(2.0, value / scale * bar_width)
            out.append(f'<rect x="{x0}" y="{row}" width="{w:.1f}" height="{bar_h}" '
                       f'rx="2" fill="{_SERIES[i % len(_SERIES)]}"/>')
            out.append(f'<text x="{x0 + w + 6:.1f}" y="{row + bar_h - 3}" '
                       f'class="perf-chart-value" fill="{_INK}">{_esc(label)}</text>')
            if badge:
                out.append(f'<text x="{x0 + w - 7:.1f}" y="{row + bar_h - 3}" '
                           f'class="perf-chart-badge" text-anchor="end">{_esc(badge)}</text>')
        y += group_h

    out += ["</svg>", "</figure>"]
    return "\n".join(out)


def html_table(head, rows):
    """A table in the compact `.datatable.serving` wrapper the stylesheet draws.

    `head` is the header rows already written as `<th>` cells, innermost first.
    """
    thead = "\n".join(f"<tr>{row}</tr>" for row in head)
    body = "\n".join("<tr>" + "".join(cells) + "</tr>" for cells in rows)
    return "\n".join([
        '<div class="datatable serving">', "<table>", "<thead>", thead,
        "</thead>", "<tbody>", body, "</tbody>", "</table>", "</div>",
    ])


def split_header(lead, groups, subhead, trailing):
    """Two header rows: `lead` and `trailing` span both, `groups` divide into `subhead`."""
    row1 = "".join(f'<th rowspan="2"{c}>{h}</th>' for h, c in lead)
    row1 += "".join(f'<th colspan="{len(subhead)}">{g}</th>' for g in groups)
    row1 += "".join(f'<th rowspan="2"{c}>{h}</th>' for h, c in trailing)
    row2 = "".join(f'<th class="subhead">{s}</th>' for _ in groups for s in subhead)
    return [row1, row2]


def table(header, rows, align=None):
    """A Markdown table; `align` is one of `l`/`r` per column, default left."""
    align = align or "l" * len(header)
    rule = ["---" if a == "l" else "---:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


# --- one run ----------------------------------------------------------------

def run_heading(result):
    """The run's line of provenance: what ran, where, and which run it was."""
    run, target = result["run"], result["target"]
    gpus = target.get("gpu_count") or 1
    gpu = target.get("gpu", EMPTY)
    where = f"{gpus}× {gpu}" if gpus > 1 else f"one {gpu}"
    date = (run.get("started_at") or "")[:10] or EMPTY
    parts = [
        f"{checkpoint_link(target.get('model', 'Unknown'))} on "
        f"{engine_link(target)}, {date}",
        f"TileOPs {commit_link(run.get('commit'))}",
        where,
        target.get("dtype", EMPTY),
        "one request at a time",
    ]
    line = ", ".join(parts) + "."
    if run.get("run_id"):
        line += f" [Workflow run]({_GH}/actions/runs/{run['run_id']})."
    return line


def speed_chart(result, name):
    """Request time per scenario: our bar against the engine's, ours badged."""
    perf = {(p["impl"], p["scenario"]): p for p in result["summary"].get("perf", [])}
    speedup = {s["scenario"]: s for s in result["summary"].get("speedup", [])}

    groups = []
    for sc in result.get("scenarios", []):
        sid = sc["id"]
        ours = perf.get(("tileops", sid))
        if not (ours or {}).get("eligible"):
            continue
        theirs = perf.get(("native", sid))
        e2e = speedup.get(sid, {}).get("e2e")
        bars = []
        for impl, badge in ((ours, f"{e2e:.2f}×" if e2e else ""), (theirs, "")):
            median = (impl or {}).get("e2e_ms", {}).get("median")
            bars.append((median, f"{ms(median)} ms" if median else EMPTY, badge))
        groups.append((sid, bars))

    if not groups:
        return ""
    return grouped_bars("Request time, scaled within each scenario — lower is better",
                        groups, ["TileOPs", name])


def speed_section(result):
    """One row per scenario: our times, the engine's, and the run's speedup."""
    name = ENGINES.get(result["target"].get("engine", ""), "the engine")
    perf = {(p["impl"], p["scenario"]): p for p in result["summary"].get("perf", [])}
    speedup = {s["scenario"]: s for s in result["summary"].get("speedup", [])}
    scenarios = result.get("scenarios", [])

    rows, samples, skipped = [], set(), []
    for sc in scenarios:
        sid = sc["id"]
        ours, theirs = perf.get(("tileops", sid)), perf.get(("native", sid))
        if ours is None or not ours.get("eligible"):
            reason = ", ".join((ours or {}).get("invalid_reasons") or []) or "not measured"
            skipped.append(f"`{sid}`: {reason}")
            continue
        samples.add(ours.get("n_valid"))
        e2e = speedup.get(sid, {}).get("e2e")

        def both(key, fmt, ours=ours, theirs=theirs):
            """Our median of `key` and the engine's, side by side."""
            return [fmt(ours[key]["median"]), fmt((theirs or {}).get(key, {}).get("median"))]

        cells = [f'<td class="wl-name"><code>{sid}</code></td>',
                 f'<td class="colsep">{count(sc.get("prompt_tokens"))}/'
                 f'{count(sc.get("output_tokens"))}</td>']
        cells += [f"<td>{v}</td>" for v in both("ttft_ms", ms)]
        cells += [f"<td>{v}</td>" for v in both("tpot_ms", lambda v: num(v, 1))]
        cells += [f"<td>{v}</td>" for v in both("e2e_ms", ms)]
        cells.append(f'<td class="colsep-l"><strong>{num(e2e, 2)}×</strong></td>'
                     if e2e else f'<td class="colsep-l">{EMPTY}</td>')
        rows.append(cells)

    if not rows:
        return "#### Latency\n\nThe run measured no scenario.\n"

    n = samples.pop() if len(samples) == 1 else None
    each = f"the median of {n} requests" if n else "the median of the run's valid requests"
    out = ["#### Latency", "",
           "**TTFT** is time to first token: how long the prompt takes to process.",
           "**TPOT** is time per output token: the gap between one later token and the next.",
           "**Request** is the whole request, prompt and output together.", "",
           f"Every time is in milliseconds, {each}. `Tokens` is the scenario's prompt "
           f"length and its output length. The speedup is {name}'s request time divided "
           f"by ours.", "",
           speed_chart(result, name), "",
           html_table(split_header([("Scenario", ""), ("Tokens", ' class="colsep"')],
                                   ["TTFT (ms)", "TPOT (ms)", "Request (ms)"],
                                   ["ours", name],
                                   [("Speedup", ' class="colsep-l"')]), rows)]
    if skipped:
        out += ["", "Not measured: " + "; ".join(skipped) + "."]
    return "\n".join(out) + "\n"


# The chat template's turn markers, stripped so a prompt reads as the question
# it is. The role a marker opens goes with it — `<|im_start|>user` leaves a bare
# "user" on its own line otherwise — and so does an empty reasoning block.
_TURN_OPEN = re.compile(r"<\|[^|>]*\|>[ \t]*(?:system|user|assistant|tool)[ \t]*\n?")
_TEMPLATE_MARK = re.compile(r"<\|[^|>]*\|>")
_EMPTY_THINK = re.compile(r"<think>\s*</think>", re.DOTALL)
# Past this, a prompt or an answer is cut: the page shows what was generated,
# not the corpus a long-context case was generated from.
_EXCERPT = 1400


def readable(text):
    """Turn markers stripped, trimmed, and cut if it runs long.

    Returns the text and whether it was cut.
    """
    text = _TEMPLATE_MARK.sub("", _TURN_OPEN.sub("", text or ""))
    text = _EMPTY_THINK.sub("", text).strip()
    if len(text) > _EXCERPT:
        return text[:_EXCERPT].rstrip() + "\n…", True
    return text, False


def turn(role, text, note="", summary=None):
    """One side of an exchange, as its own block inside the case card.

    With a `summary`, the text is folded behind it: a long-context prompt is
    tens of thousands of characters, and a card that opens with all of them is
    not a card.
    """
    label = f'<span class="gen-role">{role}</span>'
    if note:
        label += f'<span class="gen-note">{note}</span>'
    body = f'<div class="gen-text">{_esc(text)}</div>'
    if summary:
        # The caret is an element of its own: the theme styles `summary::after`
        # as the admonition chevron, and a pseudo-element here fights it.
        body = (f'<details class="gen-long"><summary><span class="gen-caret"></span>'
                f'{_esc(summary)}</summary>{body}</details>')
    return f'<div class="gen-turn gen-{role.lower()}">{label}{body}</div>'


def strip_markers(text):
    """Turn markers stripped and trimmed, with nothing cut."""
    text = _TEMPLATE_MARK.sub("", _TURN_OPEN.sub("", text or ""))
    return _EMPTY_THINK.sub("", text).strip()


def generation_section(result):
    """The answers the run came back with, for the cases a reader can read.

    This section is the generated text, not the verdict on it: whether a case
    passed is two sections up, in the accuracy table, and repeating it on every
    card here would turn a page of answers back into a page of CI output.

    The page boundary cases are left out: their prompts differ by one token to
    land a page edge, and their continuations say nothing a reader can judge.
    A needle case shows its answer and the size of the haystack, never the
    haystack.

    Every answer is escaped and shown as the text the model emitted, code
    fences and all. Rendering it as Markdown would dress up whatever the model
    wrote and let its markup act on the page; what is interesting here is what
    came out, not how it looks once a renderer has been at it.
    """
    shown = [c for c in result.get("cases", []) if c.get("kind") in ("readable", "needle")]
    if not shown:
        return ""

    cards = []
    for i, case in enumerate(shown):
        # A colour per card, from the chart's series in their validated order,
        # so a page of answers is not one grey slab.
        hue = i % len(_SERIES) + 1
        head = (f'<div class="gen-head"><span class="gen-id">{_esc(case["id"])}</span>'
                f'<span class="gen-meta">{count(case.get("prompt_tokens"))} prompt tokens '
                f'&rarr; {count(case.get("completion_tokens"))} generated</span></div>')

        if case.get("kind") == "needle":
            # The haystack in full, folded: the point of the case is that the
            # marker was found somewhere in all of it, which a reader can only
            # judge by being able to look.
            full = strip_markers(case.get("input_text"))
            prompt = turn("Prompt", full, "folded",
                          summary=f"{len(full):,} characters, one marker buried in them "
                                  f"\u2014 show the prompt")
        else:
            text, cut = readable(case.get("input_text"))
            prompt = turn("Prompt", text, "excerpt" if cut else "")
        answer, cut = readable(case.get("output_text"))
        cards.append(f'<div class="gen-case gen-hue-{hue}">{head}{prompt}'
                     f'{turn("Answer", answer, "excerpt" if cut else "")}</div>')

    return "\n".join([
        "#### Generation", "",
        "What the run actually got back, not a sample picked afterwards. Each prompt has "
        "the chat template's turn markers stripped; each answer is the text the model "
        "emitted, unrendered.", "",
        '<div class="gen-cases">', *cards, "</div>", "",
    ])


def correctness_section(result):
    """The case and scenario checks, and what a check means."""
    summary = result["summary"]
    name = ENGINES.get(result["target"].get("engine", ""), "the engine")
    threshold = summary.get("max_gap_threshold")
    passed, total = summary.get("cases_passed"), summary.get("cases_total")

    tokens = {c["id"]: (c.get("prompt_tokens"), c.get("completion_tokens"))
              for c in result.get("cases", [])}
    tokens.update({s["id"]: (s.get("prompt_tokens"), s.get("output_tokens"))
                   for s in result.get("scenarios", [])})
    # A score names either a case or a scenario, never both.
    scored = {s.get("case") or s.get("scenario"): s for s in result.get("scores", [])}

    rows = []
    for kind, group in (("case", summary.get("cases", {})),
                        ("scenario", summary.get("scenarios", {}))):
        for cid, status in group.items():
            prompt, output = tokens.get(cid, (None, None))
            score = scored.get(cid, {})
            # One attribute, not two: a second `class` is dropped by the parser
            # and the failing row would render like every passing one.
            cls = "colsep-l" if status == "pass" else "colsep-l check-fail"
            rows.append([
                f'<td class="wl-name"><code>{cid}</code></td>',
                f'<td class="colsep">{kind}</td>',
                f"<td>{count(prompt)}</td>", f"<td>{count(output)}</td>",
                f'<td>{count(score.get("not_top1"))}</td>',
                f'<td>{num(score.get("max_gap"), 3)}</td>',
                f'<td class="{cls}">{status}</td>',
            ])
    if not rows:
        return "#### Accuracy\n\nThe run checked no answer.\n"

    header = ["".join([
        '<th>Check</th>', '<th class="colsep">Kind</th>',
        "<th>Prompt tokens</th>", "<th>Output tokens</th>",
        "<th>Off top-1</th>", "<th>Max gap</th>",
        '<th class="colsep-l">Result</th>',
    ])]
    return "\n".join([
        "#### Accuracy", "",
        f"**{passed} of {total} checks passed.**", "",
        f"{name}'s own model scores every token TileOPs produced, and a check fails on a "
        f"token it scores more than {threshold} below its own first choice.", "",
        "`Off top-1` counts the tokens that were not that first choice. `Max gap` is the "
        "largest of their log-probability gaps.", "",
        html_table(header, rows),
    ]) + "\n"


def environment_section(result):
    """What the run ran on, and what each server held on the device.

    It opens the block rather than closing it: the numbers below mean nothing
    without the machine and the image they were taken on.
    """
    env = result.get("environment", {})
    packages = env.get("packages", {})
    name = ENGINES.get(result["target"].get("engine", ""), "the engine")
    bits = [f"CUDA {env.get('cuda', EMPTY)}", f"driver {env.get('driver', EMPTY)}"]
    for label, key in (("PyTorch", "torch"), ("TileLang", "tilelang")):
        if packages.get(key):
            bits.insert(1, f"{label} {packages[key]}")
    lines = [", ".join(bits) + "."]
    if env.get("image"):
        lines += ["", f"Image `{env['image'].split('@')[0]}`."]

    servers = {s["impl"]: s for s in result.get("servers", [])}
    rows = []
    for impl, label in (("tileops", "TileOPs"), ("native", f"{name}'s own model")):
        s = servers.get(impl)
        if s:
            rows.append([label, num(s.get("weights_gib"), 2), num(s.get("kv_cache_gib"), 2),
                         num(s.get("peak_gpu_gib"), 2), num(s.get("ready_s"), 0)])
    if rows:
        lines += ["", table(["Server", "Weights (GiB)", "KV cache (GiB)",
                             "Peak GPU (GiB)", "Ready (s)"], rows, "lrrrr")]
    return "\n".join(lines) + "\n"


def run_block(result):
    """One run under one engine: what it ran on, then latency, accuracy, answers.

    The heading names the engine alone. Which checkpoint and which version are
    the first line under it, where they read as prose rather than stretching
    the heading past the width of the table of contents.
    """
    engine = ENGINES.get(result["target"].get("engine", ""), "the engine")
    parts = [f"### In {engine}", "", run_heading(result), ""]
    if result["run"].get("status") != "pass":
        parts += ['!!! warning "This run did not pass"', "",
                  f"    The run ended as `{result['run'].get('status')}` at stage "
                  f"`{result['run'].get('stage')}`.", ""]
    parts += [environment_section(result), speed_section(result),
              correctness_section(result), generation_section(result)]
    return "\n".join(parts)


# --- the fragments ----------------------------------------------------------

def model_fragment(model, results):
    """A model page's serving section: every run that covers one of its checkpoints."""
    if not results:
        return (f"No serving run has published results for {model['title']} yet. The nightly "
                f"[Serving workflow]({_GH}/actions/workflows/serving.yml) covers the targets "
                f"listed on [Serving](serving.md).\n")
    return "\n".join(run_block(r) for r in results)


def summary_fragment(by_slug):
    """The index's cross-model table: one row per model, newest run first."""
    rows = []
    for model in MODELS:
        page = f"[{model['title']}]({model['slug']}.md)"
        results = by_slug[model["slug"]]
        if not results:
            rows.append([page, EMPTY, EMPTY, EMPTY, EMPTY])
            continue
        for r in results:
            speedups = [s["e2e"] for s in r["summary"].get("speedup", []) if s.get("e2e")]
            span = EMPTY
            if speedups:
                lo, hi = min(speedups), max(speedups)
                span = (f"{lo:.2f}×" if lo == hi else f"{lo:.2f}×–{hi:.2f}×")
            rows.append([
                page, engine_link(r["target"]), (r["run"].get("started_at") or "")[:10] or EMPTY,
                f"{r['summary'].get('cases_passed')} / {r['summary'].get('cases_total')}", span,
            ])
            page = ""  # a second run of the same model does not repeat its name
    head = ("Each run sends the same requests to one engine twice: once with TileOPs' model "
            "and once with the engine's own. The speedup spans the run's scenarios.")
    return head + "\n\n" + table(
        ["Model", "Engine", "Run", "Checks", "Request speedup"], rows, "lllrr") + "\n"


def group(results):
    """Results by page slug, and the checkpoints no page claims."""
    by_slug = {m["slug"]: [] for m in MODELS}
    unclaimed = []
    for result in results:
        name = result.get("target", {}).get("model")
        slug = next((m["slug"] for m in MODELS if name in m["checkpoints"]), None)
        if slug is None:
            unclaimed.append(str(name))
            continue
        by_slug[slug].append(result)
    for slug in by_slug:
        by_slug[slug].sort(key=lambda r: r["run"].get("started_at") or "", reverse=True)
    return by_slug, unclaimed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="serving_results.json of the snapshot")
    parser.add_argument("--out-dir", default=os.path.join(REPO, "_serving"))
    args = parser.parse_args()

    with open(args.results, encoding="utf-8") as f:
        snapshot = json.load(f)
    by_slug, unclaimed = group(snapshot.get("results", []))

    os.makedirs(args.out_dir, exist_ok=True)
    pages = {f"{m['slug']}.md": model_fragment(m, by_slug[m["slug"]]) for m in MODELS}
    pages["summary.md"] = summary_fragment(by_slug)
    for name, text in pages.items():
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            f.write(text)

    covered = sum(1 for s in by_slug.values() if s)
    print(f"wrote {len(pages)} fragments to {args.out_dir}: "
          f"{covered} of {len(MODELS)} models have a published run")
    for name in snapshot.get("missing", []):
        print(f"warning: the snapshot reports {name} as missing", file=sys.stderr)
    if unclaimed:
        print("warning: checkpoints no model page claims: " + ", ".join(sorted(unclaimed)),
              file=sys.stderr)


if __name__ == "__main__":
    main()
