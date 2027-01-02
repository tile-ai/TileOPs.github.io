"""Draw interfaces.svg: the benchmark API's public types and how they relate.

A class figure. bench.cases() builds the cases; a case holds the manifest call it came
from and the registry entry that builds its inputs; the runner takes an op and a case
and compares implementations. Run it as ``interfaces.py <zh|en> <out.svg>``; render.sh
does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import (  # noqa: E402
    API,
    DOMAIN,
    GROUP_INK,
    INTERNAL,
    USED,
    Drawing,
    Row,
    main,
    text_width,
)

WIDTH = 1560
COL_W = 330


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("Benchmark 公开接口及其关系",
              "Benchmark public interfaces and their relations"))

    cases = d.class_box("cases", 30, 70, "bench.cases()", [
        Row("+ cases(op): list[bench.Case]", fill=USED),
    ], fill=API, w=COL_W)

    call = d.class_box("call", 30, 250, L("manifest Call", "manifest Call"), [
        Row(L("+ tensors: 形状与 dtype", "+ tensors: shapes and dtypes")),
        Row(L("+ params: manifest 参数", "+ params: manifest parameters")),
        Row("+ signature"),
    ], fill=INTERNAL, w=COL_W)

    case = d.class_box("case", 430, 250, "bench.Case", [
        Row("+ id: str", fill=USED),
        Row("+ inputs: tuple", fill=USED),
        Row("+ arguments: dict", fill=USED),
        Row("+ params: dict"),
        Row("+ reference: Callable", fill=USED),
        Row("+ verification"),
        Row("+ count_copies: bool"),
        Row("+ workload"),
    ], fill=API, w=COL_W)

    entry = d.class_box("entry", 830, 250, L("case 注册项", "case entry"), [
        Row("+ workload(call)"),
        Row("+ inputs(workload)"),
        Row("+ count_copies: bool"),
        Row("+ binder(op, case): Implementation"),
    ], fill=INTERNAL, w=COL_W)

    op = d.class_box("op", 30, 560, "Op", [
        Row("+ __call__(*inputs)"),
        Row("+ eval_roofline()"),
    ], fill=DOMAIN, w=COL_W)

    runner = d.class_box("runner", 430, 560, "bench.Runner", [
        Row("+ Runner(op, case)", fill=USED),
        Row("+ compare(implementations): dict", fill=USED),
    ], fill=API, w=COL_W)

    impl = d.class_box("impl", 830, 560, "bench.Implementation", [
        Row("+ run: Callable"),
        Row("+ args: tuple | None"),
        Row("+ reset: Callable | None"),
        Row("+ noncomparable_reason: str | None"),
    ], fill=API, w=COL_W)

    # bench.cases() builds the cases; a case holds its call and its registry entry.
    d.edge([(cases.x + 165, cases.y2), (cases.x + 165, 200),
            (case.x + 165, 200), (case.x + 165, case.y)],
           kind="depend", label=L("生成", "builds"), at=1, dx=0, dy=-8, anchor="middle")
    d.edge([(case.x - 7, case.y + 60), (call.x2, case.y + 60)], kind="hold")
    d.edge([(case.x2 + 7, case.y + 60), (entry.x, case.y + 60)], kind="hold")

    # The runner takes an op and a case, and reports one Implementation per comparison.
    d.edge([(runner.x + 165, runner.y - 7), (runner.x + 165, case.y2)], kind="hold")
    d.edge([(runner.x - 7, runner.y + 40), (op.x2, runner.y + 40)], kind="hold")
    d.edge([(runner.x2, runner.y + 40), (impl.x, runner.y + 40)], kind="depend")

    # The legend names what a fill and the red of a member mean.
    lx, ly = 1200, 70
    rows = [
        (API, L("公开 benchmark API", "public benchmark API")),
        (INTERNAL, L("框架内部类型", "framework-internal type")),
        (DOMAIN, L("TileOPs op", "TileOPs op")),
    ]
    note = L("红色成员：benchmark 文件直接使用",
             "A member in red: named by a benchmark file")
    w = max([text_width(note, 12)] + [text_width(t, 12) + 30 for _, t in rows]) + 24
    d.parts.append(
        f'<rect x="{lx}" y="{ly}" width="{w:.1f}" height="{30 + 22 * len(rows) + 22:.1f}" '
        f'rx="4" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1"/>'
    )
    d.text(lx + 12, ly + 20, L("图例", "Legend"), size=12, weight="bold", fill=GROUP_INK)
    d.legend(lx + 12, ly + 44, rows)
    d.text(lx + 12, ly + 44 + 22 * len(rows) + 4, note, size=12, fill=USED)

    return d.render(impl.y2 + 40)


if __name__ == "__main__":
    main(draw, sys.argv)
