"""Draw execution.svg: the order bench.Runner.compare() runs in.

A sequence figure: the runner, the checker it calls first, and the timer it calls
after. Run it as ``execution.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import PLAN, SYS, Drawing, Seq, main  # noqa: E402

WIDTH = 1320

COLS = [
    ("runner", 230, PLAN, ("runner : bench.Runner",), ("runner : bench.Runner",)),
    ("verify", 620, SYS, ("workloads.numerics", ".verify()"),
     ("workloads.numerics", ".verify()")),
    ("timer", 960, SYS, ("benchmarks.timing", ".bench_kernel()"),
     ("benchmarks.timing", ".bench_kernel()")),
]


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("bench.Runner.compare() 的执行顺序",
              "The order bench.Runner.compare() runs in"))
    cols = [(k, x, fill, zh if lang == "zh" else en) for k, x, fill, en, zh in COLS]
    s = Seq(d, cols)

    s.enter("runner", ["compare({name: implementation})"])
    s.self_msg("runner", [
        L("绑定主实现 tileops", "bind the TileOPs op as tileops"),
        L("把对比对象转换为 Implementation", "turn each comparison into an Implementation"),
    ])
    s.self_msg("runner", [
        L("跳过 reference 自比较", "skip the reference against itself"),
        L("记录 noncomparable 原因", "record noncomparable reasons"),
    ])

    s.open("group", L("正确性校验", "Correctness check"), right="verify")
    s.msg("runner", "verify", [
        "verify(reference, inputs, evidence,",
        "{name: (run, args, reset)})",
    ])
    s.self_msg("verify", [
        "expected = reference(*inputs)",
        L("复制为稳定的期望结果", "copied as the expected result"),
    ])
    s.open("loop", L("每个待校验的实现", "each implementation to check"), right="verify")
    s.self_msg("verify", [L("reset()（若有）", "reset() if any")])
    s.self_msg("verify", ["run(*args)"])
    s.self_msg("verify", [
        L("与 expected 比较", "compare with expected"),
        L("检查共享输入未被改写", "check the shared inputs are unchanged"),
    ])
    s.close()
    s.self_msg("verify", [L("释放 expected", "release expected")])
    s.msg("verify", "runner", [
        "dict[name, CheckResult]",
        L("任一失败即抛出", "raises on any failure"),
    ], dashed=True)
    s.close()

    s.open("group", L("性能测量：按 A B C C B A 顺序，两趟平分预算",
                      "Timing: in the order A B C C B A, two passes sharing the budget"))
    s.msg("runner", "timer", [
        "bench_kernel(run, args, reset,",
        "count_copies=case.count_copies)",
    ])
    s.open("loop", L("每次迭代", "each iteration"))
    s.self_msg("timer", [L("reset()（若有）", "reset() if any")])
    s.self_msg("timer", ["flush L2"])
    s.self_msg("timer", [L("计时 run(*args)", "timed run(*args)")])
    s.self_msg("timer", [L("记录本次迭代的设备时间",
                           "record this iteration's device time")])
    s.close()
    s.msg("timer", "runner", ["list[Sample]"], dashed=True)
    s.close()

    s.self_msg("runner", [L("聚合样本，计算 roofline，写入报告",
                            "aggregate samples, compute roofline, record the report")])
    s.enter("runner", ["{name: result}"], leave=True)
    return s.finish()


if __name__ == "__main__":
    main(draw, sys.argv)
