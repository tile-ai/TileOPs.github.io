"""Draw new-op.svg: adding an op, step by step, in two lanes.

The left lane is what the developer writes, the right what the system does with it.
Steps run down the page in order; the loop near the bottom is CI refusing the change.
Run it as ``new-op.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import DEV, SYS, Drawing, main  # noqa: E402

WIDTH = 900
DEV_X, DEV_W, DEV_BOX = 20, 410, 370      # the developer's lane, and a step in it
SYS_X, SYS_W, SYS_BOX = 470, 410, 370
GAP = 16                                   # between one step and the next
LANE_TOP = 56


class Steps:
    """Places one step under the last, and joins them."""

    def __init__(self, d):
        self.d = d
        self.y = 90
        self.last = None
        self.n = 0

    def add(self, lane, lines, key=None):
        x, w = (DEV_X + 20, DEV_BOX) if lane == "dev" else (SYS_X + 20, SYS_BOX)
        self.n += 1
        key = key or f"s{self.n}"
        box = self.d.node(key, x, self.y, w, lines,
                          fill=DEV if lane == "dev" else SYS, align="start")
        if self.last is not None:
            self.join(self.last, box)
        self.last = box
        self.y = box.y2 + GAP
        return box

    def join(self, a, b):
        ax, bx = a.x + a.w / 2, b.x + b.w / 2
        if abs(ax - bx) < 1:
            self.d.edge([(ax, a.y2), (bx, b.y)])
        else:                      # a lane change: down, across the gap, then down
            mid = (a.y2 + b.y) / 2
            self.d.edge([(ax, a.y2), (ax, mid), (bx, mid), (bx, b.y)])


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("新增一个 op：开发者的步骤与系统的检查",
              "Adding an op: the developer's steps and the system's checks"))

    s = Steps(d)
    start_x = DEV_X + 20 + DEV_BOX / 2
    d.terminal(start_x, 70)
    d.edge([(start_x, 78), (start_x, 90)])

    s.add("dev", [L("写 spec，status 为 spec-only", "Write the spec with status spec-only")])
    s.add("sys", [
        L("validator 静态检查签名，", "The validator checks the signature"),
        L("并实例化每一条 workload 行", "statically and instantiates every"),
        L("", "workload row"),
    ])
    s.add("dev", [
        L("写 call spec、kernel 接口与它的实现：", "Write the call spec, the kernel interface"),
        L("按需覆盖 entry_for，声明 devices、", "and its implementations: override entry_for"),
        L("supported_archs、refusal、", "where needed, and declare devices,"),
        L("preferred_over 或 general", "supported_archs, refusal, preferred_over"),
        L("", "or general"),
    ])
    s.add("dev", [
        L("写 Op 类（__init__、interfaces、", "Write the Op class (__init__, interfaces,"),
        L("forward 与 docstring），在实现包与", "forward and docstring), and export it"),
        L("tileops.<family> 中导出", "from its package and tileops.<family>"),
    ])
    s.add("dev", [
        L("把实现注册到 kernel 包对应", "Register each implementation in the kernel"),
        L("family 的 registry.py", "package's registry.py for the family"),
    ])
    s.add("sys", [
        L("由签名生成调用检查、shape 推导、", "Generate the call checks, shape inference,"),
        L("dtype 检查与 eval_roofline；", "dtype checks and eval_roofline from the"),
        L("类没有 composition 时，还生成", "signature, and for a class with no"),
        L("编译边界算子与 fake/meta", "composition, the compile-boundary"),
        L("", "operator and fake/meta"),
    ])
    s.add("dev", [L("在 workloads/ 写 ref_program", "Write ref_program in workloads/")])
    s.add("dev", [
        L("在 tests/ops/ 写正确性测试：", "Write correctness tests in tests/ops/:"),
        L("默认 BUILTIN target，设备取自", "BUILTIN target by default, device from"),
        L("run_device()，按需标记", "run_device(), marked in_tree_kernels"),
        L("in_tree_kernels 或 cuda_only", "or cuda_only where needed"),
    ])
    s.add("dev", [
        L("在 benchmarks/ops/ 写 benchmark 函数：", "Write the benchmark function in"),
        L("case 取自 bench.cases，给出对比实现，", "benchmarks/ops/: cases from bench.cases,"),
        L("并在 workloads/calls/ 加一条", "and the implementations to compare,"),
        L("call workload", "add a call workload in workloads/calls/"),
    ])
    s.add("dev", [L("把 status 改为 implemented", "Set status to implemented")])
    ci = s.add("sys", [
        L("CI：validator 按 spec 检查代码，", "CI: the validator checks code against"),
        L("然后在 GPU 上跑 manifest 测试", "the spec, then manifest tests and"),
        L("与正确性测试", "correctness tests on a GPU"),
    ])

    # The loop: CI refuses, the developer fixes the implementation, CI runs again.
    dec_y = s.y + 4
    dec = d.decision("check", SYS_X + 65, dec_y, 320, 82, L("检查通过？", "Checks pass?"))
    d.edge([(ci.x + ci.w / 2, ci.y2), (dec.x + dec.w / 2, dec.y)])

    fix = d.node("fix", DEV_X + 20, dec.y2 + 30, DEV_BOX,
                 [L("修实现，不改 spec", "Fix the implementation, not the spec")],
                 fill=DEV, align="start")
    again = d.node("again", SYS_X + 20, fix.y2 + 22, SYS_BOX,
                   [L("CI 再检查一次", "CI checks again")], fill=SYS, align="start")
    d.edge([(dec.x, dec.y + 41), (fix.x + fix.w / 2, dec.y + 41),
            (fix.x + fix.w / 2, fix.y)], label=L("否", "no"), at=0, dx=-16, dy=-8,
           anchor="end")
    d.edge([(fix.x + fix.w / 2, fix.y2), (fix.x + fix.w / 2, fix.y2 + 11),
            (again.x + again.w / 2, fix.y2 + 11), (again.x + again.w / 2, again.y)])
    rail = WIDTH - 24
    d.edge([(again.x2, again.y + 22), (rail, again.y + 22), (rail, ci.y - 13),
            (ci.x + ci.w / 2, ci.y - 13), (ci.x + ci.w / 2, ci.y)])

    # And the path a passing change takes, down the gap between the lanes.
    lane_gap = (DEV_X + DEV_W + SYS_X) / 2
    merge_y = again.y2 + 32
    d.edge([(dec.x + dec.w / 2, dec.y2), (dec.x + dec.w / 2, dec.y2 + 15),
            (lane_gap, dec.y2 + 15), (lane_gap, merge_y - 10),
            (SYS_X + 20 + SYS_BOX / 2, merge_y - 10),
            (SYS_X + 20 + SYS_BOX / 2, merge_y)], label=L("是", "yes"), at=0, dx=8, dy=-4)

    s.y, s.last = merge_y, None
    s.add("sys", [L("合入 main", "Merge into main")])
    s.add("sys", [
        L("nightly 按 case id 跑 benchmark，", "Nightly runs the benchmarks by case id"),
        L("并检查每个调用都被测到", "and checks every call is measured"),
    ])
    last = s.add("sys", [
        L("roofline 工具算出效率，", "The roofline tool computes efficiency,"),
        L("文档站随之更新", "and the docs site updates"),
    ])
    d.edge([(last.x + last.w / 2, last.y2), (last.x + last.w / 2, last.y2 + 22)])
    d.terminal(last.x + last.w / 2, last.y2 + 34, stop=True)

    height = last.y2 + 70
    # The lanes are the backdrop; they are inserted ahead of everything drawn above.
    lanes = []
    for x, w, name in ((DEV_X, DEV_W, L("开发者", "Developer")),
                       (SYS_X, SYS_W, L("系统", "System"))):
        lanes.append(
            f'<rect x="{x}" y="{LANE_TOP}" width="{w}" height="{height - LANE_TOP - 16:.0f}" '
            f'rx="8" fill="#FBFAFE" stroke="#CFC6E6" stroke-width="1.2"/>'
            f'<text x="{x + w / 2}" y="{LANE_TOP - 10}" font-size="14" font-weight="bold" '
            f'fill="#4A2C8F" text-anchor="middle">{name}</text>'
        )
    d.parts[:0] = lanes
    return d.render(height)


if __name__ == "__main__":
    main(draw, sys.argv)
