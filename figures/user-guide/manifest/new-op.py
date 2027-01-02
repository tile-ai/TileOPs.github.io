"""Draw new-op.svg: adding an op, step by step, in two lanes.

The left lane is what the developer writes, the right what the system does with it.
Steps run down the page in order; the loop near the bottom is CI refusing the change.
Run it as ``new-op.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import DEV, SYS, Drawing, main  # noqa: E402

# A step sits 20 inside its lane on both sides, so the lane's right edge does not
# run against the text.
WIDTH = 650
DEV_X, DEV_W, DEV_BOX = 10, 300, 260
SYS_X, SYS_W, SYS_BOX = 335, 300, 260
GAP = 32                                   # between one step and the next,
                                           # enough for an arrowhead at each end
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
        box = self.d.node(key, x, self.y, w, lines, pad=12,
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
            mid = a.y2 + 16
            self.d.edge([(ax, a.y2), (ax, mid), (bx, mid), (bx, b.y)])


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("新增一个 op：步骤与检查", "Adding an op: steps and checks"), size=18)

    s = Steps(d)
    start_x = DEV_X + 20 + DEV_BOX / 2
    d.terminal(start_x, 62)
    d.edge([(start_x, 70), (start_x, 90)])

    s.add("dev", L("写 spec，status 为 spec-only", "Write the spec, status spec-only"))
    s.add("sys", L("validator 静态检查签名，并实例化每一条 workload 行",
                   "The validator checks the signature and instantiates every "
                   "workload row"))
    s.add("dev", L("写 call spec、kernel 接口与它的实现",
                   "Write the call spec, the kernel interface and its implementations"))
    s.add("dev", L("写 Op 类，并在实现包与 tileops.<family> 中导出",
                   "Write the Op class, and export it from its package and "
                   "tileops.<family>"))
    s.add("dev", L("把实现注册到 kernel 包该 family 的 registry.py",
                   "Register the implementations in the kernel package's registry.py"))
    s.add("sys", L("由签名生成调用检查、shape 推导与编译边界",
                   "Generate the call checks, the shape inference and the compile "
                   "boundary from the signature"))
    s.add("dev", L("在 workloads/ 写 ref_program", "Write ref_program in workloads/"))
    s.add("dev", L("在 tests/ops/ 写正确性测试", "Write correctness tests in tests/ops/"))
    s.add("dev", L("在 benchmarks/ops/ 写 benchmark 函数",
                   "Write the benchmark function in benchmarks/ops/"))
    s.add("dev", L("把 status 改为 implemented", "Set status to implemented"))
    ci = s.add("sys", L("CI：validator 按 spec 检查代码，并在 GPU 上跑 manifest 测试与正确性测试",
                        "CI: the validator checks code against the spec, then manifest "
                        "and correctness tests on a GPU"))

    # The loop: CI refuses, the developer fixes the implementation, CI runs again.
    dec_y = s.y + 4
    dec = d.decision("check", ci.x + ci.w / 2 - 115, dec_y, 230, 70,
                     L("检查通过？", "Checks pass?"))
    d.edge([(ci.x + ci.w / 2, ci.y2), (dec.x + dec.w / 2, dec.y)])

    fix = d.node("fix", DEV_X + 20, dec.y2 + 32, DEV_BOX,
                 L("修实现，不改 spec", "Fix the implementation, not the spec"),
                 fill=DEV, pad=12, align="start")
    again = d.node("again", SYS_X + 20, fix.y2 + 32, SYS_BOX,
                   L("CI 再检查一次", "CI checks again"), fill=SYS, pad=12,
                   align="start")
    d.edge([(dec.x, dec.y + 35), (fix.x + fix.w / 2, dec.y + 35),
            (fix.x + fix.w / 2, fix.y)], label=L("否", "no"), at=0, dx=-16, dy=-8,
           anchor="end")
    d.edge([(fix.x + fix.w / 2, fix.y2), (fix.x + fix.w / 2, fix.y2 + 16),
            (again.x + again.w / 2, fix.y2 + 16), (again.x + again.w / 2, again.y)])
    rail = WIDTH - 3
    d.edge([(again.x2, again.y + 22), (rail, again.y + 22),
            (rail, ci.y + ci.h / 2), (ci.x2, ci.y + ci.h / 2)])

    # And the path a passing change takes, down the gap between the lanes.
    lane_gap = (DEV_X + DEV_W + SYS_X) / 2
    merge_y = again.y2 + 40
    d.edge([(dec.x + dec.w / 2, dec.y2), (dec.x + dec.w / 2, dec.y2 + 20),
            (lane_gap, dec.y2 + 20), (lane_gap, merge_y - 24),
            (SYS_X + 20 + SYS_BOX / 2, merge_y - 24),
            (SYS_X + 20 + SYS_BOX / 2, merge_y)], label=L("是", "yes"), at=0, dx=8, dy=-6)

    s.y, s.last = merge_y, None
    s.add("sys", L("合入 main", "Merge into main"))
    s.add("sys", L("nightly 按 case id 跑 benchmark，检查每个调用都被测到",
                   "Nightly runs the benchmarks by case id and checks every call "
                   "is measured"))
    last = s.add("sys", L("roofline 工具算出效率，文档站随之更新",
                          "The roofline tool computes efficiency, and the docs site "
                          "updates"))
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
