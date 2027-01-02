"""Draw device.svg: which device a call runs on.

Two questions and their answers. Workload instantiation places its tensors by the same
rule. Run it as ``device.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import DEV, SUB, SYS, Drawing, main  # noqa: E402

WIDTH = 1000


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("调用设备的确定方式", "How the call device is chosen"), y=30)
    d.text(WIDTH / 2, 52, L("（workload 实例化按同一规则放置张量）",
                            "(workload instantiation places tensors by the same rule)"),
           size=13, fill=SUB, anchor="middle")

    pre = d.node("pre", 180, 86, 640, [
        L("声明 device: cpu 的张量固定在 CPU，不参与下面的判定",
          "A tensor declaring device: cpu stays on the CPU and takes no part below"),
    ], fill=DEV)
    ask = d.node("ask", 280, pre.y2 + 40, 440, [
        L("有调用期张量？", "Any call-time tensor?"),
        L("（张量序列的每个元素都计入）", "(each element of a tensor sequence counts)"),
    ], fill=DEV)
    yes = d.node("yes", 600, ask.y2 + 50, 380, [
        L("取这些张量的设备；它们须位于同一设备",
          "Their device; they must share one"),
    ], fill=DEV)
    no = d.node("no", 40, ask.y2 + 50, 360, [
        L("拒绝这次调用：", "The call is rejected:"),
        L("没有张量确定设备", "no tensor places it"),
    ], fill=SYS)

    d.edge([(pre.x + 320, pre.y2), (pre.x + 320, ask.y)])
    d.edge([(ask.x, ask.y + 30), (no.x + 180, ask.y + 30), (no.x + 180, no.y)],
           label=L("否", "no"), at=0, dx=-14, dy=-8, anchor="end")
    d.edge([(ask.x2, ask.y + 30), (yes.x + 190, ask.y + 30), (yes.x + 190, yes.y)],
           label=L("是", "yes"), at=0, dx=14, dy=-8)

    note_y = yes.y2 + 34
    lines = [
        L("确定调用设备后，", "Once the call device is chosen, out and the outputs"),
        L("out 与输出在该设备上检查或分配", "are checked or allocated on it"),
    ]
    lines = [ln for ln in lines if ln]
    nx, nw = 440, 540
    d.parts.append(
        f'<path d="M{nx:.1f},{note_y:.1f} h{nw - 12:.1f} l12,12 '
        f'v{19 * len(lines) + 2:.1f} H{nx:.1f} Z" fill="#FBFAFE" stroke="#CFC6E6" '
        f'stroke-width="1.1"/>'
    )
    for i, ln in enumerate(lines):
        d.text(nx + 14, note_y + 20 + 19 * i, ln, size=12, fill=SUB)
    d.edge([(yes.x + 190, yes.y2), (yes.x + 190, note_y)])

    return d.render(note_y + 19 * len(lines) + 50)


if __name__ == "__main__":
    main(draw, sys.argv)
