"""Draw extension.svg: where a call goes once the generated checks have passed.

Two ways to serve it, side by side: a target that registered a builder takes the whole
op, or the op's own forward runs and picks among the implementations installed for one
kernel interface. Run it as ``extension.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import DEV, EXT, SYS, Drawing, main  # noqa: E402

WIDTH = 700
HEIGHT = 500


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L

    chk = d.node("chk", 250, 24, 200, [L("生成的调用检查", "Generated call checks")], fill=SYS)

    # The two ways a call is served. The group is the backdrop, so it is drawn first.
    d.group(24, 140, 310, 118, [L("target：替换整个 op", "target: replaces the whole op")])
    tgt = d.node("tgt", 44, 180, 270, [
        L("register_kernel_builder", "build_kernel registered by"),
        L("注册的 build_kernel", "register_kernel_builder"),
    ], fill=EXT)

    d.group(366, 140, 310, 281,
            [L("op 实例的 in-tree 实现", "The op instance's in-tree implementation")])
    body = d.node("body", 386, 180, 270, [L("Op 类的 forward", "The Op class's forward")],
                  fill=DEV)
    d.group(386, 272, 270, 133, [
        L("一个 kernel 接口的实现", "Implementations of one"),
        L("（构造时安装）", "kernel interface"),
        L("", "(installed at construction)"),
    ])
    d.node("intree", 406, 327, 230, [
        L("kernel 包的 registry 中", "Package registry classes"),
        L("继承该接口的类", "inheriting the interface"),
    ], fill=DEV)

    d.edge([(320, chk.y2), (320, 104), (tgt.x + 135, 104), (tgt.x + 135, tgt.y)],
           label=L("target 为该 op\n注册了 builder", "a target registered\na builder for the op"),
           at=1, dx=-10, dy=-26, anchor="end")
    d.edge([(380, chk.y2), (380, 104), (body.x + 135, 104), (body.x + 135, body.y)],
           label=L("由 in-tree 实现服务", "served in-tree"), at=1, dx=8, dy=-8)
    d.edge([(body.x + 135, body.y2), (body.x + 135, 272)],
           label=L("kernel_for 按选择规则\n在这些实现中选择",
                   "kernel_for selects among\nthese by the selection rule"),
           dx=-10, dy=-6, anchor="end")

    d.legend(28, 438, [
        (SYS, L("系统提供", "provided by the system")),
        (DEV, L("TileOPs 开发者编写", "written by TileOPs developers")),
        (EXT, L("backend 提供", "provided by a backend")),
    ])
    return d.render(HEIGHT)


if __name__ == "__main__":
    main(draw, sys.argv)
