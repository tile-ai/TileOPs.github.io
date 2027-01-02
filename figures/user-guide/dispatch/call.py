"""Draw call.svg: how one call reaches a kernel entry.

A sequence figure. The bands over the heads say who wrote each participant. Run it as
``call.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import DEV, SYS, Drawing, Seq, main  # noqa: E402

WIDTH = 860

COLS = [
    ("op", 90, DEV, ("Op class", "forward"), ("Op 类", "forward")),
    ("base", 270, SYS, ("Op base", "kernel_for"), ("Op 基类", "kernel_for")),
    ("facts", 450, SYS, ("CallSpec", "device facts"), ("CallSpec", "设备事实")),
    ("impl", 640, DEV, ("Kernel interface", "implementations"),
     ("kernel 接口的", "实现")),
    ("entry", 800, DEV, ("entry",), ("entry",)),
]


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    cols = [(k, x, fill, zh if lang == "zh" else en) for k, x, fill, en, zh in COLS]
    s = Seq(d, cols, top=96)
    s.band(["op"], L("开发者编写", "Written by the developer"), fill="#F8F5FD")
    s.band(["base", "facts"], L("系统提供", "Provided by the system"), fill="#F3FBFC")
    s.band(["impl", "entry"], L("开发者编写", "Written by the developer"), fill="#F8F5FD")

    s.self_msg("op", L("由张量与 op 的参数构造 call spec",
                       "Build the call spec from the tensors and the op's params"))
    s.msg("op", "base", ["kernel_for(interface, call)"])
    s.activate("base")
    s.self_msg("base", L("以 (interface, call) 查派发缓存",
                         "Look up (interface, call) in the dispatch cache"))
    s.open("alt", L("命中", "Hit"), right="entry")
    s.msg("base", "op", [L("已解析的 entry", "the resolved entry")], dashed=True)
    s.alt_else(L("未命中", "Miss"))
    s.self_msg("base", L("检查 call 的类型与可哈希性",
                         "Check the call's type and hashability"))
    s.open("loop", L("接口的每个实现", "Each implementation of the interface"),
           right="impl")
    s.msg("base", "impl", L("unavailable(call)，可用时再问 refusal(call)",
                            "unavailable(call), then refusal(call) if available"))
    s.msg("impl", "facts", L("读取 arch、sm_count、calibration、smem_budget",
                             "Read arch, sm_count, calibration, smem_budget"))
    s.self_msg("facts", L("首次读取时从 call.device 解析",
                          "Resolved from call.device on first read"))
    s.msg("impl", "base", [L("理由，或 None", "a reason, or None")], dashed=True)
    s.close()
    s.self_msg("base", L("在可用且适用的实现中按优先关系取唯一胜者",
                         "Take the one winner by precedence among the available, "
                         "applicable ones"))
    s.msg("base", "impl", ["entry_for(call)"])
    s.msg("impl", "base", [L("(build identity, 构建函数)", "(build identity, factory)")],
          dashed=True)
    s.open("opt", L("这个 (实现类, build identity) 尚未构建",
                    "This (implementation class, build identity) is not built yet"),
           right="entry")
    s.msg("base", "entry", L("以 call.device 为当前设备运行构建函数",
                             "Run the factory with call.device current"))
    s.close()
    s.self_msg("base", L("op 处于调优模式时对 entry 中的 kernel 调用 request_tune()；"
                         "写入派发缓存",
                         "Call request_tune() on the entry's kernels when the op is "
                         "in tuned mode; store in the dispatch cache"))
    s.msg("base", "op", ["entry"], dashed=True)
    s.close()
    s.deactivate("base")
    s.msg("op", "entry", [L("entry(张量)", "entry(tensors)")])
    s.msg("entry", "op", [L("结果", "result")], dashed=True)
    return s.finish()


if __name__ == "__main__":
    main(draw, sys.argv)
