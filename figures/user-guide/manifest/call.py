"""Draw call.svg: the path of one op call, from the constructor to the outputs.

A sequence figure: the generated checks take the call, and either build the outputs,
hand them to a target, or run the op's own forward. Run it as ``call.py <zh|en>
<out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import DEV, SYS, Drawing, Seq, main  # noqa: E402

# The columns are as tight as the participants' names and the longest self-message
# allow: the figure fits an article column at 1:1, so its type is full size.
WIDTH = 820

COLS = [
    ("caller", 60, None, ("Caller",), ("调用方",)),
    ("chk", 200, SYS, ("Generated", "checks"), ("生成的", "检查")),
    ("base", 340, SYS, ("Op base",), ("Op 基类",)),
    ("op", 470, DEV, ("Op class",), ("Op 类",)),
    ("kern", 610, DEV, ("Kernel", "impl."), ("Kernel", "实现")),
    ("tgt", 750, "#F4F4F6", ("target",), ("target",)),
]


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("一次 op 调用的执行路径", "The path of one op call"))
    cols = [(k, x, fill, zh if lang == "zh" else en) for k, x, fill, en, zh in COLS]
    s = Seq(d, cols, top=110)
    s.band(["chk", "base"], L("系统生成", "Generated"), fill="#F3FBFC")
    s.band(["op", "kern"], L("开发者编写", "Written by the developer"), fill="#F8F5FD")

    s.divider(L("构造", "Construction"))
    s.msg("caller", "chk", [L("Op(参数)", "Op(params)")])
    s.activate("chk")
    s.self_msg("chk", L("按 type 检查参数；检查 invariant；完成构造时可以求值的检查",
                        "Check params by type; check invariants; run the checks "
                        "construction can evaluate"))
    s.msg("chk", "caller", [L("op 实例", "op instance")], dashed=True)
    s.deactivate("chk")

    s.divider(L("调用", "Call"))
    s.msg("caller", "chk", [L("op(张量, ...)", "op(tensors, ...)")])
    s.activate("chk")
    s.self_msg("chk", [
        L("1. 确定每个调用期实参持有的成员", "1. Settle each argument's member"),
        L("2. 检查定义域限制", "2. Check domain restrictions"),
        L("3. 选择 type family 分支", "3. Choose type-family branches"),
        L("4. 推断 index，检查 refinement", "4. Infer indices, check refinements"),
        L("5. 检查输出缓冲", "5. Check output buffers"),
    ])
    s.open("alt", L("所有写入的张量都为空", "Every written tensor is empty"))
    s.self_msg("chk", L("按签名构造输出，不执行实现",
                        "Build the outputs from the signature; run nothing"))
    s.alt_else(L("target 为 op 注册了 builder", "A target registered a builder"))
    s.msg("chk", "tgt", [L("以 forward 的输入调用", "Call with forward's inputs")])
    s.msg("tgt", "chk", [L("输出", "outputs")], dashed=True)
    s.alt_else(L("in-tree 实现", "In-tree implementation"))
    s.msg("chk", "op", [L("6. forward(张量, ...)", "6. forward(tensors, ...)")])
    s.activate("op")
    s.msg("op", "base", ["kernel_for(interface, call spec)"])
    s.activate("base")
    s.open("opt", L("call spec 首次出现", "First time this call spec is seen"),
           left="base", right="kern")
    s.self_msg("base", L("选择实现：可用性 → 适用性 → 优先级",
                         "Select an implementation: availability → applicability "
                         "→ precedence"))
    s.msg("base", "kern", ["entry_for(call)"])
    s.msg("kern", "base", [L("build identity 与构建函数", "build identity and factory")],
          dashed=True)
    s.open("opt", L("build identity 首次出现", "First time this build identity is seen"),
           left="base", right="kern")
    s.msg("base", "kern", [L("构造 entry", "Build the entry")])
    s.close()
    s.close()
    s.msg("base", "op", ["entry"], dashed=True)
    s.deactivate("base")
    s.msg("op", "kern", [L("entry(张量)", "entry(tensors)")])
    s.msg("kern", "op", [L("结果", "result")], dashed=True)
    s.msg("op", "chk", [L("输出", "outputs")], dashed=True)
    s.deactivate("op")
    s.close()
    s.self_msg("chk", L("7. 检查输出的数量、形状、dtype、设备与内存布局",
                        "7. Check the outputs' count, shapes, dtypes, device "
                        "and layout"))
    s.msg("chk", "caller", [L("输出", "outputs")], dashed=True)
    s.deactivate("chk")

    s.note_over("chk", "kern",
                L("有编译边界的 op（没有 composition）：Op.__call__ 调用生成的 "
                  "_call_boundary，同样的步骤在生成的 torch.library operator 内执行，"
                  "计算本体仍写在 forward 中；fake/meta 由同一份签名生成",
                  "An op with a compile boundary (no composition): Op.__call__ calls "
                  "the generated _call_boundary, the same steps run inside the "
                  "generated torch.library operator, the computation is still "
                  "forward, and fake/meta come from the same signature"))
    return s.finish()


if __name__ == "__main__":
    main(draw, sys.argv)
