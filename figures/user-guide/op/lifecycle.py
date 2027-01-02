"""Draw lifecycle.svg: one op from class definition to the end of a call.

A sequence figure. Participants are columns; messages run down the page in order, and
a frame (alt, opt, break) is a box drawn behind the messages it covers. The four phase
dividers are the figure's spine. Run it as ``lifecycle.py <zh|en> <out.svg>``; render.sh
does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import (  # noqa: E402
    KERNEL,
    LINE,
    OP,
    PLAN,
    SUB,
    TITLE_INK,
    Drawing,
    esc,
    main,
    text_width,
)

WIDTH = 1960
TOP = 70                 # below the title, where the participant heads sit
HEAD_H = 46
ROW = 18                 # a line of message text
MSG_GAP = 16             # between one message and the next
FRAME_PAD = 12
SELF_W = 34              # how far a self-message loops out to the right

COLS = [
    # key, x, fill, label lines
    ("caller", 70, None, ("Caller",)),
    ("sub", 250, OP, ("op subclass",)),
    ("base", 520, OP, ("Op base class",)),
    ("plan", 800, PLAN, ("_SignaturePlan",)),
    ("cb", 1010, PLAN, ("_CompileBoundary",)),
    ("cop", 1200, PLAN, ("custom op",)),
    ("child", 1380, OP, ("sub-op",)),
    ("kern", 1600, KERNEL, ("kernel implementation", "class · entry")),
    ("tk", 1860, KERNEL, ("target's kernel",)),
]
ZH = {
    "caller": ("调用方",), "sub": ("op 子类",), "base": ("Op 基类",),
    "plan": ("_SignaturePlan",), "cb": ("_CompileBoundary",), "cop": ("custom op",),
    "child": ("子 op",), "kern": ("kernel 实现类 · entry",), "tk": ("target 的 kernel",),
}


class Seq:
    """Places messages down the page, and the frames that group them."""

    def __init__(self, d):
        self.d = d
        self.x = {key: x for key, x, _, _ in COLS}
        self.y = TOP + HEAD_H + 26
        self.frames: list[str] = []
        self.stack: list[dict] = []

    # --- messages -------------------------------------------------------

    def msg(self, a, b, lines=(), *, dashed=False):
        lines = [ln for ln in lines if ln]
        x1, x2 = self.x[a], self.x[b]
        self.y += ROW * len(lines)
        for i, ln in enumerate(lines):
            self.d.text(min(x1, x2) + 10, self.y - ROW * (len(lines) - i) + 4, ln,
                        size=13, fill=SUB)
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.d.parts.append(
            f'<path d="M{x1:.1f},{self.y + 8:.1f} L{x2:.1f},{self.y + 8:.1f}" '
            f'stroke="{LINE}" stroke-width="1.3"{dash} marker-end="url(#arrow)"/>'
        )
        self.y += MSG_GAP + 8

    def self_msg(self, a, lines):
        """A message an object sends itself: a small loop, text to its right."""
        lines = [ln for ln in lines if ln]
        x = self.x[a]
        top = self.y + 4
        bottom = top + max(18, ROW * len(lines) - 4)
        self.d.parts.append(
            f'<path d="M{x:.1f},{top:.1f} L{x + SELF_W:.1f},{top:.1f} '
            f'L{x + SELF_W:.1f},{bottom:.1f} L{x + 2:.1f},{bottom:.1f}" fill="none" '
            f'stroke="{LINE}" stroke-width="1.3" marker-end="url(#arrow)"/>'
        )
        for i, ln in enumerate(lines):
            tx = x + SELF_W + 10
            # The mask hides the lifelines the text crosses. text_width is an upper
            # bound, so it is taken in a little; a few pixels of dotted line showing
            # beats a white bar stretching past the words on a frame's grey.
            w = text_width(ln, 13) * 0.92
            self.d.parts.append(
                f'<rect x="{tx - 3:.1f}" y="{top + ROW * i - 9:.1f}" width="{w + 6:.1f}" '
                f'height="17" fill="#FFFFFF" fill-opacity="0.92"/>'
            )
            self.d.text(tx, top + ROW * i + 4, ln, size=13, fill=SUB)
        self.y = max(bottom, top + ROW * len(lines)) + MSG_GAP

    def note(self, a, lines):
        """A note pinned beside a participant."""
        x = self.x[a] + 16
        w = max(text_width(ln, 12) for ln in lines) + 20
        h = ROW * len(lines) + 12
        self.d.parts.append(
            f'<path d="M{x:.1f},{self.y:.1f} h{w - 10:.1f} l10,10 v{h - 10:.1f} '
            f'H{x:.1f} Z" fill="#FFFDF2" stroke="#D9C68A" stroke-width="1.1"/>'
        )
        for i, ln in enumerate(lines):
            self.d.text(x + 10, self.y + 17 + ROW * i, ln, size=12, fill=SUB)
        self.y += h + MSG_GAP

    def divider(self, label):
        self.y += 14
        w = text_width(label, 16, bold=True) + 40
        x = (WIDTH - w) / 2
        self.d.parts.append(
            f'<line x1="30" y1="{self.y + 12:.1f}" x2="{WIDTH - 30}" '
            f'y2="{self.y + 12:.1f}" stroke="{LINE}" stroke-width="1.2"/>'
            f'<rect x="{x:.1f}" y="{self.y:.1f}" width="{w:.1f}" height="26" rx="4" '
            f'fill="#CBD5E6" stroke="{LINE}" stroke-width="1.2"/>'
        )
        self.d.text(WIDTH / 2, self.y + 18, label, size=15, weight="bold",
                    fill=TITLE_INK, anchor="middle")
        self.y += 26 + 20

    # --- frames ---------------------------------------------------------

    def open(self, kind, label, left=None, right=None):
        self.y += 6
        self.stack.append({"kind": kind, "label": label, "top": self.y,
                           "left": left, "right": right, "else_ys": []})
        self.y += 24

    def alt_else(self, label):
        f = self.stack[-1]
        self.y += 6
        f["else_ys"].append((self.y, label))
        self.y += 22

    def close(self):
        f = self.stack.pop()
        self.y += FRAME_PAD
        x1 = self.x.get(f["left"], 0) - 40 if f["left"] else 40
        x2 = self.x.get(f["right"], 0) + 40 if f["right"] else WIDTH - 40
        top, bottom = f["top"], self.y
        tab_w = text_width(f["label"], 12) + text_width(f["kind"], 12, True) + 30
        parts = [
            f'<rect x="{x1:.1f}" y="{top:.1f}" width="{x2 - x1:.1f}" '
            f'height="{bottom - top:.1f}" rx="3" fill="#F1F5F9" fill-opacity="0.55" '
            f'stroke="#94A3B8" stroke-width="1.1"/>',
            f'<path d="M{x1:.1f},{top:.1f} h{tab_w:.1f} l8,16 v2 H{x1:.1f} Z" '
            f'fill="#E2E8F0" stroke="#94A3B8" stroke-width="1.1"/>',
            f'<text x="{x1 + 9:.1f}" y="{top + 14:.1f}" font-size="12" '
            f'font-weight="bold" fill="{TITLE_INK}">{esc(f["kind"])}</text>',
            f'<text x="{x1 + 13 + text_width(f["kind"], 12, True):.1f}" '
            f'y="{top + 14:.1f}" font-size="12" fill="{SUB}">{esc(f["label"])}</text>',
        ]
        for ey, elabel in f["else_ys"]:
            parts.append(
                f'<line x1="{x1:.1f}" y1="{ey:.1f}" x2="{x2:.1f}" y2="{ey:.1f}" '
                f'stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="5,4"/>'
                f'<text x="{x1 + 9:.1f}" y="{ey + 16:.1f}" font-size="12" '
                f'fill="{SUB}">[{esc(elabel)}]</text>'
            )
        self.frames.extend(parts)
        self.y += 6


def body(s, d):
    L = d.L
    s.divider(L("1. 类定义：每个 op 类一次", "1. Class definition: once per op class"))
    s.msg("caller", "sub", [L("导入模块，执行类语句",
                              "import the module, run the class statement")])
    s.msg("sub", "base", ["Op.__init_subclass__"])
    s.open("opt", L("类有 manifest 条目", "the class has a manifest entry"),
           right="cop")
    s.msg("base", "plan", [L("取同类实例共享的 _signature",
                             "take the _signature every instance of the class shares")])
    s.self_msg("base", [
        L("安装生成的签名检查与输出 shape 推导；",
          "install the generated signature checks and output-shape inference;"),
        L("条目有 roofline 时安装 eval_roofline",
          "install eval_roofline when the entry has a roofline"),
    ])
    s.open("opt", L("条目没有 composition", "the entry has no composition"), right="cop")
    s.msg("base", "cb", [L("安装编译边界", "install the compile boundary")])
    s.msg("cb", "cop", [L("每个 effect 分支注册一个 custom op",
                          "register a custom op per effect branch")])
    s.msg("cb", "base", [L("生成 _call_boundary，设置 compile_op_names",
                           "generate _call_boundary, set compile_op_names")])
    s.close()
    s.close()
    s.self_msg("base", [L("记下 target 的 builder 被调用时传的 manifest 参数名",
                          "record the manifest param names a target's builder is "
                          "called with")])

    s.divider(L("2. 构造：每个 op 实例一次", "2. Construction: once per op instance"))
    s.msg("caller", "sub", ["op = RMSNormFwdOp(...)"])
    s.self_msg("sub", [L("确定 manifest 参数的取值", "settle the manifest params' values")])
    s.msg("sub", "base", ["super().__init__(target=target)"])
    s.self_msg("base", [L("保存 target", "store target")])
    s.self_msg("base", [L("第 1 步　加载 backend 注册表",
                          "step 1: load the backend registry")])
    s.msg("base", "plan", [L("第 2 步　按 manifest 检查参数取值",
                             "step 2: check the param values against the manifest")])
    s.msg("plan", "base", ["_construction_indices"], dashed=True)
    s.self_msg("base", [
        L("第 3 步　安装实现表 _layers（每个 kernel 来源一层），检查契约；",
          "step 3: install the implementation table _layers, one layer per kernel "
          "source, and check the contracts;"),
        L("建立两个 entry 缓存", "build the two entry caches"),
    ])
    s.self_msg("base", [L("第 4 步　登记实例，取得 _instance_key",
                          "step 4: register the instance, get _instance_key")])
    s.self_msg("base", [L("第 5 步　建立绑定组与运行组其余的空字段",
                          "step 5: build the remaining empty fields of the binding "
                          "and running groups")])
    s.msg("base", "sub", [], dashed=True)
    s.self_msg("sub", [L("建立派生属性", "build derived attributes")])
    s.open("opt", L("组合 op", "composite op"), right="child")
    s.msg("sub", "base", ["delegate_for(stage, identity, ...)"])
    s.open("opt", L("这个 (stage, identity) 还没持有",
                    "this (stage, identity) is not held yet"), right="child")
    s.msg("base", "child", [
        L("没有 given 时构造子 op，并传入 target；",
          "without given, build the sub-op, passing target;"),
        L("调优模式下对新持有的子 op 调用 request_tune()",
          "in tuned mode, call request_tune() on the newly held sub-op"),
    ])
    s.close()
    s.msg("base", "sub", [L("持有的子 op；given 按传入原样持有",
                            "the held sub-op; given is held as passed")], dashed=True)
    s.close()
    s.msg("sub", "caller", [L("op 实例；未选择、也未构造 kernel",
                              "the op instance; no kernel selected or built")],
          dashed=True)

    s.divider(L("3. 调用：普通张量上的每一次 eager 调用",
                "3. Call: every eager call on ordinary tensors"))
    s.msg("caller", "base", [L("y = op(x, weight)，即 Op.__call__",
                               "y = op(x, weight), that is Op.__call__")])
    s.open("alt", L("有编译边界（compile_op_names 非空）",
                    "compile boundary (compile_op_names non-empty)"), right="cop")
    s.msg("base", "cop", [L("生成的 _call_boundary(...)", "the generated _call_boundary(...)")])
    s.msg("cop", "base", [
        L("按 _instance_key 找回实例，", "look the instance up by _instance_key,"),
        L("_execute(inputs, writes)", "_execute(inputs, writes)"),
    ])
    s.alt_else(L("没有编译边界", "no compile boundary"))
    s.self_msg("base", [
        L("按 forward 的签名拆分参数，", "split the arguments by forward's signature,"),
        L("_execute(inputs, writes)", "_execute(inputs, writes)"),
    ])
    s.close()
    s.self_msg("base", [L("第 1 步　开始本次调用：压入调用栈",
                          "step 1: begin the call: push the call stack")])
    s.msg("base", "plan", [L("第 2 步　检查签名", "step 2: check the signature")])
    s.msg("plan", "base", ["SignatureCall"], dashed=True)
    s.open("alt", L("第 3 步　至少写一个输出，且每个被写的张量都没有元素",
                    "step 3: at least one write, and every write holds no elements"))
    s.self_msg("base", [L("第 5 步　按签名构造结果",
                          "step 5: build the result from the signature")])
    s.alt_else(L("需要运行一个实现", "an implementation has to run"))
    s.open("opt", L("第 4 步　实例还没有 target",
                    "step 4: the instance has no target yet"))
    s.self_msg("base", [
        L("_bind_target：构造参数 → 进程默认 target → 由调用设备探测",
          "_bind_target: constructor argument → process default target → detect "
          "from the call device"),
    ])
    s.open("break", L("选中的 target 不是 BUILTIN，没有为该 op 注册 builder，"
                      "而该 op 声明了自己的 kernel",
                      "the selected target is not BUILTIN, registers no builder for "
                      "the op, and the op declares kernels of its own"))
    s.self_msg("base", [
        L("抛出 OpNotAvailableError；", "raise OpNotAvailableError;"),
        L("弹出调用栈，_reset_binding 撤销刚选中的 target",
          "pop the call stack, _reset_binding undoes the target selected now"),
    ])
    s.msg("base", "caller", [L("向上抛出 OpNotAvailableError；第 5、6 步不执行",
                               "re-raise OpNotAvailableError; steps 5 and 6 do not run")],
          dashed=True)
    s.close()
    s.close()
    s.open("alt", L("第 5 步　选中的 target 为该 op 注册了 builder",
                    "step 5: the selected target registered a builder for the op"))
    s.self_msg("base", [
        L("按设备与各输入的 dtype、shape 查缓存；",
          "look up the cache by device and each input's dtype and shape;"),
        L("缺席的可选输入以 None 占位", "an absent optional input holds its slot as None"),
    ])
    s.open("opt", L("缓存未命中", "cache miss"))
    s.msg("base", "tk", [L("调用 target 的 builder 构造 kernel",
                           "call the target's builder to build the kernel")])
    s.close()
    s.msg("base", "tk", ["kernel(tensors)"])
    s.msg("tk", "base", [L("结果", "result")], dashed=True)
    s.alt_else(L("第 5 步　没有 target builder", "step 5: no target builder"))
    s.msg("base", "sub", ["forward(...)"])
    s.note("sub", [
        L("下面两块按 forward 的写法出现：", "the two blocks below appear as the body is"),
        L("都可缺席，顺序也可互换", "written: either may be absent, in either order"),
    ])
    s.open("opt", L("op 声明了自己的 kernel", "the op declares kernels of its own"),
           right="kern")
    s.msg("sub", "base", ["kernel_for(interface, call)"])
    s.open("opt", L("(interface, call) 未命中缓存", "cache miss on (interface, call)"),
           right="kern")
    s.self_msg("base", [L("选择实现", "select the implementation")])
    s.msg("base", "kern", [L("实现类.entry_for(call)", "implementation class.entry_for(call)")])
    s.msg("kern", "base", [L("identity 与构造函数", "identity and builder")], dashed=True)
    s.self_msg("base", [
        L("按 (实现类, identity) 查已构造的 entry；", "look up built entries by "
          "(implementation class, identity);"),
        L("未命中则运行构造函数", "run the builder on a miss"),
    ])
    s.close()
    s.msg("base", "sub", ["entry"], dashed=True)
    s.msg("sub", "kern", ["entry(tensors)"])
    s.msg("kern", "sub", [L("结果", "result")], dashed=True)
    s.close()
    s.open("opt", L("组合 op", "composite op"), right="child")
    s.msg("sub", "base", ["delegate_for(stage, identity, ...)"])
    s.open("opt", L("这个 (stage, identity) 还没持有",
                    "this (stage, identity) is not held yet"), right="child")
    s.msg("base", "child", [
        L("没有 given 时构造子 op，并传入 target；",
          "without given, build the sub-op, passing target;"),
        L("调优模式下对新持有的子 op 调用 request_tune()",
          "in tuned mode, call request_tune() on the newly held sub-op"),
    ])
    s.close()
    s.msg("base", "sub", [L("持有的子 op；given 按传入原样持有",
                            "the held sub-op; given is held as passed")], dashed=True)
    s.msg("sub", "child", [L("子 op(...)，同样走完这七步",
                             "sub-op(...), completing through the same seven steps")])
    s.msg("child", "base", [L("子 op 完成时上报自己的调用记录",
                              "the sub-op reports its call record on completion")])
    s.msg("child", "sub", [L("结果", "result")], dashed=True)
    s.close()
    s.msg("sub", "base", [L("结果", "result")], dashed=True)
    s.close()
    s.close()
    s.msg("base", "plan", [L("第 6 步　按签名检查返回值",
                             "step 6: check the return value against the signature")])

    s.divider(L("4. 结束：每一次调用", "4. End: every call"))
    s.open("alt", L("成功", "success"), right="child")
    s.self_msg("base", [
        L("第 7 步　子 op 的记录按 stage 归入 stages；弹出调用栈；",
          "step 7: sub-op records into stages, by stage; pop the call stack;"),
        L("留作 last_call；上报给外层调用",
          "keep as last_call; report to the enclosing call"),
    ])
    s.msg("base", "caller", [L("结果，沿着进入 _execute 的每一层调用返回",
                               "the result, returned through each caller that led "
                               "into _execute")], dashed=True)
    s.alt_else(L("任一步抛出 Exception", "any step raises an Exception"))
    s.self_msg("base", [
        L("弹出调用栈，丢弃本次调用的记录；last_call 不变",
          "pop the call stack, discard this call's record; last_call unchanged"),
    ])
    s.open("opt", L("target 是在本次调用第 4 步选中的",
                    "the target was selected in this call's step 4"), right="child")
    s.self_msg("base", [
        L("_reset_binding：重置绑定组，丢弃刚构造的 kernel",
          "_reset_binding: reset the binding group, drop the kernels built now"),
    ])
    s.msg("base", "child", [L("对每个持有的子 op 递归调用 _reset_binding",
                              "_reset_binding on every held sub-op, recursively")])
    s.close()
    s.msg("base", "caller", [L("向上重新抛出，逐层传播",
                               "re-raise, propagating up through each caller")],
          dashed=True)
    s.close()


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    d.title(d.L("一个 op：从类定义到一次调用结束",
                "One op from class definition to the end of a call"))
    s = Seq(d)
    body(s, d)
    height = s.y + 40

    heads = []
    for key, x, fill, label in COLS:
        lines = ZH[key] if lang == "zh" else label
        w = max(text_width(ln, 14, bold=True) for ln in lines) + 32
        hx, hy = x - w / 2, TOP
        heads.append(
            f'<line x1="{x}" y1="{hy + HEAD_H}" x2="{x}" y2="{height - 24:.0f}" '
            f'stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="4,5"/>'
            f'<rect x="{hx:.1f}" y="{hy}" width="{w:.1f}" height="{HEAD_H}" rx="4" '
            f'fill="{fill or "#FFFFFF"}" stroke="#64748B" stroke-width="1.4"/>'
        )
        for i, ln in enumerate(lines):
            ty = hy + (28 if len(lines) == 1 else 20 + 17 * i)
            heads.append(
                f'<text x="{x}" y="{ty}" font-size="14" font-weight="bold" '
                f'fill="{TITLE_INK}" text-anchor="middle">{esc(ln)}</text>'
            )
    d.parts[:0] = s.frames
    d.parts[:0] = heads
    return d.render(height)


if __name__ == "__main__":
    main(draw, sys.argv)
