"""Draw lifecycle.svg: one op from class definition to the end of a call.

A sequence figure drawn with the primitives in _svg.py. Run it as
``lifecycle.py <zh|en> <out.svg>``; render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import KERNEL, OP, PLAN, Drawing, Seq, main  # noqa: E402

WIDTH = 1960

COLS = [
    # key, x, fill, label lines; the Chinese labels are beside them
    ("caller", 70, None, ("Caller",), ("调用方",)),
    ("sub", 250, OP, ("op subclass",), ("op 子类",)),
    ("base", 520, OP, ("Op base class",), ("Op 基类",)),
    ("plan", 800, PLAN, ("_SignaturePlan",), ("_SignaturePlan",)),
    ("cb", 1010, PLAN, ("_CompileBoundary",), ("_CompileBoundary",)),
    ("cop", 1200, PLAN, ("custom op",), ("custom op",)),
    ("child", 1380, OP, ("sub-op",), ("子 op",)),
    ("kern", 1600, KERNEL, ("kernel implementation", "class · entry"),
     ("kernel 实现类 · entry",)),
    ("tk", 1860, KERNEL, ("target's kernel",), ("target 的 kernel",)),
]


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
    cols = [(k, x, fill, zh if lang == "zh" else en) for k, x, fill, en, zh in COLS]
    s = Seq(d, cols)
    body(s, d)
    return s.finish()


if __name__ == "__main__":
    main(draw, sys.argv)
