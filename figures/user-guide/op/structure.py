"""Draw structure.svg: the Op class, what a subclass adds, and what it points at.

Three columns: the compile boundary, the signature plan and the call record on the left,
Op in the middle with its two subclasses above it, and one kernel's classes on the right.
Edges run in the gaps between the columns. Run it as ``structure.py <zh|en> <out.svg>``;
render.sh does both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _svg import (  # noqa: E402
    ABSTRACT,
    DATA,
    GENERATED,
    KERNEL,
    OP,
    PLAN,
    Drawing,
    Row,
    heading,
    main,
    rule,
)

WIDTH = 1240
LEFT_X, LEFT_W = 20, 330        # the generated plan and the record of a call
MID_X, MID_W = 390, 520         # Op
RIGHT_X, RIGHT_W = 960, 260     # one kernel and the interfaces it inherits
CHANNEL = 940                   # the gap the kernel's inheritance edge runs in


def op_rows(d):
    L = d.L
    return [
        heading(L("类属性（每个 op 类一份）", "Class attributes (one per op class)")),
        Row(L("kernel_types : key → 实现类（tileops 的 op 读到 kernel 包的）",
              "kernel_types : key → implementation class (the kernel package's)")),
        Row(L("interfaces : interface → 接口类", "interfaces : interface → interface class")),
        Row(L("delegate_types : stage → Op 类", "delegate_types : stage → Op class")),
        Row("injected_parameters"),
        Row("compile_op_names"),
        Row(L("_signature : _SignaturePlan（同类实例共享）",
              "_signature : _SignaturePlan (shared by the class's instances)")),

        heading(L("实例状态", "Instance state")),
        Row(L("构造", "construction"), italic=True),
        Row(L("manifest 参数", "manifest params")),
        Row("target"),
        Row(L("_layers : 每个 kernel 来源一层，一层持有",
              "_layers : one layer per kernel source, each holding")),
        Row(L("（kernel_types、preferred_over、keys_by_interface）",
              "(kernel_types, preferred_over, keys_by_interface)")),
        Row(L("_kernel_package : 安装的包，或 None",
              "_kernel_package : the package installed, or None")),
        Row("_construction_indices"),
        Row("_instance_key"),
        Row(L("绑定", "binding"), italic=True),
        Row("_target_builder"),
        Row("_serving_target"),
        Row("_entries_by_call : (interface, call) → entry"),
        Row("_built_entries : interface → entries"),
        Row(L("_target_kernels : (设备, 各输入 dtype、shape) → kernel",
              "_target_kernels : (device, each input's dtype, shape) → kernel")),
        Row(L("运行", "running"), italic=True),
        Row("_tune_requested"),
        Row("_delegates : stage → identity → Op"),
        Row("_delegate_stages"),
        Row("_effect_branches"),
        Row("_last_call : _CallRecord"),
        Row("_tune_warned"),

        heading(L("方法", "Methods")),
        Row(L("对外接口", "external interface"), italic=True),
        Row(L("__call__(*args) —— 参数即 forward 的签名",
              "__call__(*args) — the parameters are forward's")),
        Row("serving_target «property»"),
        Row("last_call «property»"),
        Row(L("eval_roofline()«生成»", "eval_roofline() «generated»"), fill=GENERATED),
        Row("request_tune()"),
        Row("kernel_config()"),
        Row("iter_kernels()"),
        Row("_entries_built(interface)"),
        Row("_held_delegates()"),
        Row(L("对内接口", "internal interface"), italic=True),
        Row("__init__(*, target=None)"),
        Row("forward(...)", fill=ABSTRACT),
        Row("kernel_for(interface, call)"),
        Row("key_for(interface, call)"),
        Row("delegate_for(stage, identity, given=None, /, **params)"),
        Row("roof_key()"),
        Row(L("内部实现", "implementation"), italic=True),
        Row(L("__init_subclass__() —— 类定义时运行，安装生成的方法",
              "__init_subclass__() — runs at class definition, installs the generated methods")),
        Row("_execute(inputs, writes)"),
        Row("_bind_target()"),
        Row("_reset_binding()"),
        Row("_get_or_build_entry(interface, call)"),
        Row("_check_signature(tensors)"),
        Row(L("_infer_output_shapes(...)«生成»", "_infer_output_shapes(...) «generated»"),
            fill=GENERATED),
    ]


def draw(lang: str) -> str:
    d = Drawing(WIDTH, lang)
    L = d.L
    d.title(L("Op 的类结构", "Op class structure"))

    # The two subclasses, above the class they inherit from.
    rms = d.class_box("rms", MID_X, 56, "RMSNormFwdOp", [
        Row(L("kernel_types : 包里的 3 个", "kernel_types : 3 from the package")),
        Row("interfaces : rms_norm"),
        rule(),
        Row("forward(x, weight=None)"),
    ], w=240)
    moe = d.class_box("moe", MID_X + 280, 56, "FusedMoEExpertsFwdOp", [
        Row(L("delegate_types : 5 个 stage", "delegate_types : 5 stages")),
        rule(),
        Row("forward(hidden_states, ...)"),
    ], w=240)
    grouped = d.class_box("grouped", MID_X + 280, 200, "MoEGroupedGEMMFwdOp", [
        Row(L("«Op 子类»", "«Op subclass»"), italic=True),
        Row("forward(...)"),
    ], w=240, title_size=13)

    op = d.class_box("op", MID_X, 300, "Op", op_rows(d), fill=OP, w=MID_W)

    # What the class definition generated, and the record one call leaves.
    boundary = d.class_box("boundary", LEFT_X, 310, "_CompileBoundary", [
        Row("plan : _SignaturePlan"),
        Row(L("branches : effect 分支 → custom op", "branches : effect branch → custom op")),
        rule(),
        Row("call(op, inputs, writes, execution)"),
        Row(L("build_call_boundary(cls) : 子类的 _call_boundary()",
              "build_call_boundary(cls) : the subclass's _call_boundary()")),
    ], fill=PLAN, w=LEFT_W)
    plan = d.class_box("plan", LEFT_X, 490, "_SignaturePlan", [
        Row("sig"), Row("constructions"), Row("checks"), Row("shapes"),
        Row("effects"), Row("roofs"),
        rule(),
        Row("check_construction(op) : indices"),
        Row("check(op, tensors) : SignatureCall"),
        Row("output_shapes(op, shapes, dtypes)"),
        Row("effect_branch(op, present)"),
        Row("eval_roofline(call)"),
    ], fill=PLAN, w=LEFT_W)
    call = d.class_box("call", LEFT_X, 810, "SignatureCall", [
        Row("indices"), Row("branch_key"), Row("device"), Row("tensors"),
        Row("traffic"), Row("written"), Row("has_out"), Row("metadata"),
        Row("stages : stage → SignatureCall*"),
        rule(),
        Row("metadata_values(name)"),
    ], fill=DATA, w=LEFT_W, stereotype="dataclass, frozen")

    # One kernel, bottom to top: the classes it inherits, and the entry built from it.
    kernel = d.class_box("kernel", RIGHT_X, 56, "Kernel", [
        Row("devices"), Row("supported_archs"), Row("general"), Row("preferred_over"),
        rule(),
        Row("refusal(call) [classmethod]"),
        Row("entry_for(call) [classmethod]"),
        Row("forward(...)", fill=ABSTRACT),
    ], fill=KERNEL, w=RIGHT_W)
    iface = d.class_box("iface", RIGHT_X, 300, "KernelInterface", [
        Row("request : CallSpec"),
        rule(),
        Row("forward(...)", fill=ABSTRACT),
    ], fill=KERNEL, w=RIGHT_W)
    rmsiface = d.class_box("rmsiface", RIGHT_X, 430, "RMSNormFwdInterface", [
        Row("request = LayerNormCall"),
        rule(),
        Row("forward(x, weight)", fill=ABSTRACT),
    ], fill=KERNEL, w=RIGHT_W)
    onchip = d.class_box("onchip", RIGHT_X, 570, "RMSNormOnChipKernel", [
        Row("supported_archs = [90]"),
        Row("preferred_over = {rms_norm_streaming}"),
        rule(),
        Row("refusal(call) [classmethod]"),
    ], fill=KERNEL, w=RIGHT_W)
    entry = d.class_box("entry", RIGHT_X, 760, "entry", [
        Row(L("运行时对象，缓存未命中时由实现类",
              "A runtime object, built on a cache miss by")),
        Row(L("entry_for 返回的构造函数构造：",
              "the builder the implementation's entry_for")),
        Row(L("一个 kernel，或多个 kernel 的组合。",
              "returns: one kernel, or several together.")),
        Row(L("本例即一个 RMSNormOnChipKernel 实例",
              "Here, one RMSNormOnChipKernel instance")),
    ], fill=KERNEL, w=RIGHT_W)

    # The subclasses inherit Op; one holds two of another op.
    d.edge([(rms.x + 120, rms.y2), (rms.x + 120, op.y)], kind="inherit")
    # Below the third subclass, which the lane runs past.
    lane, turn = MID_X + 258, grouped.y2 + 9
    d.edge([(moe.x, moe.y + 44), (lane, moe.y + 44), (lane, turn),
            (op.x + 400, turn), (op.x + 400, op.y)], kind="inherit")
    d.edge([(moe.x + 120, moe.y2), (moe.x + 120, grouped.y)], kind="hold",
           label="2", dx=8, dy=-8)

    # Op against what the class definition generated for it.
    d.edge([(op.x, 360), (boundary.x2, 360)], kind="depend")
    d.edge([(op.x, 620), (plan.x2, 620)], label="0..1", dx=0, dy=-8, anchor="middle")
    d.edge([(op.x, 920), (call.x2, 920)], label="last_call", dx=0, dy=-8, anchor="middle")
    d.edge([(boundary.x + 110, boundary.y2), (boundary.x + 110, plan.y)])
    d.edge([(plan.x + 230, plan.y2), (plan.x + 230, call.y)], kind="depend")

    # Op, the kernel its table selects, and the entry it caches.
    d.edge([(op.x2, 640), (onchip.x, 640)], label=L("实现表[key]", "table[key]"),
           dx=0, dy=-8, anchor="middle")
    d.edge([(op.x2, 830), (entry.x, 830)], kind="hold", label="0..*",
           dx=0, dy=-8, anchor="middle")
    d.edge([(onchip.x, 600), (CHANNEL, 600), (CHANNEL, 160), (kernel.x, 160)],
           kind="inherit")
    d.edge([(onchip.x + 130, onchip.y), (onchip.x + 130, rmsiface.y2)], kind="inherit")
    d.edge([(rmsiface.x + 65, rmsiface.y), (rmsiface.x + 65, iface.y2)], kind="inherit")
    d.edge([(onchip.x + 65, onchip.y2), (onchip.x + 65, entry.y)], kind="depend")

    return d.render(op.y2 + 40)


if __name__ == "__main__":
    main(draw, sys.argv)
