# 组合 op

组合 op 通过子 op 完成计算，不构造或只部分构造自己的 kernel。本页说明：

- `Op` 基类如何声明和持有子 op；
- 子 op 的调用如何归入父调用；
- 子 op 在何时构造。

## 1. 声明与持有 {#declare}

`FusedMoEExpertsFwdOp` 通过子 op 运行路由专家：前后两个 permute、两个 grouped GEMM，以及路由数少时使用的 indexed 流水线。

```python
_TIGHT = ContiguousLayoutSpec.tight_physical_psum()


class FusedMoEExpertsFwdOp(Op):
    delegate_types: ClassVar[Mapping[str, type[Op]]] = {
        "pre_permute": MoEPrePermuteWithScalesFwdOp,
        "gate_up": MoEGroupedGEMMFwdOp,
        "down": MoEGroupedGEMMFwdOp,
        "post_permute": MoEPostPermuteFwdOp,
        "indexed_small_route": IndexedExpertMLPFwdOp,
    }

    def __init__(
        self,
        routed_scaling_factor: float = 1.0,
        *,
        activation: str = "silu_and_mul",
        target: Target = None,
    ):
        self.routed_scaling_factor = routed_scaling_factor
        self.activation = activation
        super().__init__(target=target)
        # Build the sub-ops now: a traced forward cannot build one on a miss.
        self._gate_up()
        self._down()
        self._post_permute()
        self._indexed_mlp()

    def _gate_up(self) -> Op:
        return self.delegate_for("gate_up", None, layout=_TIGHT, activation=self.activation)

    def _down(self) -> Op:
        return self.delegate_for("down", None, layout=_TIGHT)

    def _post_permute(self) -> Op:
        epilogue = RoutingEpilogueSpec(routed_scaling_factor=self.routed_scaling_factor)
        return self.delegate_for("post_permute", None, layout=_TIGHT, epilogue=epilogue)

    def _indexed_mlp(self) -> Op | None:
        if self.activation != "silu_and_mul":
            return None
        return self.delegate_for(
            "indexed_small_route", None, routed_scaling_factor=self.routed_scaling_factor
        )
```

示例省略了 docstring、`contraction_dtype_from`、`roofline_data_terms` 与 `forward`，完整代码见 [`src/tileops/_ops/moe/routed_expert/fused_routed_expert.py`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_ops/moe/routed_expert/fused_routed_expert.py)。构造函数不构造 `pre_permute`：`forward` 按专家数各持有一个，见[§ 3](#when)。子 op 遵循与 kernel 相同的规则：先在类上声明，再经基类的方法取得。

- **声明。** `delegate_types` 按 **stage** 名映射组合 op 可能持有的子 op 类；validator 检查它与 manifest 条目的 composition 一致。
    - 映射的顺序就是 stage 的顺序，与 manifest 的 composition 一致。
    - 组合关系因此是类的事实，在任何调用之前就能检查。
- **持有。** `delegate_for(stage, identity, given=None, /, **params)` 是持有子 op 的唯一方式。
    - 同一个 `(stage, identity)` 只构造一次。
    - `identity` 包含所有会改变子 op 构造结果的参数，与 kernel 侧 `entry_for` 返回的 identity 同义。
    - 子 op 的参数来自组合 op 的参数时，`identity` 取 `None`。这时子 op 按组合 op 的特化持有：参数改变时构造新的子 op，参数改回之前的值时重用为它构造的子 op。
    - `forward` 再次经 `delegate_for` 取得子 op，不经属性取得，从而拿到与当前参数对应的子 op。
- **继承执行策略。**
    - 基类构造的子 op 继承组合 op 的 `target`。
    - 调用方注入的子 op 通过 `given` 传入，按原样持有，保持自己的 `target`。
    - 组合 op 处于调优模式时，基类对新持有的子 op 调用 `request_tune()`，构造的与注入的都是如此。
- **一个实例只登记一次。**
    - 同一个 `(stage, identity)` 的重复调用，返回已持有的实例。
    - 把已经持有的实例用另一个 `(stage, identity)` 再次登记，`delegate_for` 报错。
- **派生的枚举。** `_held_delegates()`、`iter_kernels()` 和 `request_tune()` 从 `delegate_for` 持有的子 op 派生，组合 op 不覆盖它们。

## 2. 子 op 的调用归入 stage {#stages}

子 op 的调用完成时：

1. 子 op 把记录报告给调用栈上的父调用，即[构造与调用 § 一次调用的七步](lifecycle.md#serve)的第 7 步；
1. 父调用按 `delegate_for` 登记的 stage，把它归入自己记录的 `stages`。

完成调用的子 op 未经 `delegate_for` 持有时，基类报错，父调用失败。因此：

- `stages` 要么完整，要么调用失败；
- 依赖 `stages` 的 roofline 不会静默算错。

## 3. 子 op 的构造时机 {#when}

**表 1** 子 op 的构造时机

| No. | 子 op 的构造参数 | 在哪里调用 `delegate_for` | 编译 |
| --- | --- | --- | --- |
| 1 | 构造时已确定 | 构造函数中，`super().__init__` 之后 | 子 op 在 trace 之前已持有 |
| 2 | 调用时才确定 | `forward` 中 | 不承诺冷启动的 `fullgraph=True` 编译 |

表 1 第二行的原因：

- 构造子 op 会运行子 op 的 `Op.__init__`，dynamo 无法 trace。
- 这样的组合 op 只在这次调用所需的子 op 都已持有之后，才能被 trace。
- 被 trace 时，组合 op 本身不是图中的节点。没有 target 的 builder、`forward` 调用子 op 且子 op 有编译边界时，子 op 的 custom op 各自是图中的节点。

`FusedMoEExpertsFwdOp` 两行都用到：

- 构造函数构造 `gate_up`、`down` 与 `post_permute`，`activation` 为 `silu_and_mul` 时还构造 `indexed_small_route`；
- `forward` 按这次调用的专家数持有 `pre_permute` 子 op，一个实例服务多个专家数。

## 4. target 与组合 op {#target}

- **选定的 target 没有为组合 op 注册 builder 时：**
    - 组合 op 不声明自己的 kernel，则运行自己的组合；
    - 组合 op 也声明自己的 kernel，则调用报 `OpNotServedError`。
- **子 op 的 target：** 基类构造的子 op 继承组合 op 的 `target`；通过 `given` 注入的子 op 保持自己的 `target`。每个子 op 各自选择服务的 target。
- **撤销：** 组合 op 的 target 选择在调用中被撤销时，基类对持有的子 op 递归撤销，见[构造与调用 § 失败与撤销](lifecycle.md#failure)。
