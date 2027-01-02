# 调用与校验

一次调用分为构造与调用两个阶段，两个阶段的检查都由签名生成。validator 在 CI 中对签名做静态检查，确保每个 spec 都能生成这些检查。本页说明调用过程中执行的检查、kernel 的选择规则、validator 的检查项，以及 `shape_rules` 中不被接受的写法。

## 1. 一次调用的两个阶段 {#call}

在**构造**阶段，op 按 `type` 检查参数的取值（包括 dtype 参数是否在允许的集合内），并检查 ADT 的 `invariant`。以下各量在构造时确定：

- `Bool`、枚举与 ADT 参数的值；
- `Maybe` 参数是否给出；
- 由参数与 ADT 字段可以算出的 `let`。

以下各量每次调用时才知道：调用期实参、每个实参持有的成员，以及由它们的张量求得的 index。

在**调用**阶段，`forward` 外层由签名生成的检查按以下顺序执行：

1. 确定每个调用期实参持有的成员；
2. 检查定义域限制；
3. 选择 type family 的分支；
4. 推断 index，并检查其余的 refinement；
5. 检查输出缓冲，并检查被写入的张量自身没有重叠，也不与其他调用张量重叠，`overlaps` 中列出的输入除外；
6. op 以 `validate_inputs=True` 构造时，检查 metadata 张量的内容（[扩展写法 7](extensions.md#generators)）；
7. 执行实现；
8. 检查输出的数量、形状、dtype、设备与内存布局。

任何一项检查失败时，op 都会报错，并指出未满足的那条声明。

op 保存签名检查的结论，之后只有张量内容与标量取值不同的调用重用这些结论。内容检查、张量之间的重叠检查与输出检查每次调用都执行，读取调用期标量取值的 refinement 也每次调用都执行。

如果一次调用写入的所有张量都不含元素，则不执行任何实现，op 返回形状与 dtype 经过检查的空输出。

## 2. kernel 的选择 {#selection}

op 在 `interfaces` 中声明它调用 kernel 的位置，每个位置对应一个 kernel 接口；一个 kernel 接口的实现，是继承它的 kernel 类。对于一次 kernel 调用，Op 基类按以下顺序选出唯一一个实现：

1. 可用性：实现的 `devices` 与 `supported_archs`；
2. 适用性：实现的 `refusal`；
3. 优先级：实现的 `general` 与 `preferred_over`。

签名只声明算法本身的要求，每个实现的限制写在实现自己的声明中。

选择规则、新增 kernel 的写法与 backend 的接入方式，见 [op 如何选择 kernel](../dispatch/index.md)。

## 3. type inference {#inference}

构造阶段先确定由参数选出的 type family 分支与由参数可以算出的 `let`，调用阶段再从实际传入的调用期张量求出其余的 index。求解的顺序由 validator 预先确定，与声明的书写顺序无关。

**表 1** 输入轴的 unification 规则

| No. | 轴的写法 | unification |
| --- | --- | --- |
| 1 | `M`，且 `M` 未知 | `M :=` 实际轴长 |
| 2 | `a * M + e`，其中 `a` 是已知的正整数常量，`e` 已知，`M` 是唯一的未知量 | `M := (实际轴长 - e) / a`，并检查能否整除、结果是否非负 |
| 3 | `*S`，其中 `S` 是该形状中唯一未知的部分，其余轴的个数已知 | `S :=` 对应的若干轴组成的元组 |
| 4 | `dtype` 为未知的 `DType` index `T` | `T :=` 实际 dtype |
| 5 | 其他写法 | 只检查等式是否成立 |

**表 2** 由声明求得的 index

| No. | spec | 声明 | 求得的 index |
| --- | --- | --- | --- |
| 1 | SiLUAndMul | `input: "[M, 2 * N]"` | `N`，同时检查轴长为偶数 |
| 2 | GQA varlen | `cu_seqlens_q: "[B + 1]"` | `B` |
| 3 | GemmW4A16 | `activation: "[M, K]"`、`packed_weight: "[N, K // 2]"` | `K` 由 `activation` 求得，`packed_weight` 的 `K // 2` 只用于检查 |

- 在某个分支上被用到的每个 `Dim`、`Shape`、`DType` index，都必须能由输入求得，或由参数给出。只出现在输出中的 index 必须是参数或 `let`。
- 如果某个 index 无法求得，或者有多个解，validator 会拒绝这个 spec。
- 如果轴长与逻辑维度之间不是 affine 关系，可以用一个名字表示物理轴，再用 `let` 计算逻辑维度。

## 4. 调用设备 {#device}

调用设备按下图确定。workload 实例化时，张量也按同样的规则放置。

<div class="diagram-scroll" markdown>
![调用设备](img/device.svg){ style="--drawing-width: 50rem" }
</div>

**图 1** 调用设备的确定方式。workload 实例化按同一规则放置张量。

- 声明了 `device: cpu` 的张量始终位于 CPU，不参与调用设备的判定。张量序列的每个元素都参与判定。
- 没有任何参与判定的张量时（例如只传了空的张量序列），调用被拒绝。每个 op 都有一个未声明 `device: cpu` 的必填张量输入，因此合法的调用总有这样的张量。
- `out` 与各输出都位于调用设备上。

## 5. torch.compile 与 SymInt {#symint}

在 `torch.compile` 下，生成的检查在 SymInt 上求值，此时各 discriminant 已经是确定的 Python 值。

spec 没有 `composition` 的 op 类自动获得编译边界，必须通过冷启动的 `fullgraph=True` 编译，因此其所有表达式都必须能在 SymInt 上求值。

调用方在 `torch.compile` 下需要遵守的约定见[接入 torch.compile](../../torch-compile.md)。

## 6. validator 的检查项 {#validator}

[`scripts/validate_manifest.py`](https://github.com/tile-ai/TileOPs/blob/main/scripts/validate_manifest.py) 按 discriminant 的取值检查每个 spec，例如 type family 的 `match`、每个实参的 `member`、`nullable` 与 `mutated`。被定义域限制排除的组合不需要构成有效的调用。

在每一种取值组合上，validator 检查以下各项：

1. 每个名字的类别与其 kind 相符，每个参数的 `type` 与其各使用位置所要求的 kind 相容。
2. type family 的 `cases` 在接受的取值上既无遗漏也无重叠，type family 之间的引用无环。
3. 每个 index 都能求得（见[第 3 节](#inference)）。
4. `let` 之间的依赖无环。
5. 每个表达式都属于表达式语言，用到的 primitive 都是内建的，调用期标量的取值只在 refinement 与 `let` 中读取。
6. 在每条 workload 行上，generator 的结果都能与声明做 unification，`requires` 都成立。
7. 每条 workload 行都能实例化。
8. 在每个 effect 分支上，operator schema、别名关系与 roofline 的读写计数一致。

对于 `implemented` 的 op，validator 还检查代码与 spec 是否一致，包括 `__init__` 与 `params`、`forward` 与调用期输入、`composition` 与类的 `delegate_types` 和 `kernel_types`，以及 `compile_op_names` 中的 operator。`spec-only` 的 op 跳过这些依赖代码的检查。

CI 对整份 manifest 运行 validator。在 TileOPs 之外定义的 op 用类属性 `spec` 给出条目，定义类时即检查该条目。

## 7. 不被接受的写法 {#rejected}

`shape_rules` 中只写 refinement。兼做形状声明、名字定义，或判断存在与类型的写法不被接受；规则通过 `present(...)` 或 `member(...)` 读取实参持有的成员：

**表 3** 不被接受的写法及对应的改写

| No. | 不被接受的写法 | 例子 | 改写为 |
| --- | --- | --- | --- |
| 1 | 读取张量的 `shape` | `x.shape == (B, S, H, D)` | 在张量上声明形状：`x: {shape: "[B, S, H, D]"}` |
| 2 | 用等式表示两个张量形状相同 | `output.shape == input.shape` | 两个张量使用同一个形状项，例如 `[*S]` |
| 3 | 用等式定义新名字 | `C_in_g == C_in // groups` | `let: {C_in_g: "C_in // groups"}` |
| 4 | 对张量使用 `x is None` | `bias is None or ...` | `not present(bias) or ...` |
| 5 | 对值使用 `v is None` | `max_seqlen is None` | `not present(max_seqlen)` |
| 6 | `isinstance` | `s[0] if isinstance(s, tuple) else s` | `per_axis(s, 0, 2)` |
| 7 | 集合推导式 | `len({d % n for d in dim}) == len(dim)` | `unique_axes(dim, n)` |
| 8 | 对实参使用 `isinstance` | `isinstance(min, torch.Tensor)` | `member(min) == 'Tensor'` |
