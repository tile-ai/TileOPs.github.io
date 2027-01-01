# 扩展写法

本页介绍只有部分 spec 才会用到的写法。每一节对应一种情况，各节可以独立阅读。大多数 spec 所需的字段见[写一个 spec](writing.md)，完整规则见 [Manifest 设计文档](../../design/manifest.md)。

## 1. 实参类型：可选输入、可空输出与可缺省参数 {#presence}

调用期输入像构造参数一样声明实参的 `type` 与 `default`。`type` 列出这个实参可以持有的成员。以 FusedMoESharedExpert 为例：

```yaml
inputs:
  correction_bias:  {type: "Tensor | None", default: null, dtype: float32, shape: "[E]"}
  shared_w_gate_up: {type: "Tensor | None", default: null, dtype: D, shape: "[2 * S, H]"}
  shared_w_down:    {type: "Tensor | None", default: null, dtype: D, shape: "[H, S]"}
outputs:
  shared_output: {dtype: D, shape: "[T, H]", nullable: "present(shared_w_gate_up)"}
  routed_output: {dtype: D, shape: "[T, H]"}
shape_rules:
- "present(shared_w_down) == present(shared_w_gate_up)"
```

**表 1** 实参类型的成员

| No. | 成员 | 接受的值 | 收窄为该成员的分支上读作 |
| --- | --- | --- | --- |
| 1 | `Tensor` | 张量 | 该声明的 `Tensor[T, s]` |
| 2 | `list[Tensor]` | 由张量组成的 list 或 tuple | 张量序列，见[第 11 节](#sequences) |
| 3 | `int` | 不是 `bool` 的 `int` | `Int`，调用期标量 |
| 4 | `float` | `float`；类型中没有 `int` 和 `Number` 成员时，也接受 `int`（`bool` 除外） | 一个值，调用期标量 |
| 5 | `Number` | `int` 或 `float` | 一个值，调用期标量 |
| 6 | `bool` | `bool` | `Bool`，调用期标量 |
| 7 | `None` | `None` | `None` |

实参类型的规则：

- `type` 默认为 `Tensor`。有 `Tensor` 或 `list[Tensor]` 成员的实参声明在 `inputs` 中，其他实参声明在 `params` 中。
- `Number` 包含 `int` 与 `float`，不与它们同时列出。
- 有 `default` 的输入可以省略。按位置传入的输入中，有 `default` 的排在没有的之后；`kw_only` 的输入排在最后，也可以是必须传入的。
- 必须传入、但可以为 `None` 的实参声明 `None` 成员，不声明 `default`，例如 `bias: {type: "Tensor | None", dtype: Wb, shape: "[N]"}`。
- `member(x)` 是 `x` 所持有成员的名字，例如 `'Tensor'`；`present(x)` 表示 `x` 不是 `None`。`member(x) == '<m>'` 把 `x` 收窄为该成员，`present(x)` 排除 `None`。
- 张量的各项声明只在实参持有张量时生效。在上例中，不传 `shared_w_gate_up` 时 `S` 没有被用到，workload 行不需要给出 `S`。

必须同时传入或同时不传的几个输入，由一条 refinement 关联起来，例如上例中的 `present(shared_w_down) == present(shared_w_gate_up)`。

可能返回 `None` 的输出使用 `nullable: "<表达式>"` 声明。在上例中，传入 `shared_w_gate_up` 时 op 返回 `shared_output`，否则该输出为 `None`。表达式只读取取值有限的 discriminant，例如 `Bool` 与枚举参数、`present(...)` 与 `member(...)`。

`int | None` 参数在 `present(v)` 成立的分支上读取，例如 `let` 中的 `R: "rotary_dim if present(rotary_dim) else D"`。

**调用期标量。** 收窄为标量成员的实参是调用期标量。RoPECosSin 的 `seqlen_offsets` 可以是所有序列共用的一个偏移，也可以是每个序列一个偏移的张量：

```yaml
inputs:
  seqlen_offsets: {type: "int | Tensor", default: 0, dtype: O, shape: "[B]"}
shape_rules:
- "member(seqlen_offsets) != 'int' or 0 <= seqlen_offsets <= P - L"
```

调用期标量的取值只在 refinement 与它们用到的 `let` 中读取，不决定形状、dtype、分支或 roofline 计数。

**workload 行。**

- `some` 列出在这条行中传入张量的、有多个成员的实参，例如 `some: [shared_w_gate_up, shared_w_down]`。
- 其他有多个成员的实参取这条行给出的标量值或 `null`，没有给出时取 `default`。例如 Clamp 的行 `{A: [4096, 4096], min: -0.5, max: 0.5, ...}` 以数值传入两个界。
- 对于 `implemented` 的 op，各条行合起来覆盖每个实参接受的所有成员。

## 2. 随参数变化的形状：type family {#type-family}

当参数决定张量的秩或轴的顺序时，形状使用 type family 描述。type family 定义在 spec 的 `signature.types` 中：

```yaml
signature:
  types:
    Mat:
      params: {t: Bool, R: Dim, C: Dim}
      match: t
      cases:
      - {when: false, is: "[R, C]"}
      - {when: true, is: "[C, R]"}
  inputs:
    a: {dtype: T, shape: "Mat[trans_a, M, K]"}   # 实参依次对应 Mat 的 t、R、C
```

- 张量的 `shape` 写作 `<Family>[实参, ...]`，实参按 `params` 的声明顺序对应。
- `match` 读取取值有限的 discriminant，即 `Bool`、枚举、ADT、`present(...)`、`member(...)`、由它们构成的布尔表达式，或由它们组成的元组。对元组做 match 时，`when` 写成列表，例如 `when: [true, false]`。
- `cases` 覆盖 spec 接受的所有取值，每个取值恰好对应一个 case。

Clamp 是按实参成员做 match 的例子。`min` 与 `max` 各自可以持有数值、张量或 `None`，只有张量形式的界参与输出形状的广播：

```yaml
types:
  ClampOut:
    params: {A: Shape, L: Shape, U: Shape, tl: Bool, tu: Bool}
    match: [tl, tu]
    cases:
    - {when: [true, true],   is: "[*broadcast(A, L, U)]"}
    - {when: [true, false],  is: "[*broadcast(A, L)]"}
    - {when: [false, true],  is: "[*broadcast(A, U)]"}
    - {when: [false, false], is: "[*A]"}
inputs:
  input: {dtype: T, shape: "[*A]"}
  min: {type: "Number | Tensor | None", default: null, dtype: T, shape: "[*L]"}
  max: {type: "Number | Tensor | None", default: null, dtype: T, shape: "[*U]"}
outputs:
  output: {dtype: T, shape: "ClampOut[A, L, U, member(min) == 'Tensor', member(max) == 'Tensor']"}
```

只读取 discriminant 的 refinement 称为**定义域限制**。被它排除的取值不需要对应的 case。以 MoEPrePermuteWithScales 为例：

```yaml
types:
  LayoutMetadata:
    params: {layout: MGroupedLayout, E: Dim, P: Dim}
    match: layout
    cases:
    - {when: {contiguous: {metadata_kind: physical_psum}}, is: "[E]"}
    - {when: {contiguous: {metadata_kind: per_row}}, is: "[P]"}
shape_rules:
- "layout.kind == 'contiguous'"
```

这条限制排除了 masked layout，因此两个 case 已经覆盖 MoEPrePermuteWithScales 接受的所有取值。Clamp 要求至少传入一个界的 `present(min) or present(max)` 也是定义域限制。

## 3. 带字段的参数：ADT {#adt}

当一个参数有有限的几种形态，且每种形态带有各自的字段时，参数的类型使用 ADT 描述。ADT 定义在 `spec/types.yaml` 中，供多个 spec 共用：

```yaml
adts:
  MGroupedLayout:
    sum:
      contiguous:
        python: tileops._ops.moe.contracts.ContiguousLayoutSpec
        fields:
          packing: {type: "'tight' | 'aligned'", python: tileops._ops.moe.contracts.ContiguousPacking}
          metadata_kind: {type: "'physical_psum' | 'per_row'", python: tileops._ops.moe.contracts.ContiguousMetadata}
          alignment: Dim
        invariant: "(packing == 'tight') == (alignment == 1) and alignment >= 1"
      masked:
        python: tileops._ops.moe.contracts.MaskedLayoutSpec
        fields: {max_m: Dim}
```

- 每个 constructor 对应一个 Python 类，由 `python` 指定。对象的 `kind` 属性是 constructor 名，各字段是同名属性，枚举字段的取值是属性的 `.value`。
- ADT 值写作 `{constructor: {字段: 值}}`，workload 行中也使用这种写法。
- `invariant` 是 constructor 上可选的 refinement。
- type family 可以按 constructor 匹配：`{masked: _}` 匹配任意 masked 值，`{contiguous: {metadata_kind: per_row}}` 同时约束一个取值有限的字段。constructor 特有的字段只在匹配了它的分支中读取，例如 `layout.max_m`。
- 不接受某个 constructor 的 spec 用一条定义域限制排除它。

## 4. 计算得到的量：let 与 primitive {#let}

形状或公式中需要用到由 index 计算得到的量时，这个量定义为 `let`。以 MaxPool2d 为例：

```yaml
let:
  kH: "per_axis(kernel_size, 0, 2)"
  sH: "per_axis(stride, 0, 2, fallback=kH)"
  H_out: "pool.out(H_in, kH, sH, pH, dH, ceil_mode)"
outputs:
  output: {dtype: T, shape: "[N, C, H_out, W_out]"}
```

- `let` 由签名计算，workload 行中不需要给出。
- 一个 `let` 可以引用其他 `let`，但不能成环，例如 `sH` 引用了 `kH`。

primitive 是表达式中可以调用的内建函数，例如 `broadcast`、`reduced`、`per_axis`、`ceil_div`。primitive、generator 与 `requires` 中的谓词都定义在 `tileops.manifest.primitives` 中，每个成员的 docstring 说明了它的计算内容。只供某一个 family 使用的成员带有 family 前缀，例如 `pool.out`。新成员添加在这个模块中，并附带测试。

## 5. 内存布局与设备 {#placement}

- 要求内存连续的张量声明 `contiguous: true`，例如 MoE staged 系列 op 的输入与输出。受支持的调用使用连续的输入（[API 稳定性](../../stability.md)）；没有这项声明的张量不连续时，不保证可用。
- 必须位于 CPU 上的张量声明 `device: cpu`，例如 `GDNFwdOp` 的 `cu_seqlens_cpu`。
- 每个 op 都有一个未声明 `device: cpu` 的必填张量输入，调用设备由这些张量决定（[调用与校验 4](calls.md#device)）。

## 6. 对参数的写入：effect {#effects}

没有 effect 声明的 op 只读取输入，并为输出分配新的张量。会写入参数的 op 在相应的张量上声明 effect。

**表 2** effect 声明

| No. | 声明 | 含义 | 例子 |
| --- | --- | --- | --- |
| 1 | 输出上的 `buffer: out` | `forward` 增加只能以关键字传入的可选参数 `out`。调用方传入时，op 将结果写入 `out`；未传入时，op 分配新张量 | MoEGroupedGEMM 的 `output` |
| 2 | 输入上的 `mutated: true` | op 可能写入这个输入，它在调用前的内容参与计算 | CausalConv1dUpdateFwdOp 的 `conv_state` |
| 3 | 输入上的 `mutated: "<discriminant 表达式>"` | 仅当表达式为 true 时，op 才写入这个输入 | 激活函数的 `mutated: inplace` |
| 4 | 输出上的 `alias: <输入名>` | 该输入被写入时，这个输出就是该输入对象本身 | 激活函数的 `alias: input` |
| 5 | 输入 `out` 上的 `mutated: true`、`write_only: true` 与 `kw_only: true` | 调用方必须传入的输出缓冲，用于无法自行分配输出的 op；一个输出声明 `alias: out` | PagedKVCacheGather 的 `out` |
| 6 | 被写入的输入或 `buffer: out` 输出上的 `overlaps: [<输入名>, ...]` | 被写入的张量可以与列出的输入共享内存 | FusedMoEExpertsFwdOp 的 `output` |

有多个输出的 op 返回一个 tuple，每个声明的输出占一个位置，缺省的 `nullable` 输出在其位置上为 `None`。唯一的 effect 是写入输入的 op 不声明输出，返回 `None`。

被写入的张量自身没有重叠，也不与本次调用的其他张量重叠，`overlaps` 中列出的输入除外；否则调用抛出 `CheckError`。只有每个实现都在写入该张量之前读完某个输入时，才在 `overlaps` 中列出这个输入。

以激活函数的 `inplace` 为例：

```yaml
params:
  inplace: {type: bool, default: false, kw_only: true}
inputs:
  input: {dtype: T, shape: "[*S]", mutated: inplace}
outputs:
  output: {dtype: T, shape: "[*S]", alias: input}
```

effect 只声明在始终为张量或 `None` 的输入上，至多一个输出声明 `buffer: out`。`alias` 指向会被写入的输入，同一个输出只声明 `alias` 与 `buffer` 之一。

## 7. metadata 张量：generator 与 requires {#generators}

varlen、paged 等 op 使用 metadata 张量，例如 `cu_seqlens`、`block_table`。metadata 张量的类型写在签名中，取值则由 generator 在实例化时生成，generator 写在张量的 `values` 字段中。以 MeanPooling 为例：

```yaml
forall: {B: Dim, S: Dim, H: Dim, D: Dim, NS: Dim, NC: Dim, T: "DType[...]", seq_lens: "Seq[Int]"}
inputs:
  cu_seqlens: {dtype: int32, type: "Tensor | None", default: null, shape: "[NS + 1]",
               values: "prefix_sum(seq_lens)", requires: ["prefix_offsets(S)"]}
  chunk_indices: {dtype: int32, type: "Tensor | None", default: null, shape: "[NC, 2]",
                  values: "chunk_indices(seq_lens, chunk_size)"}
shape_rules:
- "present(chunk_indices) == present(cu_seqlens)"
```

generator 的规则如下：

- workload 行给出 generator 的实参，例如长度列表 `seq_lens`，它的 kind 是 `Seq[Int]`。行中写成整数列表，或写成返回列表的 primitive，例如 `seq_lens: "repeat(512, 64)"`。
- 由生成的取值求得的 index 不在行中给出，例如上例中的 `NS` 与 `NC`。
- 同一条行每次生成的取值都相同。
- 生成的张量声明 `int32` 或 `int64`。

`requires` 的规则如下：

- `requires` 列出约束 metadata 张量内容的谓词。例如 `prefix_offsets(S)` 要求张量首项为 0、单调不减、末项为 `S`。
- 一条谓词可以约束两个 metadata 张量之间的关系，例如 GroupedGEMM 的 `batch_offsets` 声明 `requires: ["exclusive_prefix_of(batch_sizes)"]`。被约束的张量存在时，它引用的张量也存在。
- 声明了 `requires` 的张量也声明 `values`，validator 用生成的取值检查这些谓词。
- 在实际调用中，这些约束由调用方保证。有 `prefix_offsets` 输入的 op 声明参数 `validate_inputs: {type: bool, default: false, kw_only: true}`，只有 `in_range` 输入的 op 也可以声明它。调用方设置它时，op 在运行前于 CPU 上检查这两种谓词；这项检查会同步设备，不能在 CUDA Graph 捕获中运行。

## 8. dtype 组合与打包 dtype {#dtype-combos}

当多个 `DType` index 只允许特定组合时，spec 用 `dtype_combos` 列出所有允许的组合。以 paged GQA 为例：

```yaml
forall: {..., T: "DType[float16 | bfloat16 | float8_e4m3fn]", KV: "DType[float16 | bfloat16 | float8_e4m3fn]"}
dtype_combos:
- {T: float16, KV: float16}
- {T: bfloat16, KV: bfloat16}
- {T: float16, KV: float8_e4m3fn}
- {T: bfloat16, KV: float8_e4m3fn}
- {T: float8_e4m3fn, KV: float8_e4m3fn}
```

一次调用的 dtype 必须与其中某一行相同。各行的键相同，键中可以包含 dtype 参数；每个键在 spec 接受的每个分支上都被用到。

fp4、int4 等打包 dtype 存放在 `uint8` 等载体 dtype 中，spec 按载体书写：

- `dtype` 写载体 dtype，`shape` 写 PyTorch 所见的载体形状，例如 GemmW4A16 的 `packed_weight: "[N, K // 2]"`；
- 逻辑 dtype 由 dtype 参数给出，或在 spec 中固定；
- roofline 按载体计算字节数。

## 9. 取值范围随 dtype 变化的标量参数 {#scalar-dtype}

有些标量参数的合法取值取决于调用时的 dtype，例如 Add 的 `alpha`。这类约束使用 primitive `category` 与 `representable` 写成 refinement：

```yaml
params:
  alpha: {type: int | float, default: 1, kw_only: true}
shape_rules:
- "category(alpha) == 'int' or category(alpha) == category(T)"
- "representable(alpha, T)"
```

## 10. 组合 op：composition {#composition}

组合 op 用 `composition` 记录其 in-tree 实现可能持有的子 op，以及它自身 kernel 的位置。以 FusedMoESharedExpert 为例：

```yaml
composition:
  kind: composite
  stages:
  - {name: route_select, op: FusedTopKFwdOp}
  - {name: routed_experts, op: FusedMoEExpertsFwdOp}
  - {name: shared_expert, op: SharedExpertMLPFwdOp, optional: true}
```

- 每个 stage 或者引用一个 manifest 中的 op（`op`），或者引用 op 自身 `kernel_types` 中的一个键（`kernel`）。
- 并非每次调用都会持有的子 op 写上 `optional: true`。
- `composition` 只记录 op 可能持有什么，构造、调度与执行由代码决定。
- 对于 `implemented` 的 op，`op` stage 与类的 `delegate_types`、`kernel` stage 与类的 `kernel_types` 按顺序一致。

## 11. 张量序列 {#sequences}

持有张量列表的实参声明 `type: "list[Tensor]"`。它的逐元素 index 的 kind 是 `Seq[Dim]`、`Seq[Shape]` 与 `Seq[DType[...]]`。以 Concat 为例：

```yaml
forall: {S: "Seq[Shape]", D: "Seq[DType[float16 | bfloat16 | float32]]"}
params:
  dim: {type: int, default: 0}
inputs:
  tensors: {type: "list[Tensor]", dtype: D, shape: "[*S]"}
outputs:
  output: {dtype: "promote(D)", shape: "[*concat(S, dim)]"}
shape_rules:
- "len(S) >= 1"
workloads:
- {S: [[2048, 1024], [2048, 4096], [2048, 3000]], dim: 1, dtype_cases: [{D: [bfloat16, bfloat16, bfloat16]}], label: uneven-cols}
```

- 在张量序列的 `shape` 与 `dtype` 中，逐元素 index 表示该元素对应的那一项：第 `i` 个元素的形状是 `S[i]`，dtype 是 `D[i]`。其他 index 由所有元素共用。声明中至少用到一个逐元素 index。
- 在其他位置，逐元素 index 表示整个列表，例如 `concat(S, dim)`。
- `Seq[Dim]` 为每个元素保存一个轴长；`Shape` 则是所有元素共用的一个轴元组。
- 张量序列每次调用都要传入，并且只被读取。它没有 effect、`values`、`requires` 或 `device`，也是其实参类型的唯一成员。
- 序列中没有 `None` 元素，输出不能是序列。
- workload 行把逐元素 index 写成每个元素一项的列表。case id 以 `.` 连接各元素的 dtype，例如 `uneven-cols-bfloat16.bfloat16.bfloat16`。
