# Extensions

This page describes forms that only some specs use. Each section covers one case and can be read on its own. The fields most specs need are in [Spec fields](writing.md), and the complete rules are in the [Manifest design document](../../design/manifest.md).

## 1. Argument types: optional inputs, nullable outputs and omittable parameters {#presence}

A call-time input declares its argument `type` and `default`, as a construction parameter does. `type` lists the members the argument may hold. FusedMoESharedExpert is an example:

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

**Table 1** Members of an argument type

| No. | Member | Value it takes | Read as, on a branch narrowed to it |
| --- | --- | --- | --- |
| 1 | `Tensor` | a tensor | the declaration's `Tensor[T, s]` |
| 2 | `list[Tensor]` | a list or tuple of tensors | a tensor sequence, see [§ 11](#sequences) |
| 3 | `int` | an `int` that is not a `bool` | `Int`, a call-time scalar |
| 4 | `float` | a `float`; also an `int` (not a `bool`) when the type has no `int` or `Number` member | a value, a call-time scalar |
| 5 | `Number` | an `int` or a `float` | a value, a call-time scalar |
| 6 | `bool` | a `bool` | `Bool`, a call-time scalar |
| 7 | `None` | `None` | `None` |

The rules for argument types:

- `type` defaults to `Tensor`. An argument with a `Tensor` or `list[Tensor]` member is declared in `inputs`, and every other argument in `params`.
- `Number` covers `int` and `float`, and is not listed together with them.
- An input with a `default` may be omitted. Among positional inputs, those with a `default` follow those without. `kw_only` inputs come last and may be required.
- A required argument that may be `None` declares the `None` member and no `default`, for example `bias: {type: "Tensor | None", dtype: Wb, shape: "[N]"}`.
- `member(x)` is the name of the member `x` holds, such as `'Tensor'`, and `present(x)` means that `x` is not `None`. `member(x) == '<m>'` narrows `x` to that member, and `present(x)` excludes `None`.
- A tensor's declarations apply only when the argument holds a tensor. In the example above, when `shared_w_gate_up` is not passed, `S` is not used and the workload row does not give it.

Inputs that must be passed together or omitted together are tied by a refinement, as `present(shared_w_down) == present(shared_w_gate_up)` does above.

An output that may be `None` is declared with `nullable: "<expression>"`. In the example above, the op returns `shared_output` when `shared_w_gate_up` is passed, and that output is `None` otherwise. The expression reads only discriminants with finitely many values, such as `Bool` and enum parameters, `present(...)` and `member(...)`.

An `int | None` parameter is read on a branch where `present(v)` holds, for example `R: "rotary_dim if present(rotary_dim) else D"` in a `let`.

**Call-time scalars.** An argument narrowed to a scalar member is a call-time scalar. RoPECosSin's `seqlen_offsets` is one offset for every sequence or a tensor of one offset per sequence:

```yaml
inputs:
  seqlen_offsets: {type: "int | Tensor", default: 0, dtype: O, shape: "[B]"}
shape_rules:
- "member(seqlen_offsets) != 'int' or 0 <= seqlen_offsets <= P - L"
```

A call-time scalar's value is read only in refinements and in the `let` entries they use. It never decides a shape, a dtype, a branch or a roofline count.

**Workload rows.**

- `some` lists the arguments with several members that pass a tensor in the row, for example `some: [shared_w_gate_up, shared_w_down]`.
- Any other argument with several members takes the row's scalar value or `null`, else its `default`. For example, the Clamp row `{A: [4096, 4096], min: -0.5, max: 0.5, ...}` passes both bounds as numbers.
- For an `implemented` op, the rows together cover every member each argument accepts.

## 2. Shapes that vary with parameters: type family {#type-family}

When a parameter determines the rank of a tensor or the order of its axes, the shape is described with a type family. A type family is defined in the spec's `signature.types`:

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
    a: {dtype: T, shape: "Mat[trans_a, M, K]"}   # arguments map to Mat's t, R, C in order
```

- A tensor's `shape` is written `<Family>[argument, ...]`, and the arguments map to `params` in declaration order.
- `match` reads a discriminant with finitely many values: `Bool`, an enum, an ADT, `present(...)`, `member(...)`, a boolean expression of these, or a tuple of these. When matching a tuple, `when` is a list, for example `when: [true, false]`.
- `cases` cover every value the spec accepts, each exactly once.

Clamp is an example of matching on argument members. `min` and `max` each hold a number, a tensor or `None`, and only a tensor bound takes part in broadcasting the output:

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

A refinement that reads only discriminants is called a **domain restriction**. The values it excludes need no case. MoEPrePermuteWithScales is an example:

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

The restriction excludes the masked layout, so the two cases cover every value MoEPrePermuteWithScales accepts. Clamp's `present(min) or present(max)`, which requires at least one bound, is also a domain restriction.

## 3. Parameters with fields: ADT {#adt}

When a parameter has a finite number of forms and each form carries its own fields, the parameter's type is described with an ADT. ADTs are defined in `spec/types.yaml` and shared by several specs:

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

- Each constructor corresponds to a Python class, given by `python`. The object's `kind` attribute is the constructor name, each field is an attribute of the same name, and the value of an enum field is the attribute's `.value`.
- An ADT value is written `{constructor: {field: value}}`, and workload rows use the same form.
- `invariant` is an optional refinement on a constructor.
- A type family matches on constructors: `{masked: _}` matches any masked value, and `{contiguous: {metadata_kind: per_row}}` also constrains a field with finitely many values. A constructor's own fields, such as `layout.max_m`, are read only in a branch that matched it.
- A spec that does not accept one of the constructors excludes it with a domain restriction.

## 4. Computed quantities: let and primitive {#let}

When a shape or formula needs a quantity computed from indices, the quantity is defined as a `let`. MaxPool2d is an example:

```yaml
let:
  kH: "per_axis(kernel_size, 0, 2)"
  sH: "per_axis(stride, 0, 2, fallback=kH)"
  H_out: "pool.out(H_in, kH, sH, pH, dH, ceil_mode)"
outputs:
  output: {dtype: T, shape: "[N, C, H_out, W_out]"}
```

- A `let` is computed from the signature, so workload rows do not give it.
- A `let` can refer to other `let` entries without forming a cycle, as `sH` refers to `kH`.

A primitive is a built-in function callable in expressions, such as `broadcast`, `reduced`, `per_axis` and `ceil_div`. The primitives, the generators and the predicates in `requires` are defined in `tileops.manifest.primitives`, where each docstring describes what the member computes. Members used by only one family carry a family prefix, such as `pool.out`. A new member is added there, with tests.

## 5. Memory layout and device {#placement}

- A tensor that must be contiguous in memory declares `contiguous: true`, for example the inputs and outputs of the MoE staged ops. Calls are supported with contiguous inputs ([API Stability](../../stability.md)); a non-contiguous tensor without this declaration is not promised to work.
- A tensor that must be on the CPU declares `device: cpu`, for example `cu_seqlens_cpu` in `GDNFwdOp`.
- Every op has a required tensor input that does not declare `device: cpu`; these tensors decide the call device ([Calls and validation § 4](calls.md#device)).

## 6. Writes to arguments: effect {#effects}

An op without effect declarations only reads its inputs and allocates new tensors for its outputs. An op that writes to an argument declares an effect on that tensor.

**Table 2** Effect declarations

| No. | Declaration | Meaning | Example |
| --- | --- | --- | --- |
| 1 | `buffer: out` on an output | `forward` gets an optional keyword-only parameter `out`. When the caller passes it, the op writes the result into it; otherwise the op allocates a new tensor | `output` of MoEGroupedGEMM |
| 2 | `mutated: true` on an input | the op may write this input, and its contents before the call take part in the computation | `conv_state` of CausalConv1dUpdateFwdOp |
| 3 | `mutated: "<discriminant expression>"` on an input | the op writes this input only when the expression is true | `mutated: inplace` of activation functions |
| 4 | `alias: <input name>` on an output | when that input is written, this output is that input object itself | `alias: input` of activation functions |
| 5 | input `out` with `mutated: true`, `write_only: true` and `kw_only: true` | an output buffer the caller must pass, for an op that cannot allocate its output; an output declares `alias: out` | `out` of PagedKVCacheGather |
| 6 | `overlaps: [<input>, ...]` on a written input or a `buffer: out` output | the written tensor may share memory with the inputs listed | `output` of FusedMoEExpertsFwdOp |

An op with several outputs returns a tuple with one slot per declared output, and an absent `nullable` output is `None` in its slot. An op whose only effect is writing its inputs declares no outputs and returns `None`.

A written tensor does not overlap itself or another tensor of the call, except the inputs listed in `overlaps`; otherwise the call raises `CheckError`. An input is listed in `overlaps` only when every implementation finishes reading it before writing the tensor.

The `inplace` parameter of activation functions is an example:

```yaml
params:
  inplace: {type: bool, default: false, kw_only: true}
inputs:
  input: {dtype: T, shape: "[*S]", mutated: inplace}
outputs:
  output: {dtype: T, shape: "[*S]", alias: input}
```

An effect is declared only on an input that is always a tensor or `None`, and at most one output declares `buffer: out`. `alias` names an input that is written, and an output declares either `alias` or `buffer`, not both.

## 7. Metadata tensors: generator and requires {#generators}

Varlen, paged and similar ops use metadata tensors such as `cu_seqlens` and `block_table`. The type of a metadata tensor is written in the signature, and its values are generated at instantiation by a generator written in the tensor's `values` field. MeanPooling is an example:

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

The rules for generators:

- The workload row gives a generator's arguments, such as the list of lengths `seq_lens`, whose kind is `Seq[Int]`. The row writes it as a list of integers or as a primitive that returns a list, for example `seq_lens: "repeat(512, 64)"`.
- Indices solved from the generated values, such as `NS` and `NC` above, are not given in the row.
- The same row generates the same values every time.
- A generated tensor declares `int32` or `int64`.

The rules for `requires`:

- `requires` lists predicates that constrain the contents of a metadata tensor. For example, `prefix_offsets(S)` requires the tensor's first element to be 0, the elements to be non-decreasing, and the last element to be `S`.
- A predicate can relate two metadata tensors. For example, `batch_offsets` in GroupedGEMM declares `requires: ["exclusive_prefix_of(batch_sizes)"]`. The tensor it refers to is present whenever the constrained one is.
- A tensor that declares `requires` also declares `values`, and the validator checks the predicates against the generated values.
- In an actual call, the caller guarantees these constraints. An op with a `prefix_offsets` input declares the parameter `validate_inputs: {type: bool, default: false, kw_only: true}`, and an op with only `in_range` inputs may declare it. When the caller sets it, the op checks these two predicates on the CPU before running, which synchronizes the device and cannot run inside CUDA Graph capture.

## 8. dtype combinations and packed dtypes {#dtype-combos}

When several `DType` indices allow only specific combinations, the spec lists every allowed combination in `dtype_combos`. Paged GQA is an example:

```yaml
forall: {..., T: "DType[float16 | bfloat16 | float8_e4m3fn]", KV: "DType[float16 | bfloat16 | float8_e4m3fn]"}
dtype_combos:
- {T: float16, KV: float16}
- {T: bfloat16, KV: bfloat16}
- {T: float16, KV: float8_e4m3fn}
- {T: bfloat16, KV: float8_e4m3fn}
- {T: float8_e4m3fn, KV: float8_e4m3fn}
```

The dtypes of a call must match one of the rows. All rows have the same keys, which may include dtype parameters, and every key is used on every branch the spec accepts.

Packed dtypes such as fp4 and int4 are stored in a carrier dtype such as `uint8`, and the spec is written in terms of the carrier:

- `dtype` is the carrier dtype, and `shape` is the carrier shape as PyTorch sees it, for example `packed_weight: "[N, K // 2]"` in GemmW4A16;
- the logical dtype is given by a dtype parameter, or fixed in the spec;
- the roofline counts bytes by the carrier.

## 9. Scalar parameters whose value range depends on dtype {#scalar-dtype}

The valid values of some scalar parameters depend on the dtype at call time, for example `alpha` in Add. Such constraints are written as refinements with the primitives `category` and `representable`:

```yaml
params:
  alpha: {type: int | float, default: 1, kw_only: true}
shape_rules:
- "category(alpha) == 'int' or category(alpha) == category(T)"
- "representable(alpha, T)"
```

## 10. Composite ops: composition {#composition}

A composite op uses `composition` to record the sub-ops its in-tree implementation may hold, and the positions of its own kernels. FusedMoESharedExpert is an example:

```yaml
composition:
  kind: composite
  stages:
  - {name: route_select, op: FusedTopKFwdOp}
  - {name: routed_experts, op: FusedMoEExpertsFwdOp}
  - {name: shared_expert, op: SharedExpertMLPFwdOp, optional: true}
```

- Each stage refers either to an op in the manifest (`op`) or to a key in the op's own `kernel_types` (`kernel`).
- A sub-op that is not held on every call is written with `optional: true`.
- `composition` records only what the op may hold. Construction, scheduling and execution are decided by code.
- For an `implemented` op, the `op` stages match the class's `delegate_types` and the `kernel` stages its `kernel_types`, in order.

## 11. Tensor sequences {#sequences}

An argument that holds a list of tensors declares `type: "list[Tensor]"`. Its element-wise indices have the kinds `Seq[Dim]`, `Seq[Shape]` and `Seq[DType[...]]`. Concat is an example:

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

- In the `shape` and `dtype` of the sequence, an element-wise index stands for the element's own item: element `i` has shape `S[i]` and dtype `D[i]`. Every other index is shared by all elements. The declaration uses at least one element-wise index.
- Elsewhere, an element-wise index is the whole list, as in `concat(S, dim)`.
- `Seq[Dim]` holds one axis length per element, and a `Shape` is one tuple of axes shared by all elements.
- A tensor sequence is passed on every call and is only read. It has no effect, `values`, `requires` or `device`, and is the only member of its argument's type.
- A sequence holds no `None` elements, and an output cannot be a sequence.
- A workload row writes an element-wise index as a list with one item per element. The case id joins the dtypes with `.`, for example `uneven-cols-bfloat16.bfloat16.bfloat16`.
