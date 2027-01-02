# Calls and validation

A call has two phases, construction and call, and the checks in both phases are generated from the signature. The validator runs static checks on the signature in CI to ensure that every spec can generate these checks. This page describes the checks run during a call, the kernel selection rules, the validator's checks, and the forms rejected in `shape_rules`.

## 1. The two phases of a call {#call}

In the **construction** phase, the op checks parameter values against their `type` (including whether a dtype parameter is in the allowed set), and checks the `invariant` of ADTs. The following are fixed at construction:

- the values of `Bool`, enum and ADT parameters;
- whether `Maybe` parameters are given;
- the `let` entries computable from the parameters and ADT fields.

The following are known only at each call: the call-time arguments, the member each holds, and the indices solved from their tensors.

In the **call** phase, the checks generated from the signature around `forward` run in the following order:

1. determine the member each call-time argument holds;
2. check domain restrictions;
3. select type family branches;
4. infer indices, and check the remaining refinements;
5. check the output buffers, and that no written tensor overlaps itself or another call tensor, except the inputs listed in `overlaps`;
6. when the op was constructed with `validate_inputs=True`, check the contents of the metadata tensors ([Extensions § 7](extensions.md#generators));
7. run the implementation;
8. check the outputs: their number, shape, dtype, device and memory layout.

When any check fails, the op raises an error that names the unsatisfied declaration.

The op keeps what the signature checks decide, and later calls that differ only in tensor contents and scalar values reuse it. The contents checks, the overlap checks between tensors and the output checks run on every call, and so do the refinements that read a call-time scalar's value.

If every tensor a call writes has no elements, no implementation runs, and the op returns empty outputs of the checked shapes and dtypes.

## 2. Kernel selection {#selection}

An op declares in `interfaces` the positions where it calls kernels, and each position corresponds to a kernel interface. An implementation of a kernel interface is a kernel class that inherits it. The Op base class selects exactly one implementation for a kernel call, in the following order:

1. availability: the implementation's `devices` and `supported_archs`;
2. applicability: the implementation's `refusal`;
3. precedence: the implementation's `general` and `preferred_over`.

The signature declares only the requirements of the algorithm itself, and the restrictions of each implementation are written in that implementation's own declarations.

The selection rules, how to add a kernel, and how a backend joins are in [How an op selects a kernel](../dispatch/index.md).

## 3. type inference {#inference}

The construction phase first settles the type family branches the parameters select and the `let` entries they make computable, and the call phase then solves the remaining indices from the call-time tensors actually passed. The validator fixes the solving order in advance, independent of the order in which declarations are written.

**Table 1** Unification rules for input axes

| No. | Axis form | unification |
| --- | --- | --- |
| 1 | `M`, with `M` unknown | `M :=` actual axis length |
| 2 | `a * M + e`, where `a` is a known positive integer constant, `e` is known, and `M` is the only unknown | `M := (actual axis length - e) / a`, checking that the division is exact and the result is non-negative |
| 3 | `*S`, where `S` is the only unknown part of the shape and the number of other axes is known | `S :=` the tuple of the corresponding axes |
| 4 | `dtype` is an unknown `DType` index `T` | `T :=` actual dtype |
| 5 | any other form | only checks that the equality holds |

**Table 2** Indices solved from declarations

| No. | spec | Declaration | Solved index |
| --- | --- | --- | --- |
| 1 | SiLUAndMul | `input: "[M, 2 * N]"` | `N`, also checking that the axis length is even |
| 2 | GQA varlen | `cu_seqlens_q: "[B + 1]"` | `B` |
| 3 | GemmW4A16 | `activation: "[M, K]"`, `packed_weight: "[N, K // 2]"` | `K` is solved from `activation`; `K // 2` in `packed_weight` is used only for checking |

- Every `Dim`, `Shape` and `DType` index used on a branch must be solvable from the inputs or given by a parameter. An index that appears only in outputs must be a parameter or a `let`.
- If an index cannot be solved, or has more than one solution, the validator rejects the spec.
- If the relation between an axis length and a logical dimension is not affine, a name can stand for the physical axis and a `let` computes the logical dimension.

## 4. Call device {#device}

The call device is determined as shown below. At workload instantiation, tensors are placed by the same rules.

<div class="diagram-scroll" markdown>
![Call device](img/device.svg){ style="--drawing-width: 50rem" }
</div>

**Figure 1** How the call device is chosen. Workload instantiation places its tensors by the same rule.

- A tensor that declares `device: cpu` is always on the CPU and does not take part in deciding the call device. Every element of a tensor sequence takes part.
- A call with no tensor that takes part, such as one passing only empty sequences, is rejected. Every op takes a required tensor input that declares no `device: cpu`, so a valid call always has one.
- `out` and each output are on the call device.

## 5. torch.compile and SymInt {#symint}

Under `torch.compile`, the generated checks are evaluated on SymInt, and each discriminant is already a concrete Python value at that point.

An op class whose spec has no `composition` gets a compile boundary automatically and must pass a cold `fullgraph=True` compile, so every expression of its spec must be evaluable on SymInt.

The conventions a caller follows under `torch.compile` are in [Bringing an op into torch.compile](../../torch-compile.md).

## 6. The validator's checks {#validator}

[`scripts/validate_manifest.py`](https://github.com/tile-ai/TileOPs/blob/main/scripts/validate_manifest.py) checks each spec over the values of its discriminants, such as the `match` of type families, the `member` of each argument, `nullable` and `mutated`. Combinations excluded by a domain restriction need not form a valid call.

On each value combination, the validator checks the following:

1. The category of each name matches its kind, and the `type` of each parameter is compatible with the kind required at each place it is used.
2. The `cases` of each type family have no gaps and no overlaps over the accepted values, and references between type families have no cycle.
3. Every index can be solved (see [§ 3](#inference)).
4. Dependencies between `let` entries have no cycle.
5. Every expression belongs to the expression language, every primitive used is built in, and a call-time scalar's value is read only in refinements and `let` entries.
6. On every workload row, the generator results unify with their declarations and every `requires` holds.
7. Every workload row can be instantiated.
8. On each effect branch, the operator schema, the aliasing and the roofline read and write counts agree.

For an `implemented` op, the validator also checks that the code agrees with the spec, including `__init__` against `params`, `forward` against the call-time inputs, `composition` against the class's `delegate_types` and `kernel_types`, and the operators in `compile_op_names`. `spec-only` ops skip these code-dependent checks.

CI runs the validator on the whole manifest. An op defined outside TileOPs states its entry in the class attribute `spec`, which is checked when the class is defined.

## 7. Rejected forms {#rejected}

`shape_rules` contains only refinements. Forms that also act as a shape declaration, a name definition, or a test of presence or type are rejected; a rule reads the member an argument holds through `present(...)` or `member(...)`:

**Table 3** Rejected forms and their rewrites

| No. | Rejected form | Example | Rewrite as |
| --- | --- | --- | --- |
| 1 | reading a tensor's `shape` | `x.shape == (B, S, H, D)` | declare the shape on the tensor: `x: {shape: "[B, S, H, D]"}` |
| 2 | an equality stating that two tensors have the same shape | `output.shape == input.shape` | the two tensors use the same shape term, such as `[*S]` |
| 3 | an equality defining a new name | `C_in_g == C_in // groups` | `let: {C_in_g: "C_in // groups"}` |
| 4 | `x is None` on a tensor | `bias is None or ...` | `not present(bias) or ...` |
| 5 | `v is None` on a value | `max_seqlen is None` | `not present(max_seqlen)` |
| 6 | `isinstance` | `s[0] if isinstance(s, tuple) else s` | `per_axis(s, 0, 2)` |
| 7 | a set comprehension | `len({d % n for d in dim}) == len(dim)` | `unique_axes(dim, n)` |
| 8 | `isinstance` on an argument | `isinstance(min, torch.Tensor)` | `member(min) == 'Tensor'` |
