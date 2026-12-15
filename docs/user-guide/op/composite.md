# Composite ops

A composite op computes through sub-ops and builds none, or only part, of its own kernels.
This page describes:

- how the `Op` base class declares and holds sub-ops;
- how a sub-op's calls are filed under the parent call;
- when sub-ops are built.

## 1. Declaring and holding {#declare}

`FusedMoEExpertsFwdOp` runs the routed experts through sub-ops: the permutes, two grouped
GEMMs, and an indexed pipeline for calls with few routes.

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

The example leaves out the docstrings, `contraction_dtype_from`, `roofline_data_terms` and
`forward`; the full code is in
[`src/tileops/_ops/moe/routed_expert/fused_routed_expert.py`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_ops/moe/routed_expert/fused_routed_expert.py).
The constructor does not build `pre_permute`: `forward` holds one per expert count, see
[§ 3](#when).
Sub-ops follow the same rule as kernels: declared on the class first, then obtained through a
method of the base class.

- **Declaring.** `delegate_types` maps each **stage** name to the sub-op class the composite op
  may hold there; the validator checks it against the manifest entry's composition.
    - The mapping's order is the stage order, the same as the manifest's composition.
    - The composition is therefore a fact about the class, checkable before any call.
- **Holding.** `delegate_for(stage, identity, given=None, /, **params)` is the only way to
  hold a sub-op.
    - One `(stage, identity)` is built once.
    - `identity` covers every argument that changes what the sub-op is built as, the same
      meaning as the identity a kernel's `entry_for` returns.
    - `identity` is `None` when the sub-op's arguments come from the composite op's params.
      The sub-op is then held per specialization of the composite op: changed params build a
      new sub-op, and a return to earlier params reuses the one built for them.
    - `forward` gets the sub-op through `delegate_for` again rather than through an
      attribute, so it reaches the sub-op of the current params.
- **Inheriting the execution policy.**
    - A sub-op the base class builds inherits the composite op's `target`.
    - A sub-op the caller injects is passed as `given` and held as passed, keeping its own
      `target`.
    - When the composite op is in tuned mode, the base class calls `request_tune()` on each
      newly held sub-op, built or injected.
- **One instance is registered once.**
    - A repeated call with the same `(stage, identity)` returns the instance already held.
    - Registering an instance already held under another `(stage, identity)` makes
      `delegate_for` raise.
- **Derived enumeration.** `_held_delegates()`, `iter_kernels()` and `request_tune()` are
  derived from the sub-ops `delegate_for` holds; a composite op does not override them.

## 2. Sub-op calls are filed under stages {#stages}

When a sub-op's call completes:

1. the sub-op reports its record to the parent call on the call stack, step 7 of
   [Construction and calls § The seven steps of a call](lifecycle.md#serve);
1. the parent call files it under the stage `delegate_for` registered, in its own record's
   `stages`.

When a sub-op that `delegate_for` does not hold completes a call, the base class raises and
the parent call fails. Therefore:

- `stages` is either complete, or the call fails;
- a roofline that depends on `stages` is never silently wrong.

## 3. When sub-ops are built {#when}

**Table 1** When sub-ops are built

| No. | The sub-op's construction arguments | Where `delegate_for` is called | Compilation |
| --- | --- | --- | --- |
| 1 | settled at construction | in the constructor, after `super().__init__` | the sub-op is held before tracing |
| 2 | known only at call time | in `forward` | a cold `fullgraph=True` compile is not promised |

Why the second row:

- Building a sub-op runs the sub-op's `Op.__init__`, which dynamo cannot trace.
- Such a composite op can be traced only once every sub-op the call needs is held.
- When traced, the composite op itself is not a node of the graph. When there is no target
  builder, and `forward` calls sub-ops that have compile boundaries, each sub-op's custom op
  is a node of the graph.

`FusedMoEExpertsFwdOp` uses both rows:

- its constructor builds `gate_up`, `down` and `post_permute`, and `indexed_small_route` when
  `activation` is `silu_and_mul`;
- `forward` holds a `pre_permute` sub-op per expert count of the call, so one instance serves
  several expert counts.

## 4. Targets and composite ops {#target}

- **When the selected target registered no builder for the composite op:**
    - a composite op that declares no kernel of its own runs its own composition;
    - a composite op that also declares kernels of its own raises `OpNotServedError` on the
      call.
- **The sub-ops' targets:** a sub-op the base class builds inherits the composite op's
  `target`; a sub-op injected through `given` keeps its own `target`. Each sub-op selects the
  target that serves it on its own.
- **Undo:** when a call undoes the composite op's target selection, the base class undoes the
  held sub-ops recursively; see [Construction and calls § Failure and undo](lifecycle.md#failure).
