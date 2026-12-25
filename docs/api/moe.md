# MoE Operators

Every op on this page is used the same way: construct it once, then call it. The
constructor takes what the kernel is compiled with; the call takes the tensors.
Both are documented under each op — `__init__` and `forward`, where `forward` is
what runs when you call `op(...)`.

A routed mixture-of-experts layer is available two ways here. `FusedMoEFwdOp` runs
the whole FFN, and `FusedMoESharedExpertFwdOp` adds a shared expert beside the routed
ones. The rest are its stages, callable on their own: the op that picks each token's
experts, the ops that move tokens into an expert-contiguous layout and back, and the
expert GEMMs that run on it. `MoEPrePermuteWithScalesFwdOp` is the pre-permute: it
also moves each row's quantization scales and routing weight when given them, and
returns `None` for those two outputs when not. `MoEGroupedGEMMFwdOp` is
one grouped GEMM; `FusedMoEExpertsFwdOp` runs two of them, the first with the gated
activation fused, between the permutes, on the tight (no-pad) layout, and
`IndexedExpertMLPFwdOp` is the backend it picks instead when the routes are few enough
to read the weights once per route rather than once per expert.
`MoEGroupedGateUpFP8FwdOp` runs the FP8 gate/up GEMM, its SwiGLU and the FP8
quantization of the result in one op.
`SharedExpertMLPFwdOp` is the dense gated MLP of the shared expert. The routing has to
produce the layout the GEMM expects.

## Fused forward

::: tileops.moe.FusedMoEFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.FusedMoESharedExpertFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Routing and layout

::: tileops.moe.FusedTopKFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.MoEPrePermuteWithScalesFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.MoEPermuteAlignFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.MoEPostPermuteFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Expert GEMMs

::: tileops.moe.MoEGroupedGEMMFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.MoEGroupedGEMMFP8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.MoEGroupedGEMMMXFP4FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.MoEGroupedGateUpFP8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.FusedMoEExpertsFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.IndexedExpertMLPFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.IndexedExpertGateUpFP8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.IndexedExpertDownFP8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.moe.SharedExpertMLPFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Layout and epilogue specs

`MoEGroupedGEMMFwdOp`, `MoEGroupedGEMMFP8FwdOp`, `MoEGroupedGEMMMXFP4FwdOp` and
`MoEPostPermuteFwdOp` take a `layout`, a `ContiguousLayoutSpec` or a `MaskedLayoutSpec`;
`MoEPrePermuteWithScalesFwdOp` and `MoEGroupedGateUpFP8FwdOp` take a
`ContiguousLayoutSpec`. `MoEPostPermuteFwdOp` also takes an `epilogue`, a
`RoutingEpilogueSpec`.

::: tileops.moe.ContiguousLayoutSpec
    options:
      show_root_heading: true
      heading_level: 3

::: tileops.moe.MaskedLayoutSpec
    options:
      show_root_heading: true
      heading_level: 3

::: tileops.moe.RoutingEpilogueSpec
    options:
      show_root_heading: true
      heading_level: 3
