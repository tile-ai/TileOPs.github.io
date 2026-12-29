# MoE Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

`FusedMoEFwdOp` runs a whole routed mixture-of-experts FFN, and
`FusedMoESharedExpertFwdOp` adds a shared expert. The other ops are its stages, each
callable on its own. The layout the routing produces must be the one the GEMM takes.

| Op | What it runs |
| --- | --- |
| `FusedTopKFwdOp` | picks each token's experts |
| `MoEPrePermuteWithScalesFwdOp` | moves tokens into the expert-contiguous layout, with their quantization scales and routing weights when given |
| `MoEGroupedGEMMFwdOp` | one grouped GEMM |
| `MoEGroupedGateUpFP8FwdOp` | the FP8 gate/up GEMM, its SwiGLU and the FP8 quantization of the result |
| `FusedMoEExpertsFwdOp` | the routed expert MLP: the permutes and both expert GEMMs on the tight (no-pad) layout, or `IndexedExpertMLPFwdOp` for an eligible call with few routes |
| `IndexedExpertMLPFwdOp` | the routed expert MLP with `silu_and_mul` and no bias, one GEMM row per route |
| `SharedExpertMLPFwdOp` | the dense gated MLP of the shared expert |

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
