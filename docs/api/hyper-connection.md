# Hyper-Connection Operators

Every op on this page is used the same way: construct it once, then call it. The
constructor takes what the kernel is compiled with; the call takes the tensors.
Both are documented under each op — `__init__` and `forward`, where `forward` is
what runs when you call `op(...)`.

## Manifold-Constrained Hyper-Connections

::: tileops.sequence_modeling.HyperConnectionPreFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.HyperConnectionPostFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.HyperConnectionPostPreFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.HyperConnectionHeadFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Gated residual streams

::: tileops.sequence_modeling.GatedResidualMixFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.GatedResidualProjectionFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.MoEResidualMergeFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.IndexedMoEResidualFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
