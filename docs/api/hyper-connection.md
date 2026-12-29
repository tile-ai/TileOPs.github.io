# Hyper-Connection Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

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

::: tileops.sequence_modeling.GatedStreamMeanFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.ResidualStreamInjectFwdOp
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
