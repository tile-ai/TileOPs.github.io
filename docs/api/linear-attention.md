# Linear Attention Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

## DeltaNet

::: tileops.linear_attention.DeltaNetChunkFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.linear_attention.DeltaNetChunkBwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.linear_attention.DeltaNetRecurrentFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.linear_attention.DeltaNetFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Gated DeltaNet

::: tileops.linear_attention.GDNFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sequence_modeling.FusedGatedDeltaNetDecodeFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Kimi Delta Attention

::: tileops.linear_attention.KDAFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Gated Linear Attention

::: tileops.linear_attention.GLAChunkFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.linear_attention.GLAChunkBwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.linear_attention.GLARecurrentFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.linear_attention.GLAFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
