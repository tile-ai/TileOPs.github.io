# RoPE Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

## Base frequencies

The leading `rotary_dim` columns of each head rotate. `is_neox_style=True` rotates their two
halves against each other; `is_neox_style=False` rotates each adjacent pair.

::: tileops.rope.RoPEFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Scaled frequencies

::: tileops.rope.RoPELlama31FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.rope.YaRNFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.rope.LongRoPEFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Caller-given cos and sin

The op reads the rotation from `cos` and `sin` rows the caller computes under any
frequency scheme.

::: tileops.rope.RoPECosSinFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
