# Mamba Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

## Full forward

`Mamba2FwdOp` runs the chunked SSD forward as five internal kernels: the chunk cumsum,
the chunk coupling, the chunk state, the state passing and the chunk scan.

::: tileops.mamba.Mamba2FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Selective scan

::: tileops.mamba.SelectiveScanFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Causal convolution

::: tileops.mamba.CausalConv1dFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Decode

::: tileops.mamba.CausalConv1dUpdateFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.mamba.SSDRecurrentFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
