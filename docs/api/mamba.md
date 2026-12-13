# Mamba Operators

Every op on this page is used the same way: construct it once, then call it. The
constructor takes what the kernel is compiled with; the call takes the tensors.
Both are documented under each op — `__init__` and `forward`, where `forward` is
what runs when you call `op(...)`.

## Full forward

`Mamba2FwdOp` runs the chunked SSD forward as five kernels it holds itself: the chunk
cumsum, the chunk coupling, the chunk state, the state passing and the chunk scan. None
of the five is an op of its own.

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
