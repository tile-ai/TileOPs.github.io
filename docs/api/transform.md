# Transform Operators

Orthogonal transforms along one axis, which rotate a tensor before it is quantized. The
quantization ops are on the [Quantization](quantization.md) page.

## Walsh-Hadamard

The rotation spreads outliers across channels, which keeps a lower bit width accurate.

::: tileops.transform.HadamardTransformFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
