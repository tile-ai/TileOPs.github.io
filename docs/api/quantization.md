# Quantization and Dequantization Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

## INT8 quantization

::: tileops.quantization.INT8QuantPerTensorFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.quantization.INT8QuantPerChannelFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.quantization.INT8QuantPerTokenGroupFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.quantization.SmoothQuantFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## FP8 quantization

::: tileops.quantization.FP8QuantPerTokenGroupFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.quantization.FP8QuantPerBlockFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## FP4 quantization

::: tileops.quantization.FP4QuantPerGroupFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## INT4 quantization

::: tileops.quantization.INT4QuantPerGroupFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## INT8 dequantization

::: tileops.quantization.INT8DequantPerTensorFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.quantization.INT8DequantPerChannelFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.quantization.INT8DequantPerBlockFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
