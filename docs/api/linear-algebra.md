# Linear Algebra Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

## Dense GEMM

::: tileops.gemm.GEMMFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

::: tileops.gemm.GEMMFP8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

::: tileops.gemm.GEMMW4A16FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

::: tileops.gemm.GEMMW4A8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

::: tileops.gemm.GEMMINT8W8A8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

## Batched GEMM

::: tileops.gemm.BMMFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

::: tileops.gemm.BMMFP8FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

::: tileops.gemm.BMMW8A16FwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false

## Grouped GEMM

::: tileops.gemm.GroupedGEMMFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
      merge_init_into_class: false
      show_signature_annotations: false
