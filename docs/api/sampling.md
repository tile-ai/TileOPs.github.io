# Top-k and Sampling Operators

Under each op, `__init__` documents the construction and `forward` the call `op(...)`.

The top-k selector returns the indices of the largest scores in each row. The masks set
the logits a filter drops to `-inf`. The samplers draw from a distribution, and take the
random seed and offset as tensors, which makes a draw reproducible.

## Top-k selection

::: tileops.attention.TopKSelectFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Logits masks

::: tileops.sampling.MinPMaskFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sampling.TopKTopPMaskFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

## Sampling

::: tileops.sampling.SamplingFromProbsFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]

::: tileops.sampling.ChainSpeculativeSamplingFwdOp
    options:
      show_root_heading: true
      heading_level: 3
      members: ["__init__", "forward"]
