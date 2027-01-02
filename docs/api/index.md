# API Reference

An op is constructed once, then called. The constructor takes the op's parameters, and
the call takes the tensors. Under each op, `__init__` documents the construction and
`forward` the call `op(...)`.

```python
import torch
from tileops.gemm import GEMMFwdOp

op = GEMMFwdOp()                     # construct once, reuse
d = op(a, b)                         # the first call builds the kernel
```

## Operators

| Page | What it covers |
| --- | --- |
| [Elementwise](elementwise.md) | unary and binary maps, activations, dropout, and the in-place forms |
| [RoPE](rope.md) | rotary position embedding: base, Llama 3.1, YaRN and LongRoPE frequencies, and caller-given cos and sin |
| [Reduction](reduction.md) | sums, extrema, arg-reductions, cumulative scans, softmax |
| [Normalization](normalization.md) | RMSNorm, LayerNorm, GroupNorm, InstanceNorm, BatchNorm, and the fused and gated variants |
| [Pooling](pool.md) | average, max and adaptive pooling, with and without indices, plus the chunked sequence mean |
| [Convolution](convolution.md) | forward convolution over 1D, 2D and 3D inputs |
| [GEMM](linear-algebra.md) | dense matmul — plain, batched and grouped, with the fp8, W4A16, W4A8 and INT8 W8A8 variants |
| [Quantization & Dequantization](quantization.md) | INT8, FP8, FP4 and INT4 quantization, and INT8 dequantization |
| [Attention](attention.md) | dense, packed, paged and sparse attention, forward and backward; attention indexing; the paged KV cache |
| [MoE](moe.md) | the routed mixture-of-experts FFN and its stages |
| [Top-k & Sampling](sampling.md) | top-k selection, logits masks, sampling and chain speculative sampling |
| [Linear Attention](linear-attention.md) | DeltaNet, Gated DeltaNet, Kimi Delta Attention and Gated Linear Attention |
| [Mamba](mamba.md) | Mamba-2 SSD, the Mamba-1 selective scan, the causal convolution, and the decode steps |
| [FFT](fft.md) | the discrete transform |
| [Transform](transform.md) | the fast Walsh-Hadamard transform along the last axis |
| [Indexing](indexing.md) | embedding lookup, concatenation and masked scatter |
| [Hyper-Connections](hyper-connection.md) | Manifold-Constrained Hyper-Connections and gated residual streams |
| [N-gram Hash](ngram-hash.md) | the n-gram hash |

## Models

| Page | What it covers |
| --- | --- |
| [Models](models/index.md) | the interface every published model shares, and the config classes |
| [DeepSeek-V4-Flash](models/deepseek-v4-flash.md) | its request cache and batched calls |

## Tools

| Page | What it covers |
| --- | --- |
| [Trace](trace.md) | the in-kernel timeline tracer |

## Related pages

| Topic | Page |
| --- | --- |
| Dtype domains, shape rules and workloads of each op | [Reading and Writing Specs](../user-guide/manifest/index.md) |
| Device time against the fastest alternative | [Benchmarks](../benchmarks/index.md) |
| Public names, and what a release may change | [API Stability](../stability.md) |

The op entries are generated from the docstrings in
[`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops).
