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

| Page | What it covers |
| --- | --- |
| [Elementwise](elementwise.md) | unary and binary maps, activations, dropout, and the in-place forms |
| [RoPE](rope.md) | rotary position embedding — NeoX and interleaved rotation, Llama 3.1, YaRN, LongRoPE, and rotation by caller-given cos and sin |
| [Reduction](reduction.md) | sums, extrema, arg-reductions, cumulative scans, softmax |
| [Normalization](normalization.md) | RMSNorm, LayerNorm, GroupNorm, BatchNorm and the fused variants, including RMSNorm with per-token quantization, the q/k RMSNorm with RoPE, the RMSNorm with RoPE on the trailing columns and the gated RMSNorm |
| [Pooling](pool.md) | average, max and adaptive pooling, with and without indices, plus the chunked sequence mean |
| [Convolution](convolution.md) | forward convolution over 1D, 2D and 3D inputs |
| [GEMM](linear-algebra.md) | dense matmul — plain, batched and grouped, with the fp8, W4A16, W4A8 and INT8 W8A8 variants |
| [Quantization & Dequantization](quantization.md) | INT8, FP8, FP4 and INT4 quantization, and INT8 dequantization |
| [Attention](attention.md) | forward and backward attention, including the paged and decode kernels, KV compression by gated pooling, the FP8 lightning indexer and its query preparation, windowed ReLU index scores from bfloat16 queries and keys, the single-token preparation of a block indexer, gated single-token attention over the selected blocks, merging attention states, writing and gathering the paged KV cache, and writing the MLA latent cache |
| [MoE](moe.md) | the routed mixture-of-experts FFN and its separately callable stages, including the grouped FP8 gate/up step and the two halves of a single-token FP8 expert MLP |
| [Top-k & Sampling](sampling.md) | top-k selection, logits masks (top-k, top-p, min-p) and sampling, including chain speculative sampling |
| [Linear Attention](linear-attention.md) | DeltaNet, Gated DeltaNet and its fused single-token decode step, Kimi Delta Attention and Gated Linear Attention |
| [Mamba](mamba.md) | the Mamba-2 chunked SSD forward, the Mamba-1 selective scan and the causal convolution, and their decode steps |
| [FFT](fft.md) | the discrete transform |
| [Transform](transform.md) | the fast Walsh-Hadamard transform along the last axis |
| [Indexing](indexing.md) | embedding lookup, concatenation and masked scatter |
| [Hyper-Connections](hyper-connection.md) | Manifold-Constrained Hyper-Connections — the pre and post steps around a block, the fused step between two blocks, and the residual-stream collapse before the LM head — and the mix, gated mean, branch injection and MoE merge of gated residual streams, including the single-token routed and shared expert decode |
| [N-gram Hash](ngram-hash.md) | the n-gram hash |
| [Models](models.md) | published models composed from the ops, and serving them in SGLang and vLLM |
| [Trace](trace.md) | the in-kernel timeline tracer, a tool rather than an op |

## Programmatic dependent launch { #pdl }

`GEMMFwdOp`, `GEMMFP8FwdOp`, `RMSNormGatedFwdOp` and `HyperConnectionPostPreFwdOp` take
`pdl=True`, which launches the calls named in the op's docstring as programmatic dependent
launches (PDL). Such a kernel may start while the previous kernel on the stream is still
running, and lets the next kernel start early.

Results are guaranteed only when the next kernel on the stream waits for this one:

- A TileLang kernel built with `T.pdl_sync()` waits, and so does any kernel launched
  without PDL.
- TileLang launches every cluster kernel as PDL. A cluster kernel built without
  `T.pdl_sync()` does not wait.

## Related pages

| Topic | Page |
| --- | --- |
| Dtype domains, shape rules and workloads of each op | [Reading and Writing Specs](../user-guide/manifest/index.md) |
| Device time against the fastest alternative | [Benchmarks](../benchmarks/index.md) |
| Public names, and what a release may change | [API Stability](../stability.md) |

The op entries are generated from the docstrings in
[`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops).
