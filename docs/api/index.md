# API Reference

Every op here is used the same way: construct it once, then call it. The constructor
takes what the kernel is compiled with — tile sizes, dimensions treated as constants,
dtypes — and the call takes the tensors. Both appear under each op as `__init__` and
`forward`, where `forward` is what runs when you write `op(...)`.

```python
import torch
from tileops.gemm import GEMMFwdOp

op = GEMMFwdOp()                        # construct once, reuse
d = op(a, b)                         # the specialized kernel is built on first call
```

The pages run in the order a reader meets the ops in a model: the pointwise
transforms and the positional rotation, then the axis reductions and the
normalizations built on them, the windowed kernels, the matmul and the
quantization around it, then attention, the expert routing after it and sampling,
then the sequence-model kernels. FFT, Transform, Indexing, Hyper-Connections and N-gram Hash
follow. Models, composed from the ops, and Trace, a tool, come last. The Benchmarks pages use the same order.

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
| [Hyper-Connections](hyper-connection.md) | Manifold-Constrained Hyper-Connections — the pre and post steps around a block, the fused step between two blocks, and the residual-stream collapse before the LM head — and the mix, branch injection and MoE merge of gated residual streams, including the single-token routed and shared expert decode |
| [N-gram Hash](ngram-hash.md) | the n-gram hash |
| [Models](models.md) | published models composed from the ops, and serving them in SGLang and vLLM |
| [Trace](trace.md) | the in-kernel timeline tracer, a tool rather than an op |

Two things this reference does not carry:

- **What each op is allowed to receive.** The authoritative dtype domains, shape rules
  and measured workloads are in the op's spec; see [Reading and
  Writing Specs](../user-guide/manifest/index.md).
- **How fast it is.** Device time against the fastest alternative on each workload is on
  the [Benchmarks](../benchmarks/index.md) pages.

Which names are public, and what a release may change, is on [API Stability](../stability.md).

These pages are generated from the docstrings in TileOPs, so an op whose docstring is
thin reads thin here. The fix belongs upstream, in
[`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops).
