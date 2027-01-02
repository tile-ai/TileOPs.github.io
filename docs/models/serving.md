# Serving

Two plugin packages in the TileOPs repository run a model's forward steps inside an
inference engine on one GPU. The engine loads the weights, schedules requests, manages the
cache and samples tokens.

| Engine | Package | How the model is selected |
| --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) 1.0.1 | [`integrations/sglang`](https://github.com/tile-ai/TileOPs/tree/main/integrations/sglang) | the plugin replaces SGLang's model of the same architecture |
| [vLLM](https://github.com/vllm-project/vllm) 0.35.0 | [`integrations/vllm`](https://github.com/tile-ai/TileOPs/tree/main/integrations/vllm) | `hf_overrides` names the architecture `TileOpsQwen3_8ForCausalLM` |

What each plugin serves:

| Checkpoint | Engine | Requests at a time | Where the KV cache lives |
| --- | --- | --- | --- |
| [Qwen3.8-27B](qwen3-8.md), text only | SGLang, vLLM | one | the engine's pools |
| [DeepSeek-V4-Flash](deepseek-v4-flash.md) | SGLang | a batch: a prefill batch is one `prefill_batch` call and a decode batch one `decode_batch` | the model's own `RequestCache`, in TileOPs |

Each package's README gives the install and launch commands, the required flags, the decode
CUDA graph settings and the unsupported features. Serving DeepSeek-V4-Flash, SGLang refuses
at startup its radix cache, its CUDA graphs, FlashInfer autotuning and a context length that
is not a multiple of 128, and answers 400 to a logprob request whose positions may lie in
the prompt. The whole checkpoint does not fit one H200, so the README's command serves its
first layers, which does not produce useful text.

The first request of a new prompt length may compile kernels. In a container, keep the
[kernel cache](../stability.md#caching-and-logging) on a volume, so that a restarted server
reuses them.

## How the results are produced

The [Serving workflow](https://github.com/tile-ai/TileOPs/actions/workflows/serving.yml)
serves real checkpoints through the plugins and measures them against the engine's own
model. It publishes one file to the `snapshots` branch of
[tile-ai/TileOPs-nightly](https://github.com/tile-ai/TileOPs-nightly), and only after a
passing run, so a failed run leaves the last good results in place. This site re-reads
that file every day and rebuilds [Benchmarks > Models](../benchmarks/models/index.md)
from it.

One target is measured today:

| Target | Engine | Results |
| --- | --- | --- |
| `sglang-qwen3.8-27b` | SGLang | [Qwen3.8](../benchmarks/models/qwen3-8.md) |
