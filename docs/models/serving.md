# Serving

Two plugin packages in the TileOPs repository run a model inside an inference engine, one
request at a time on one GPU. The engine loads the weights, schedules requests, manages the
cache and samples tokens.

| Engine | Package | How the model is selected |
| --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) 1.0.1 | [`integrations/sglang`](https://github.com/tile-ai/TileOPs/tree/main/integrations/sglang) | the plugin replaces SGLang's model of the same architecture |
| [vLLM](https://github.com/vllm-project/vllm) 0.35.0 | [`integrations/vllm`](https://github.com/tile-ai/TileOPs/tree/main/integrations/vllm) | `hf_overrides` names the architecture `TileOpsQwen3_8ForCausalLM` |

Each package's README gives the install and launch commands, the required flags, the decode
CUDA graph settings and the unsupported features.

The first request of a new prompt length may compile kernels. In a container, keep the
[kernel cache](../stability.md#caching-and-logging) on a volume, so that a restarted server
reuses them.

## The nightly run

The [Serving workflow](https://github.com/tile-ai/TileOPs/actions/workflows/serving.yml)
serves real checkpoints through the plugins and measures them against the engine's own
model. It publishes one file to the `snapshots` branch of
[tile-ai/TileOPs-nightly](https://github.com/tile-ai/TileOPs-nightly), and only after a
passing run, so a failed night leaves the last good results in place.

Each target's results are rendered onto that model's page:

| Target | Model page |
| --- | --- |
| `sglang-qwen3.8-27b` | [Qwen3.8](qwen3-8.md) |
