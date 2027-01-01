# Serving

Two plugin packages in the TileOPs repository run the Qwen3.8-27B text decoder inside an
inference engine, one request at a time on one GPU. The engine loads the weights, schedules
requests, manages the cache and samples tokens.

| Engine | Package | How the model is selected |
| --- | --- | --- |
| SGLang 1.0.1 | [`integrations/sglang`](https://github.com/tile-ai/TileOPs/tree/main/integrations/sglang) | the plugin replaces SGLang's model of the same architecture |
| vLLM 0.35.0 | [`integrations/vllm`](https://github.com/tile-ai/TileOPs/tree/main/integrations/vllm) | `hf_overrides` names the architecture `TileOpsQwen3_8ForCausalLM` |

Each package's README gives the install and launch commands, the required flags, the decode
CUDA graph settings and the unsupported features.

The first request of a new prompt length may compile kernels. In a container, keep the
[kernel cache](../stability.md#caching-and-logging) on a volume, so that a restarted server
reuses them.
