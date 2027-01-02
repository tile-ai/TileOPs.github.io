# Models

[`tileops.models`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models) holds
published models composed from the public ops. Each runs on one device. The shared
interface advances one request at a time; DeepSeek-V4-Flash also
[prefills and decodes a batch](../api/models/deepseek-v4-flash.md).

The models are installed from TileOPs `main`. The `models` extra adds
[`safetensors`](https://github.com/huggingface/safetensors), used to load a checkpoint:

```bash
pip install "tileops[models] @ git+https://github.com/tile-ai/TileOPs"
```

```python
from tileops.models.qwen3_8 import Qwen3_8ForCausalLM

model = Qwen3_8ForCausalLM.from_pretrained("/path/to/Qwen3.8-27B", max_seq_len=4096)
tokens = model.generate(prompt_ids, max_new_tokens=128)   # prompt_ids: a list of token IDs
```

The caller tokenizes the prompt and decodes the tokens. The constructor options and the
methods every model shares are in the [Models API](../api/models/index.md).

## Supported models

| # | Model | Module | Checkpoints |
| ---: | --- | --- | --- |
| 1 | [Qwen3.8](qwen3-8.md) | `tileops.models.qwen3_8` | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B); text only |
| 2 | [Qwen3.8-Flash-Next](qwen3-8-flash-next.md) | `tileops.models.qwen3_8_flash_next` | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); text only |
| 3 | [Qwen3.6-35B-A3B](qwen3-5-moe.md) | `tileops.models.qwen3_5_moe` | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B); text only |
| 4 | [DeepSeek-V4-Flash](deepseek-v4-flash.md) | `tileops.models.deepseek_v4_flash` | [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) |
| 5 | [GLM-5.3-Flash](glm5-next.md) | `tileops.models.glm5_next` | [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash); text, images and videos |


## In this section

- [Serving](serving.md): running a model inside [SGLang](https://github.com/sgl-project/sglang) or [vLLM](https://github.com/vllm-project/vllm), what each plugin serves, and where the measured results come from.
- [Models API](../api/models/index.md): the constructor options, the methods and the config classes.
- [Serving benchmark results](../benchmarks/models/index.md): what the nightly run measured against the engine's own implementation.
