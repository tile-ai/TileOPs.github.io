# Models

`tileops.models` holds published models composed from the public ops. Each model runs on
one device and advances one request at a time.

The models are installed from TileOPs `main`. The `models` extra adds `safetensors`, used
to load a checkpoint:

```bash
pip install "tileops[models] @ git+https://github.com/tile-ai/TileOPs"
```

## Available models

| Module | Model classes | Checkpoint |
| --- | --- | --- |
| `tileops.models.deepseek_v4_flash` | `DeepseekV4FlashForCausalLM` | DeepSeek-V4-Flash |
| `tileops.models.glm5_next` | `Glm5NextForCausalLM`, and `Glm5NextForConditionalGeneration` with the vision encoder | GLM-5.3-Flash |
| `tileops.models.qwen3_5_moe` | `Qwen3_5MoEForCausalLM` | Qwen3.6-35B-A3B, Qwen3.5-35B-A3B; text only |
| `tileops.models.qwen3_8` | `Qwen3_8ForCausalLM` | Qwen3.8-27B, Qwen3.6-27B, Qwen3.5-27B; text only |
| `tileops.models.qwen3_8_flash_next` | `Qwen3_8FlashNextForCausalLM` | Qwen3.8-Flash-Next; text only |

Each module also exports the model's config classes. `from_hf` on a config class reads the
contents of a Hugging Face `config.json`, and raises `ValueError` on a setting the model
does not compute.

## Loading and generating

```python
from tileops.models.qwen3_8 import Qwen3_8ForCausalLM

model = Qwen3_8ForCausalLM.from_pretrained("/path/to/Qwen3.8-27B", max_seq_len=4096)
tokens = model.generate(prompt_ids, max_new_tokens=128)   # prompt_ids: a list of token IDs
```

The caller tokenizes the prompt and decodes the tokens.

### Constructor options

`from_pretrained` passes its keywords to the constructor.

| Option | Default | Meaning |
| --- | --- | --- |
| `device` | `"cuda"` | the device that holds the weights and the decoding state |
| `max_seq_len` | `4096` | the most tokens a request holds, prompt included |
| `cuda_graph` | `True` | on CUDA, captures the decode step as a CUDA graph and replays it |
| `mtp` | `False` | DeepSeek-V4-Flash and GLM-5.3-Flash: also builds the multi-token prediction (MTP) layer, which `speculate` needs; its weights load with the rest |
| `fused_decode` | `False` | Qwen3.8-Flash-Next: runs the fused single-token residual ops, on SM90 with at least 132 SMs |

### Methods

| Method | What it does |
| --- | --- |
| `from_pretrained(path, **options)` | builds the model from a Hugging Face checkpoint directory of `config.json` and `safetensors` shards |
| `load_weights(weights)` | fills a constructed model, once, from an iterable of `(name, tensor)` pairs under the checkpoint's names |
| `forward(input_ids, start_pos=0)` | runs `[1, S]` token IDs from `start_pos` and returns the last token's float32 logits `[1, vocab_size]`; position 0 starts a new request |
| `generate(prompt_ids, max_new_tokens, *, eos_token_id=None)` | extends the prompt greedily and returns the new tokens |
| `speculate(prompt_ids, max_new_tokens, *, eos_token_id=None)` | generates greedily with one MTP draft a step, and returns the new tokens and the number of accepted drafts |
| `reset()` | ends the request |

`Glm5NextForConditionalGeneration` takes images and videos with a request's first call, as the
keywords `pixel_values`, `image_grid_thw`, `pixel_values_videos` and `video_grid_thw` of
`forward`, `generate` and `speculate`.

## In this section

- [Serving](serving.md): running the models in SGLang and vLLM.
- [Results](results.md): answers and request times of the latest serving run.
