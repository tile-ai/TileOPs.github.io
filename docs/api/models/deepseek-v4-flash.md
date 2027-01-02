# DeepSeek-V4-Flash API

Beyond the [shared interface](index.md), this model serves several requests at once. The
caller holds a `RequestCache` and gives each request a slot; `prefill_batch` runs the next
chunk of each, and `decode_batch` takes one token of each in a single step.

What the model computes is on its [model page](../../models/deepseek-v4-flash.md).

```python
from tileops.models.deepseek_v4_flash import DeepseekV4FlashForCausalLM, RequestCache

model = DeepseekV4FlashForCausalLM.from_pretrained("/path/to/DeepSeek-V4-Flash")
cache = RequestCache(model.config, slots=8, max_seq_len=4096, device=model.device)
slots = [cache.allocate() for _ in prompts]

logits = model.prefill_batch(prompts, [0] * len(prompts), slots, cache)
positions = [len(p) for p in prompts]          # the next position of each request
for _ in range(max_new_tokens):
    next_ids = logits[:, -1].argmax(-1).tolist()
    logits = model.decode_batch(next_ids, positions, slots, cache)
    positions = [p + 1 for p in positions]
for slot in slots:
    cache.free(slot)
```

A prompt may be split into chunks of any size; `decode_batch` continues wherever the chunks
left off. On a CUDA device with `cuda_graph`, the first decode step of a given number of
requests captures a graph that later steps replay.

## Batched calls

::: tileops.models.deepseek_v4_flash.model.DeepseekV4FlashForCausalLM
    options:
      show_root_heading: true
      heading_level: 3
      members: ["prefill_batch", "decode_batch"]
      show_bases: false
      inherited_members: false

## The request cache

::: tileops.models.deepseek_v4_flash.cache.RequestCache
    options:
      show_root_heading: true
      heading_level: 3
      members: ["allocate", "free", "states", "check"]

## Configuration

::: tileops.models.deepseek_v4_flash.DeepseekV4FlashConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]
