# DeepSeek-V4-Flash

[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) composed from the
public TileOPs ops. It ships as Hugging Face `model_type` `deepseek_v4`.

!!! info "At a glance"

    **Module** [`tileops.models.deepseek_v4_flash`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models/deepseek_v4_flash) ·
    **Classes** `DeepseekV4FlashForCausalLM`, `DeepseekV4FlashConfig` ·
    **Inputs** text

    **Checkpoints** [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

## Using it

```python
from tileops.models.deepseek_v4_flash import DeepseekV4FlashForCausalLM

model = DeepseekV4FlashForCausalLM.from_pretrained(
    "/path/to/DeepSeek-V4-Flash", max_seq_len=4096, mtp=True)
tokens, accepted = model.speculate(prompt_ids, max_new_tokens=128)
```

Besides the shared options of the [Models API](../api/models.md#tileops.models._causal_lm.CausalLM),
this class takes one of its own.

| Option | Default | Meaning |
| --- | --- | --- |
| `mtp` | `False` | also builds the multi-token prediction layer, which `speculate` needs; its weights load with the rest |

## Architecture

!!! note "Coming soon"

    A diagram of the model is on its way.

## Performance

<!-- serving-results -->
