# Qwen3.8-Flash-Next

The [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) text model and its
components composed from the public TileOPs ops.

!!! info "At a glance"

    **Module** [`tileops.models.qwen3_8_flash_next`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models/qwen3_8_flash_next) ·
    **Classes** `Qwen3_8FlashNextForCausalLM`, `Qwen3_8FlashNextConfig` ·
    **Inputs** text

    **Checkpoints** [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)

## Using it

```python
from tileops.models.qwen3_8_flash_next import Qwen3_8FlashNextForCausalLM

model = Qwen3_8FlashNextForCausalLM.from_pretrained(
    "/path/to/Qwen3.8-Flash-Next", max_seq_len=4096, fused_decode=True)
tokens = model.generate(prompt_ids, max_new_tokens=128)
```

Besides the shared options of the [Models API](../api/models/index.md#tileops.models._causal_lm.CausalLM),
this class takes one of its own.

| Option | Default | Meaning |
| --- | --- | --- |
| `fused_decode` | `False` | runs the fused single-token residual ops, on SM90 with at least 132 SMs |

## Architecture

!!! note "Coming soon"

    A diagram of the model is on its way.

## Performance

[Serving benchmark results](../benchmarks/models/qwen3-8-flash-next.md): latency, accuracy checks and generated text, from the latest nightly run that published.
