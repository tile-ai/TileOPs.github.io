# Qwen3.6-35B-A3B

The Qwen3.6-35B-A3B text decoder composed from the public TileOPs ops, a mixture-of-experts
model with 3B parameters active per token. It ships as Hugging Face `model_type`
`qwen3_5_moe`; [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) has the same
config values and the same text decoder tensor names, so its checkpoint loads as well.

!!! info "At a glance"

    **Module** [`tileops.models.qwen3_5_moe`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models/qwen3_5_moe) ·
    **Classes** `Qwen3_5MoEForCausalLM`, `Qwen3_5MoEConfig` ·
    **Inputs** text

    **Checkpoints** [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) ·
    [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)

## Using it

```python
from tileops.models.qwen3_5_moe import Qwen3_5MoEForCausalLM

model = Qwen3_5MoEForCausalLM.from_pretrained("/path/to/Qwen3.6-35B-A3B", max_seq_len=4096)
tokens = model.generate(prompt_ids, max_new_tokens=128)
```

The class takes the shared constructor options and adds none of its own. They are documented
in the [Models API](../api/models/index.md#tileops.models._causal_lm.CausalLM). The expert routing
runs on the [MoE ops](../api/moe.md).

## Architecture

!!! note "Coming soon"

    A diagram of the model is on its way.

## Performance

[Serving benchmark results](../benchmarks/models/qwen3-5-moe.md): latency, accuracy checks and generated text, from the latest nightly run that published.
