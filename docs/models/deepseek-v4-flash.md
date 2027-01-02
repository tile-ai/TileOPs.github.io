# DeepSeek-V4-Flash

[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) composed from the
public TileOPs ops. It ships as Hugging Face `model_type` `deepseek_v4`.

!!! info "At a glance"

    **Module** [`tileops.models.deepseek_v4_flash`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models/deepseek_v4_flash) ·
    **Classes** `DeepseekV4FlashForCausalLM`, `DeepseekV4FlashConfig`, `RequestCache` ·
    **Inputs** text

    **Checkpoint** [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) ·
    43 layers · 4,096 wide · 256 routed experts, 6 per token · 1M positions

## Using it

```python
from tileops.models.deepseek_v4_flash import DeepseekV4FlashForCausalLM

model = DeepseekV4FlashForCausalLM.from_pretrained(
    "/path/to/DeepSeek-V4-Flash", max_seq_len=4096, mtp=True)
tokens, accepted = model.speculate(prompt_ids, max_new_tokens=128)
```

Besides the shared options of the [Models API](../api/models/index.md#tileops.models._causal_lm.CausalLM),
this class takes one of its own.

| Option | Default | Meaning |
| --- | --- | --- |
| `mtp` | `False` | also builds the multi-token prediction layer, which `speculate` needs; its weights load with the rest |

## Serving many requests

The calls above run one request. To serve several at once — a `RequestCache` of slots,
`prefill_batch` and `decode_batch` — see the
[DeepSeek-V4-Flash API](../api/models/deepseek-v4-flash.md). SGLang serves this model over
those calls; the flags it needs are in [Serving](serving.md).

## Model architecture

The decoder is 43 layers over `hc_mult` parallel streams: multi-way Hyper-Connections carry
four streams through the stack, and a head collapses them before the LM head. Each layer is
attention and a mixture of experts, each wrapped in its own Hyper-Connection.

**Attention** is multi-query over a 128-token sliding window. Queries come from a low-rank
projection; key and value share one 512-wide row whose trailing 64 dimensions carry
interleaved RoPE. A compressed layer's frequencies are YaRN-interpolated against the
checkpoint's 65,536 trained positions, at every position; a window-only layer rotates by
ordinary RoPE. The output
is projected per group and mixed back.

**Compressed entries.** `compress_ratios[i]` says what layer `i` attends to beyond its
window: 0 is the window alone, 4 adds overlapping compressed entries chosen by the lightning
indexer, and any other ratio attends to every closed entry. A compressor pools every `ratio`
tokens of the KV into one entry. Of the 43 decoder layers, 21 compress at 4, 20 at 128 and 2 use the window alone; the MTP layer is window-only, which the model requires.

**The lightning indexer** selects each query's top 512 compressed entries of an indexed layer.
It keeps its entries as FP8 rows with power-of-two scales, the layout `FP8LightningIndexerFwdOp`
reads, so a decode step scores them in place.

**The MoE** is 256 routed MXFP4 experts and one shared FP8 expert, six routed experts a token,
with a clamped SwiGLU. The first three layers route by a token-id table; the rest by
`sqrtsoftplus` scores and a selection bias.

!!! note "Coming soon"

    Diagrams of the stack, a layer and the two attention paths.

## Performance

[Serving benchmark results](../benchmarks/models/deepseek-v4-flash.md): latency, accuracy checks and generated text, from the latest nightly run that published.
