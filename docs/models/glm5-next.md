# GLM-5.3-Flash

[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) composed from the public
TileOPs ops: the text decoder, alone or with its vision encoder. It ships as Hugging Face
`model_type` `glm5_next`.

!!! info "At a glance"

    **Module** [`tileops.models.glm5_next`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models/glm5_next) ·
    **Inputs** text; images and videos through `Glm5NextForConditionalGeneration`

    **Classes** `Glm5NextForCausalLM`, `Glm5NextForConditionalGeneration`,
    `Glm5NextConfig`, `Glm5NextVisionConfig`, `Glm5NextMultimodalConfig`

    **Checkpoints** [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)

## Using it

```python
from tileops.models.glm5_next import Glm5NextForCausalLM

model = Glm5NextForCausalLM.from_pretrained("/path/to/GLM-5.3-Flash", max_seq_len=4096, mtp=True)
tokens, accepted = model.speculate(prompt_ids, max_new_tokens=128)
```

Besides the shared options of the [Models API](../api/models/index.md#tileops.models._causal_lm.CausalLM),
the text decoder takes one of its own.

| Option | Default | Meaning |
| --- | --- | --- |
| `mtp` | `False` | also builds the multi-token prediction layer, which `speculate` needs; its weights load with the rest |

### Images and videos

`Glm5NextForConditionalGeneration` builds the vision encoder beside the decoder. It takes the
pixels with a request's first call, as the keywords `pixel_values`, `image_grid_thw`,
`pixel_values_videos` and `video_grid_thw` of `forward`, `generate` and `speculate`.

```python
from tileops.models.glm5_next import Glm5NextForConditionalGeneration

model = Glm5NextForConditionalGeneration.from_pretrained("/path/to/GLM-5.3-Flash")
tokens = model.generate(prompt_ids, max_new_tokens=128,
                        pixel_values=pixels, image_grid_thw=grid)
```

## Architecture

!!! note "Coming soon"

    A diagram of the model is on its way.

## Performance

[Serving benchmark results](../benchmarks/models/glm5-next.md): latency, accuracy checks and generated text, from the latest nightly run that published.
