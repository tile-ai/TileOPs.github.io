# Models API

The classes under [`tileops.models`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models)
share one interface: construct or load a model, run tokens through it, and end the request.
Which checkpoints each class loads, and what is particular to one of them, is on the
[Models](../models/index.md) pages.

## The model interface

Every model class derives from `CausalLM`. `from_pretrained` passes its keywords to the
constructor, so the constructor's parameters are the options a caller sets.

::: tileops.models._causal_lm.CausalLM
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3
      members:
        - __init__
        - from_pretrained
        - load_weights
        - forward
        - generate
        - speculate
        - draft
        - verify
        - reset

## Configurations

Each model exports a config class. `from_hf` reads the contents of a Hugging Face
`config.json` and raises `ValueError` on a setting the model does not compute.

::: tileops.models.qwen3_8.Qwen3_8Config
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]

::: tileops.models.qwen3_8_flash_next.Qwen3_8FlashNextConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]

::: tileops.models.qwen3_5_moe.Qwen3_5MoEConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]

::: tileops.models.deepseek_v4_flash.DeepseekV4FlashConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]

::: tileops.models.glm5_next.Glm5NextConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]

::: tileops.models.glm5_next.Glm5NextVisionConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]

::: tileops.models.glm5_next.Glm5NextMultimodalConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ["from_hf"]
