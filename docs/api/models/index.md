# Models API

The classes under [`tileops.models`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models)
share one interface: construct or load a model, run tokens through it, and end the request.
This page is that interface. Each model below has a page of its own: its classes, its
config, and the calls only it offers.

What each model computes, and which checkpoints it loads, is in the [Models Guide](../../models/index.md).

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

## The models

| Model | Classes |
| --- | --- |
| [Qwen3.8](qwen3-8.md) | `Qwen3_8ForCausalLM`, `Qwen3_8Config` |
| [Qwen3.8-Flash-Next](qwen3-8-flash-next.md) | `Qwen3_8FlashNextForCausalLM`, `Qwen3_8FlashNextConfig` |
| [Qwen3.6-35B-A3B](qwen3-5-moe.md) | `Qwen3_5MoEForCausalLM`, `Qwen3_5MoEConfig` |
| [DeepSeek-V4-Flash](deepseek-v4-flash.md) | `DeepseekV4FlashForCausalLM`, `DeepseekV4FlashConfig`, `RequestCache` |
| [GLM-5.3-Flash](glm5-next.md) | `Glm5NextForCausalLM`, `Glm5NextForConditionalGeneration`, three config classes |

Each model's config class reads a Hugging Face `config.json` with `from_hf`, which raises
`ValueError` on a setting the model does not compute.
