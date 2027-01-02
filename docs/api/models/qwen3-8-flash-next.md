# Qwen3.8-Flash-Next API

Takes `fused_decode`, which runs the fused single-token residual ops on SM90 with at least 132 SMs. The interface it shares with every other model is on the [Models API](index.md); what it computes is on its [model page](../../models/qwen3-8-flash-next.md).

## Classes

::: tileops.models.qwen3_8_flash_next.Qwen3_8FlashNextForCausalLM
    options:
      show_root_heading: true
      heading_level: 3
      members: ['__init__']
      show_bases: false
      inherited_members: false

## Configuration

::: tileops.models.qwen3_8_flash_next.Qwen3_8FlashNextConfig
    options:
      show_root_heading: true
      heading_level: 3
      members: ['from_hf']
      show_bases: false
      inherited_members: false
