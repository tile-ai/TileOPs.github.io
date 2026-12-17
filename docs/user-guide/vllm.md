# Using TileOPs in vLLM

A dense Qwen MLP constructs its activation with `SiluAndMul()`. A plugin
can have TileOPs run the CUDA computation of that layer while keeping the
model name, weights and vLLM worker unchanged.

Start in an empty directory. Two files make up the plugin. A third checks it.

| # | File | What it does |
| --- | --- | --- |
| 1 | `pyproject.toml` | Declares the entry point each worker discovers |
| 2 | `tileops_vllm_demo.py` | Registers a subclass that calls `SiLUAndMulFwdOp` in `forward_cuda` |
| 3 | `check.py` | Saves generated token IDs for comparison |

## Step 1: declare the entry point in `pyproject.toml`

Before building the model, each vLLM process loads the
[general plugins](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/plugin_system.md) in the `vllm.general_plugins` group.
Here `tileops_demo` names the plugin and `tileops_vllm_demo:load_plugin`
identifies the Python function to call. Importing a module in the client
alone cannot register a class in a fresh worker.

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "tileops-vllm-oot-demo"
version = "0.1.0"
description = "Opt-in SiLU-and-Mul example for an existing vLLM 0.34.0 and TileOPs environment"
requires-python = ">=3.10"

[project.entry-points."vllm.general_plugins"]
tileops_demo = "tileops_vllm_demo:load_plugin"

[tool.setuptools]
py-modules = ["tileops_vllm_demo"]
```

## Step 2: replace `SiluAndMul`

The model still constructs `SiluAndMul()`. When vLLM constructs the layer, its
[out-of-tree (OOT) registry](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/custom_op.py)
looks up the **class name** `SiluAndMul`. The decorator
`@SiluAndMul.register_oot` registers a subclass under that key. The string
`silu_and_mul` is the original op's configuration name.

The subclass overrides `forward_cuda`. It flattens leading dimensions,
calls `SiLUAndMulFwdOp` with a matrix of shape `[M, 2*N]`, then restores the
leading dimensions of the result. The first half of each row is the gate.
The layer keeps the TileOPs instance alive and reuses it across calls.

This registration applies to every model using that class in the process.
A fused MLP that skips `SiluAndMul` will skip this override too.

Save the following as `tileops_vllm_demo.py`. With `TILEOPS_DEMO=1`, the entry
point calls `register()`. The cache prevents a second registration in the same
interpreter. The plugin stays inactive by default.

```python
"""Importing this module alone leaves vLLM's registry unchanged."""

import os
from functools import cache


def load_plugin():
    """vLLM discovers installed plugins by default. Require explicit opt-in."""
    if os.environ.get("TILEOPS_DEMO") == "1":
        register()


@cache
def register():
    """Install one replacement per interpreter, before constructing model layers."""
    import torch
    from vllm.model_executor.layers.activation import SiluAndMul

    @SiluAndMul.register_oot
    class TileOpsSiluAndMul(SiluAndMul):
        report_first_call = os.getenv("TILEOPS_DEMO_TRACE") == "1"
        observed = False

        def __init__(self, *, compile_native=True):
            super().__init__(compile_native=compile_native)
            from tileops.elementwise import SiLUAndMulFwdOp

            self.tile_op = SiLUAndMulFwdOp()

        def forward_cuda(self, x):
            # Narrow inference example for NVIDIA GPUs and ordinary packed gates.
            if (
                torch.version.hip is not None
                or not x.is_cuda
                or x.dtype not in (torch.float16, torch.bfloat16)
                or x.ndim not in (2, 3)
                or not x.is_contiguous()
                or x.numel() == 0
                or x.shape[-1] % 2 != 0
                or torch.is_grad_enabled()
            ):
                return super().forward_cuda(x)
            y = self.tile_op(x.reshape(-1, x.shape[-1]))
            if self.report_first_call and not self.observed and not torch.compiler.is_compiling():
                type(self).observed = True
                print(
                    f"[tileops_demo pid={os.getpid()}] SiLUAndMulFwdOp {tuple(x.shape)}", flush=True
                )
            return y.reshape(*x.shape[:-1], x.shape[-1] // 2)

    return TileOpsSiluAndMul
```

For a single-process experiment you can also put this file on the import
path and call `register()` explicitly before constructing any layers.
This bypasses the environment switch.

## Step 3: build and install the plugin

Use an environment that can already run both projects. The example wheel
contains only the adapter and leaves the CUDA stack and model dependencies
alone. The test environment used Python 3.12, PyTorch 2.14.0+cu132,
TileLang 0.1.16, [TileOPs at b8a2d62](https://github.com/tile-ai/TileOPs/tree/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a)
and vLLM 0.34.0 on an H200. See the [development guide](development.md)
for the dev image. TileOPs uses a [TileLang version override](https://github.com/tile-ai/TileOPs/blob/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a/.github/runner/overrides.txt)
because the two projects pin different versions.

Build the wheel in the directory containing the two files above. Install it
in the Python environment of each worker.

```bash
python -c 'import vllm; from tileops.elementwise import SiLUAndMulFwdOp; print(vllm.__version__)'
python -m pip wheel --no-deps . -w dist
python -m pip install --force-reinstall --no-deps dist/tileops_vllm_oot_demo-0.1.0-py3-none-any.whl
```

If you already use a `VLLM_PLUGINS` allowlist, add `tileops_demo` to it.
Avoid loading two plugins that replace the same class.

## Step 4: check dispatch and generated tokens

Save the following as `check.py` in the same directory. It runs the native
vLLM model implementation on one NVIDIA GPU in eager mode. The environment
variable at startup selects the implementation for each run.

```python
"""Run one side of a greedy-generation comparison in a fresh process."""

import json
import sys
from pathlib import Path

from vllm import LLM, SamplingParams


def main(model, output):
    llm = LLM(
        model=model,
        dtype="bfloat16",
        enforce_eager=True,
        seed=0,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.6,
    )
    prompts = [
        "The capital of France is",
        "The first four prime numbers are",
        "1 + 1 =",
        "Hello, my name is",
    ]
    params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    results = llm.generate(prompts, params, use_tqdm=False)
    ids = [list(result.outputs[0].token_ids) for result in results]
    if [len(row) for row in ids] != [16] * len(prompts):
        raise RuntimeError("Expected 16 output tokens per prompt")
    Path(output).write_text(json.dumps(ids), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
```

Copy the check into an empty directory so Python imports the installed package.
Run each implementation in a fresh process with the same checkpoint. Replace
the model ID with a local snapshot path to run offline.

```bash
set -eu
work=$(mktemp -d)
cp check.py "$work/"
cd "$work"
model=Qwen/Qwen3-0.6B
export TILEOPS_DEMO_TRACE=1
TILEOPS_DEMO=1 python check.py "$model" tileops.json >tileops.log 2>&1
grep -F '[tileops_demo pid=' tileops.log
TILEOPS_DEMO=0 python check.py "$model" native.json >native.log 2>&1
if grep -Fq '[tileops_demo pid=' native.log; then
    echo "Unexpected TileOPs call in the native run"
    exit 1
fi
cmp native.json tileops.json
```

`check.py` uses greedy decoding on four prompts and saves 16 token IDs per
prompt. The trace prints once per process after a successful TileOPs call.
A line such as `[tileops_demo pid=692] SiLUAndMulFwdOp (2048, 6144)`
can come from warmup. The marker confirms dispatch. The token comparison
checks the model output separately.

On the H200, all 64 output IDs matched for [this Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca).
The activation values can still differ due to rounding. A token mismatch
on another input warrants checking the layer outputs and logits.

## Serve and switch back

```bash
TILEOPS_DEMO=1 TILEOPS_DEMO_TRACE=1 vllm serve Qwen/Qwen3-0.6B \
    --host 127.0.0.1 --enforce-eager --dtype bfloat16 \
    --max-model-len 512 --max-num-seqs 4 --gpu-memory-utilization 0.6
```

Omit `TILEOPS_DEMO_TRACE` to silence the marker. Restart with
`TILEOPS_DEMO=0` to restore the original class. Changing the environment
does not alter an existing model.

If no marker appears, check the worker's Python environment, plugin allowlist
and model class. The example delegates to the parent for inputs outside its
guards, including FP32. It propagates kernel errors. Compiled execution,
CUDA graph replay and other model backends need separate validation.
