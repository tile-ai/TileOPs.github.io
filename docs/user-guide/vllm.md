# Using TileOPs in vLLM

Replace the `SiluAndMul` activation in a dense Qwen MLP while keeping the model
name, weights, and vLLM worker unchanged. This example uses the native model
implementation in vLLM 0.34.0 on one NVIDIA GPU in eager mode.

## What gets replaced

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

## Build the plugin

Use an environment that can already run both projects. The example wheel
contains only the adapter and leaves the CUDA stack and model dependencies
alone. The test environment used Python 3.12, PyTorch 2.14.0+cu132,
TileLang 0.1.16, [TileOPs at b8a2d62](https://github.com/tile-ai/TileOPs/tree/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a)
and vLLM 0.34.0 on an H200. See the [development guide](development.md)
for the dev image. TileOPs uses a [TileLang version override](https://github.com/tile-ai/TileOPs/blob/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a/.github/runner/overrides.txt)
because the two projects pin different versions.

Start in the root of the [documentation repository](https://github.com/tile-ai/TileOPs.github.io).
The [example directory](https://github.com/tile-ai/TileOPs.github.io/tree/main/examples/vllm-oot)
contains the plugin, its package metadata and the test driver.
Install the wheel in the environment of each worker.

```bash
python -c 'import vllm; from tileops.elementwise import SiLUAndMulFwdOp; print(vllm.__version__)'
python -m pip wheel --no-deps ./examples/vllm-oot -w dist
python -m pip install --force-reinstall --no-deps dist/tileops_vllm_oot_demo-0.1.0-py3-none-any.whl
```

The [general plugin entry point](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/plugin_system.md)
lets vLLM call `load_plugin()` in each process before the model is built.
Importing a module in the client alone cannot register a class in a fresh worker.

```toml
{% include "../../examples/vllm-oot/pyproject.toml" %}
```

The plugin stays inactive until you set `TILEOPS_DEMO=1`. If you already
use a `VLLM_PLUGINS` allowlist, add `tileops_demo` to it. Avoid loading two
plugins that replace the same class.

```python
{% include "../../examples/vllm-oot/tileops_vllm_demo.py" %}
```

For a single-process experiment you can also put `tileops_vllm_demo.py`
on the import path and call `register()` explicitly before constructing any
layers. This bypasses the environment switch. The cache prevents a second
registration in the same interpreter.

## Check dispatch and generated tokens

Run the plugin and the original implementation in separate processes outside
the plugin source directory.
Use the same checkpoint for both. Replace the model ID with a local snapshot
path to run offline.

```bash
set -eu
work=$(mktemp -d)
cp examples/vllm-oot/check.py "$work/"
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

```python
{% include "../../examples/vllm-oot/check.py" %}
```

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
