# 在 vLLM 中使用 TileOPs

Qwen 的稠密 MLP 在构造时调用 `SiluAndMul()`。本页用一个仓外插件把这一层的
CUDA 计算交给 TileOPs。模型名、权重和 vLLM worker 保持不变。

在空目录中写两个文件，就能构建这个插件。第三个文件用来验证替换结果。

| # | 文件 | 作用 |
| --- | --- | --- |
| 1 | `pyproject.toml` | 声明插件入口，让每个 worker 都能找到插件 |
| 2 | `tileops_vllm_demo.py` | 注册替换类，在 `forward_cuda` 中调用 `SiLUAndMulFwdOp` |
| 3 | `check.py` | 用同一组提示词对比两次生成的 token ID |

## 第一步，在 `pyproject.toml` 中声明入口

vLLM 在各进程构造模型前，按[通用插件协议](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/plugin_system.md) 加载
`vllm.general_plugins` 组的入口。下面的 `tileops_demo` 是插件名，
`tileops_vllm_demo:load_plugin` 指向 Python 模块中的函数。
仅在客户端导入模块，新启动的 worker 进程无法获得注册结果。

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

## 第二步，替换 `SiluAndMul`

模型仍然调用 `SiluAndMul()`。构造这一层时，vLLM 在
[仓外实现（OOT）注册表](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/custom_op.py)
中查找**类名** `SiluAndMul`。`@SiluAndMul.register_oot` 将子类注册到这个名字下。
小写的 `silu_and_mul` 是原生 op 的配置名。

子类重写 `forward_cuda`，将输入的前导维度展平，向 `SiLUAndMulFwdOp`
传入形状为 `[M, 2*N]` 的矩阵，再恢复输出的前导维度。每行的前半部分是门控值。
层在构造时保存 TileOPs 实例，后续调用复用该实例。

同一进程内所有使用这个类的模型都会受影响。如果模型的融合 MLP 跳过了
`SiluAndMul`，这次替换也不会生效。

将以下代码保存为 `tileops_vllm_demo.py`。插件默认关闭。设置
`TILEOPS_DEMO=1` 时，入口函数调用 `register()`。缓存可避免同一解释器重复注册。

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

做单进程实验时，也可以将这个文件放在 Python 导入路径下，在创建层之前显式调用
`register()`。手动调用会跳过环境变量开关。

## 第三步，构建并安装插件

先准备好能同时运行两个项目的环境。示例 wheel 只包含适配代码，安装时保留现有
CUDA 和模型依赖。测试环境为 H200、Python 3.12、PyTorch 2.14.0+cu132、
TileLang 0.1.16、[TileOPs b8a2d62](https://github.com/tile-ai/TileOPs/tree/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a)
和 vLLM 0.34.0。开发镜像见[开发指南](development.md)。两个项目指定的
TileLang 版本不同，TileOPs 使用[版本覆盖配置](https://github.com/tile-ai/TileOPs/blob/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a/.github/runner/overrides.txt)
解决这一冲突。

在前两步的文件所在目录中构建 wheel。每个 worker 的 Python 环境都要安装这个 wheel。

```bash
python -c 'import vllm; from tileops.elementwise import SiLUAndMulFwdOp; print(vllm.__version__)'
python -m pip wheel --no-deps . -w dist
python -m pip install --force-reinstall --no-deps dist/tileops_vllm_oot_demo-0.1.0-py3-none-any.whl
```

若已配置 `VLLM_PLUGINS` 白名单，请加入 `tileops_demo`。避免同时启用两个替换同一类的插件。

## 第四步，验证算子调用和生成结果

在同一目录中写 `check.py`。脚本使用 vLLM 原生模型实现，在单张 NVIDIA GPU 上以
eager 模式运行。两次运行的代码相同，是否替换由进程启动时的环境变量决定。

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

将验证脚本复制到空目录，确保加载的是安装好的包。分别启动两个新进程，
两次使用同一份权重。离线运行时可以将模型名换成本地快照路径。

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

`check.py` 对四条提示词做贪心解码，每条保存 16 个输出 token ID。
每个进程首次成功调用 TileOPs 后会打印一条日志，例如
`[tileops_demo pid=692] SiLUAndMulFwdOp (2048, 6144)`。
这条日志可能来自预热，能确认实际调用。生成结果要另用 `cmp` 核对。

在 H200 上使用[这一版 Qwen3-0.6B 权重](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，
两次运行的 64 个输出 token ID 全部相同。激活值仍可能因舍入而略有差异。
如果其他输入上出现 token 差异，请进一步对比层输出和 logits。

## 启动服务和切回原生实现

```bash
TILEOPS_DEMO=1 TILEOPS_DEMO_TRACE=1 vllm serve Qwen/Qwen3-0.6B \
    --host 127.0.0.1 --enforce-eager --dtype bfloat16 \
    --max-model-len 512 --max-num-seqs 4 --gpu-memory-utilization 0.6
```

去掉 `TILEOPS_DEMO_TRACE` 可关闭调用日志。设置 `TILEOPS_DEMO=0` 并重启服务
即可恢复原生类。修改环境变量不会改变已经构造的模型。

如果没有出现调用日志，请检查 worker 的 Python 环境、插件白名单和实际模型类。
FP32 等不符合示例条件的输入会交给父类处理。kernel 执行报错会直接抛出。
编译模式、CUDA Graph 回放和其他模型后端需要分别验证。
