# 在 vLLM 中使用 TileOPs

本例用 TileOPs 替换 Qwen 稠密 MLP 里的 `SiluAndMul` 激活函数。模型名、
权重和 vLLM worker 都保持不变。验证范围是 vLLM 0.34.0 的原生模型实现，
单张 NVIDIA GPU，eager 模式。

## 替换发生在哪里

模型仍然调用 `SiluAndMul()`。构造这一层时，vLLM 在
[仓外实现（OOT）注册表](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/custom_op.py)
中查找**类名** `SiluAndMul`。`@SiluAndMul.register_oot` 将子类注册到这个名字下。
小写的 `silu_and_mul` 是原生 op 的配置名。

子类重写 `forward_cuda`，将输入的前导维度展平，向 `SiLUAndMulFwdOp`
传入形状为 `[M, 2*N]` 的矩阵，再恢复输出的前导维度。每行的前半部分是门控值。
层在构造时保存 TileOPs 实例，后续调用复用该实例。

同一进程内所有使用这个类的模型都会受影响。如果模型的融合 MLP 跳过了
`SiluAndMul`，这次替换也不会生效。

## 构建插件

先准备好能同时运行两个项目的环境。示例 wheel 只包含适配代码，安装时保留现有
CUDA 和模型依赖。测试环境为 H200、Python 3.12、PyTorch 2.14.0+cu132、
TileLang 0.1.16、[TileOPs b8a2d62](https://github.com/tile-ai/TileOPs/tree/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a)
和 vLLM 0.34.0。开发镜像见[开发指南](development.md)。两个项目指定的
TileLang 版本不同，TileOPs 使用[版本覆盖配置](https://github.com/tile-ai/TileOPs/blob/b8a2d6208ff8cc16f8b7377bcd77629302ef8f9a/.github/runner/overrides.txt)
解决这一冲突。

在[文档仓库](https://github.com/tile-ai/TileOPs.github.io)根目录执行以下命令。
[示例目录](https://github.com/tile-ai/TileOPs.github.io/tree/main/examples/vllm-oot)包含插件、
打包配置和验证脚本。
每个 worker 的 Python 环境都要安装这个 wheel。

```bash
python -c 'import vllm; from tileops.elementwise import SiLUAndMulFwdOp; print(vllm.__version__)'
python -m pip wheel --no-deps ./examples/vllm-oot -w dist
python -m pip install --force-reinstall --no-deps dist/tileops_vllm_oot_demo-0.1.0-py3-none-any.whl
```

通过[通用插件入口](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/plugin_system.md)，
vLLM 在各进程构造模型前调用 `load_plugin()`。仅在客户端导入模块，
新启动的 worker 进程无法获得注册结果。

```toml
{% include "../../examples/vllm-oot/pyproject.toml" %}
```

插件默认关闭。设置 `TILEOPS_DEMO=1` 后才会自动注册。若已配置
`VLLM_PLUGINS` 白名单，请加入 `tileops_demo`。避免同时启用两个替换同一类的插件。

```python
{% include "../../examples/vllm-oot/tileops_vllm_demo.py" %}
```

做单进程实验时，也可以将 `tileops_vllm_demo.py` 放在 Python 的导入路径下，
在创建层之前显式调用 `register()`。手动调用会跳过环境变量开关。
缓存可避免在同一解释器中重复注册。

## 验证算子调用和生成结果

离开插件源码目录，在两个新进程中分别运行替换版和原生版。两次使用同一份权重。
离线运行时可以将模型名换成本地快照路径。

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

`check.py` 对四条提示词做贪心解码，每条保存 16 个输出 token ID。
每个进程首次成功调用 TileOPs 后会打印一条日志，例如
`[tileops_demo pid=692] SiLUAndMulFwdOp (2048, 6144)`。
这条日志可能来自预热，能确认实际调用。生成结果要另用 `cmp` 核对。

```python
{% include "../../examples/vllm-oot/check.py" %}
```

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
