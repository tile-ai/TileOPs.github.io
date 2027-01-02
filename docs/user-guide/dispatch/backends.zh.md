# backend 如何接入 TileOPs

第三方 backend 通过 target 接入：为 op 注册 builder，接管这个 op 的全部调用。TileOPs 各 op 的 kernel 接口与 call spec 不是公开 API，backend 不为单个 kernel 接口新增实现。

## 1. target 与 in-tree 实现各自服务的范围 {#choose}

<div class="diagram-scroll" markdown>
![target 与 in-tree 实现服务的范围](img/extension.svg){ style="--drawing-width: 35rem" }
</div>

**图 1** target 与 in-tree 实现各自服务的范围。青色为系统提供的部分，紫色为 TileOPs 开发者编写的部分，绿色为 backend 提供的部分。

**表 1** target 的作用范围

| No. | 项目 | target |
| --- | --- | --- |
| 1 | 改变什么 | op 的全部调用，所有写入张量都为空的调用除外 |
| 2 | 作用于 | 选中该 target 的 op 实例 |
| 3 | 依据的契约 | manifest 中 op 的签名 |

## 2. 替换整个 op：target {#target}

target 协议的完整写法、一个可运行的模板 backend 与常见报错，见[接入新硬件 backend](../../backends.md)。本节只给出概要。

target 是 backend 为一组 kernel 取的名字。target 为某个 op 注册 builder 之后，选中该 target 的 op 实例的调用都由 target 服务，op 自己的 `forward` 不执行。一次调用写入的所有张量都为空时例外：这时 target 与 in-tree 实现都不执行，输出按签名构造。

```python
from tileops.backend import TensorSpec, register_detector, register_kernel_builder
from .kernels import AcmeRMSNorm

register_detector(target="acme", detect=lambda device: device.type == "acme")

def build_rms_norm(x: TensorSpec, weight: TensorSpec | None, *,
                   normalized_shape, eps, group_size, zero_centered):
    if group_size is not None or zero_centered:
        raise ValueError(f"acme rms_norm implements neither group_size nor zero_centered, "
                         f"got group_size={group_size}, zero_centered={zero_centered}")
    return AcmeRMSNorm(normalized_shape, eps, x.dtype)

register_kernel_builder(op="RMSNormFwdOp", target="acme", build_kernel=build_rms_norm)
```

- `build_kernel` 按 op 的 `signature.inputs` 顺序接收每个输入的描述：张量是 `TensorSpec`，张量序列是由它组成的 tuple，调用期标量是它的 Python 类型，持有 `None` 的输入是 `None`，例如未传入的 `RMSNormFwdOp` 的 `weight`。它以关键字接收 `signature.params`。它返回的 kernel 在调用时按同样的顺序接收输入本身，并以关键字接收调用方传入的输出缓冲与执行参数。导入模块时不编译任何代码，构建在 `build_kernel` 被调用时发生。
- 返回的 kernel 可选定义 `request_tune()` 与 `config`，含义与 in-tree `Kernel` 的同名成员相同，见[接入新硬件 backend § build_kernel](../../backends.md#build-kernel)。
- op 实例按调用设备、每个输入的描述、各 manifest 参数的值与 builder，缓存 `build_kernel` 返回的 kernel，见[接入新硬件 backend § kernel 的重建条件](../../backends.md#memo)。
- op 实例在第一次需要执行实现的调用中确定 target，此后不变：构造参数 `target=` 优先，其次是 `set_default_target` 设置的进程默认值，最后由各 target 的 detector 检测调用设备；没有 target 认领时使用 in-tree 实现，多个 target 认领时报 `AmbiguousTargetError`。写入张量都为空的调用不确定 target；确定 target 的那次调用失败时，选择被撤销，下一次调用重新确定。
- 传给 target 的调用已经通过由签名生成的检查，没有编译边界的 op 在被 trace 时例外，此时不运行检查；除声明了 `device: cpu` 的张量外，所有张量位于调用设备上；所有不被写入的输入都是连续的，被写入的输入在声明了 `contiguous: true` 时是连续的；每个调用张量的起始地址都在 16 字节边界上；被写入的张量不与其他调用张量共享字节，manifest 条目在 `overlaps` 中列出的输入除外。
- 选中的 target 没有为这个 op 注册 builder、而 op 自己持有 kernel 时，调用报 `OpNotServedError`（`OpNotAvailableError` 的子类），不退回 in-tree 实现。

注册在 backend 模块被导入时完成。backend 在 `pyproject.toml` 中声明 entry point，TileOPs 在构造第一个 op 时导入它：

```toml
[project.entry-points."tileops.backends"]
acme = "tileops_acme"
```

模块导入失败时，它的全部注册被撤销，TileOPs 发出 `RuntimeWarning`，失败记录可以通过 `tileops.backend.load_failures()` 查看。
