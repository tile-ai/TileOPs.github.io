# 添加新 op

新增一个 op 需要在以下七个位置添加代码，表格的顺序也是推荐的编写顺序。

spec 最先编写，因为其余六处的内容都由 spec 决定，最后也都由 spec 校验。**spec 是这条流程的输入，其余六处都依照它编写。**{ .keystone }

| # | 文件 | 由谁对照 spec 检查 | 内容 |
| --- | --- | --- | --- |
| 1 | [`src/tileops/manifest/spec/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/manifest/spec)`<family>.yaml` | 校验器的 `schema` 与 `signature` 两级 | spec 本身 |
| 2 | [`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops)`<family>/…` | 校验器对照 `__init__`、`forward` 与声明的 kernel；每次调用前后生成的检查 | op 类，继承 `Op` |
| 3 | [`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops)`<family>/__init__.py` 与 [`src/tileops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops)`<family>.py` | 校验器：family 的 `__all__` 与 manifest 一致 | op 名，由所属 family 导出，并出现在公开路径 `tileops.<family>.<Op>` 上 |
| 4 | [`src/tileops/_kernels/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_kernels)`<family>/…` | —— | kernel 类，继承 `Kernel` |
| 5 | [`workloads/`](https://github.com/tile-ai/TileOPs/tree/main/workloads)`<family>…` 与 [`workloads/calls/`](https://github.com/tile-ai/TileOPs/tree/main/workloads/calls)`<family>.py` | `bench.cases()`：op 没有登记调用 workload 的工厂时，收集用例即报错；每个 case 在 benchmark 运行时调用这个工厂 | workload 类：输入、参考实现 `ref_program` 与容差；调用 workload 的工厂登记在 `workloads/calls/` 中 |
| 6 | [`tests/ops/`](https://github.com/tile-ai/TileOPs/tree/main/tests/ops)`test_<名字>.py` | 契约测试，逐个运行每个 workload 行 | 与 workload 的 `ref_program` 的数值比对 |
| 7 | [`benchmarks/ops/`](https://github.com/tile-ai/TileOPs/tree/main/benchmarks/ops)`bench_<名字>.py` | 校验器的 `bench` 级 | benchmark |

下文以最简单的矩阵乘 `GEMMFwdOp` 为例，依次说明这七处。示例中的 `GEMMFwdOp` 只做矩阵乘，实际的 op 还接收 `bias`、`out_dtype`、`activation` 与 `pdl`。

## 第一步：写 spec

spec 各字段的含义与写法见[读写 manifest](user-guide/manifest/index.md)。新 op 的 spec 先写成 `status: spec-only`，表示接口已经确定、实现尚未完成。此时所有需要读取代码的检查都会跳过，不会因为找不到类而报错。

`GEMMFwdOp` 的 spec 只列出一行 workload：

```yaml
GEMMFwdOp:
  ref_api: torch.matmul
  family: gemm
  status: spec-only
  signature:
    types:
      Mat:
        params: {t: Bool, R: Dim, C: Dim}
        match: t
        cases:
          - {when: false, is: "[R, C]"}
          - {when: true, is: "[C, R]"}
    forall: {M: Dim, N: Dim, K: Dim, T: "DType[float16 | bfloat16]"}
    params:
      trans_a: {type: bool, default: false}
      trans_b: {type: bool, default: true}
    inputs:
      a: {dtype: T, shape: "Mat[trans_a, M, K]"}
      b: {dtype: T, shape: "Mat[trans_b, K, N]"}
    outputs:
      d: {dtype: T, shape: "[M, N]"}
  workloads:
    - {M: 4096, N: 4096, K: 7168, trans_a: false, trans_b: true,
       dtype_cases: [{T: float16}, {T: bfloat16}], label: ds-v3-prefill-mlp-up}
  roofline:
    flops: "2 * M * N * K"
```

spec 不写文件路径，也不写 kernel。由哪些 kernel 服务这个 op 属于代码的范围，在第二步的 op 类上声明。

## 第二步：写 op 类 {#op-class}

op 类继承 [`Op`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_ops/op_base.py)，位于 spec 与 kernel 之间。每次调用前后的检查，包括 dtype、形状、约束与输出形状推导，都在类定义时依照签名生成，op 类不手写其中任何一项。op 类需要编写的是一次调用如何到达 kernel。TileOPs 之外继承 `Op` 的代码从 `tileops.authoring` 导入 `Op`、`Kernel`、`KernelInterface`、`CallSpec` 与 `Entry`。

### 类的骨架与成员

`GEMMFwdOp` 的骨架如下，略去 docstring：

```python
class GEMMFwdOp(Op):
    contraction_dtype_from = "T"                      # FLOPs priced on T's tensor cores
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gemm_tma": GEMMTMAKernel,
        "gemm_cp_async": GEMMCpAsyncKernel,
        "gemv": GemvKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"gemm": GEMMFwdInterface}

    def __init__(self, trans_a=False, trans_b=True, *, target=None):
        self.trans_a = trans_a
        self.trans_b = trans_b
        super().__init__(target=target)               # checks the params, installs kernel_types

    def forward(self, a, b):                          # the generated checks have run
        a, b = a.contiguous(), b.contiguous()         # handed over as the spec declares it

        def call() -> GEMMCall:                       # what this call is
            m, k = (a.shape[1], a.shape[0]) if self.trans_a else a.shape
            return GEMMCall(
                m=m,
                n=b.shape[0] if self.trans_b else b.shape[1],
                k=k,
                dtype=a.dtype,
                trans_a=self.trans_a,
                trans_b=self.trans_b,
                device=a.device,
            )

        return self.kernel_for("gemm", call)(a, b)
```

| # | 成员 | 编写依据 |
| --- | --- | --- |
| 1 | `__init__` | `signature.params` 的名字、顺序与默认值，再加上仅限关键字的 `target`；先把每个 manifest 参数赋给同名属性，再调用 `super().__init__(target=target)`；没有参数的 op 不写 |
| 2 | `kernel_types` | 能服务这个 op 的 Kernel 类，各对应一个 key |
| 3 | `interfaces` | op 发出的每一个 kernel 调用各占一条，从 `kernel_for` 使用的名字映射到服务这个调用的各实现所继承的 `KernelInterface` 类 |
| 4 | `forward` | 参数按 `signature.inputs` 的顺序，有 manifest `default` 的输入以它为默认值，排在没有 `default` 的输入之后；方法体把输入转为连续张量，写出构造 call spec 的函数，取得 kernel，再调用它 |
| 5 | `contraction_dtype_from` | 可选。FLOPs 属于矩阵乘收缩的 op 用它指明收缩所用 dtype 来自哪个输入或 dtype 索引，roofline 据此按该 dtype 的 tensor core 峰值计价，而不是 fp32 CUDA core |

`_infer_output_shapes` 与 `eval_roofline` 都依照 spec 生成，不需要编写。

`forward` 是 op 的计算本体，也是唯一承载计算的方法。调用方写 `op(a, b)`，不直接调用 `op.forward(a, b)`：`Op.__call__` 先运行生成的检查，再运行 `forward`。spec 没有 `composition` 的 op，在类定义时生成编译边界，`__call__` 经编译边界运行 `forward`：普通 eager 调用直接运行，其他调用在生成的 operator 之内运行。具体机制见[接入 torch.compile](torch-compile.md)。

构造函数不接收调优参数。需要调优时，先构造 op，再调用 `op.request_tune()`。

输入 schema、数学定义或输出 schema 不同的，是另一个 op 类；schema 相同的语义模式是构造参数。所有 op 共同遵守的约定，例如 softmax 缩放 `sm_scale`、`validate_inputs` 对打包 offsets 与 `in_range` 上下界的检查、`Bwd` op 与其前向的配对，见 [Op Interfaces § Shared semantics](design/ops-design.md#shared-semantics)。

### `kernel_for` 与 kernel 的选择 {#kernel-selection}

kernel 是编译产物，构造一次需要几百毫秒到几秒，而一个 op 实例会以不同的形状与 dtype 被反复调用。因此 op 层维护一张缓存表：本次调用所需的 kernel 已经构造过时直接取出，否则构造后存入表中。`kernel_for` 是 in-tree 实现访问这张表的唯一入口；[target](backends.md) 服务的是整个 op，不经过 `kernel_for`。

`kernel_for` 接受两个参数：

- **`interface`**：`interfaces` 的一个 key，指 op 发出的某一个 kernel 调用。`GEMMFwdOp` 只发出一个 kernel 调用，因此只声明一个 `"gemm"`。只有语义或调用契约改变时才新增一个 kernel 接口，例如 `BatchNormFwdOp` 的 `batch_norm_fwd_train` 与 `batch_norm_fwd_infer` 返回的内容不同。在某个形状范围或某个架构上更快的 kernel 是已有 kernel 接口的另一个实现。
- **`call`**：一个不接受参数、返回 call spec 的函数。call spec 是一个冻结的 `CallSpec` 子类，包含选择实现和构造 kernel 所需的信息，即形状、dtype、op 的语义参数与设备，它必须是这个 kernel 接口的 `request` 指定的类型。设备事实（`arch`、`sm_count`、`calibration`、`smem_budget`）由派发机制在缓存未命中时从 call spec 的 `device` 推出，调用方不填写。调用的 Op plan 保存这个 call spec，所以 `call` 只在每个特化的第一次调用时运行，重复的特化不构造 call spec、也不查缓存就取得 entry。有实参持有标量时，`call` 每次调用都运行。

op 按 kernel 接口的抽象 `forward` 方法所声明的参数及其顺序调用取得的 kernel。

kernel 接口是写在 [`src/tileops/_kernels/<family>/call_spec.py`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_kernels) 中的一个类，与它在 `request` 中指定的 call spec 放在一起；只有一个 kernel 文件的 family 把两者都写在那个文件中。类名的格式是 `{Name}{Fwd|Bwd}Interface`，表示变体的词写在方向之前，由 `interface-names-lint` 检查。kernel 接口的抽象 `forward` 是所有实现（in-tree 实现与 backend 提供的实现）共同依据的唯一契约，因此它的 docstring 写明每个张量的形状、dtype、内存布局、设备，以及是否被原地写入：

```python
class GEMMFwdInterface(KernelInterface):
    """Dense matmul under the ``(trans_a, trans_b)`` layout the call states."""

    request = GEMMCall

    @abstractmethod
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Multiply the two matrices; nothing is written in place.

        Both operands are contiguous on ``call.device`` in ``call.dtype``, which is
        ``float16`` or ``bfloat16``; the contraction accumulates in ``float32``.

        Args:
            a: ``(call.m, call.k)``, or ``(call.k, call.m)`` when ``call.trans_a``.
            b: ``(call.n, call.k)`` when ``call.trans_b``, else ``(call.k, call.n)``.

        Returns:
            A new ``(call.m, call.n)`` tensor in ``call.dtype``.
        """
```

实现是同时继承 `Kernel` 与某一个 kernel 接口的类，以一个 key 列在 `kernel_types` 中。一次调用由哪个实现服务，取决于各实现自己声明的可用性、适用范围与优先关系，op 不参与选择。只有一个实现的 kernel 接口，除继承 kernel 接口外不需要其他声明。选择规则、各项声明的写法与常见报错见 [op 如何选择 kernel](user-guide/dispatch/index.md) 与[如何为 op 新增 kernel](user-guide/dispatch/writing.md)。

op 不编写 `entry_for`，也不自行维护 kernel 缓存。完全没有 in-tree 实现、只依赖外部 backend 的 op 不写 `kernel_types` 与 `interfaces`；没有 target 认领调用设备时，调用抛出 `OpNotAvailableError`。backend 新增实现或接管整个 op 的方式见 [backend 如何接入](user-guide/dispatch/backends.md)。

### 注册

op 名需要加入两处的导入与 `__all__`：

1. 所属 family 的 [`src/tileops/_ops/<family>/__init__.py`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_ops)，即类的实现位置；
1. [`src/tileops/<family>.py`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops)，即公开路径。

缺少后者时，`from tileops.<family> import ...` 无法导入这个 op，API 参考也不会收录它。

## 第三步：写 kernel

kernel 类继承 [`Kernel`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_kernels/kernel_base.py) 与它实现的 kernel 接口，放在 [`src/tileops/_kernels/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_kernels) 下，用 TileLang 编写：构造函数只保存会编译进程序的值；首次使用某个配置调用程序时，`self.program` 才构建并编译对应的程序。kernel 类实现 `forward`，由基类的 `__call__` 调用。构造函数由本类 `entry_for` 返回的 builder 调用；`forward` 接受 kernel 接口规定的参数，也就是第二步中的 `kernel(a, b)`。

kernel 是这七处中唯一不受 spec 约束的一处：kernel 不读取 spec，也不对照 spec 检查。

构造参数与调用参数的划分有一条硬性要求：**只有会被编译进生成代码的值才作为构造参数。** `GEMMTMAKernel` 的划分如下：

```python
class GEMMTMAKernel(Kernel, GEMMFwdInterface):
    def __init__(self, m, n, k, dtype, config=None, trans_a=False, trans_b=False,
                 device_index=None, ...):
        super().__init__(device_index=device_index)  # build device, arch check
        self.m, self.n, self.k, self.dtype = m, n, k, dtype
        self.trans_a, self.trans_b = trans_a, trans_b
        self.init_config(config)            # tile sizes and pipeline depth

    def forward(self, a, b):                # a call passes tensors, nothing else
        return self.program(self._launcher)(a, b)

    def _launcher(self, cfg):               # runs once per config
        return _gemm_kernel(self.m, self.n, self.k, self.trans_a, self.trans_b, ...)(**cfg)
```

`m`、`n`、`k`、dtype 与两个布局标志是构造参数，因为它们在生成的代码中是常量：循环边界、TMA 描述符与 WGMMA 的形状都按这些值展开，tile 尺寸也是如此。张量本身由 `forward` 接收，每次调用只更换指针。

构造函数也可以接收整个 call spec，此时 `entry_for` 返回的 builder 写作 `lambda: cls(call)`。上面的硬性要求同样适用：构造函数只从 call spec 中读取会编译进生成代码的值，`RMSNormGatedKernel` 就是这样写的。

构建函数（上例中的 `_gemm_kernel`）用 `tileops._kernels.build_target.target_cache` 缓存，它同时按构建所针对的设备区分结果；每个参数都必须可哈希。lint 不允许在 `src/tileops/_kernels/` 下直接使用 `functools` 缓存。

划分错误的后果是重新编译。decode 逐步推进时，`seq_len` 每一步加 1，batch 随 running set 变化：

```python
# 错：seq_len 进了构造函数 —— 每一步都是一个新 kernel
kernel = AttnKernel(batch, seq_len, num_heads, dtype)

# 对：只有编译期常量进构造函数，变化的量随调用传入
kernel = AttnKernel(num_heads, head_dim, dtype)
out = kernel(q, k, v)                       # seq_len 从张量形状里读
```

在前一种写法下，`entry_for` 返回的 build identity 包含 `seq_len`，每一步都无法命中缓存，每一步都编译一次，decode 因此无法正常运行。

## 第四步：写 workload {#workload}

workload 存放测试与 benchmark 对同一个 op 共用的内容：一次调用的输入、参考实现与容差。测试与 benchmark 都导入它，自己不持有参考实现或容差；分工见[测试](design/testing.md)。workload 放在 [`workloads/`](https://github.com/tile-ai/TileOPs/tree/main/workloads) 下所属 family 的模块或包中：

```python
# workloads/gemm.py
@dataclass(eq=False)
class GEMMWorkload(WorkloadBase):
    m: int
    n: int
    k: int
    dtype: torch.dtype
    trans_a: bool = False
    trans_b: bool = False

    @classmethod
    def from_call(cls, call) -> "GEMMWorkload":     # one manifest call, as a workload
        i = call.indices
        return cls(i["M"], i["N"], i["K"], getattr(torch, i["T"]), i["trans_a"], i["trans_b"])

    def gen_inputs(self):                            # the call-time inputs, in signature order
        shape_a = (self.k, self.m) if self.trans_a else (self.m, self.k)
        shape_b = (self.n, self.k) if self.trans_b else (self.k, self.n)
        return (torch.randn(*shape_a, device=run_device(), dtype=self.dtype),
                torch.randn(*shape_b, device=run_device(), dtype=self.dtype))

    def ref_program(self, a, b):                     # float32, rounded once at the output
        a = a.T if self.trans_a else a
        b = b.T if self.trans_b else b
        return torch.matmul(a.float(), b.float()).to(self.dtype)

    def torch_program(self, a, b):                   # PyTorch at the input dtype
        a = a.T if self.trans_a else a
        b = b.T if self.trans_b else b
        return matmul_fp32_reduction(a, b)

    def verification(self, *inputs):                 # the tolerance, scaled with K
        return _summation_order_verification(self.dtype, self.k)
```

| # | 成员 | 规则 |
| --- | --- | --- |
| 1 | `gen_inputs()` | 按 `signature.inputs` 顺序返回调用期输入，张量放在 `run_device()` 上 |
| 2 | `ref_program(*inputs)` | 浮点结果以 float32 或更宽、且不低于输出的精度计算，只在输出处舍入一次到输出 dtype；op 的契约保存中间结果时，在那里提前舍入。整数、布尔与数据搬运的结果在其自身 dtype 下精确 |
| 3 | `verification(*inputs)` | 可选：返回 [`workloads/numerics.py`](https://github.com/tile-ai/TileOPs/blob/main/workloads/numerics.py) 中的 `Exact`、`Partial` 或 `Custom` 声明；默认是按 dtype 取容差的 `Exact()` |
| 4 | `torch_program(*inputs)` | 可选：以输入 dtype 由 PyTorch 执行这个 op，benchmark 把它作为 `case.torch` 计时；没有它时，`case.torch` 就是 `ref_program` |
| 5 | `from_call(call)` | 由一次 manifest 调用构造 workload；GEMM 把它登记为调用 workload 的工厂 |

调用 workload 的工厂是把一次 manifest 调用变成 workload 的可调用对象，可以是 `from_call` 这样的类方法、workload 类本身，或普通函数。它以 op 名登记在 [`workloads/calls/`](https://github.com/tile-ai/TileOPs/tree/main/workloads/calls) 中所属 family 的模块里；缺少这一行时，benchmark 在收集用例时报错：

```python
# workloads/calls/gemm.py
WORKLOADS = {
    "GEMMFwdOp": GEMMWorkload.from_call,
}
```

## 第五步：写测试

测试放在 [`tests/ops/`](https://github.com/tile-ai/TileOPs/tree/main/tests/ops) 中，比对对象是 workload 定义的参考实现 `ref_program`。测试自行选择形状，以覆盖 kernel 的各个分支。用例按运行时机分为三类：

- `smoke` 用例在每个 PR 中运行；
- `full` 用例在修改了其测试文件的 PR 和 nightly 中运行；
- 耗时长的用例标记为 `nightly`，只在 nightly 中运行。

workload 行不属于单元测试的覆盖范围，因为契约测试已经用 op 运行过每一行。

测试把用例写在 `FixtureBase` 子类的 `PARAMS` 中，构造 op 与 workload，再调用 [`tests/workload_test_base.py`](https://github.com/tile-ai/TileOPs/blob/main/tests/workload_test_base.py) 中的 `check(workload, op, *workload.gen_inputs())`：

```python
# tests/ops/test_gemm.py
class GEMMFixture(FixtureBase):
    PARAMS = [
        ("m, n, k, dtype, trans_a, trans_b", [
            pytest.param(1024, 1024, 1024, torch.float16, False, False,
                         marks=pytest.mark.smoke, id="smoke-fp16-square"),
        ]),
    ]


@GEMMFixture
def test_gemm(m, n, k, dtype, trans_a, trans_b) -> None:
    workload = GEMMWorkload(m, n, k, dtype, trans_a, trans_b)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b)
    check(workload, op, *workload.gen_inputs())
```

op 有可选输入时，传入与不传入各至少需要一条用例，因为两种情况通常走不同的 kernel。

有编译边界的 op，即 spec 没有 `composition` 的 op，还需要一个冷启动的 `torch.compile(op, fullgraph=True)` 测试，并通过 [`tests/compile_contract.py`](https://github.com/tile-ai/TileOPs/blob/main/tests/compile_contract.py) 中的 `register_compile_contract` 登记。一项测试比较已登记的 op 与有编译边界的 implemented op 两个集合，二者不一致即失败。

## 第六步：写 benchmark

benchmark 放在 [`benchmarks/ops/`](https://github.com/tile-ai/TileOPs/tree/main/benchmarks/ops) 中。用例不需要手写：`bench.cases(<Op>)` 为每个 workload 行的每个 dtype case 各生成一个 `bench.Case`，并以 case id 命名；`bench.Runner(op, case).compare()` 先用 case 的 reference 校验 op 与各个对比实现，再为它们计时并记录结果。校验器的 `bench` 级会检查每个 benchmark 文件都调用了这两个接口：

```python
import pytest

from benchmarks import api as bench
from tileops.gemm import GEMMFwdOp


@pytest.mark.parametrize("case", bench.cases(GEMMFwdOp), ids=lambda case: case.id)
def test_gemm_bench(case) -> None:
    op = GEMMFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch-cublas": case.torch})
```

每个 case 通过[第四步](#workload)登记的工厂构造自己的 workload。

benchmark 至少还需要记录一个非 TileOPs 的实现，否则这一行没有比较对象。对比实现需要转换输入时，转换代码保留在它自己的计时区间内。需要私有参数的对比实现如何传入、各实现按什么顺序校验和计时，见[编写 benchmark](user-guide/benchmark/writing.md)；报出的各个数字的含义见 [benchmark 的计时方法](timing.md)。

## 第七步：更新实现状态，让 op 进入 CI 校验

其余六处都写完之后，把 spec 的 `status` 从 `spec-only` 改为 `implemented`，这一改动启用所有需要读取代码的检查。然后运行以下三条命令：

```bash
python scripts/validate_manifest.py --check-op GEMMFwdOp   # spec and code agree
python -m pytest tests/ops/test_gemm.py -v                # numerics match ref_program
python -m pytest benchmarks/ops/bench_gemm.py             # the benchmark produces numbers
```

三条命令都通过后，op 可以合入，并由 CI 持续检查：此后每次改动，spec 校验器、测试与 nightly benchmark 都会对照 spec 检查一遍。

## 后续步骤

op 能够运行之后，让它在其他硬件上由其他 kernel 服务是可选的工作，见[接入新硬件 backend](backends.md)。op 在使用者的编译图中的形态见[接入 torch.compile](torch-compile.md)。
