# 调用记录与调优

本页说明 `Op` 基类在调用之后提供的信息与操作：

- 最近一次调用的记录；
- 从记录求出的 roofline；
- 已构造的 kernel 的枚举；
- 调优。

## 1. last_call {#last-call}

`op.last_call` 返回最近一次完成调用的记录 `SignatureCall`：

- 完成的调用提交它的记录；`last_call` 在第一次读取时由记录构造 `SignatureCall`，在下一次调用完成之前每次读取都返回同一个对象；
- 还没有调用完成时，它抛出 `RuntimeError`；
- 失败的调用不替换记录，见[构造与调用 § 失败与撤销](lifecycle.md#failure)。

**表 1** `SignatureCall` 的字段

| No. | 字段 | 含义 |
| --- | --- | --- |
| 1 | `indices` | 签名中各 index 求出的值：`forall` 的标量与 dtype index、位于 index 位置的构造参数与 `let`；`forall` 中 `Seq[Int]` 类型的 index 不在其中 |
| 2 | `branch_key` | 签名检查采用的判别分支 |
| 3 | `device` | 签名检查确定的调用设备，基类据此选择 target |
| 4 | `tensors` | • 按签名中的名字，记录这次调用出现的输入与输出的 shape 与 dtype<br>• 调用方传入的 `out` 不单列 |
| 5 | `traffic` | 每个张量的读写次数，由 manifest 的 effect 规则给出 |
| 6 | `written`、`has_out` | 这次调用写入的输入，以及调用方是否传入了 `out` |
| 7 | `metadata` | 声明了 `values` 的 metadata 输入张量 |
| 8 | `stages` | 组合 op 每个 stage 中子 op 完成的调用，按完成顺序排列，见[组合 op](composite.md#stages) |

使用记录时注意：

- **记录对外按不可变对象使用。** `stages` 在第一次读取、构造记录时写入一次。
- **`metadata` 保存的是张量引用，不是拷贝。**
    - `metadata_values(name)` 在被调用时才读取张量内容，所以调用过程中不需要同步到 host。
    - 调用方之后修改这些张量，早先记录读到的值也会随之改变。

## 2. roofline {#roofline}

- **`eval_roofline()`**
    - 由 manifest 条目的 `roofline` 字段生成，对 `last_call` 求值，返回 `(flops, bytes)`。
    - 公式的语法与计时口径见设计文档 [Roofline](../../design/roofline.md)。
- **`roof_key()`**
    - 给出为这些 FLOPs 定价的计算单元，基类默认值为 `"cuda_core.fp32"`。
    - FLOPs 来自矩阵乘的子类把 `contraction_dtype_from` 设为收缩所用 dtype 所在的输入或 dtype 索引，基类按该 dtype 的 tensor core 计价；计算单元随实例状态变化的子类覆写 `roof_key()`。见设计文档 [Roofline § 1.4](../../design/roofline.md#14-compute-roof)。

子类还可以覆盖两个方法：

1. **`eval_roofline_read_bytes()`** 返回 `bytes` 中读的部分，供 NCU 的字节审计使用。
    - 基类用 `bytes` 减去写入量：默认按整个张量计，只写入一部分的张量按 `roofline_written_bytes()` 给出的字节数计。
    - 签名无法确定读的部分时，子类覆盖并返回 `None`。
1. **`roofline_data_terms()`** 返回由输入的值决定 FLOPs 或 bytes 的那些量。
    - 例如 DSA 这次调用选中的 key 数，与访问到的不同 `kv` 行数。
    - benchmark 把它记录在读数旁边，不参与 `(flops, bytes)`。
    - 基类返回空字典。

## 3. 枚举 {#enumerate}

**表 2** 枚举方法

| No. | 方法 | 返回 |
| --- | --- | --- |
| 1 | `iter_kernels()` | • 各接口的 entry 和持有的子 op 中的每个 `Kernel`，每个只返回一次<br>• 不遍历 target 构造的 kernel，它们由 `_entries_built(interface)` 查看 |
| 2 | `_entries_built(interface)` | • in-tree 路径：返回这个 kernel 接口已构造的 entry，按 `(实现类, identity, build target)` 区分<br>• target 服务时：返回这个 op 的全部 target kernel，按设备、manifest 参数与每个输入的 dtype、shape 区分，`interface` 不参与筛选 |
| 3 | `_held_delegates()` | 组合 op 持有的子 op，按 stage 顺序 |

三个方法的用途：

- `_entries_built()` 只用于测试与 benchmark 报告。
- `request_tune()` 与 `kernel_config()` 经 `iter_kernels()` 取得 in-tree kernel，另按设备取得 target 构造的 kernel。
- `_held_delegates()` 还供失败时递归撤销子 op 使用。

调用路径不用这三个方法取得 kernel：

- `forward` 通过 `kernel_for` 取得；target 路径由基类按缓存键查找。
- 二者在缓存未命中时选择并构造 kernel，不因未命中而报错。
- 调用或实现不符合要求时仍会报错，见[构造与调用 § kernel 缓存](lifecycle.md#kernel)。

`iter_kernels()` 只枚举声明过的位置，不反射扫描属性：

- 枚举的位置：各接口的 entry 和持有的子 op。
- 反射扫描会漏掉嵌套得更深、或存放在无法识别类型的属性中的 kernel，且不报错。
- 只枚举声明的位置，遗漏就表现为缺少声明。

## 4. 调优 {#tune}

- **`request_tune()`：** 进入调优模式的唯一方式，op 与 kernel 都不接收 `tune` 构造参数。它把 op 及其持有的子 op 置为调优模式。
    - 对已构造的每个 kernel 调用 `Kernel.request_tune()`：程序已构建的 kernel 立即调优，尚未构建的在构建程序的那次启动时调优；没有 `autotune_configs` 的 kernel 不调优。
    - 之后构造的 entry，基类构造后立即对其中每个 `Kernel` 调用 `request_tune()`。
- **target：** target 构造的 kernel 可选定义 `request_tune()`。`request_tune()` 对已构造的每个 target kernel，在它所属的每个设备上各调用一次，调用时该设备是当前设备；之后构造的 target kernel 在首次调用之前调用。kernel 没有定义它时发出警告，每个实例只警告一次。约定见[接入新硬件 backend § build_kernel](../../backends.md#build-kernel)。
- **kernel 覆盖：** kernel 类可以覆盖 `autotune()`。`GEMMW4A16Kernel` 不支持通用调优：它的 `autotune()` 发出警告，保留由校准过的选择给出的配置。
- **`kernel_config()`：** 返回 op 自己的配置；没有时，先在 `iter_kernels()` 枚举的 kernel 中、再在 target 构造的 kernel 中，返回第一个非空的 `config`。
