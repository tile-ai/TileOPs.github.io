# 构造与调用

本页说明一个 op 实例从构造到每次调用，在 `Op` 基类内部经过的步骤：

- `Op.__init__` 做什么；
- 调用从哪个入口进入基类；
- 一次调用的七步；
- 基类如何选择 target、安装实现表、缓存 kernel；
- 调用失败时撤销什么。

## 1. 构造：`Op.__init__` {#construct}

子类的构造函数按直接父类分两种写法：

- **直接继承 `Op`：** 先把 manifest 参数赋给同名属性，再调用 `super().__init__(target=target)`。没有 manifest 参数的 op 不写构造函数。
- **经过 family 基类：** 按 family 基类的签名传递参数，例如归约类传 `dim`、`keepdim`；由 family 基类赋值这些参数，最终调用 `Op.__init__`。

两种写法都要在 `Op.__init__` 运行之前确定 manifest 参数的取值。

`Op.__init__` 保存 `target`，然后依次完成以下五步。每一步放在构造时各有原因；它不选择、也不构造任何 kernel。

**表 1** `Op.__init__` 的步骤

| No. | 步骤 | 为什么在构造时 |
| --- | --- | --- |
| 1 | 加载 backend 注册表 | • 必须在任何被 trace 的代码之前完成<br>• 实例的第一次调用可能已在 `torch.compile` 中，dynamo 无法 trace 模块导入与注册<br>• 构造按约定在编译之外进行 |
| 2 | 按 manifest 检查参数取值，把求出的值保存为 `_construction_indices` | • 构造参数的错误在构造时报出<br>• 调用复用求出的值；plan 未命中时按当时的参数重新求 |
| 3 | 安装实现表并检查契约，见[第 4 节](#target)；同时建立两个 entry 缓存 `_entries_by_call` 与 `_built_entries`，均为空 | • 结果由 op 类的 `kernel_types` 与注册表决定，对一个实例不变<br>• 只解析类，不需要设备 |
| 4 | 登记实例为 `_instance_identity`，由它得到 `_instance_key`；有编译边界的 op，key 还包含各 manifest 参数的值 | • 编译边界的 custom op 按这个字符串 key 找回实例<br>• key 必须在 trace 之前存在，作为编译期常量；不会分给其他实例<br>• 有编译边界的 op 在 manifest 参数被赋值时重新计算它 |
| 5 | 建立绑定组的 `_target_kernels`、构造组的锁 `_building`，以及运行组的 `_delegates`、`_delegate_stages`、`_effect_branches`、`_plans`，全部为空，见[类结构与实例状态 § 实例状态](structure.md#state) | 基类读写这些字段时不判断字段是否存在 |

选择实现与构造 kernel 要等到调用时张量的 dtype、shape 与设备都已知：运行 in-tree kernel 时由 `kernel_for` 选择实现并取得 entry，见[第 5 节](#kernel)；由 target 服务时由基类调用 target 的 builder 构造 kernel，见[第 4 节](#target)。

**构造的顺序要求：**

- **manifest 参数的最终值要在调用 `super().__init__` 之前确定。** `Op.__init__` 检查的是调用它时 manifest 参数的取值。
    - 例如 `FusedMoEFwdOp` 与 `FusedMoESharedExpertFwdOp` 的 `activation` 可以由注入的 `experts` 决定。
    - 这两个 op 先按注入对象确定 `activation`，再调用 `super().__init__`。
- **不属于 manifest 参数的派生属性，可以在 `super().__init__` 之后赋值。** 例如池化 op 按维度展开的 kernel 大小。
- **组合 op 在 `super().__init__` 之后，通过 `delegate_for` 构造子 op。**

**构造参数：** 构造接收 manifest 参数、执行策略 `target`，以及类列出的[额外参数](#extra-params)。调优不是构造参数，构造后用 `request_tune()` 请求。调用张量携带的以下两类事实不作为构造参数：

1. **张量的 shape。** 张量携带的维度随调用到达。构造时再接收一次，实例就可能与传入的张量不一致。
1. **输入张量的 dtype。**
    - 基类从本次调用的输入张量读取 dtype，用于签名检查；子类把它写进 call spec。
    - 选中哪个实现、是否复用已构造的 entry，由实现的选择规则与 `entry_for` 返回的 identity 决定，见[第 5 节](#kernel)。
    - 输出 dtype 由签名中的 dtype 表达式给出，见[调用与校验 § type inference](../manifest/calls.md#inference)。

例外与补充：

- **manifest 把一个维度或 dtype 声明为参数时，它是构造参数。**
    - `GEMMFP8FwdOp` 在构造时接收输出 dtype `out_dtype`。
    - `ProdFwdOp` 在构造时接收累加使用的 `dtype`，覆盖基类上默认为 `None` 的 `dtype`。
- **额外参数：**{ #extra-params } 两个类属性列出 manifest 没有声明的构造参数。manifest validator 只接受列出的名字，参数由 op 自己定义和使用。
    - `injected_parameters` 列出调用方传入的实现对象，例如 `FusedMoEFwdOp` 的 `experts`。
    - `launch_parameters` 列出启动选项，它们改变 kernel 的启动方式，不改变计算内容。目前只有 `pdl`（programmatic dependent launch）一项，只能以关键字传入，默认为 `False`：kernel 可以在 stream 上的前一个 kernel 结束之前启动，并允许下一个 kernel 提前启动。只有下一个 kernel 会等待时，结果才有保证：不以 PDL 启动的 kernel 会等待，用 `T.pdl_sync()` 构建的 TileLang kernel 也会等待；TileLang 以 PDL 启动所有 cluster kernel，其中没有用 `T.pdl_sync()` 构建的不会等待。

**构造不探测设备：**

- 安装实现表只解析类，不读取设备属性。
- 调用期张量在构造之后才到达，可能位于进程还没有使用过的设备上。
- 不能运行 op 的设备，在第一次选择、构造或调用 kernel 时才被拒绝。

## 2. 调用入口 {#entry}

需要运行实现的 eager 调用都经过同一个执行函数 `Op._execute`：

- 它运行子类的计算本体 `forward`（每个 op 只写这一个方法），或 target 的 kernel；
- 进入 `_execute` 的方式，取决于子类是否有编译边界。

**表 2** 调用入口

| No. | 入口 | 适用的 op | 进入 `_execute` 的方式 |
| --- | --- | --- | --- |
| 1 | `op(...)` | 有编译边界 | `__call__` 就是生成的 `_call_boundary`：<br>• 没有执行参数的普通 eager 调用直接运行 `_execute`，位于 in-place 记账之下，并为它写入的每个参数增加 version<br>• 其他调用，例如需要 autograd 或其他 dispatcher 模式介入的调用，作为 custom op 的 eager 本体进入 `_execute` |
| 2 | `op(...)` | 没有编译边界 | `__call__` 按 `forward` 的签名拆分参数，再调用 `_execute` |
| 3 | 以 meta 张量 eager 调用 `op(...)` | 有编译边界 | • 不进入<br>• 生成的 fake 运行签名检查并保存调用记录，按签名构造结果 |
| 4 | 被 trace 的 `op(...)` | 没有编译边界 | • 不进入，也不运行签名检查<br>• 按实参中的张量确定调用设备，没有张量确定设备的调用被拒绝；实例尚未选定 target 时按这个设备选择，再调用 target 的 kernel；没有 target 服务时调用 `forward`<br>• 组合 op 的子 op 的 custom op 成为图中的节点：trace 时运行各自的 fake，执行图中的节点时才进入 `_execute` |

表 2 的说明：

- **哪些 op 有编译边界：** 类定义时，基类为同时满足以下两条的 op 类生成编译边界，由 `_CompileBoundary` 注册 custom op，并把它们的名字写入类属性 `compile_op_names`：
    1. 有 manifest 条目；
    1. 条目没有 composition，即不是组合 op。
- **这是要求，不是选项：** 满足两条的 implemented op 都必须支持 `torch.compile(op, fullgraph=True)`，没有逐个 op 的豁免。validator 检查每个 implemented 条目：类的 `compile_op_names` 非空，当且仅当条目满足两条；测试另外要求每个这样的 op 都登记了 `fullgraph=True` 的冷编译测试，作为可编译的证据。
- **前两行的选择：** `__call__` 按 `compile_op_names` 是否为空，选择表 2 的前两行。
- **编译边界的细节**（custom op 如何生成、如何找回实例；被 trace 的路径受哪些限制：有编译边界时 trace 的是生成的 `_call_boundary`，没有编译边界的组合 op trace 的是 `forward`）见[接入 torch.compile](../../torch-compile.md)。
- **只有一个执行函数：** 运行实现的调用无论经哪条路径，都运行 `_execute`，所以检查、记录和失败处理只有一份实现。

## 3. 一次调用的七步 {#serve}

七步在时序中的位置见[索引页 § op 的生命周期](index.md#lifecycle)图 1。

**表 3** 一次调用的步骤

| No. | 步骤 | 内容 |
| --- | --- | --- |
| 1 | 开启调用 | • 确定这次调用的特化，在 `_plans` 中查找它的 plan<br>• 压入当前线程的调用栈<br>• 收集本次调用期间子 op 完成的调用 |
| 2 | 检查签名 | • plan 未命中：运行 `_SignaturePlan` 生成的检查，把检查的结论保存为 plan<br>• 命中：重用 plan 及其中的结论<br>• 每次调用：检查读取调用期标量取值的 refinement<br>• 每次调用：被写入的张量与另一个调用张量有共享字节、且 manifest 条目的 `overlaps` 没有列出后者时，抛出 `CheckError`<br>• 以 `validate_inputs=True` 构造的 op，每次调用都在 CPU 上检查打包的 offsets 与 `in_range` 上下界 |
| 3 | 判断空写 | plan 表明至少有一个写入、且所有写入都没有元素时，不运行任何实现，按签名构造结果 |
| 4 | 选择 target | 实例尚未选定 target、且这次调用需要运行实现时选择，见[第 4 节](#target) |
| 5 | 执行 | • 运行空写结果、target 的 kernel 或 `forward`，三者取一<br>• 起始地址不在 16 字节边界上的调用张量以对齐的副本运行，被写入的副本在第 6 步之后拷回 |
| 6 | 检查结果 | 每次运行了实现的调用，都用 plan 中的结果检查核对返回值：返回结构，每个输出的 shape、dtype、设备与布局，以及 `out` 与被写入输入的身份 |
| 7 | 记录 | 1. 弹出调用栈<br>2. 把子 op 的记录按 stage 归档<br>3. 把这次调用的记录提交为 `_last_call`<br>4. 报告给外层调用 |

plan（Op plan）：

- **以什么为键：** 调用的特化，即检查读取的全部内容：每个张量的布局、dtype、设备与是否传入，每个调用张量的起始地址是否在 16 字节边界上，每个调用期标量的类型（不含它的值），参数与执行参数。
- **保存什么：** 检查后的调用事实、effect branch、结果检查、是否没有写入任何元素，以及 `forward` 构造的 call spec（见[第 5 节](#kernel)）；不保存任何调用的张量。
- **保存多久：** `_plans` 至多保存 256 个 plan，最早的先移除；被移除的特化在下一次调用时重新检查。
- **不重用的部分：** version 增加、子 op 调用的收集与记录，每次调用都执行；结果检查在每次运行了实现的调用中执行。

签名检查与 dtype：

- 签名检查判断调用是否满足 manifest，dtype 在内。
- 调用期输入张量的 dtype 由这次调用决定，构造时无从比较；签名检查也会用到构造时已确定的内容，例如 dtype 参数的取值。
- 通过检查的调用仍可能在选择 kernel 时被拒绝，例如没有实现支持这个 dtype，见 [op 如何选择 kernel § 一次调用如何找到 kernel](../dispatch/index.md#call-path)。

## 4. target 与实现表 {#target}

backend 通过 target 接管整个 op，接入方法见 [backend 如何接入 TileOPs](../dispatch/backends.md#choose)。本节说明基类如何处理它：target 在调用的第 4 步选定，之后不再改变。

### 选择 target {#select-target}

第一次需要运行实现的调用，按以下顺序选定 target：

1. 构造时传入的 `target`；
1. 为 `None` 时，取进程默认 target（`set_default_target` 设置）；
1. 仍为 `None` 时，按调用设备检测。

选定之后：

- **没有 backend 认领这个设备：** 运行 in-tree kernel，`serving_target` 为 `BUILTIN`。
- **有 backend 认领：** 运行这个 target 为 op 注册的 builder 构造的 kernel，子类的 `forward` 不运行。
    - 基类调用 builder 时，按 `signature.inputs` 的顺序传入参数：张量传 `TensorSpec`，张量序列传由 `TensorSpec` 组成的元组，调用期标量传它的 Python 类型，未传入的可选输入传 `None`。
    - 实例上的 manifest 参数以关键字传入，见 [backend 如何接入 TileOPs § 替换整个 op](../dispatch/backends.md#target)。
- **选定的 target 没有为 op 注册 builder：**
    - 声明了自己 kernel 的 op 报 `OpNotServedError`，不退回 in-tree 实现；
    - 不声明 kernel 的组合 op 运行自己的组合。
- target 的 builder 服务这个 op 时，`serving_target` 为 target 的名字；运行 in-tree 实现或组合 op 自己的组合时为 `BUILTIN`；选定之前为 `None`。

调用设备由签名检查确定：取未声明 `device: cpu` 的调用期张量所在的设备。没有这种张量的调用被拒绝（[调用与校验 § 调用设备](../manifest/calls.md#device)）。

target 构造的 kernel 的缓存：

- 缓存键由调用设备、builder 收到的各输入描述、manifest 参数与 builder 组成；
- 未传入的可选输入单独占位；
- 输出缓冲不进入缓存键。

target 被调用前，生成的检查已经运行，基类保证以下五点：

1. 除声明 `device: cpu` 的张量外，所有张量都在调用设备上；
1. 这次调用不写入的输入都是连续的，写入的输入在声明 `contiguous: true` 时是连续的；
1. 调用，包括调用方提供的输出缓冲，满足签名；
1. 每个调用张量的起始地址都在 16 字节边界上；
1. 被写入的张量不与其他调用张量共享字节，manifest 条目在 `overlaps` 中列出的输入除外。

### 安装实现表 {#install}

实现表 `_installed_kernel_types` 记录每个 key 对应的实现类。`Op.__init__` 依次：

1. 合并 `kernel_types` 与 backend 为这个 op 注册的 kernel type，key 不能重复；
1. 检查实现符合 kernel 接口的契约，不合要求时在构造时抛出 `TypeError` 或 `ValueError`：
    - 同时继承 `Kernel` 与所在 key 的 kernel 接口；
    - `entry_for` 是类方法；
    - 声明了 `supported_archs` 的实现，`devices` 中恰好只有一种设备类型；
    - `forward` 接受接口的参数；
    - 每个 key 属于某个接口；
    - 每个接口至多一个 `general` 实现；
    - `preferred_over` 只列同一接口的其他实现，`general` 实现不声明它；
    - `preferred_over` 不成环。

不声明自己 kernel 的组合 op，实现表为空；它的子 op 各自安装自己的实现表。

## 5. kernel 缓存 {#kernel}

本节区分三个词：

- **kernel type** 是 `Kernel` 的子类，即 [op 如何选择 kernel § 术语](../dispatch/index.md#terms)中的「实现」。它声明自己能在哪些设备上运行、适用于哪些调用，以及如何构造。
- **entry** 是 kernel type 的 `entry_for` 按一次调用构造出的对象，`kernel_for` 返回它，子类调用它完成计算。
- **kernel** 是可调用的对象：entry 中的 `Kernel` 实例，一个 entry 包含一个或多个；或 target 的 builder 返回的可调用对象。持有 TileLang 程序的 `Kernel` 实例，其程序可能在第一次启动时才构建。

一个 kernel type 按 identity 构造出多个 entry。以 `RMSNormOnChipKernel` 为例：

**表 4** kernel type 与 entry

| No. | | kernel type | entry |
| --- | --- | --- | --- |
| 1 | 例子 | `RMSNormOnChipKernel` 这个类 | 按 `n=4096`、fp16 等参数构造出的对象 |
| 2 | 何时存在 | 导入模块时 | 第一次需要它的调用到来时构造 |
| 3 | 携带什么 | 可用性与适用范围的声明（`supported_archs`、`refusal`、`preferred_over`）和 `entry_for` | 构造参数（由 identity 确定）与一个或多个 kernel |
| 4 | 数量 | 每个 key 一个 | 每个接口下，每个 `(kernel type, identity, build target)` 至多一个，例如 `n=4096`、fp16 一个，`n=8192`、bf16 又一个 |
| 5 | 保存在 | `kernel_types`、`_installed_kernel_types` | `_built_entries` |
| 6 | 用途 | 基类据此选择这次调用的实现 | 子类调用它：`entry(x, weight)` |

`register_kernel_builder` 登记的 builder 直接构造 target 的 kernel，不经过 kernel type 的选择，见[第 4 节](#target)。

子类通过 `self.kernel_for(interface, call)` 取得 kernel，其中 `call` 是一个不接受参数、返回 call spec 的函数：

- 参数的写法见[添加新 op § kernel_for](../../new-op.md#kernel-selection)；
- kernel 接口、实现、call spec 与 entry 的定义见 [op 如何选择 kernel § 术语](../dispatch/index.md#terms)。

`kernel_for` 依次完成：

1. **确认接口。**
    - `interface` 不在 `interfaces` 中时，抛出 `OpNotAvailableError`。
    - `call` 不可调用时，抛出 `TypeError`。
1. **复用 plan 中的请求。**
    - 在有 plan 的调用中，plan 按请求顺序保存 `forward` 发出的每个请求，按接口和 `call` 的代码对应。
    - 只有 plan 中没有这个请求时才运行 `call`，即特化的第一次调用；已经对应到 entry 的请求直接返回该 entry。
    - 在调用之外，例如被 trace 的 `forward` 中，每次请求都运行 `call`。
1. **按调用查找。**
    - call spec 没有给出设备、而进程有 accelerator 时，基类填入它的当前设备，使缓存键带有设备。
    - `_entries_by_call` 以 `(interface, call spec)` 为键。
    - 相等的 call spec 表示同一种调用，命中只需一次查表，不读取设备属性。
1. **检查 call spec。** 未命中时，以下任一不满足就抛出 `TypeError`：
    - call spec 是接口 `request` 声明的类型；
    - 每个字段都能作为缓存键；
    - 不自行给出设备事实。
1. **按构造查找。**
    - 派发机制选出一个实现，见 [op 如何选择 kernel § 一次调用如何找到 kernel](../dispatch/index.md#call-path)；`key_for(interface, call)` 返回这一步选中的 key。
    - 实现的 `entry_for(call)` 给出 identity 与构造函数。
    - `_built_entries` 按接口分开，在每个接口下以 `(实现类, identity, build target)` 为键。build target 是设备类型，加上构造所针对的设备事实。
    - identity 与 build target 都相同的调用共用一个 entry；identity 或 build target 不同则构造新的 entry 并保存。
    - 构造 entry 与处理调优请求时，基类经 `torch.accelerator` 把 call spec 的设备设为当前设备；设备不是进程 accelerator 的类型时不切换。

补充说明：

- **dtype 与 entry：** 不同 dtype 的 call spec 分别派发；是否复用已构造的 entry，由选中实现的 `entry_for` 返回的 identity 与 build target 决定。
- **identity 只有实现知道：** 子类不定义 identity，也不维护自己的缓存。
- **entry 只由基类持有：** 子类在 `forward` 中用局部变量接收 `kernel_for` 返回的 entry，不保存到实例上；第二次调用再经 `kernel_for` 取得，返回 plan 保存的 entry。
- **在 `forward` 中读取 call spec：** `forward` 自己需要 call spec 中的事实（例如缓冲区大小）时，用 `call_spec(interface, call)` 取得，plan 以同样方式保存它；之后把 `lambda: spec` 传给 `kernel_for`。

## 6. 失败与撤销 {#failure}

调用中抛出 `Exception` 时：

- 调用栈弹出；
- 这次调用不成为 `last_call`，上一次的记录保持不变。

如果 target 是在这次调用的第 4 步选定的：

- `_reset_binding` 把绑定组重置为 `Op.__init__` 建立时的初值；
- 这次调用构造的 kernel 一并丢弃；
- 对持有的子 op 递归执行同样的处理。

处理之后，绑定组回到尚未选定 target 的状态；已完成调用的记录和持有的子 op 保留。下一次调用重新选择 target。

**表 5** 失败后的实例状态

| No. | 情况 | target | 已构造的 kernel | `last_call` |
| --- | --- | --- | --- | --- |
| 1 | target 在这次调用中选定 | 撤销 | 丢弃 | 不变 |
| 2 | target 在之前的调用中选定 | 保留 | 保留 | 不变 |

另外：

- 已经写入张量的内容不会撤销；
- `KeyboardInterrupt` 等不继承 `Exception` 的异常不经过上述处理。
