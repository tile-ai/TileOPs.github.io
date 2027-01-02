# 开发指南 { #development-guide }

本指南面向参与开发 TileOPs 本身的贡献者。使用 TileOPs 只需 `pip install tileops`，见[首页的安装说明](../index.md)。

## 获取代码 { #get-code }

```bash
git clone https://github.com/<your-name>/TileOPs
cd TileOPs
git remote add upstream https://github.com/tile-ai/TileOPs
git fetch upstream
git switch -c <branch> upstream/main
```

`<your-name>` 是 fork [tile-ai/TileOPs](https://github.com/tile-ai/TileOPs) 所在的 GitHub 账号。开发分支从上游最新的 `main` 创建，上游仓库记录为 `upstream`。

## 搭建开发环境 { #setup }

### 使用 dev 镜像 { #docker }

```bash
docker run --rm -it --gpus all \
  -v "$(pwd)":/workspace -w /workspace \
  ghcr.io/tile-ai/tileops-dev:cuda13.2-torch2.14-tilelang0.1.16

# 以下命令在容器内执行
pip install -e . -e ./targets/nvidia/h200 --no-deps --no-build-isolation
```

- 镜像发布在 [ghcr.io/tile-ai/tileops-dev](https://github.com/tile-ai/TileOPs/pkgs/container/tileops-dev)，tag 的格式为 `cuda<版本>-torch<版本>-tilelang<版本>`，其中 TileLang 版本与 `main` 上 `pyproject.toml` 固定的 `tilelang` 版本一致。
- 镜像包含 CUDA、PyTorch、TileLang 与测试工具。CI 的 GPU 任务在 dev 镜像中运行。
- `--no-deps` 保留镜像中已有的依赖。

同一个包中另有两个 tag 包含推理引擎，TileOPs 以 editable 方式安装在 `/workspace/TileOPs`：

**表 1** 开发镜像及其用途

| 引擎 | tag 前缀 | 命令 |
| --- | --- | --- |
| SGLang | `sglang<版本>-` | [SGLang dev image](https://github.com/tile-ai/TileOPs/blob/main/docs/development.md#sglang-dev-image) |
| vLLM | `vllm<版本>-` | [vLLM dev image](https://github.com/tile-ai/TileOPs/blob/main/docs/development.md#vllm-dev-image) |

这两个镜像内用 `uv pip install` 安装软件包，它会应用镜像中的版本覆盖。

dev 镜像不包含 pre-commit，它安装在宿主机或另一个 Python 环境中：

```bash
pip install pre-commit
pre-commit install
```

### 使用本地环境 { #local }

```bash
pip install -e . -e ./targets/nvidia/h200 --group dev -c constraints.txt
pre-commit install
```

- 支持的 Python、PyTorch、CUDA、GPU 架构与 TileLang 版本组合，以 TileOPs 仓库 [README](https://github.com/tile-ai/TileOPs#installation) 的 Installation 一节为准。
- `-c constraints.txt` 使用仓库提供的依赖约束，使本地依赖与 CI 验证的组合一致。

### 确认环境可用 { #verify }

```bash
python -m pytest -q tests -m smoke
```

被测的 kernel 在首次调用时编译并写入缓存，之后相同的调用复用缓存，见 [kernel 的编译与缓存](#compile)。

## 修改代码 { #change }

### 相关的 spec 与设计文档 { #design-first }

设计文档与 manifest 定义 op、kernel 与测试的约束。实现的变更影响这些约束时，同一个 PR 同步更新对应的 spec。

**表 2** 一次改动需要同步的文档

| 改动内容 | 相关文档 |
| --- | --- |
| 新增 op | [添加新 op](../new-op.md) |
| 修改已有的 op 或 kernel | [Op 接口](../design/ops-design.md)、[Slot 规则](../design/op-slot-rules.md) |
| 修改 manifest 中的 spec | [写一个 spec](manifest/writing.md)、[manifest 规范](../design/manifest.md) |
| 修改测试 | [测试](../design/testing.md)、[层间边界](../design/layer-boundaries.md) |
| 修改 op 的 docstring | [docstring 的写法](https://github.com/tile-ai/TileOPs/blob/main/docs/development.md#docstrings) |

### kernel 的编译与缓存 { #compile }

```python
op = GEMMFwdOp()
d = op(a, b)   # 首次调用：编译 kernel 并写入缓存
d = op(a, b)   # 相同的调用：复用缓存
```

- 安装 TileOPs 时不编译 kernel。kernel 在 op 首次被调用时由 TileLang 编译。
- 编译结果按 build identity 与 build target 缓存，实现类与这两项都相同的调用共用同一份。两个术语的定义见 [op 如何选择 kernel](dispatch/index.md)。
- editable 安装下，Python 源码的改动直接生效；依赖或构建配置变更后，需要重新执行安装命令。

## 运行测试 { #tests }

**表 3** 各测试命令覆盖的范围

| 命令 | 包含的测试 |
| --- | --- |
| `python -m pytest -q tests -m smoke` | `smoke`：关键路径 |
| `python -m pytest -q tests -m "smoke or full"` | 另含 `full`：标准的正确性覆盖 |
| `python -m pytest -q tests -m "smoke or full or nightly"` | 另含 `nightly`：穷举与耗时长的用例 |
| `python -m pytest -q tests` | 全部测试，不按 marker 过滤 |

单个测试文件以 `python -m pytest -q <test-file>` 运行。

以下检查不需要 GPU：

```bash
python -m pytest -q tests/test_validate_manifest.py   # manifest spec 校验
python -m pytest -q benchmarks/tests                  # benchmark 基础设施测试
pre-commit run --all-files                            # 代码检查，与 CI 中的 pre-commit 一项相同
```

以下几项在 `tests.privateuse1` 构建的 PrivateUse1 测试 backend 上运行测试，需要主机上的 C++ 编译器。`tests.privateuse1.target` 另外注册 `tileops_test` target，它为每个 op 构建的 kernel 在测试设备上计算该 op 的 reference：

```bash
python -m pytest -q -p tests.privateuse1 --tileops-device=tileops_test \
  tests benchmarks/tests --ignore=tests/ops                       # 可移植的测试
python -m pytest -q -p tests.privateuse1.target --tileops-device=tileops_test \
  --tileops-target=tileops_test -m smoke tests/ops                # tests/ops 的 smoke 测试
python -m pytest -q -p tests.privateuse1 --tileops-device=tileops_test \
  --tileops-cuda-only-must-fail tests --ignore=tests/ops          # 每个 cuda_only 测试在 CUDA 之外都失败
python -m pytest -q -p tests.privateuse1.target --tileops-device=tileops_test \
  --tileops-target=tileops_test --tileops-cuda-only-must-fail tests/ops
```

在这个 target 下，op 调用不被 target 服务的测试报告为 unvalidated。用 `-n` 并行运行时设置 `OMP_NUM_THREADS=1`。

## 运行 benchmark { #bench }

```bash
UV_NO_BUILD_ISOLATION=1 uv pip install -e . -e ./targets/nvidia/h200 --group dev --group bench \
  -c constraints.txt --override .github/runner/overrides.txt
python -m pytest -q <bench-file>
```

- 改动 kernel 或 op 的 PR 需附上 benchmark 结果，对比对象是 TileOPs 以外的实现。
- benchmark 的对比库通过 `bench` 依赖组安装。vLLM 固定了较旧的 TileLang，并限制了 transformers 的版本，`uv` 用 `overrides.txt` 中的版本替换这两项。
- FlashAttention-2 与 FlashAttention-3 不在这个依赖组里。dev 镜像已包含这两个库；其他环境从 FlashAttention 仓库编译安装，FlashAttention-3 位于其 `hopper/` 目录。
- dev 镜像也安装了这些库，但个别库安装失败时镜像构建不会中止。容器内缺少的库按仓库声明的版本另行安装。
- 加上 `--tileops-verify` 时，benchmark 只做正确性校验，不计时。
- benchmark 文件的写法见[编写 benchmark](benchmark/writing.md)，计时方式见 [benchmark 的计时方法](../timing.md)。

## 提交 PR { #pr }

### 标题 { #pr-title }

**表 4** PR 标题的格式

| 格式 | 例子 |
| --- | --- |
| `[Type] <description>` | `[Doc] Fix the install command in the README` |
| `[Type][Scope] <description>` | `[BugFix][Elementwise] Build the floored tiers at every tuned fold width` |
| `[Type][foundry][Scope] <description>` | `[Perf][foundry][Elementwise] Take the floored tier's reciprocal from one MUFU instruction` |

- CI 检查 PR 标题的格式。`Type` 的取值定义在 [`scripts/ci/types.sh`](https://github.com/tile-ai/TileOPs/blob/main/scripts/ci/types.sh) 中。
- `foundry` 标记 kernel 由 [TileFoundry](https://github.com/tile-ai/TileFoundry) 生成的 PR。

### 描述 { #pr-body }

PR 描述按 [PR 模板](https://github.com/tile-ai/TileOPs/blob/main/.github/PULL_REQUEST_TEMPLATE.md)填写。改动涉及 `tests/` 时，描述中附上测试用例数量的变化：

```bash
python scripts/test_node_delta.py --base upstream/main
```

### CI { #ci }

提交到 `main` 的 PR 运行以下检查：

- PR 标题检查与 manifest 统计在 draft PR 上也会运行。下面的 CPU 检查与 GPU smoke 测试在 PR 转为 **Ready for review** 后运行。
- CPU 检查包括 pre-commit、gitleaks、manifest 校验、actionlint、编译约定检查、CUDA 之外的测试与打包检查；改动涉及 benchmark 时，另含 benchmark 约定测试。
- GPU smoke 测试在 pre-commit、gitleaks 与 actionlint 通过后运行，测试范围由改动的文件决定。没有改动 Python、manifest 或原生代码的 PR 跳过 GPU smoke；作者没有写权限、且改动了构建或 workflow 文件的 PR 仍会运行。
- 改动涉及 `integrations/` 或 `src/tileops/models/` 时，运行 SGLang 与 vLLM 插件的测试，draft PR 也会运行。vLLM 插件的 CUDA 测试属于 GPU smoke 测试。

## 常见问题 { #faq }

### 本地安装在重新解析 CUDA 或 TileLang 时失败 { #faq-rebuild }

```bash
PIP_NO_BUILD_ISOLATION=1 pip install -e . -e ./targets/nvidia/h200 --group dev -c constraints.txt
```

本机已安装 CUDA 与 TileLang 时，关闭构建隔离，构建过程直接使用已安装的版本。

### 没有 SM90 GPU 时可运行的检查 { #faq-no-gpu }

[运行测试](#tests)一节中不需要 GPU 的检查可以在本地运行。需要 GPU 的测试由 PR 上的 CI 运行。
