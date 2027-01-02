# Development Guide { #development-guide }

This guide is for contributors working on TileOPs itself. Using TileOPs needs only
`pip install tileops`; see [Installation](../index.md#installation).

## Getting the code { #get-code }

```bash
git clone https://github.com/<your-name>/TileOPs
cd TileOPs
git remote add upstream https://github.com/tile-ai/TileOPs
git fetch upstream
git switch -c <branch> upstream/main
```

`<your-name>` is the GitHub account that holds the fork of
[tile-ai/TileOPs](https://github.com/tile-ai/TileOPs). A development branch starts
from the latest upstream `main`, and the upstream repository is recorded as
`upstream`.

## Setting up an environment { #setup }

### The dev image { #docker }

```bash
docker run --rm -it --gpus all \
  -v "$(pwd)":/workspace -w /workspace \
  ghcr.io/tile-ai/tileops-dev:cuda13.2-torch2.14-tilelang0.1.16

# inside the container
pip install -e . -e ./targets/nvidia/h200 --no-deps --no-build-isolation
```

- The image is published at [ghcr.io/tile-ai/tileops-dev](https://github.com/tile-ai/TileOPs/pkgs/container/tileops-dev)
  under tags of the form `cuda<version>-torch<version>-tilelang<version>`. The TileLang
  version in the tag matches the `tilelang` pin in `pyproject.toml` on `main`.
- It carries CUDA, PyTorch, TileLang and the test tools. CI's GPU jobs run in the dev
  images.
- `--no-deps` keeps the dependencies the image already has.

Two more tags of the same package carry an inference engine, with TileOPs installed editable
at `/workspace/TileOPs`:

**Table 1** The development images and what they are for

| Engine | Tag prefix | Commands |
| --- | --- | --- |
| SGLang | `sglang<version>-` | [SGLang dev image](https://github.com/tile-ai/TileOPs/blob/main/docs/development.md#sglang-dev-image) |
| vLLM | `vllm<version>-` | [vLLM dev image](https://github.com/tile-ai/TileOPs/blob/main/docs/development.md#vllm-dev-image) |

Packages in these two images are installed with `uv pip install`, which applies the image's
version overrides.

pre-commit is not in the dev image. It is installed on the host, or in another Python
environment:

```bash
pip install pre-commit
pre-commit install
```

### A local environment { #local }

```bash
pip install -e . -e ./targets/nvidia/h200 --group dev -c constraints.txt
pre-commit install
```

- The supported combination of Python, PyTorch, CUDA, GPU architecture and
  TileLang is the one listed under Installation in the TileOPs
  [README](https://github.com/tile-ai/TileOPs#installation).
- `-c constraints.txt` applies the repository's dependency constraints, so the
  local dependencies match the combination CI validates.

### Checking the environment { #verify }

```bash
python -m pytest -q tests -m smoke
```

Each kernel under test is compiled and cached on its first call, and later
identical calls reuse the cache; see [Kernel compilation and caching](#compile).

## Making a change { #change }

### The relevant spec and design docs { #design-first }

The design docs and the manifest define the constraints on ops, kernels and
tests. When a change to the implementation affects those constraints, the same PR
updates the spec.

**Table 2** Which documents a change has to keep in step

| Change | Documents |
| --- | --- |
| Adding an op | [Adding a new op](../new-op.md) |
| An existing op or kernel | [Op Interfaces](../design/ops-design.md), [Slot Rules](../design/op-slot-rules.md) |
| A spec in the manifest | [Spec Fields](manifest/writing.md), [Manifest](../design/manifest.md) |
| Tests | [Testing](../design/testing.md), [Layer Boundaries](../design/layer-boundaries.md) |
| An op's docstring | [Docstrings](https://github.com/tile-ai/TileOPs/blob/main/docs/development.md#docstrings) |

### Kernel compilation and caching { #compile }

```python
op = GEMMFwdOp()
d = op(a, b)   # first call: compiles the kernel and caches it
d = op(a, b)   # the same call: reuses the cache
```

- Installing TileOPs compiles no kernels. TileLang compiles a kernel the first time
  an op is called.
- The compiled result is cached by build identity and build target, and calls that agree on
  the implementation and on both share it. The terms are defined in
  [How an op selects a kernel](dispatch/index.md).
- Under an editable install, changes to Python source take effect directly; a
  change to dependencies or build configuration needs the install command run
  again.

## Running the tests { #tests }

**Table 3** What each test command covers

| Command | Tests included |
| --- | --- |
| `python -m pytest -q tests -m smoke` | `smoke`: the critical path |
| `python -m pytest -q tests -m "smoke or full"` | adds `full`: standard correctness coverage |
| `python -m pytest -q tests -m "smoke or full or nightly"` | adds `nightly`: exhaustive and long-running cases |
| `python -m pytest -q tests` | every test, with no marker filter |

A single test file runs with `python -m pytest -q <test-file>`.

These checks need no GPU:

```bash
python -m pytest -q tests/test_validate_manifest.py   # manifest spec validation
python -m pytest -q benchmarks/tests                  # benchmark infrastructure tests
pre-commit run --all-files                            # lint, the same as CI's pre-commit check
```

More run the suite on a PrivateUse1 test backend that `tests.privateuse1` builds, and
need a host C++ compiler. `tests.privateuse1.target` adds the `tileops_test` target, whose
kernel for each op computes that op's reference on the test device:

```bash
python -m pytest -q -p tests.privateuse1 --tileops-device=tileops_test \
  tests benchmarks/tests --ignore=tests/ops                       # the portable tests
python -m pytest -q -p tests.privateuse1.target --tileops-device=tileops_test \
  --tileops-target=tileops_test -m smoke tests/ops                # the tests/ops smoke tests
python -m pytest -q -p tests.privateuse1 --tileops-device=tileops_test \
  --tileops-cuda-only-must-fail tests --ignore=tests/ops          # every cuda_only test fails off CUDA
python -m pytest -q -p tests.privateuse1.target --tileops-device=tileops_test \
  --tileops-target=tileops_test --tileops-cuda-only-must-fail tests/ops
```

Under the target, a test whose op call the target does not serve is reported unvalidated.
Set `OMP_NUM_THREADS=1` when running these with `-n`.

## Running benchmarks { #bench }

```bash
UV_NO_BUILD_ISOLATION=1 uv pip install -e . -e ./targets/nvidia/h200 --group dev --group bench \
  -c constraints.txt --override .github/runner/overrides.txt
python -m pytest -q <bench-file>
```

- A PR that changes a kernel or an op includes benchmark results, compared against
  an implementation outside TileOPs.
- The baseline libraries install through the `bench` dependency group. vLLM pins an older
  TileLang and caps transformers, and `uv` replaces both with the versions in
  `overrides.txt`.
- FlashAttention-2 and FlashAttention-3 are outside the group. The dev image includes both;
  elsewhere, build them from the FlashAttention repository, FlashAttention-3 from its
  `hopper/` directory.
- The dev image installs the baseline libraries too, but its build continues when some of them
  fail. One missing from the container is installed at the version the repository declares.
- With `--tileops-verify`, a benchmark checks correctness and times nothing.
- How to write a benchmark file is in [Writing benchmarks](benchmark/writing.md); how the
  numbers are timed is in [How a benchmark is timed](../timing.md).

## Opening a PR { #pr }

### Title { #pr-title }

**Table 4** The title format of a pull request

| Format | Example |
| --- | --- |
| `[Type] <description>` | `[Doc] Fix the install command in the README` |
| `[Type][Scope] <description>` | `[BugFix][Elementwise] Build the floored tiers at every tuned fold width` |
| `[Type][foundry][Scope] <description>` | `[Perf][foundry][Elementwise] Take the floored tier's reciprocal from one MUFU instruction` |

- CI checks the PR title's format. The values of `Type` are defined in
  [`scripts/ci/types.sh`](https://github.com/tile-ai/TileOPs/blob/main/scripts/ci/types.sh).
- `foundry` marks a PR whose kernels were generated by
  [TileFoundry](https://github.com/tile-ai/TileFoundry).

### Description { #pr-body }

The PR description follows the
[PR template](https://github.com/tile-ai/TileOPs/blob/main/.github/PULL_REQUEST_TEMPLATE.md).
When a change touches `tests/`, the description includes the change in the test
count:

```bash
python scripts/test_node_delta.py --base upstream/main
```

### CI { #ci }

A PR to `main` runs these checks:

- The PR title check and the manifest statistics run on draft PRs too. The CPU checks and GPU
  smoke tests below run once the PR is marked **Ready for review**.
- The CPU checks are pre-commit, gitleaks, manifest validation, actionlint, the
  compile contract check, the off-CUDA tests and the packaging check, plus the benchmark
  contract tests when a change touches the benchmarks.
- The GPU smoke tests run once pre-commit, gitleaks and actionlint pass, scoped by
  the files the PR changes. A PR that changes no Python, manifest or native source
  skips them, unless its author has no write access and it changes build or workflow files.
- The SGLang and vLLM plugin tests run when a change touches `integrations/` or
  `src/tileops/models/`, on draft PRs too. The vLLM plugin's CUDA tests are part of the
  GPU smoke tests.

## FAQ { #faq }

### A local install fails while re-resolving CUDA or TileLang { #faq-rebuild }

```bash
PIP_NO_BUILD_ISOLATION=1 pip install -e . -e ./targets/nvidia/h200 --group dev -c constraints.txt
```

With CUDA and TileLang already installed, turning off build isolation lets the
build use the installed versions.

### Checks that run without an SM90 GPU { #faq-no-gpu }

The GPU-free checks under [Running the tests](#tests) run locally. The tests
that need a GPU run in the PR's CI.
