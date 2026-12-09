# Writing benchmarks

A benchmark for a manifest op centers on one call:

```python
bench.Runner(op, case).compare(implementations)
```

Here, `op` is the TileOPs implementation, which appears as `tileops` in the report.
`case` represents one workload call from the manifest and comes from `bench.cases(Op)`.
`implementations` contains the other implementations you want to compare with TileOPs.

Before timing begins, `compare()` checks each implementation against the case's
reference. It then writes one report row for each implementation. The four public
interfaces are defined in
[`benchmarks/api.py`](https://github.com/tile-ai/TileOPs/blob/main/benchmarks/api.py):

| Interface | Kind | What it does |
| --- | --- | --- |
| `bench.cases(Op)` | function | Creates a list of `bench.Case` objects from the op's manifest workload rows. |
| `bench.Case` | class | Holds the inputs, op constructor arguments, reference, numerical check, and copy policy for one benchmark. |
| `bench.Runner` | class | Checks, times, and records the TileOPs implementation and the implementations being compared with it. |
| `bench.Implementation` | class | Describes an implementation that needs private arguments or state restoration, or cannot be compared numerically. |

To write a benchmark, you usually add a test function in `benchmarks/ops/`, register the
op's call workload in `workloads/calls/`, and choose the implementations to compare. The
next three sections walk through these steps.

## Example {#example}

This example compares TileOPs batched matmul with FlagGems and PyTorch/cuBLAS:

```python
import pytest

from benchmarks import api as bench
from benchmarks.baselines import flaggems_op
from tileops.gemm import BMMFwdOp


@pytest.mark.parametrize("case", bench.cases(BMMFwdOp), ids=lambda case: case.id)
def test_bmm_bench(case):
    op = BMMFwdOp(**case.arguments)

    bench.Runner(op, case).compare(
        {
            "flaggems": flaggems_op("bmm"),
            "torch-cublas": case.torch,
        }
    )
```

Here is how the example works:

- `bench.cases(BMMFwdOp)` creates a case for each dtype case of every manifest workload
  row. The `case.id` also serves as the pytest test ID.
- `case.arguments` supplies the arguments used to construct the op.
- `flaggems_op("bmm")` returns FlagGems' bmm, a callable that accepts the same inputs as the op.
  `Runner` calls it with `case.inputs`.
- The mapping keys appear unchanged in the report. The name `tileops` is reserved for
  the op. If you pass one implementation instead of a mapping, it appears as `baseline`.
- `case.torch` runs the op in PyTorch at the input dtype, cuBLAS for bmm, and takes part
  in the timing. Every implementation is checked against `case.reference`.

Benchmark files run under pytest. With `--tileops-verify`, pytest runs the correctness
check without timing. This is useful for checking numerical results after a kernel change:

```bash
python -m pytest benchmarks/ops/bench_bmm.py
python -m pytest benchmarks/ops/bench_bmm.py --tileops-verify
```

The validator's `bench` level checks that every benchmark file in `benchmarks/ops/`
calls both `bench.cases` and `bench.Runner`.

## Registering a case {#register}

`bench.cases()` builds each case's workload from the op's factory in
[`workloads/calls/`](https://github.com/tile-ai/TileOPs/tree/main/workloads/calls): each family module maps an op name to a function from a
manifest call to a workload. A new op adds one line to its family's module; without it,
pytest fails while collecting the cases. From `workloads/calls/gemm.py`:

```python
WORKLOADS = {
    "BMMFwdOp": BMMWorkload.from_call,
    "GEMMFwdOp": GEMMWorkload.from_call,
}
```

By default the benchmark calls the op on the workload's `gen_inputs()`. An op that needs
more adds an `Entry` to `ENTRIES` in [`benchmarks/_cases.py`](https://github.com/tile-ai/TileOPs/blob/main/benchmarks/_cases.py):

| Argument | Default | When to set it |
| --- | --- | --- |
| `inputs` | The workload's `gen_inputs()` supplies the inputs. | The op needs different call-time inputs, such as a backward op that needs tensors saved by a forward pass. |
| `count_copies` | `False` | The op produces its result through a device-to-device copy inside `run`, as in-place elementwise ops and MoE write-back do. See [How a benchmark is timed](../../timing.md#when-to-change). |
| `binder` | The op is called with `case.inputs`. | The op needs a different calling convention, such as trimming its return value, writing output to a private buffer (as MoE ops do), or restoring its state. |

Because `count_copies` belongs to the entry, every implementation in a case follows
the same timing policy. A custom `binder` changes how `Runner` calls the op, while the
benchmark file still passes the original `op`.

## Passing implementations {#implementation}

Most implementations only read their inputs, so you can pass them as plain callables.
`Runner` calls each one with `case.inputs`. Passing `fn` is equivalent to passing
`bench.Implementation(run=fn)`.

For a fair comparison, every timed round must start with the same input data. An
implementation therefore cannot modify the shared `case.inputs`; if it does,
`compare()` raises an error before timing begins. Use `bench.Implementation` for a
library function that writes to an argument in place or carries state between calls.
For example, `vendor_add` computes `x + y` but writes the result into `y`:

```python
from benchmarks import api as bench

x, y = case.inputs
private_y = y.clone()


def vendor_add(x, y):
    return y.add_(x)


def reset_vendor_inputs():
    private_y.copy_(y)


vendor = bench.Implementation(
    run=vendor_add,
    args=(x, private_y),
    reset=reset_vendor_inputs,
)

bench.Runner(op, case).compare({"vendor": vendor})
```

In this example:

- The values in `args` follow the signature of `run`. With `args=None`, `run` receives
  `case.inputs`. With `args=()`, it receives no arguments, as a closure would require.
- Only overwritten arguments need private copies and restoration through `reset`.
  Other arguments can use tensors from `case.inputs`. Here, only `y` needs a copy.
- `reset` runs before each correctness call and before each timed round's L2 flush, so
  its work does not count toward the measurement. [Timing](#timing) explains why this
  order matters.

### Implementations that are not numerically comparable {#noncomparable}

An external implementation may have different semantics from the case, while its
performance is still useful to record. In that situation, give the reason on the
implementation:

```python
vendor = bench.Implementation(
    run=vendor_fn,
    noncomparable_reason="vendor uses different rounding semantics",
)
```

`Runner` times this implementation as usual and checks that it leaves the shared inputs
unchanged, but skips the numerical check. The report records the reason and omits the
ratio against TileOPs. An empty reason, or this field on the TileOPs implementation,
causes an error before timing.

Use this field only for differences in semantics. A numerical error beyond tolerance
is a failed check, not a semantic difference.

## Running on an external backend {#external-backend}

`--tileops-target` selects the implementation of the public Op. The benchmark function
chooses the comparison implementations and passes their callables to `compare()`.
Selecting a target does not replace those callables or select a different test file.

For example, the existing FP8 grouped GEMM benchmark selects DeepGEMM. To measure a
MUSA implementation against another baseline, write a separate entrypoint using the
same public cases in the backend repository. The backend maintains the test, vendor
adapter and CI invocation; TileOPs supplies the workloads and Runner. Save the following
as `tests/benchmarks/test_musa_fp8.py` in the backend repository:

```python
import pytest

from benchmarks import api as bench
from tileops.moe import MoEGroupedGEMMFP8FwdOp


@pytest.mark.parametrize("case", bench.cases(MoEGroupedGEMMFP8FwdOp))
def test_musa_fp8_bench(case):
    op = MoEGroupedGEMMFP8FwdOp(**case.arguments)
    baseline = case.reference
    bench.Runner(op, case).compare({"torch-ref": baseline})
```

This first example times the public Torch reference on the case's device. It provides
a baseline without a vendor adapter; it is not a MATE/MUTLASS implementation. The
reference is also the correctness oracle, so its check status follows the rule for
[timing the reference itself](#verify).

The call sequence is:

1. The backend's launcher loads the shared pytest configuration. pytest collects the
   backend test selected on the command line and calls it once per manifest case.
2. The test constructs the public Op and passes the baseline callable to `compare()`.
3. The Runner verifies the Op against the workload reference, then times both. Calling
   the Op reaches the selected backend's builder/kernel; calling the baseline executes
   the supplied callable directly.

### Run the example {#external-backend-run}

Use a compatible TileOPs and Torch/Torch-MUSA environment with a backend installed that
serves `MoEGroupedGEMMFP8FwdOp`. Torch-MUSA must also support the Torch operations used
by the workload's input generation and reference. The commands below assume the
registered target is named `musa`; substitute the backend's actual target name.

Keep a separate TileOPs source checkout at a revision compatible with the installed
runtime and backend. `benchmarks` and `workloads` come from that checkout, not the runtime
wheel. For example:

```text
workspace/
├── TileOPs/                         # Shared workloads and benchmark facilities
└── TileOPs-MUSA/                    # Backend repository
    ├── tools/run_benchmarks.py
    └── tests/benchmarks/test_musa_fp8.py
```

Importing `Runner` does not load pytest hooks from another checkout. Save this launcher
as `tools/run_benchmarks.py` in the backend repository. It loads TileOPs' root configuration
for target/device selection and its benchmark configuration for timing, reporting and
cleanup through [pytest's plugin argument](https://docs.pytest.org/en/stable/how-to/usage.html#calling-pytest-from-python-code):

```python
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch_musa  # noqa: F401 -- initialize the MUSA device before pytest configures it


def main():
    source = Path(os.environ["TILEOPS_SOURCE"]).resolve()
    sys.path.insert(0, str(source))

    spec = importlib.util.spec_from_file_location(
        "_tileops_run_config", source / "conftest.py"
    )
    run_config = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run_config
    spec.loader.exec_module(run_config)
    benchmark_config = importlib.import_module("benchmarks.conftest")

    return pytest.main(sys.argv[1:], plugins=[run_config, benchmark_config])


if __name__ == "__main__":
    raise SystemExit(main())
```

This is a backend-owned bridge to the checkout's current `conftest.py` files, not an
installed TileOPs pytest plugin. Pin the source revision in the backend's CI and maintain
the bridge with it. Use the launcher for backend benchmark files outside the TileOPs
checkout; selecting TileOPs' own test files could load the same hooks a second time.
Existing backend configuration must not register the same options or hooks again.

From the backend repository root, point `TILEOPS_SOURCE` at that checkout. First list
the cases, then check correctness, then measure:

```bash
export TILEOPS_SOURCE="$(cd ../TileOPs && pwd)"

python tools/run_benchmarks.py tests/benchmarks/test_musa_fp8.py \
  --tileops-target=musa --tileops-device=musa:0 --collect-only -q

python tools/run_benchmarks.py tests/benchmarks/test_musa_fp8.py \
  --tileops-target=musa --tileops-device=musa:0 --tileops-verify -q

python tools/run_benchmarks.py tests/benchmarks/test_musa_fp8.py \
  --tileops-target=musa --tileops-device=musa:0 \
  --junitxml=musa-fp8.xml -q
```

To start with one case, replace the file argument with a complete quoted node ID from
the collection output. The backend's CI selects this test file explicitly; selecting
the `musa` target alone does not discover it. Running TileOPs' original DeepGEMM
entrypoint still selects DeepGEMM and follows the
[baseline availability policy](../../backends.md#reports).

The measured cases report `tileops` and `torch-ref` timings. MUSA uses device events,
reported as `timing=events`; see [Timing](#timing). Verification-only runs produce no
timing rows. Inspect verification flags and skipped cases as well as the timings.

### Supply a vendor callback {#external-backend-vendor}

For a vendor baseline, replace the reference assignment and comparison with:

```python
baseline = make_mate_baseline(case)
bench.Runner(op, case).compare({"mate": baseline})
```

Here `make_mate_baseline` is a helper the backend author implements and imports into
the test. It is not a TileOPs hook or a MATE API name. The test calls it directly; it
returns a callable or `bench.Implementation` for the Runner to execute. Its implementation
depends on the installed vendor library and the case's masked or contiguous layout.

Build its arguments from `case.inputs`, reading layout parameters from `case.arguments`
as needed. Keep the mathematical inputs and output contract unchanged. When a library
needs adapted arguments, private output buffers or state restoration, use `args` and
`reset` as described in [Passing implementations](#implementation), following the case's
copy policy. The callback returns the result the workload checks; a vendor function
that only writes a buffer needs an adapter that returns that buffer.

The vendor callback is checked against the same `case.reference` with the same
`case.verification` as the Op. A numerical failure stops the comparison before timing.
The backend maintains its vendor adapter; the shared workload and Runner continue to
own the inputs, correctness policy and measurement.

## Inside compare() {#compare}

![The order bench.Runner.compare() runs in](img/execution.svg)

`compare()` gets the TileOPs implementation from the binder and converts each comparison
implementation to a `bench.Implementation`. It then checks correctness, times the
implementations, aggregates the samples, computes the roofline, and writes the report.

### Correctness check {#verify}

`case.reference` runs once per `compare()` and produces the expected result. TileOPs
and every other implementation are checked against that result, rather than
against one another:

```text
TileOPs op  ↔ case.reference
FlagGems    ↔ case.reference
cuBLAS      ↔ case.reference
```

Before each implementation runs, its `reset` runs. Afterwards, `Runner` checks whether
the shared inputs changed. If any check fails, the comparison stops before timing.

The workload determines how outputs are compared. Its `verification()` returns one of
the declarations in
[`workloads/numerics.py`](https://github.com/tile-ai/TileOPs/blob/main/workloads/numerics.py).
Some cases cannot be checked numerically, and the report shows which rows were:

| Declaration | What is checked | In the report |
| --- | --- | --- |
| `Exact` | All outputs are compared. | The report includes a normal row and a ratio. |
| `Partial` | Only the first few outputs are compared. | The report notes which outputs were not checked and includes a ratio. |
| `Custom` | A case-specific assertion checks the outputs. | The report notes how they were checked and includes a ratio. |
| `Unestablished`, `ReferenceInfeasible`, `Noncomparable` | No numerical comparison is made. | The report marks the row as unverified and omits the ratio. |

If the reference runs out of memory, every implementation in that case is also marked
unverified. A row with timing results is therefore not necessarily verified. Check its
unverified mark and whether it has a ratio.

Two kinds of implementation are never checked numerically:

- An implementation with `noncomparable_reason` set; see
  [Implementations that are not numerically comparable](#noncomparable).
- The reference itself, when `run` is `case.reference`, `args` is `None`, and there is
  no `reset`. Checking it against itself would prove nothing, so it inherits the TileOPs
  implementation's status. A wrapper around the reference, a call with different
  arguments, or a compiled version is a separate implementation and is checked as usual.

### Timing {#timing}

`benchmarks.timing.bench_kernel()` handles calibration, warm-up, the L2 flush, sampling,
and recording the time: CUPTI records on CUDA, device events on another accelerator. `Runner` determines the order in which implementations are timed.
Each implementation is timed twice in the order A B C C B A, with the time budget split
between the two passes. [How a benchmark is timed](../../timing.md#comparing) explains
why this order is used.

Every calibration, warm-up, and sampling round follows this sequence:

```text
reset → flush L2 → timed run(*args)
```

This sequence ensures that:

- Every round starts with the same input data.
- Restoring state does not add to the measurement. On CUDA, the copies `reset` issues are
  not attributed to that round's CUPTI records; on another accelerator, `reset` runs
  before the round's start event.
- Restored data does not remain in L2. If `reset` ran inside the timed function, the
  inputs it rewrites would be warm in L2, giving that implementation a cache advantage.

`count_copies` controls whether copies inside `run` count toward the measurement.
`reset` always runs outside the timed region. If you want to time a single call without
a case or a correctness check, you can call `bench_kernel` directly. See
[How a benchmark is timed](../../timing.md#how-it-runs) for its usage and the meaning
of each measurement.

## bench.Case {#case}

A `bench.Case` holds the information needed for one benchmark:

| Attribute | Meaning |
| --- | --- |
| `id` | A stable identifier used by pytest and the report. |
| `inputs` | The call-time inputs, ordered according to the op's signature. |
| `arguments` | The keyword arguments used to construct the op. |
| `params` | The tensor shapes, dtypes, and manifest parameters written to the report. |
| `reference` | The callable that produces the expected result. |
| `verification` | The workload's rules for checking outputs; see [Correctness check](#verify). |
| `count_copies` | Whether device-to-device copies inside `run` that are part of the op count toward the measurement. This is set in the case entry. |
| `workload` | The workload that generates `inputs`. An implementation can read derived data here, such as an attention window, chunk boundaries, or preprocessed weights. |

A case creates its data on first access and releases it when the test ends, so pytest
can collect cases without a GPU. The correctness check and timing use the same tensors.
As a result, the TileOPs implementation, the reference, and the report parameters all
correspond to the same case.

## Who owns what {#layers}

![Benchmark public interfaces and their relations](img/interfaces.svg)

The information used by a benchmark comes from several layers:

| Layer | Responsibility |
| --- | --- |
| manifest | Defines the op signature, side effects, model workloads, and roofline. |
| workload (`workloads/`) | Defines the input data distribution, reference, and numerical check. |
| call workload (`workloads/calls/`) and case entry (`benchmarks/_cases.py`) | Builds a case's workload from a manifest call; an entry, where needed, sets the copy policy and how the TileOPs implementation is called. |
| `bench.Runner` | Handles checking, timing order, roofline computation, and reporting. |
| tests (`tests/`) | Cover kernel branches, edge cases, and numerical regressions. |

Benchmarks only read calls from the manifest. They do not add fields to it for a
benchmark or a particular implementation. Manifest workloads describe model scenarios
and help track performance over time; they are not meant to exercise every kernel
branch. Tests cover implementation paths and edge cases. They can reuse a workload's
data and numerical rules without going through `bench.cases()`.

## FAQ {#faq}

**An implementation overwrites one of its arguments. Can't `Runner` just clone all the
inputs?**

`Runner` does not clone the inputs. Cloning would lose aliasing or view relationships
between them and could not capture state outside the inputs. Instead, the implementation
passes a private copy of the overwritten argument in `args` and restores it in `reset`.
See [Passing implementations](#implementation) for an example.

**Only one implementation copies data inside `run`. Can the copies count for just that
one?**

`count_copies` applies to the whole case and is set in its entry. If implementations
chose their own copy policies, rows in the same table would follow different timing
rules, and their ratios would no longer be meaningful.

**The TileOPs op needs a wrapper before it can take `case.inputs`. Can I pass the wrapper
to `Runner`?**

`Runner` finds the op in the manifest by its class name and uses that name in the
report. Passing a wrapper or subclass therefore raises an error when `Runner` is
constructed. Put the adaptation in the `binder` of the op's case entry.
