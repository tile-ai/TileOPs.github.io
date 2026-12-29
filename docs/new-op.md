# Adding a new op

Adding an op means writing code in the seven places below. The order of the table is
also the recommended order of writing.

The spec is written first, because it decides what the other six places contain, and
in the end they are checked against it. **The spec is the input to this workflow, and
the other six places are written from it.**{ .keystone }

| # | File | Held to the spec by | Contents |
| --- | --- | --- | --- |
| 1 | [`src/tileops/manifest/spec/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/manifest/spec)`<family>.yaml` | the validator's `schema` and `signature` levels | the spec itself |
| 2 | [`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops)`<family>/…` | the validator, against `__init__`, `forward` and the declared kernels; the checks generated around every call | the op class, subclassing `Op` |
| 3 | [`src/tileops/_ops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_ops)`<family>/__init__.py` and [`src/tileops/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops)`<family>.py` | the validator: the family's `__all__` agrees with the manifest | the op's name, exported by its family and on the public path `tileops.<family>.<Op>` |
| 4 | [`src/tileops/_kernels/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_kernels)`<family>/…` | — | the kernel classes, subclassing `Kernel` |
| 5 | [`workloads/`](https://github.com/tile-ai/TileOPs/tree/main/workloads)`<family>…` and [`workloads/calls/`](https://github.com/tile-ai/TileOPs/tree/main/workloads/calls)`<family>.py` | `bench.cases()`, which fails at collection when the op has no registered call-workload factory; each case calls the factory when the benchmark runs | the workload class: the inputs, the reference `ref_program` and the tolerance; the call-workload factory, registered in `workloads/calls/` |
| 6 | [`tests/ops/`](https://github.com/tile-ai/TileOPs/tree/main/tests/ops)`test_<name>.py` | the contract tests, which run every workload row | the numerical comparison against the workload's `ref_program` |
| 7 | [`benchmarks/ops/`](https://github.com/tile-ai/TileOPs/tree/main/benchmarks/ops)`bench_<name>.py` | the validator's `bench` level | the benchmark |

The steps below take `GEMMFwdOp`, the simplest matmul, through all seven places, reduced
to the plain product: the shipped op also takes `bias`, `out_dtype`, `activation` and `pdl`.

## Step 1: write the spec

What each field means and how to write it is in
[Reading and writing the manifest](user-guide/manifest/index.md). A new op starts at
`status: spec-only`: the interface is settled and the implementation is not written
yet. The checks that read code are skipped at this status, so they do not fail on the
missing class.

`GEMMFwdOp`'s spec, with one workload row:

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

The spec names no file and no kernel. Which kernels serve the op belongs to the code,
and is declared on the op class in step 2.

## Step 2: write the op class {#op-class}

The op class subclasses [`Op`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_ops/op_base.py) and sits between the spec and the kernel. The checks
around every call (dtypes, shapes, the refinements and output shape inference) are
generated from the signature when the class is defined, and the class writes none of
them. What the class writes is how a call reaches a kernel. Code outside TileOPs that
subclasses `Op` imports `Op`, `Kernel`, `KernelInterface`, `CallSpec` and `Entry` from
`tileops.authoring`.

### The class, and its members

`GEMMFwdOp`'s skeleton, with docstrings elided:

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

| # | Member | Written from |
| --- | --- | --- |
| 1 | `__init__` | the names, order and defaults in `signature.params`, then the keyword-only `target`; it assigns each manifest parameter to the attribute of the same name, then calls `super().__init__(target=target)`; an op without params writes none |
| 2 | `kernel_types` | the Kernel classes that can serve the op, each under a key |
| 3 | `interfaces` | one entry per kernel call the op makes, mapping the name `kernel_for` uses to the `KernelInterface` class that the implementations serving that call inherit |
| 4 | `forward` | the parameters: the order of `signature.inputs`, an input with a manifest `default` taking it as its default and following the inputs without one; the body: making the inputs contiguous, writing the function that builds the call spec, fetching the kernel and calling it |
| 5 | `contraction_dtype_from` | optional: for an op whose FLOPs are matmul contractions, the input or dtype index whose dtype they run in; the roofline then prices them on that dtype's tensor cores instead of fp32 CUDA cores |

`_infer_output_shapes` and `eval_roofline` are generated from the spec and are not
written by hand.

`forward` is the op's computation and the only method that carries it. A caller writes
`op(a, b)`, never `op.forward(a, b)`: `Op.__call__` runs the generated checks and then
`forward`. An op whose spec has no `composition` gets a
compile boundary generated for it, and `__call__` runs `forward` through it: a plain eager
call directly, any other call inside the generated operator. How that works is in [Bringing an op into torch.compile](torch-compile.md).

The constructor takes no tuning parameter. To tune, construct the op, then call
`op.request_tune()`.

A different input schema, different math or a different output schema is a separate op
class; a semantic mode with the same schemas is a construction parameter. Conventions every
op follows, such as the softmax scale `sm_scale`, the `validate_inputs` check of packed
offsets and `in_range` bounds, and the pairing of a `Bwd` op with its forward, are in
[Op Interfaces § Shared semantics](design/ops-design.md#shared-semantics).

### `kernel_for`, and choosing among kernels {#kernel-selection}

A kernel is a compiled artefact that takes hundreds of milliseconds to seconds to
build, while an op instance is called many times at different shapes and dtypes. The
op layer therefore keeps a cache table: a kernel this call needs that has been built
before is returned from the table, and otherwise the kernel is built and stored.
`kernel_for` is the only way in-tree implementations reach that table; a
[target](backends.md) serves the whole op and does not go through `kernel_for`.

`kernel_for` takes two arguments:

- **`interface`**: a key of `interfaces`, naming one kernel call the op makes.
  `GEMMFwdOp` makes one kernel call, so it declares one interface, `"gemm"`. A second
  kernel interface is added only where the semantics or the call contract changes:
  `BatchNormFwdOp` has `batch_norm_fwd_train` and `batch_norm_fwd_infer`, which return
  different things. A kernel that is faster on some shape range or some architecture
  is another implementation of the existing kernel interface.
- **`call`**: a function of no argument that returns the call spec, a frozen `CallSpec`
  subclass carrying the facts needed to select an implementation and build the kernel:
  shapes, the dtype, the op's semantic parameters, and the device. The spec must be the
  type the kernel interface names in `request`. The dispatcher derives the device facts
  (`arch`, `sm_count`, `calibration`, `smem_budget`) from the spec's `device` on a cache
  miss; the caller does not fill them in. The call's Op plan holds the spec, so `call`
  runs only on the first call of each specialization, and a repeated specialization gets
  its entry without building a spec or looking one up. When an argument holds a scalar,
  `call` runs on every call.

The op calls the returned kernel with the parameters of the kernel interface's
abstract `forward`, in that order.

A kernel interface is a class in
[`src/tileops/_kernels/<family>/call_spec.py`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_kernels),
next to the call spec it names in `request`; a family with one kernel file keeps both
in that file. Its name has the form `{Name}{Fwd|Bwd}Interface`, with variant words
before the direction, and `interface-names-lint` checks it. Its abstract `forward` is
the only contract every implementation, in-tree or from a backend, is written against,
so its docstring states each tensor's shape, dtype, memory layout, device, and whether
it is written in place:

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

An implementation is a class that inherits both `Kernel` and one kernel interface, and
is listed in `kernel_types` under a key. Which implementation serves a call follows
from the availability, applicability and precedence each implementation declares about
itself; the op takes no part in the selection. A kernel interface with one
implementation needs no declaration beyond the inheritance. The selection rules, how to
write each declaration, and the common errors are in
[How an op selects a kernel](user-guide/dispatch/index.md) and
[Adding a kernel to an op](user-guide/dispatch/writing.md).

An op does not write `entry_for` and keeps no kernel cache of its own. An op with no
in-tree implementation, which depends only on an external backend, declares neither
`kernel_types` nor `interfaces`; when no target claims the call's device, the call
raises `OpNotAvailableError`. How a backend adds an implementation or serves the whole
op is in [How a backend joins TileOPs](user-guide/dispatch/backends.md).

### Registering

Add the op's name to the imports and `__all__` in two places:

1. its family's [`src/tileops/_ops/<family>/__init__.py`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_ops), where the class is implemented;
1. [`src/tileops/<family>.py`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops), the public path.

Without the second, `from tileops.<family> import ...` does not find the op, and the
API reference does not include it.

## Step 3: write the kernel

A kernel class subclasses [`Kernel`](https://github.com/tile-ai/TileOPs/blob/main/src/tileops/_kernels/kernel_base.py) and the kernel interface it implements, lives under [`src/tileops/_kernels/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/_kernels), is written in
TileLang. The constructor records the values compiled into the program; `self.program`
builds and compiles it the first time a call runs under a given config. It implements `forward`, which the base
class's `__call__` runs. Its constructor is called by the builder its own `entry_for`
returns, and its `forward` takes the kernel interface's parameters, the `kernel(a, b)`
of step 2.

The kernel is the only one of the seven places the spec does not constrain: a kernel
neither reads the spec nor is checked against it.

The split of arguments between the constructor and the call is a hard requirement:
**only values compiled into the generated code go in the constructor.** `GEMMTMAKernel`
splits them like this:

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

`m`, `n`, `k`, the dtype and the two layout flags are constructor arguments because
the generated code treats them as constants: loop bounds, TMA descriptors and the WGMMA
shape are all unrolled from them, and so are the tile sizes. The tensors are passed to
`forward`, and each call only changes the pointers.

A constructor may instead take the whole call spec, which `entry_for` passes as
`lambda: cls(call)`. The requirement is the same: the constructor reads from the call
only values compiled into the generated code, as `RMSNormGatedKernel` does.

Memoize the builder (`_gemm_kernel` above) with
`tileops._kernels.build_target.target_cache`, which also keys a build by the device it
compiles for; every parameter must be hashable. Lint rejects a plain `functools` cache
under `src/tileops/_kernels/`.

A wrong split causes recompilation. Decode advances one token per step, so `seq_len`
grows by one every step, and the batch changes with the running set:

```python
# wrong: seq_len in the constructor — every step is a new kernel
kernel = AttnKernel(batch, seq_len, num_heads, dtype)

# right: compile-time constants in the constructor, the varying sizes per call
kernel = AttnKernel(num_heads, head_dim, dtype)
out = kernel(q, k, v)                       # seq_len is read off the tensor shapes
```

With the first form, the build identity `entry_for` returns contains `seq_len`, so
every step misses the cache and compiles once, and decode cannot run at a usable
speed.

## Step 4: write the workload {#workload}

A workload holds what a test and a benchmark share for one op: the inputs of a call, the
reference and the tolerance. Tests and benchmarks import it, and hold no reference or
tolerance of their own; the split is in [Testing](design/testing.md). Workloads live under
[`workloads/`](https://github.com/tile-ai/TileOPs/tree/main/workloads), in the family's module or package:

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

| # | Member | Rule |
| --- | --- | --- |
| 1 | `gen_inputs()` | returns the call-time inputs in `signature.inputs` order, on `run_device()` |
| 2 | `ref_program(*inputs)` | computes a float result in float32 or wider, never below the output's precision, and rounds once to the output dtype, earlier only where the op's contract stores an intermediate; an integer, boolean or data-movement result is exact at its own dtype |
| 3 | `verification(*inputs)` | optional: returns an `Exact`, `Partial` or `Custom` declaration from [`workloads/numerics.py`](https://github.com/tile-ai/TileOPs/blob/main/workloads/numerics.py); the default is `Exact()` with the dtype's tolerances |
| 4 | `torch_program(*inputs)` | optional: the op as PyTorch runs it at the input dtype, which a benchmark times as `case.torch`; without it, `case.torch` is `ref_program` |
| 5 | `from_call(call)` | builds the workload of one manifest call; GEMM registers it as the call-workload factory |

The call-workload factory is a callable that turns a manifest call into a workload: a
classmethod such as `from_call`, a workload class, or a plain function. It is registered
under the op's name in the family's module in
[`workloads/calls/`](https://github.com/tile-ai/TileOPs/tree/main/workloads/calls); without it, the benchmark fails while
collecting its cases:

```python
# workloads/calls/gemm.py
WORKLOADS = {
    "GEMMFwdOp": GEMMWorkload.from_call,
}
```

## Step 5: write the test

Tests live in [`tests/ops/`](https://github.com/tile-ai/TileOPs/tree/main/tests/ops) and compare against `ref_program`, the reference
implementation the workload defines. Each test chooses its own
shapes to cover the kernel's branches. Cases fall into three groups by when they run:

- cases marked `smoke` run on every PR;
- cases marked `full` run on any PR that changes their test file, and in the nightly;
- long-running cases are marked `nightly` and run only in the nightly.

The workload rows are not part of unit-test coverage, because the contract tests
already run each row through the op.

A test lists its cases in the `PARAMS` of a `FixtureBase` subclass, builds the op and the
workload, and calls `check(workload, op, *workload.gen_inputs())` from
[`tests/workload_test_base.py`](https://github.com/tile-ai/TileOPs/blob/main/tests/workload_test_base.py):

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

When the op has an optional input, it needs at least one case with the input passed
and one without, because the two often run different kernels.

An op with a compile boundary, that is, one whose spec has no `composition`, also needs a cold `torch.compile(op, fullgraph=True)` test, registered
through `register_compile_contract` in
[`tests/compile_contract.py`](https://github.com/tile-ai/TileOPs/blob/main/tests/compile_contract.py).
A test compares the registered ops with the implemented ones that have a compile
boundary, and fails on any difference.

## Step 6: write the benchmark

Benchmarks live in [`benchmarks/ops/`](https://github.com/tile-ai/TileOPs/tree/main/benchmarks/ops). The cases are not written by hand:
`bench.cases(<Op>)` turns each workload row, with each of its dtype cases, into one
`bench.Case` named by its case id, and `bench.Runner(op, case).compare()` checks the op
and every implementation it is compared with against the case's reference, then times
them and records the results. The validator's `bench` level checks that every benchmark
file calls both:

```python
import pytest

from benchmarks import api as bench
from tileops.gemm import GEMMFwdOp


@pytest.mark.parametrize("case", bench.cases(GEMMFwdOp), ids=lambda case: case.id)
def test_gemm_bench(case) -> None:
    op = GEMMFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch-cublas": case.torch})
```

Each case builds its workload through the call-workload factory registered in
[Step 4](#workload).

A benchmark also records at least one non-TileOPs implementation; without one, the row
has nothing to compare against. Where an implementation needs its input converted, the
conversion stays inside its own timed region. How to pass implementations that need
private arguments, and the order in which they are checked and timed, are in
[Writing benchmarks](user-guide/benchmark/writing.md); what the reported numbers mean
is in [How a benchmark is timed](timing.md).

## Step 7: flip the status, and let CI take over

With the other six places written, change the spec's `status` from `spec-only` to
`implemented`. That one edit turns on the checks that read code. Then run the three commands
below:

```bash
python scripts/validate_manifest.py --check-op GEMMFwdOp   # spec and code agree
python -m pytest tests/ops/test_gemm.py -v                # numerics match ref_program
python -m pytest benchmarks/ops/bench_gemm.py             # the benchmark produces numbers
```

When all three pass, the op is ready to merge. CI covers it from then on: the validator, the tests and the nightly benchmark check every change against the
spec.

## Afterwards

Once the op runs, letting other kernels serve it on other hardware is optional; see
[Adding a hardware backend](backends.md). How the op behaves inside a user's compiled
graph is in [Bringing an op into torch.compile](torch-compile.md).
