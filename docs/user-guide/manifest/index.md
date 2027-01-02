# Reading and writing the manifest

The manifest describes the external contract of every public op in TileOPs. It consists of the YAML files under [`src/tileops/manifest/spec/`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/manifest/spec). Each op has one entry in the manifest, and that entry is called the op's **spec**. The op's implementation follows the spec, and the validator checks in CI that the implementation agrees with the spec. When the two disagree, the implementation is what changes.

Once the developer has written the spec for an op, the system generates the following from it:

- the construction and call checks, output shape inference, and dtype checks;
- the calls and inputs used by the manifest tests and the benchmarks;
- the FLOPs and byte count of each call;
- the content of the docs site that is taken from the spec, such as the support matrix.

The developer writes:

- the kernel;
- the op class, including `__init__`, `forward` and the docstring;
- the numerical reference and the correctness tests;
- the comparison baselines for the benchmark.

The first three sections of this page describe, in order, the components of the system, how one call executes, and the full workflow for adding an op.

## 1. System overview {#overview}

The components of TileOPs fall into four layers:

1. Declaration layer: the spec.
1. Implementation layer: the code generated from the spec, and the op and kernel written by the developer.
1. Verification and measurement layer: tests, benchmarks and the validator.
1. Publishing layer: nightly, the roofline tools and the docs site.

In the figure below, purple components are written by the developer, cyan components are provided by the system, and light green components belong to the publishing layer.

<div class="diagram-scroll" markdown>
![Components of TileOPs and how they call each other](img/overview.svg){ style="--drawing-width: 35rem" }
</div>

**Figure 1** The components of TileOPs and how they call each other. Purple is written by the developer, cyan is provided by the system, and green is published.

**Table 1** Parts written by the developer

| No. | Part | Location | Contents |
| --- | --- | --- | --- |
| 1 | spec | `src/tileops/manifest/spec/<family>.yaml` | signature, workload rows, roofline formulas |
| 2 | kernel interface and implementations | the kernel interface and the call spec in `src/tileops/contracts/<family>.py`; the implementations in a kernel package, `targets/nvidia/h200/tileops_nvidia_h200/` for the default one | The kernel interface fixes the type of the call spec and the parameters of `forward`; an implementation is a subclass of `Kernel` that also inherits the corresponding kernel interface. The default `entry_for(call)` constructs the implementation directly from the call spec; it is overridden only when that does not express the construction arguments correctly |
| 3 | Op class | `src/tileops/_ops/`, exported by `tileops.<family>` | an `__init__` that matches `params` and calls `super().__init__(target=target)` once the manifest parameters are assigned, written only when the manifest declares params; `kernel_types` (key to implementation class) and `interfaces` (call site to kernel interface); the computation `forward`, which constructs the call spec and obtains the entry to call through `kernel_for`; a Google-style docstring, from which the docs site generates the API reference |
| 4 | reference implementation | `workloads/` | `ref_program` on the workload class named after the op, or on a parameterized workload class shared by the family, plus the input construction that the workload rows cannot determine |
| 5 | correctness tests | `tests/ops/` | numerical tolerances, and the shapes needed to cover every branch of the kernel |
| 6 | benchmark function | the benchmark file in `benchmarks/ops/` for the module the op belongs to; a new file is added only when no suitable one exists | a test function parameterized with `bench.cases(Op)`, and the choice of implementations to compare against, such as the torch reference implementation and kernels from other libraries; the op also needs its call workload in `workloads/calls/` |

The following are written only when needed:

- when an inline formula cannot express the cost, a roofline `func` in `tileops._perf.formulas`;
- when the op's FLOPs are a matrix-multiply contraction, `contraction_dtype_from`, which prices them on the tensor cores of that dtype: the unit the best implementation uses, independent of the running kernel;
- when one kernel interface has several implementations, a declaration on each implementation of which calls it serves (`refusal`) and which devices it runs on (`devices`, `supported_archs`); when the applicability of implementations overlaps, `preferred_over` declares which one takes precedence, and the fallback implementation declares `general = True`, see [Adding a kernel to an op](../dispatch/writing.md#rule);
- an external backend does not modify the op. It calls `tileops.backend.register_kernel_builder` to register a target's builder for the op, and that target takes over every call of the op. Its `op` argument is the op name in the manifest, see [How a backend joins TileOPs](../dispatch/backends.md#target);
- a composite op declares `delegate_types` on the class, matching the spec's `composition`; it declares `kernel_types` and `interfaces` only when it also runs kernels of its own;
- an op whose spec has no `composition` gets a compile boundary generated when the class is defined; it must pass a cold `fullgraph=True` compile, with a cold-compile test registered in `tests/compile_contract.py`.

**Table 2** Parts provided by the system

| No. | Component | Input | Work done for the developer |
| --- | --- | --- | --- |
| 1 | code generation | signature, `roofline` | construction checks, call checks wrapped around `forward`, `_infer_output_shapes` and `eval_roofline()`; a class without `composition` also gets a compile boundary, that is, a `torch.library` operator and fake/meta functions |
| 2 | Op base class | `kernel_types`, `interfaces`, call spec | at construction, checking that every implementation conforms to its kernel interface; at call time, selecting the implementation and constructing and caching the entry; holding sub-ops (`delegate_for`), target selection and tuning (`request_tune()`) |
| 3 | workload instantiation | workload rows | expanding each row into calls according to `dtype_cases`, and generating input tensors that fit the call, including the values of shapes, dtypes, parameters and metadata |
| 4 | `bench.Runner` | the case and the op | checking every implementation against the reference, timing, taking FLOPs and byte count from `eval_roofline()`, and recording results under the op name; see [Writing benchmarks](../benchmark/writing.md) |
| 5 | manifest tests | all specs | running every call on meta tensors; checking target conformance; checking that the public API agrees with the manifest; checking that the roofline byte count agrees with what the signature derives |
| 6 | validator | all fields | static checks of the signature; for `implemented` ops, checking `__init__`, `forward` and `composition` |
| 7 | nightly | benchmarks | running the benchmarks each night, checking that every call the sweep selects is measured, and recording history by case id |
| 8 | roofline tools | device time, GPU profile | computing SOL efficiency and identifying the bottleneck |
| 9 | docs site | spec, docstring, benchmark and roofline results | generating the API reference, the support matrix and the performance pages |

The calls used by the manifest tests and the benchmarks, including shapes, dtypes and input tensors, are all generated from the workload rows; the benchmark function only decides which implementations to compare against. The correctness tests choose their own shapes that cover every branch of the kernel. When ordinary random tensors do not satisfy the value range of an input, the workload class overrides `gen_inputs()`.

## 2. The execution path of one call {#call-path}

An op call has two phases: construction and call. In the figure below, cyan participants are generated from the signature or provided by the Op base class, and purple participants are written by the developer.

<div class="diagram-scroll" markdown>
![The execution path of one op call](img/call.svg){ style="--drawing-width: 41rem" }
</div>

**Figure 2** The path of one op call, from the constructor to the checked outputs.

- In the construction phase, the generated checks check the parameters against their `type`, and run the checks that can already be evaluated at construction.
- In the call phase, the generated checks first determine the inputs, select the branch and infer the indices, and only then call the implementation written by the developer. After the implementation returns, they check the number, shape, dtype, device and memory layout of the outputs, and verify that `out` and `alias` outputs are the corresponding tensor objects. The implementation therefore does not repeat checks the spec already declares.
- The implementation obtains the entry to call through `kernel_for(interface, call)`, where `call` is a function that returns the call spec; the entry is usually a single kernel. The Op base class looks up each distinct call spec only once. When a call spec first appears, the Op base class selects exactly one of the kernel interface's implementations, whose `entry_for(call)` returns the build identity and the factory. Within one kernel interface, an entry with the same implementation class, build identity and build target is constructed only once. The selection rules are in [Calls and validation § 2](calls.md#selection).
- For an op with a compile boundary, `Op.__call__` calls the generated `_call_boundary`, which runs `forward` inside the node through the operator; for an op without one, `Op.__call__` runs `forward` directly. Either way, the computation is written in `forward`.
- When a target has registered a builder for the op through `register_kernel_builder`, the kernel returned by the target is called after the generated checks, and the op's `forward` does not run.
- If every tensor a call writes (each output and each written input) has no elements, neither the in-tree implementation nor the target runs: new outputs are created on the call device with the checked shapes and dtypes, and `out` and the written inputs are returned unchanged. When the inputs are empty but the outputs are not, the implementation runs as usual.

The details of each check are in [Calls and validation § 1](calls.md#call).

## 3. Workflow for adding an op {#new-op}

The left side of the figure below shows the developer's steps; the right side shows the generation and checks the system runs after each step.

<div class="diagram-scroll" markdown>
![Workflow for adding an op](img/new-op.svg){ style="--drawing-width: 32.5rem" }
</div>

**Figure 3** Adding an op: what the developer writes, what the system generates and checks, and the loop CI puts a failing change through.

1. The spec is committed with `status: spec-only`. At this point the validator runs only static checks and does not require the code to exist.
2. The developer writes the kernel and the op class, and exports the op from the package that holds the implementation (for example `src/tileops/_ops/reduction/__init__.py`) and from the public module `src/tileops/<family>.py`; the `__all__` of both must include it. As soon as the op class exists, the methods generated from the signature are added to it.
3. The developer writes the reference implementation, the correctness tests and the benchmark function, adding them to the family's or module's existing file if there is one. See the design document [Testing](../../design/testing.md).
    - Correctness tests use the `BUILTIN` target by default and take their device from `workloads.device.run_device()`. Device availability is checked with `workloads.device.run_device_available()`, not `torch.cuda.is_available()`.
    - A test that depends on in-tree kernel state is marked `pytest.mark.in_tree_kernels` or passes `target=BUILTIN` explicitly.
    - A test that needs CUDA to run is marked `pytest.mark.cuda_only(<reason>)`, with one reason: `cuda-graph`, `cuda-kernel` or `cuda-reference`. A test whose `sm*` mark already needs CUDA carries no `cuda_only`, and a test in `tests/ops` that needs CUDA only because the in-tree kernels do is marked `in_tree_kernels` alone.
    - Benchmarks also accept `--tileops-target` and `--tileops-device`, and use `BUILTIN` by default. They run on CUDA or on the process's accelerator, timed with CUPTI on CUDA, with hardware traces on an Ascend NPU and with device events elsewhere.
4. After `status` changes to `implemented`, the validator starts checking the code against the spec, and CI runs the manifest tests and the correctness tests on GPU. When a check fails, the implementation is changed, not the spec.
5. After the change is merged into main, nightly runs the benchmarks by case id, the roofline tools compute efficiency, and the docs site is updated accordingly.

## 4. The spec and the implementation {#authority}

The spec is the authority for the op's external contract, and the implementation follows the spec.

- The spec is written from an authoritative reference, such as the PyTorch API the op follows semantically, not reverse-engineered from existing TileOPs code.
- `status` is `implemented` only when the implementation conforms to the spec. When an op that is already `implemented` is found to disagree with its spec, `status` goes back to `spec-only` and the implementation is changed, not the spec.
- The runtime checks are generated from the signature, and implementing an op does not require writing them by hand. When a generated check is wrong, the code generation or the validator is fixed; the op does not work around the check.
- Checks that depend on code are skipped only for `spec-only` ops. There is no per-op switch to turn off a check.

## 5. Contents and scope of the spec {#scope}

The spec describes the op's external contract. Its contents fall into five groups of fields:

**Table 3** The five groups of fields in a spec

| No. | Content | Fields | Described in |
| --- | --- | --- | --- |
| 1 | type signature | `signature` | [Spec fields](writing.md) |
| 2 | side effects | `mutated`, `write_only`, `buffer`, `alias`, `overlaps` on tensors | [Extensions § 6](extensions.md#effects) |
| 3 | test cases | `workloads`, and `values`, `requires` on tensors | [Spec fields § 8](writing.md#workloads), [Extensions § 7](extensions.md#generators) |
| 4 | cost model | `roofline` | [Spec fields § 9](writing.md#roofline) |
| 5 | internal structure of a composite op | `composition` | [Extensions § 10](extensions.md#composition) |

The last four groups all build on the signature:

- side effects are annotated on tensors in the signature;
- workload rows are concrete values of the signature;
- cost formulas use the names in the signature.

The following belong to the implementation, are decided by code, and do not appear in the spec:

- source paths;
- the choice of kernels, and the order in which several kernels are called;
- workspace, tile sizes and autotune configuration.

## 6. File layout {#layout}

- The YAML files are in `src/tileops/manifest/spec/`. Each family has one file `<family>.yaml`; a large family is split into several `<family>_<shard>.yaml` files.
- Each file is a non-empty mapping from op name to spec, and the `family` of every spec in a file equals the family the file name denotes.
- At load time all files are merged into one manifest. A duplicated op name, or a file that does not follow the naming rules above, is an error.
- ADTs shared by several specs are defined in `spec/types.yaml`, see [Extensions § 3](extensions.md#adt).
- The key of a spec is the op's Python class name, and the validator requires `cls.__name__` to equal the key exactly. Keys end in `FwdOp` or `BwdOp`, and words that name a variant go before the direction suffix, for example `GQAPagedFwdOp`.

## 7. Pages of this guide {#pages}

**Table 4** Contents of each page in this guide

| No. | Page | Contents |
| --- | --- | --- |
| 1 | [Concepts](concepts.md) | the concepts used to describe an op's type |
| 2 | [Spec fields](writing.md) | how to write the fields most specs need |
| 3 | [Extensions](extensions.md) | how to write argument types, shapes that vary with parameters, side effects, metadata tensors, tensor sequences and similar cases |
| 4 | [Calls and validation](calls.md) | the signature-based checks at call time, the validator's checks, and forms that are rejected |
| 5 | [Examples](examples.md) | real specs from the manifest |

Reference tables such as the full set of field values, the kind mapping and the expression language are in the design document [Manifest](../../design/manifest.md#reference-tables), and this guide does not repeat them.
