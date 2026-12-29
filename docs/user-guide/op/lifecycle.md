# Construction and calls

This page describes the steps an op instance goes through inside the `Op` base class, from
construction to each call:

- what `Op.__init__` does;
- through which entry point a call reaches the base class;
- the seven steps of a call;
- how the base class selects a target, installs the implementation table and caches kernels;
- what a failed call undoes.

## 1. Construction: `Op.__init__` {#construct}

A subclass's constructor is written one of two ways, by its direct parent class:

- **Inheriting `Op` directly:** assign the manifest parameters to attributes of the same name,
  then call `super().__init__(target=target)`. An op without manifest parameters writes no
  constructor.
- **Through a family base class:** pass arguments by the family base's signature, for example
  `dim` and `keepdim` for a reduction. The family base assigns them and ends by calling
  `Op.__init__`.

Either way, the manifest parameters' values are settled before `Op.__init__` runs.

`Op.__init__` stores `target`, then takes the five steps below in order. Each step has its
reason to be at construction; none of them selects or builds a kernel.

**Table 1** The steps of `Op.__init__`

| No. | Step | Why at construction |
| --- | --- | --- |
| 1 | Load the backend registry | • It must finish before any traced code<br>• An instance's first call may already be inside `torch.compile`, and dynamo cannot trace module imports and registration<br>• By convention, construction happens outside compilation |
| 2 | Check the parameter values against the manifest, and keep the solved values as `_construction_indices` | • Errors in the constructor's arguments are reported at construction<br>• A call reuses the solved values; a plan miss solves them again for the parameters as they are then |
| 3 | Install the implementation table and check the contracts, see [§ 4](#target); this also builds the two entry caches `_entries_by_call` and `_built_entries`, both empty | • The result depends on the op class's `kernel_types` and the registry, and does not change for an instance<br>• It resolves classes only and needs no device |
| 4 | Register the instance as `_instance_identity`, and build `_instance_key` from it; in an op with a compile boundary, the key also encodes the manifest parameters' values | • The compile boundary's custom ops look the instance up by this string key<br>• The key must exist before tracing, as a compile-time constant; no other instance gets it<br>• In an op with a compile boundary, assigning a manifest parameter recomputes it |
| 5 | Build the binding group's `_target_kernels`, the construction group's lock `_building`, and the running group's `_delegates`, `_delegate_stages`, `_effect_branches` and `_plans`, all empty; see [Class structure and instance state § Instance state](structure.md#state) | The base class reads and writes these fields without asking whether they exist |

Selecting an implementation and building a kernel wait until the call, when the tensors'
dtypes, shapes and device are known: with in-tree kernels, `kernel_for` selects the
implementation and gets the entry, see [§ 5](#kernel); with a target, the base class calls the
target's builder to build the kernel, see [§ 4](#target).

**Ordering requirements of construction:**

- **The manifest parameters' final values are settled before `super().__init__` is called.**
  `Op.__init__` checks the values the manifest parameters hold when it is called.
    - For example, the `activation` of `FusedMoEFwdOp` and `FusedMoESharedExpertFwdOp` can be
      decided by the injected `experts`.
    - These two ops settle `activation` from the injected object first, then call
      `super().__init__`.
- **Derived attributes that are not manifest parameters may be assigned after
  `super().__init__`.** For example, a pooling op's kernel size expanded per dimension.
- **A composite op builds its sub-ops through `delegate_for` after `super().__init__`.**

**Construction parameters:** construction takes the manifest parameters, the execution policy
`target`, and the [extra parameters](#extra-params) the class lists. Tuning is not a construction
parameter; it is requested after construction with `request_tune()`. Two kinds of fact the
call's tensors carry are not construction parameters:

1. **The tensors' shapes.** A tensor's dimensions arrive with the call. Taking them again at
   construction would let the instance disagree with the tensors passed.
1. **The input tensors' dtypes.**
    - The base class reads the dtypes from this call's input tensors for the signature check;
      the subclass writes them into the call spec.
    - Which implementation is selected, and whether a built entry is reused, are decided by
      the implementations' selection rules and the identity `entry_for` returns; see
      [§ 5](#kernel).
    - The output dtype is given by the dtype expression in the signature; see
      [Calls and validation § type inference](../manifest/calls.md#inference).

Exceptions and additions:

- **When the manifest declares a dimension or a dtype as a parameter, it is a construction
  parameter.**
    - `GEMMFP8FwdOp` takes the output dtype `out_dtype` at construction.
    - `ProdFwdOp` takes the accumulation `dtype` at construction, overriding the base class's
      `dtype`, which defaults to `None`.
- **Extra parameters:**{ #extra-params } two class attributes list the constructor parameters
  the manifest does not declare. The manifest validator accepts only the listed names; the op
  defines and uses the parameters.
    - `injected_parameters` names implementation objects the caller passes, such as
      `FusedMoEFwdOp`'s `experts`.
    - `launch_parameters` names launch options, which change how kernels launch and not what
      they compute. The one option is `pdl` (programmatic dependent launch), keyword-only and
      `False` by default: the kernel may start before the previous one on the stream ends, and
      lets the next one start early. Results are guaranteed only when the next kernel waits: one
      launched without PDL does, and so does a TileLang kernel built with `T.pdl_sync()`;
      TileLang launches every cluster kernel as PDL, so one built without it does not.

**Construction probes no device:**

- Installing the implementation table resolves classes and reads no device property.
- Call-time tensors arrive after construction, possibly on a device the process has not used
  yet.
- A device that cannot run the op is refused only when a kernel is first selected, built or
  called.

## 2. Call entry points {#entry}

Every eager call that runs an implementation passes through one executor, `Op._execute`:

- it runs the subclass's computation `forward`, the one method every op writes, or the
  target's kernel;
- how the call reaches `_execute` depends on whether the subclass has a compile boundary.

**Table 2** Call entry points

| No. | Entry point | Applies to | How it reaches `_execute` |
| --- | --- | --- | --- |
| 1 | `op(...)` | ops with a compile boundary | `__call__` is the generated `_call_boundary`:<br>• a plain eager call with no execution argument runs `_execute` directly, below the in-place bookkeeping, and bumps the version of each argument it writes<br>• any other call, such as one autograd or another dispatcher mode has to see, reaches `_execute` as the custom op's eager body |
| 2 | `op(...)` | ops without a compile boundary | `__call__` splits the arguments by `forward`'s signature, then calls `_execute` |
| 3 | an eager `op(...)` on meta tensors | ops with a compile boundary | • Does not reach it<br>• The generated fake runs the signature check, keeps the call record, and builds the result from the signature |
| 4 | a traced `op(...)` | ops without a compile boundary | • Does not reach it, and runs no signature check<br>• Places the call by its tensor arguments, rejecting a call no tensor places, and selects a target from that device when the instance has none yet; then calls the target's kernel, or `forward` when no target serves it<br>• A composite's sub-ops' custom ops become nodes of the graph: tracing runs their fakes, and `_execute` is reached when the graph's nodes run |

Notes on Table 2:

- **Which ops have a compile boundary:** at class definition, the base class generates a
  compile boundary for an op class that meets both conditions below; `_CompileBoundary`
  registers the custom ops and their names go into the class attribute `compile_op_names`:
    1. it has a manifest entry;
    1. the entry has no composition, that is, it is not a composite op.
- **This is a requirement, not an option:** every implemented op that meets both
  conditions must support `torch.compile(op, fullgraph=True)`, with no per-op exemption. The
  validator checks every implemented entry: the class's `compile_op_names` is non-empty if
  and only if the entry meets both conditions. The tests further require every such op
  to register a cold `fullgraph=True` compile test as the evidence that it compiles.
- **Choosing between the first two rows:** `__call__` picks row 1 or row 2 of Table 2 by
  whether `compile_op_names` is empty.
- **Details of the compile boundary** (how the custom ops are generated and find the
  instance; the limits on the traced path: with a compile boundary what is traced is the
  generated `_call_boundary`, and for a composite op without one it is `forward`) are in
  [Bringing an op into torch.compile](../../torch-compile.md).
- **One executor:** a call that runs an implementation runs `_execute`, whichever route
  reaches it, so the check, the record and the failure handling exist once.

## 3. The seven steps of a call {#serve}

Where the seven steps sit in time is shown in Figure 1 of
[the index page § The lifecycle of an op](index.md#lifecycle).

**Table 3** The steps of a call

| No. | Step | What happens |
| --- | --- | --- |
| 1 | Begin the call | • Observe the call's specialization and look up its plan in `_plans`<br>• Push the current thread's call stack<br>• Collect the calls sub-ops complete during this call |
| 2 | Check the signature | • On a plan miss: run the checks `_SignaturePlan` generated, and hold what they decide as the plan<br>• On a hit: reuse the plan and what it decided<br>• On every call: check the refinements that read a call-time scalar's value<br>• On every call: raise `CheckError` when a tensor the call writes shares a byte with another call tensor its manifest entry does not list in `overlaps`<br>• On every call of an op constructed with `validate_inputs=True`: check the packed offsets and `in_range` bounds on the CPU |
| 3 | Detect an empty write | When the plan says there is at least one write and every write holds no elements, run no implementation and build the result from the signature |
| 4 | Select the target | Select one when the instance has none yet and this call needs to run an implementation; see [§ 4](#target) |
| 5 | Run | • Run one of the three: the empty-write result, the target's kernel, or `forward`<br>• A call tensor off a 16-byte boundary runs as an aligned copy; a written copy is copied back after step 6 |
| 6 | Check the result | Check the return value with the plan's result check, on every call that runs an implementation: the returned structure, each output's shape, dtype, device and layout, and the identities of `out` and the written inputs |
| 7 | Record | 1. Pop the call stack<br>2. File the sub-ops' records under their stages<br>3. Commit the call's record as `_last_call`<br>4. Report it to the enclosing call |

The plan (the Op plan):

- **What it is keyed by:** the call's specialization, that is, everything the checks read:
  each tensor's layout, dtype, device and presence, whether each call tensor starts on a
  16-byte boundary, the type of each call-time scalar (not its value), the params and the
  execution arguments.
- **What it holds:** the checked call's facts, the effect branch, the result check, whether
  the call writes no element, and the call specs `forward` built
  (see [§ 5](#kernel)); it holds no tensor of any call.
- **How long it lives:** `_plans` holds up to 256 plans, oldest out first; an evicted
  specialization is checked again on its next call.
- **What is not reused:** the version bumps, the sub-op collection and the record run on
  every call, and the result check on every call that runs an implementation.

The signature check and dtypes:

- The signature check decides whether the call satisfies the manifest, dtypes included.
- The dtypes of call-time input tensors are decided by the call, so construction has nothing
  to compare them with; the signature check also uses what construction settles, such as
  a dtype parameter's value.
- A call that passes the check may still be refused when its kernel is selected, for example
  when no implementation supports the dtype; see
  [How an op selects a kernel § How a call finds its kernel](../dispatch/index.md#call-path).

## 4. Targets and the implementation table {#target}

A backend takes over a whole op through a target; how to use it is in
[How a backend joins TileOPs](../dispatch/backends.md#choose). This section describes how the
base class handles it: the target is selected in step 4 of a call, and unchanged after that.

### Selecting the target {#select-target}

The first call that needs to run an implementation selects the target in this order:

1. the `target` passed at construction;
1. when that is `None`, the process default target (set by `set_default_target`);
1. when that is still `None`, detection from the call's device.

Once selected:

- **No backend claims the device:** the in-tree kernels run, and `serving_target` is
  `BUILTIN`.
- **A backend claims it:** the kernel built by the builder this target registered for the op
  runs, and the subclass's `forward` does not.
    - The base class calls the builder with arguments in `signature.inputs` order: a
      `TensorSpec` for a tensor, a tuple of them for a tensor sequence, the Python type for a
      call-time scalar, and `None` for an optional input that is not passed.
    - The manifest parameters on the instance are passed by keyword; see
      [How a backend joins TileOPs § Replace a whole op](../dispatch/backends.md#target).
- **The selected target registered no builder for the op:**
    - an op that declares kernels of its own raises `OpNotServedError` and does not fall
      back to the in-tree implementation;
    - a composite op that declares no kernel runs its own composition.
- `serving_target` is the target's name when its builder serves the op, `BUILTIN` when the
  in-tree implementation or a composite's own composition runs, and `None` before a target
  is selected.

The call's device is settled by the signature check: the device of the call-time tensors that
do not declare `device: cpu`. A call with no such tensor is rejected
([Calls and validation § Call device](../manifest/calls.md#device)).

The cache of kernels a target builds:

- the key is the call's device, the description of each input as the builder receives it, the
  manifest parameters and the builder;
- an optional input that is not passed holds its own slot;
- output buffers are not part of the key.

Before a target is called, the generated checks have run, and the base class guarantees five
things:

1. every tensor is on the call's device, except tensors declaring `device: cpu`;
1. every input this call does not write is contiguous, and a written input is contiguous when
   it declares `contiguous: true`;
1. the call, including the output buffers the caller provides, satisfies the signature;
1. every call tensor starts on a 16-byte boundary;
1. a tensor the call writes shares no byte with another call tensor, except the inputs its
   manifest entry lists in `overlaps`.

### Installing the implementation table {#install}

The implementation table `_installed_kernel_types` records the implementation class of each
key. `Op.__init__`, in order:

1. merges `kernel_types` with the kernel types backends registered for this op; keys must not
   repeat;
1. checks that the implementations follow their kernel interfaces' contracts, raising
   `TypeError` or `ValueError` at construction otherwise:
    - each inherits both `Kernel` and the kernel interface of its key;
    - `entry_for` is a classmethod;
    - an implementation that declares `supported_archs` names exactly one device type in
      `devices`;
    - `forward` takes the interface's arguments;
    - every key belongs to some interface;
    - each interface has at most one `general` implementation;
    - `preferred_over` names only other implementations of the same interface, and the
      `general` implementation declares none;
    - `preferred_over` forms no cycle.

A composite op that declares no kernel of its own has an empty implementation table; its
sub-ops each install their own.

## 5. Kernel cache {#kernel}

This section distinguishes three words:

- **A kernel type** is a subclass of `Kernel`, the "implementation" of
  [How an op selects a kernel § Terms](../dispatch/index.md#terms). It declares which devices
  it runs on, which calls it applies to, and how it is built.
- **An entry** is the object a kernel type's `entry_for` builds for a call. `kernel_for`
  returns it, and the subclass calls it to compute.
- **A kernel** is a callable object: a `Kernel` instance in an entry, of which an entry holds
  one or more, or the callable a target's builder returns. A `Kernel` instance holding a
  TileLang program may build the program only at its first launch.

One kernel type builds several entries, one per identity. Taking `RMSNormOnChipKernel` as the
example:

**Table 4** Kernel type and entry

| No. | | Kernel type | Entry |
| --- | --- | --- | --- |
| 1 | Example | the class `RMSNormOnChipKernel` | an object built for `n=4096`, fp16 and other arguments |
| 2 | Exists from | module import | built when the first call that needs it arrives |
| 3 | Carries | its availability and applicability declarations (`supported_archs`, `refusal`, `preferred_over`) and `entry_for` | its construction arguments (settled by the identity) and one or more kernels |
| 4 | How many | one per key | under each interface, at most one per `(kernel type, identity, build target)`, for example one for `n=4096`, fp16 and another for `n=8192`, bf16 |
| 5 | Kept in | `kernel_types`, `_installed_kernel_types` | `_built_entries` |
| 6 | Used for | the base class selects this call's implementation from it | the subclass calls it: `entry(x, weight)` |

`register_kernel_builder` registers a builder that builds the target's kernel directly,
without selecting among kernel types; see [§ 4](#target).

A subclass gets a kernel through `self.kernel_for(interface, call)`, where `call` is a
function of no argument that returns the call spec:

- how to write the arguments is in
  [Adding a new op § kernel_for](../../new-op.md#kernel-selection);
- kernel interfaces, implementations, call specs and entries are defined in
  [How an op selects a kernel § Terms](../dispatch/index.md#terms).

`kernel_for` takes these steps in order:

1. **Confirm the interface.**
    - When `interface` is not in `interfaces`, it raises `OpNotAvailableError`.
    - When `call` is not callable, it raises `TypeError`.
1. **Reuse the plan's request.**
    - Inside a call with a plan, the plan holds each request `forward` made, in request
      order, matched by interface and by the code of `call`.
    - `call` runs only when the plan lacks the request, that is, on the specialization's
      first call; a request that already resolved to an entry returns that entry.
    - `call` runs on every request when an argument holds a scalar, and outside a call, such as
      in a traced `forward`.
1. **Look up by call.**
    - When the call spec gives no device and the process has an accelerator, the base class
      fills in the accelerator's current device, so the cache key names a device.
    - `_entries_by_call` is keyed by `(interface, call spec)`.
    - Equal call specs describe the same call: a hit is one lookup and reads no device
      property.
1. **Check the call spec.** On a miss, it raises `TypeError` unless all of these hold:
    - the call spec is the type the interface's `request` declares;
    - every field can key a cache;
    - it states no device facts of its own.
1. **Look up by build.**
    - Dispatch selects one implementation; see
      [How an op selects a kernel § How a call finds its kernel](../dispatch/index.md#call-path).
      `key_for(interface, call)` returns the key this step selects.
    - The implementation's `entry_for(call)` gives the identity and the builder.
    - `_built_entries` is split by interface and keyed by
      `(implementation class, identity, build target)` within each. The build target is the
      device type and the device facts a build compiles for.
    - Calls with the same identity on the same build target share one entry; a new identity
      or build target builds a new entry and keeps it.
    - Building the entry and handling a tuning request both run with the call spec's device
      made current through `torch.accelerator`; a device that is not of the process's
      accelerator type is left alone.

Further notes:

- **Dtypes and entries:** call specs with different dtypes are dispatched separately; whether
  a built entry is reused is decided by the identity the selected implementation's
  `entry_for` returns and by the build target.
- **Only the implementation knows the identity:** a subclass defines no identity and keeps no
  cache of its own.
- **Only the base class holds entries:** in `forward`, a subclass receives the entry
  `kernel_for` returns in a local variable and does not store it on the instance; the next
  call gets it through `kernel_for` again, which returns the entry the plan holds.
- **Reading the call spec in `forward`:** a `forward` that needs the spec's facts itself,
  such as a buffer size, gets the spec with `call_spec(interface, call)`, which the plan
  holds the same way, then passes `lambda: spec` to `kernel_for`.

## 6. Failure and undo {#failure}

When a call raises an `Exception`:

- the call stack is popped;
- this call does not become `last_call`, and the previous record stays.

If the target was selected in this call's step 4:

- `_reset_binding` resets the binding group to the initial values `Op.__init__` gave it;
- the kernels this call built are dropped with it;
- the same is done to every held sub-op, recursively.

After that, the binding group is back to having no target selected; the records of completed
calls and the held sub-ops are kept. The next call selects the target again.

**Table 5** Instance state after a failure

| No. | Case | Target | Built kernels | `last_call` |
| --- | --- | --- | --- | --- |
| 1 | the target was selected in this call | undone | dropped | unchanged |
| 2 | the target was selected in an earlier call | kept | kept | unchanged |

In addition:

- what has already been written into tensors is not undone;
- exceptions that do not inherit `Exception`, such as `KeyboardInterrupt`, skip this handling.
