# Design

Architecture and design documentation for TileOPs internals. The pages
below mirror `docs/design/` in the [`tile-ai/TileOPs`](https://github.com/tile-ai/TileOPs)
repository — the source of truth — pulled in at site build time.

## System structure

- [Layer Boundaries](layer-boundaries.md)
  What each layer owns and depends on, and the interfaces layers compose through.

## The spec

- [Op Manifest](manifest.md)
  The `src/tileops/manifest/` package as the source of truth for op interfaces.

## Building an op

- [Op Interface Design](ops-design.md)
  What an op is, how a call finds its kernel, what a call guarantees, and how an op compiles.
- [Slot Rules](op-slot-rules.md)
  How to write an op: the rule for each part of an op file, when ops share a base,
  and how ops and kernels are named.

## Acceptance

- [Testing & Benchmarking](testing.md)
  How tests and benchmarks verify an op, and the reporting rules.
- [Roofline](roofline.md)
  How a kernel is judged against the hardware limit: what the metric means, how an op
  states its cost, and what a reader of that cost may assume.
