# Models

A nightly run sends the same requests to one serving engine twice: once with TileOPs'
model and once with the engine's own. These pages report what it measured.

<!-- serving-summary -->

The operator pages measure one op against the fastest other implementation of the same op.
A model's request time covers scheduling, sampling and the engine's own work as well as
the kernels, so the two sets of numbers are not comparable.

Each model's page below carries the run in full: the latency of every scenario, the
accuracy checks, and the text the model generated. What a model computes, and how to call
it, are in the [Models Guide](../../models/index.md).
