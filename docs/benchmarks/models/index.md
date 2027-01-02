# Models

A nightly run sends the same requests to one serving engine twice: once with TileOPs'
model and once with the engine's own implementation of the same checkpoint.

<!-- serving-summary -->

An operator page measures one op against the fastest other implementation of it. A
model's request time covers scheduling, sampling and the engine's own work as well as
the kernels, so the two sets of numbers are not comparable.

What a model computes, and how to call it, are in the
[Models Guide](../../models/index.md).
