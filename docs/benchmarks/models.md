# Models

How the published models compare against the engine's own, measured by the nightly serving
run. The numbers on this page are the latest run that passed; each model's page carries the
same run in full, with its latency, its accuracy checks and the text it generated.

<!-- serving-summary -->

The operator pages measure one op against the fastest other implementation of the same op.
This page measures a whole model against a whole engine, so the two are not comparable: a
model's request time covers scheduling, sampling and the engine's own work as well as the
kernels.
