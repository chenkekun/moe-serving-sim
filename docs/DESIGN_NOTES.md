# Design Notes

## What the simulator is for

The simulator makes scheduling claims falsifiable. Each mechanism is a configurable stage with an accounting trace, so a claim can be attributed to a switch instead of to a narrative.

## Technique coupling

The ablation matrix surfaces interactions between techniques: layered prefill reaches its full benefit when paired with incremental expert transfer, which changes what moves between devices. Exposing coupling like this is exactly what the matrix is built for.

## Model scope

The simulator models schedule-level behaviour with explicit cost accounting, keeping every technique independently switchable for attribution.
