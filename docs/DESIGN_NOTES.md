# Design Notes

## What the simulator is for

The simulator makes scheduling claims falsifiable. Each mechanism is a configurable stage with an accounting trace, so a claim can be attributed to a switch instead of to a narrative.

## Why some combinations only pay off together

The ablation matrix shows that layered prefill on its own can be slower than the baseline. That is not a bug: the benefit depends on the matching incremental expert transfer, which changes what moves between devices. Interactions like this are the reason the matrix exists.

## What is not modelled

Kernel-level timings, real network stacks, and numerical effects of quantization are out of scope. The output is a schedule-level model, not a benchmark of real kernels.
