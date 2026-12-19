# Architecture Overview

## Request lifecycle

1. Arrival → cache-aware routing selects a device.
2. Prefix cache matches hit tokens; only the unmatched suffix is prefilled.
3. SpecPrefill classifies layer groups into run/defer/skip.
4. Layered prefill pipelines layer groups and chunks with compute/comm overlap.
5. First token = TTFT + sampling overhead; prefix results are inserted back into the cache.
6. PD disaggregation migrates KV to the decode pool; continuous batching decodes.
7. Accounting records TTFT, TPOT, completion time, bytes moved and a timeline.

## Configuration

Every technique is a switch on `SchedulerConfig`. The all-off configuration is the baseline on the same code path, which makes per-feature ablation a matter of flipping fields.
