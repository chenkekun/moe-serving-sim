# moe-serving-sim

**A pure-Python simulator for MoE inference serving: prefix-cache-aware routing, layered prefill, incremental expert transfer, speculative sparse prefill, and prefill/decode disaggregation.**

[![verify](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-Research-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

**English** | [简体中文](README.zh-CN.md)

Pure Python 3 standard library — zero external dependencies. Every scheduling claim is *falsifiable*: each technique is a switch in `SchedulerConfig`, and a single test script runs the baseline against every ablation and asserts the numbers.

```bash
python3 tests/test_engine.py
# ... ALL PASS —— 15 assertion groups
```

## Highlights

- **Full request-lifecycle model** — routing → prefix cache → speculative prefill → layered prefill → PD disaggregation → accounting, all instrumented.
- **Six independently switchable techniques** — layered prefill, incremental expert transfer, compute/comm overlap, prefix cache, SpecPrefill, PD disaggregation.
- **Ablation-first design** — every mechanism has a baseline on the same code path; the matrix attributes each gain to its switch.
- **Zero dependencies** — standard library only; runs anywhere Python 3.10+ runs.
- **CI-enforced numbers** — the test script asserts every published measurement.

## What is simulated

The engine walks a request through its full lifecycle, with every stage instrumented (TTFT / TPOT / bytes moved / cache hits / timeline):

| Module | File | What it models |
|---|---|---|
| Device & lanes | `engine/device.py` | per-device compute/memory/network/disk bandwidth, dual-channel resource occupancy, LRU expert residency |
| Prefix cache | `engine/prefix_cache.py` | radix-tree KV prefix cache, block-aligned match, leaf-LRU eviction, cache-aware routing score |
| Layered prefill | `engine/layered_prefill.py` | layer-group × chunk two-dimensional pipeline, compute/comm overlap, cross-device layer pipeline |
| Incremental expert comm | `engine/inc_moe.py` | delta-only expert transfer vs. full reload; relay cost comparison |
| Speculative prefill | `engine/spec_prefill.py` | U-shaped layer-group importance score, run/defer/skip classification |
| PD disaggregation | `engine/pd_disagg.py` | separate prefill/decode pools, KV migration, continuous batching |
| Remote KV | `engine/remote_kv.py` | optional node-shared prefix KV over HTTP with fetch-through (default off) |
| Resource probe | `engine/resource_probe.py` | adaptive cache budget from measured available resources |
| Scheduler | `engine/scheduler.py` | ties the modules together; `SchedulerConfig` switches each technique for ablation |

## Measured properties (from `tests/test_engine.py`)

The test script asserts every number below, so a regression fails the run rather than silently drifting:

- **Layered prefill + incremental expert transfer** beats the baseline: TTFT `4216.7 → 400.7 ms`, communication `4182 → 1416 MB` (single-module ablation: INC-MoE alone cuts communication by **−88%**).
- **Compute/comm overlap** cuts TTFT `234.2 → 219.4 ms`.
- **SpecPrefill** removes 2 of 4 layer groups from the critical path, TTFT `560.8 → 438.1 ms`.
- **PD disaggregation** beats co-located serving: wall time `749.0 → 481.4 ms`, with bounded intra-batch TPOT growth (`max batch = 4`).
- **Prefix cache**: cold start `4368.1 ms` → cache hit `1947.4 ms`, `512` shared tokens hit.
- **End-to-end (12 requests, 3 devices, all switches on)**: mean TTFT `187.38 ms`, P90 `224.91 ms`, `862.5 MB` moved, `768` cache-hit tokens.
- **Ablation matrix (8 requests × 2 devices, overloaded)**: baseline mean TTFT `7258.6 ms` → all-on `198.9 ms`; the matrix also surfaces the interaction between techniques — layered prefill delivers its full benefit when paired with incremental expert transfer (`198.9 ms` all-on vs. `12404.2 ms` for layered prefill alone), which is exactly the kind of coupling a simulator is built to expose.

## Model

`ModelConfig` defaults to a sparse MoE: 32 layers, layer group size 8, 1024 fine-grained experts, top-k 3, shared expert, configurable per-token KV bytes. `DeviceConfig` models heterogeneous nodes (different FLOPs, memory bandwidth, network bandwidth, expert cache capacity). All parameters are plain dataclasses — construct them directly in tests or load them from your own config.

## Quick start

```python
from engine.config import DeviceConfig, ModelConfig, SchedulerConfig
from engine.scheduler import Request, Scheduler

sched = Scheduler(
    devices=[DeviceConfig(name="gpu-0"), DeviceConfig(name="gpu-1")],
    model=ModelConfig(),
    sched=SchedulerConfig(use_layered_prefill=True, use_inc_moe=True,
                          use_prefix_cache=True, use_pd_disagg=True),
)
report = sched.run_workload([Request(prompt_tokens=list(range(512)), gen_tokens=32)])
print(report.pretty())
```

## Status

A self-contained reference implementation of the serving scheduler. It models the serving mechanics and validates scheduling decisions numerically; `use_remote_kv` is an integration hook for a node-shared KV service and is off by default.

## Citation

```bibtex
@software{chen2026moeservingsim,
  author  = {Chen, Kekun},
  title   = {moe-serving-sim: A Pure-Python Simulator for MoE Inference Serving},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/chenkekun/moe-serving-sim}
}
```

## License

Released under the Chen Kekun Research License — free for research, evaluation and learning; commercial use and redistribution require permission. See [LICENSE](LICENSE).
