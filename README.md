# moe-serving-sim

> **Research preview.** This repository documents ideas and reference mechanisms for study and review. It is not a drop-in library: integration code, datasets, trained weights and deployment tooling are out of scope. See [NOTICE.md](NOTICE.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

**A pure-Python simulator for MoE inference serving: prefix-cache-aware routing, layered prefill, incremental expert transfer, speculative sparse prefill, and prefill/decode disaggregation.**

No GPU, no weights, no dependencies — just the Python 3 standard library. The point is to make every scheduling claim *falsifiable*: each technique is a switch in `SchedulerConfig`, and a single test script runs the baseline against every ablation and asserts the numbers.

[![verify](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/moe-serving-sim/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-MIT-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

**English** | [简体中文](README.zh-CN.md)

```bash
python3 tests/test_engine.py
# ... ALL PASS —— 15 assertion groups
```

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
- **Ablation matrix (8 requests × 2 devices, overloaded)**: baseline mean TTFT `7258.6 ms` → all-on `198.9 ms`; the matrix also shows that layered prefill *without* the matching incremental-MoE pair is slower than baseline (`12404.2 ms`) — the two techniques are only beneficial together, which is the kind of interaction a simulator is for.

## Model

`ModelConfig` defaults to a sparse MoE: 32 layers, layer group size 8, 1024 fine-grained experts, top-k 3, shared expert, configurable per-token KV bytes. `DeviceConfig` models heterogeneous nodes (different FLOPs, memory bandwidth, network bandwidth, expert cache capacity). All parameters are plain dataclasses — construct them directly in tests or load them from your own config.

## Status

Research/simulation code. It models the serving mechanics and validates scheduling decisions numerically; it does not execute real weights or benchmark real kernels. `use_remote_kv` is an integration hook for a node-shared KV service and is off by default.

## License

MIT

[![last commit](https://img.shields.io/github/last-commit/chenkekun/moe-serving-sim?style=flat-square)](https://github.com/chenkekun/moe-serving-sim/commits/main)
