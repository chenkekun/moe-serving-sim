# Reproducible Results

All numbers below are produced by the self-contained demo scripts in `demos/` (Python standard library only, no GPU, no weights). Run each script with `python demos/<file>.py`, or run everything with `python verify_all.py`.

## 1. Layered prefill + incremental expert transfer

Script: `demos/demo_prefill_mechanisms.py` — 16 layers, layer group size 4, 512 prompt tokens.

| Configuration | TTFT | Communication |
|---|---:|---:|
| Baseline (monolithic prefill, full expert reload) | 4216.7 ms | 4182 MB |
| Layered prefill + INC-MoE | 400.7 ms | 1416 MB |

Chunked layered prefill keeps the hot expert working set resident, so incremental transfer moves only the delta.

## 2. Compute/communication overlap

Script: `demos/demo_prefill_mechanisms.py` — 256 tokens, chunk size 32.

| Configuration | TTFT |
|---|---:|
| Serialized | 234.2 ms |
| Overlapped | 219.4 ms |

## 3. Speculative sparse prefill

Script: `demos/demo_prefill_mechanisms.py` — 4096-token prompt, chunk size 128.

| Configuration | Layer groups on critical path | TTFT |
|---|---:|---:|
| Full run | 4 / 4 | 560.8 ms |
| SpecPrefill | 2 / 4 | 438.1 ms |

## 4. Radix prefix cache

Script: `demos/demo_prefix_cache.py` — block size 4, 64-token base sequence.

| Check | Result |
|---|---:|
| Empty-tree match | 0 |
| Full-sequence match after insert | 64 |
| Prefix match at 41 tokens (block-aligned) | 40 |
| Fork match (32 shared tokens) | 32 |
| LRU eviction under capacity pressure | 2 evictions, usage within capacity |

## 5. PD disaggregation

Script: `demos/demo_pd_disagg.py` — 4 devices, 8 requests, decode batch size 4.

| Configuration | Wall time |
|---|---:|
| Co-located (monolithic) | 749.0 ms |
| PD disaggregation + continuous batching | 481.4 ms |

## 6. End-to-end scheduler

Script: `demos/demo_scheduler_e2e.py` — 12 requests, 3 heterogeneous devices, all switches on.

| Metric | Value |
|---|---:|
| Mean TTFT | 187.38 ms |
| P90 TTFT | 224.91 ms |
| Wall time | 5098.98 ms |
| Bytes moved | 862.5 MB |
| Cache-hit tokens | 768 |

## 7. Ablation matrix

Script: `demos/demo_ablation.py` — 8 requests, 2 devices, overloaded.

| Configuration | Mean TTFT | P90 TTFT | Wall time | Bytes moved |
|---|---:|---:|---:|---:|
| Baseline (all off) | 7258.6 ms | 11152.7 ms | 12882.9 ms | 15549.0 MB |
| + Layered prefill | 12404.2 ms | 17375.2 ms | 19107.4 ms | 25371.0 MB |
| + Layered + INC | 268.3 ms | 286.6 ms | 2737.3 ms | 1818.0 MB |
| + Layered + INC + overlap | 225.1 ms | 242.5 ms | 2700.8 ms | 1818.0 MB |
| + INC-MoE | 257.7 ms | 275.1 ms | 2733.0 ms | 1827.0 MB |
| + Prefix cache | 7258.6 ms | 11152.7 ms | 12882.9 ms | 15549.0 MB |
| + SpecPrefill | 7258.6 ms | 11152.7 ms | 12882.9 ms | 15549.0 MB |
| + PD disaggregation | 10005.1 ms | 14299.0 ms | 16033.8 ms | 15549.0 MB |
| All on | 198.9 ms | 224.9 ms | 3136.5 ms | 862.5 MB |

INC-MoE alone reduces communication by 88%. The matrix also exposes technique coupling: layered prefill delivers its full benefit when paired with incremental expert transfer (198.9 ms all-on vs. 12404.2 ms for layered prefill alone).

## Environment

Python 3.10–3.12, standard library only. `verify_all.py` asserts every number in this file and exits non-zero on any mismatch.
