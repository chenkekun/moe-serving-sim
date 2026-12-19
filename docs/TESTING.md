# Testing

```bash
python verify_all.py
```

`verify_all.py` runs all five demos, parses their output, asserts every number against [RESULTS.md](../RESULTS.md), and exits non-zero on any mismatch.

## Individual demos

```bash
python demos/demo_prefill_mechanisms.py
python demos/demo_prefix_cache.py
python demos/demo_pd_disagg.py
python demos/demo_scheduler_e2e.py
python demos/demo_ablation.py
```

CI runs `verify_all.py` on Python 3.10 and 3.12.
