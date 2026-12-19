# Testing

```bash
python3 tests/test_engine.py
```

The script runs four sections — component-level checks, mechanism-level assertions, an end-to-end workload, and an ablation matrix — and exits non-zero on any failed assertion.

CI runs the same command on Python 3.10 and 3.12.
