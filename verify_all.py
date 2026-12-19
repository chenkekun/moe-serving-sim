#!/usr/bin/env python3
"""Run every demo, parse its output, and assert the numbers published in RESULTS.md.

This is the CI entry point and the single-command check for a reader who wants to
know whether the README is telling the truth. Exit code is non-zero on any
mismatch, so a broken claim fails the build rather than quietly ageing.

Run: python verify_all.py
Deps: standard library only
"""
import re
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
FAILURES = []


def run(script):
    p = subprocess.run([sys.executable, script], cwd=HERE,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def check(name, ok, detail):
    print(f"[{name}] {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        FAILURES.append(name)


def num(pattern, text, group=1):
    m = re.search(pattern, text)
    return float(m.group(group)) if m else None


# ---------------------------------------------------- 1: prefill mechanisms
rc, out = run("demos/demo_prefill_mechanisms.py")
base_ttft = num(r"layered\+inc: TTFT ([\d.]+) ->", out)
new_ttft = num(r"layered\+inc: TTFT [\d.]+ -> ([\d.]+)", out)
base_mb = num(r"comm ([\d.]+) ->", out)
new_mb = num(r"comm [\d.]+ -> ([\d.]+)", out)
ok = (rc == 0 and base_ttft is not None and new_ttft is not None
      and abs(base_ttft - 4216.7) < 0.1 and abs(new_ttft - 400.7) < 0.1
      and abs(base_mb - 4182) < 1 and abs(new_mb - 1416) < 1)
check("1/5 layered prefill + INC-MoE", ok,
      f"TTFT {base_ttft} -> {new_ttft} ms, comm {base_mb} -> {new_mb} MB" if ok else out[:300])

# ---------------------------------------------------- 2: overlap + spec prefill
ovl = num(r"overlap: TTFT [\d.]+ -> ([\d.]+)", out)
spec = num(r"specprefill: (\d+)/", out)
spec_ttft = num(r"specprefill: [^T]*TTFT [\d.]+ -> ([\d.]+)", out)
ok = (rc == 0 and ovl is not None and abs(ovl - 219.4) < 0.1
      and spec is not None and spec == 2 and spec_ttft is not None
      and abs(spec_ttft - 438.1) < 0.1)
check("2/5 overlap + SpecPrefill", ok,
      f"overlap TTFT -> {ovl} ms, SpecPrefill cuts {spec}/4 layer groups, TTFT -> {spec_ttft} ms"
      if ok else out[:300])

# ---------------------------------------------------- 3: prefix cache
rc, out = run("demos/demo_prefix_cache.py")
empty = num(r"empty tree match=(\d+)", out)
hit = num(r"after insert match=(\d+)", out)
trunc = num(r"truncated=(\d+)", out)
fork = num(r"fork match=(\d+)", out)
evicted = num(r"evicted=(\d+)", out)
ok = (rc == 0 and empty == 0 and hit == 64 and trunc == 40 and fork == 32
      and evicted is not None and evicted > 0)
check("3/5 radix prefix cache", ok,
      f"empty={empty}, hit={hit}, truncated={trunc}, fork={fork}, evicted={evicted}"
      if ok else out[:300])

# ---------------------------------------------------- 4: PD disaggregation
rc, out = run("demos/demo_pd_disagg.py")
mono = num(r"mono wall=([\d.]+)ms", out)
pdw = num(r"pd wall=([\d.]+)ms", out)
ok = (rc == 0 and mono is not None and pdw is not None
      and abs(mono - 749.0) < 0.1 and abs(pdw - 481.4) < 0.1 and pdw < mono)
check("4/5 PD disaggregation", ok,
      f"wall {mono} -> {pdw} ms" if ok else out[:300])

# ---------------------------------------------------- 5: end-to-end + ablation
rc, out = run("demos/demo_scheduler_e2e.py")
ttft = num(r"mean_ttft=([\d.]+)ms", out)
p90 = num(r"p90=([\d.]+)ms", out)
hit_tok = num(r"hit=(\d+)tok", out)
ok = (rc == 0 and ttft is not None and abs(ttft - 187.38) < 0.01
      and p90 is not None and abs(p90 - 224.91) < 0.01 and hit_tok == 768)
check("5/5 end-to-end scheduler", ok,
      f"mean TTFT {ttft} ms, P90 {p90} ms, cache-hit {hit_tok} tokens"
      if ok else out[:300])

rc2, out2 = run("demos/demo_ablation.py")
red = num(r"INC comm reduction: (\d+)%", out2)
all_on = "all-on faster: True" in out2
ok2 = rc2 == 0 and red == 88 and all_on
check("5/5 ablation matrix", ok2,
      f"INC-MoE communication -{red}%, all-on beats baseline" if ok2 else out2[:300])

print()
if FAILURES:
    print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
    sys.exit(1)
print("5/5 passed")
