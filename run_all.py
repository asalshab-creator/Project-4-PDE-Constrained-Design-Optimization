"""Regenerate every result and every number on the website.

    python run_all.py            # full run, ~15 min
    python run_all.py --quick    # skip the optimizations, re-export only
"""
import subprocess, sys, time

steps = [["verify.py"], ["gradcheck.py"], ["optimize.py"], ["export_site.py"]]
if "--quick" in sys.argv:
    steps = [["verify.py"], ["export_site.py"]]

for st in steps:
    t = time.time()
    print(f"==> python {' '.join(st)}", flush=True)
    subprocess.run([sys.executable, *st], check=True)
    print(f"    done in {time.time() - t:.0f} s\n", flush=True)
