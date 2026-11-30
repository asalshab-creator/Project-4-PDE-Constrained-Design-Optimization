"""
V6: adjoint gradients vs central differences, plus a Taylor test (step sweep)
and a timing comparison against a finite-difference Jacobian.

Writes results/gradcheck.json and assets/fig/v6_taylor.png
"""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bridge import Bridge

os.makedirs("results", exist_ok=True)
os.makedirs("assets/fig", exist_ok=True)

b = Bridge()
rng = np.random.default_rng(7)

# a perturbed, non-symmetric design so that no gradient term vanishes by luck
d = b.initial_design(r=0.06, H=2.4, c=0.2)
d[:b.nm] *= rng.uniform(0.75, 1.35, b.nm)

NAMES = {"mass": "mass", "stress": "R2 fatigue (KS)", "defl": "R3 deflection (KS)",
         "freq": "R4 frequency (KS)", "buck": "R5 buckling (KS)"}


def val(o, k):
    return o["mass_total"] if k == "mass" else o["g_" + k]


def grad(o, k):
    return o["dmass"] if k == "mass" else o["dg_" + k]


o0 = b.analyse(d)
table, sweep = [], {}
steps = np.logspace(-1, -9, 17)

for kind in ("size", "shape"):
    for trial in range(3):
        v = np.zeros(b.n_design)
        if kind == "size":
            v[:b.nm] = rng.normal(size=b.nm) * 0.01      # ~1 cm scale per radius
        else:
            v[b.nm:] = rng.normal(size=2) * 0.5          # ~0.5 m scale
        ad = {k: grad(o0, k) @ v for k in NAMES}
        errs = {k: [] for k in NAMES}
        for h in steps:
            op = b.analyse(d + h * v, grads=False)
            om = b.analyse(d - h * v, grads=False)
            for k in NAMES:
                fd = (val(op, k) - val(om, k)) / (2 * h)
                errs[k].append(abs(fd - ad[k]) / max(abs(ad[k]), 1e-30))
        best = {k: float(min(errs[k])) for k in NAMES}
        h3 = int(np.argmin(abs(steps - 1e-4)))
        for k in NAMES:
            op = b.analyse(d + 1e-4 * v, grads=False)
            om = b.analyse(d - 1e-4 * v, grads=False)
            fd = (val(op, k) - val(om, k)) / 2e-4
            table.append({"response": NAMES[k], "variables": kind, "direction": trial + 1,
                          "adjoint": float(ad[k]), "central_fd": float(fd),
                          "rel_err": float(abs(fd - ad[k]) / abs(ad[k]))})
        if trial == 0:
            sweep[kind] = {k: [float(e) for e in errs[k]] for k in NAMES}

# Taylor-test plot
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
cols = {"mass": "#7f7f7f", "stress": "#1f4e79", "defl": "#2e86c1",
        "freq": "#b9770e", "buck": "#943126"}
for ax, kind in zip(axs, ("size", "shape")):
    for k in NAMES:
        ax.loglog(steps, sweep[kind][k], "o-", ms=3, lw=1.2, color=cols[k], label=NAMES[k])
    ref = steps**2
    ax.loglog(steps, ref / ref[0] * 1e-2, "k--", lw=0.8, label=r"$\propto \epsilon^2$")
    ax.set_xlabel(r"step $\epsilon$")
    ax.set_title(f"{kind} direction", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.invert_xaxis()
    ax.set_ylim(1e-14, 1)
axs[0].set_ylabel("|central FD - adjoint| / |adjoint|")
axs[1].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig("assets/fig/v6_taylor.png", dpi=150); plt.close(fig)

# timing: one analysis, the adjoint gradients, and an FD Jacobian
for _ in range(2):
    b.analyse(d)                           # warm up jit
t0 = time.perf_counter()
for _ in range(10):
    b.analyse(d, grads=False)
t_an = (time.perf_counter() - t0) / 10
t0 = time.perf_counter()
for _ in range(10):
    b.analyse(d, grads=True)
t_adj = (time.perf_counter() - t0) / 10
n = b.n_design
timing = {"n_design": n, "t_analysis": t_an, "t_analysis_plus_adjoint": t_adj,
          "t_forward_fd": (n + 1) * t_an, "t_central_fd": 2 * n * t_an}

json.dump({"table": table, "steps": steps.tolist(), "sweep": sweep, "timing": timing},
          open("results/gradcheck.json", "w"), indent=1)
print(json.dumps(timing, indent=1))
print("worst rel err at h=1e-4:", max(t["rel_err"] for t in table))
