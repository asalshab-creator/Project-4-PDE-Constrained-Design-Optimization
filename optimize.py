"""
Minimum-mass design of the footbridge with SLSQP (scipy).

Runs:
  main          all requirements R1-R6, from the starting design (r=50 mm, H=2 m)
  no_R5         same without the buckling requirement (nonlinear component off)
  no_R6         same without the slenderness requirement
  R6_210        slenderness limit relaxed to 210 (checks the multiplier estimate)
  start_A/B/C   three more starting points (local-optimum spread)
plus the lightest *uniform* design (all tubes equal) found by a scan.

Writes results/opt_<name>.json and results/uniform.json
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize, nnls

import src.bridge as B
from src.bridge import Bridge

os.makedirs("results", exist_ok=True)
b = Bridge()
NM = b.nm
LB = np.r_[np.full(NM, B.R_MIN), 1.0, 0.0]
UB = np.r_[np.full(NM, B.R_MAX), 4.0, 1.5]


class Problem:
    def __init__(self, d0, use_R5=True, use_R6=True, slend_lim=200.0, alpha_lim=3.0):
        # scale x = d / s. The camber starts at 0, so it gets a 1 m scale
        # instead of its starting value (otherwise it can never move).
        self.dstart = d0.copy()
        self.d0 = np.where(np.abs(d0) > 1e-12, d0, 1.0)
        self.use_R5, self.use_R6 = use_R5, use_R6
        self.slend_scale = 200.0 / slend_lim
        self.alpha_lim = alpha_lim
        self.m0 = b.analyse(d0, grads=False, buckling=False)["mass_total"]
        self._x, self._o = None, None
        self.hist = []

    def ev(self, x):
        if self._x is None or not np.array_equal(x, self._x):
            b.alpha_lim = self.alpha_lim
            self._o = b.analyse(x * self.d0, grads=True, buckling=self.use_R5)
            self._x = x.copy()
        return self._o

    def f(self, x):
        return self.ev(x)["mass_total"] / self.m0

    def df(self, x):
        return self.ev(x)["dmass"] * self.d0 / self.m0

    def keys(self):
        k = ["stress", "defl", "freq"] + (["buck"] if self.use_R5 else [])
        return k

    def g(self, x):          # scipy wants c(x) >= 0
        o = self.ev(x)
        c = [-o["g_" + k] for k in self.keys()]
        if self.use_R6:
            s = (o["g_slender"] + 1.0) * self.slend_scale - 1.0
            c = np.r_[c, -s]
        return np.array(c)

    def dg(self, x):
        o = self.ev(x)
        J = [-o["dg_" + k] for k in self.keys()]
        if self.use_R6:
            J = np.vstack([J, -o["dg_slender"] * self.slend_scale])
        return np.array(J) * self.d0[None, :]

    def callback(self, x):
        o = self.ev(x)
        self.hist.append({"mass_total": o["mass_total"],
                          "g": {k: float(o["g_" + k]) for k in self.keys()},
                          "slender_max": float(o["slender"].max()),
                          "H": float(x[NM] * self.d0[NM]), "c": float(x[NM + 1] * self.d0[NM + 1]),
                          "d": (x * self.d0).tolist()})


def kkt(prob, x, tol=2e-4):
    """Recover multipliers from grad f + sum mu_i grad g_i = 0 over the active set."""
    gi = -prob.g(x)                      # g <= 0 convention
    Ji = -prob.dg(x)
    names = prob.keys() + ([f"R6 member {m}" for m in range(NM)] if prob.use_R6 else [])
    act = np.where(gi > -tol)[0]
    cols, labels = [Ji[i] for i in act], [names[i] for i in act]
    lo, hi = LB / prob.d0, UB / prob.d0
    for j in range(len(x)):              # active bounds behave like constraints
        if x[j] <= lo[j] * (1 + 1e-6):
            e = np.zeros(len(x)); e[j] = -1; cols.append(e); labels.append(f"lower bound {j}")
        elif x[j] >= hi[j] * (1 - 1e-6):
            e = np.zeros(len(x)); e[j] = 1; cols.append(e); labels.append(f"upper bound {j}")
    A = np.array(cols).T
    mu, res = nnls(A, -prob.df(x))
    return {"labels": labels, "mu": mu.tolist(), "residual": float(res),
            "grad_norm": float(np.linalg.norm(prob.df(x))),
            "g_active": [float(gi[i]) for i in act]}


def run(name, d0, **kw):
    prob = Problem(d0, **kw)
    x0 = d0 / prob.d0
    t0 = time.time()
    res = minimize(prob.f, x0, jac=prob.df, method="SLSQP",
                   bounds=list(zip(LB / prob.d0, UB / prob.d0)),
                   constraints=[{"type": "ineq", "fun": prob.g, "jac": prob.dg}],
                   callback=prob.callback,
                   options={"maxiter": 600, "ftol": 1e-10})
    dt = time.time() - t0
    d = res.x * prob.d0
    b.alpha_lim = prob.alpha_lim
    o = b.analyse(d, grads=False, buckling=True)
    b.alpha_lim = B.ALPHA_LIM
    out = {"name": name, "success": bool(res.success), "message": res.message,
           "nit": int(res.nit), "nfev": int(res.nfev), "time_s": dt,
           "d": d.tolist(), "d0": d0.tolist(),
           "mass_total": o["mass_total"], "mass_steel": o["mass_steel"],
           "svm_max": o["svm_max"], "defl_max": o["defl_max"],
           "f1": float(o["freqs"][0]), "alpha_cr": o["alpha_cr"],
           "slender_max": float(o["slender"].max()),
           "g": {k: float(o["g_" + k]) for k in ("stress", "defl", "freq", "buck")},
           "history": prob.hist, "kkt": kkt(prob, res.x),
           "settings": {k: v for k, v in kw.items()}}
    json.dump(out, open(f"results/opt_{name}.json", "w"), indent=1)
    print(f"{name:8s} {res.message[:30]:30s} it={res.nit:3d} {dt:5.0f}s  "
          f"mass={o['mass_total']:7.0f} steel={o['mass_steel']:6.0f} H={d[NM]:.2f} c={d[NM+1]:.2f} "
          f"svm={o['svm_max']/1e6:5.1f} defl={o['defl_max']*1e3:5.1f} f1={o['freqs'][0]:.2f} "
          f"acr={o['alpha_cr']:.2f} L/r={o['slender'].max():.0f}", flush=True)
    return out


def feasible(o, tol=0.0):
    return (o["svm_max"] <= B.SIG_FAT * (1 + tol) and o["defl_max"] <= B.DEFL_LIM
            and o["freqs"][0] >= B.FREQ_LIM and o["alpha_cr"] >= B.ALPHA_LIM
            and o["slender"].max() <= B.SLEND_LIM)


def uniform_scan():
    best = None
    rows = []
    for H in np.arange(1.5, 4.01, 0.25):
        lo, hi = B.R_MIN, B.R_MAX
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            o = b.analyse(b.initial_design(mid, H, 0.0), grads=False)
            lo, hi = (lo, mid) if feasible(o) else (mid, hi)
        o = b.analyse(b.initial_design(hi, H, 0.0), grads=False)
        rows.append({"H": float(H), "r": float(hi), "mass_total": o["mass_total"]})
        if best is None or o["mass_total"] < best["mass_total"]:
            best = {"H": float(H), "r": float(hi), "mass_total": o["mass_total"],
                    "mass_steel": o["mass_steel"], "svm_max": o["svm_max"],
                    "defl_max": o["defl_max"], "f1": float(o["freqs"][0]),
                    "alpha_cr": o["alpha_cr"], "slender_max": float(o["slender"].max())}
    json.dump({"best": best, "scan": rows}, open("results/uniform.json", "w"), indent=1)
    print("uniform:", best)


if __name__ == "__main__":
    which = sys.argv[1:] or ["uniform", "main", "no_R5", "no_R6", "R6_210",
                             "start_A", "start_B", "start_C",
                             "alpha12", "alpha15", "alpha20"]
    d_start = b.initial_design(0.050, 2.0, 0.0)
    if "uniform" in which: uniform_scan()
    if "main" in which: run("main", d_start)
    if "no_R5" in which: run("no_R5", d_start, use_R5=False)
    if "no_R6" in which: run("no_R6", d_start, use_R6=False)
    if "R6_210" in which: run("R6_210", d_start, slend_lim=210.0)
    if "start_A" in which: run("start_A", b.initial_design(0.040, 1.5, 0.0))
    if "start_B" in which: run("start_B", b.initial_design(0.080, 3.0, 0.5))
    for a in (12, 15, 20):
        if f"alpha{a}" in which: run(f"alpha{a}", d_start, alpha_lim=float(a))
    if "start_C" in which: run("start_C", b.initial_design(0.060, 2.5, 1.0))
