"""
Verification ladder V1-V5 (V6, the gradient check, is in gradcheck.py).

Expected values are closed-form textbook results, typed in here by hand.
Writes results/verification.json and assets/fig/v3_convergence.png
"""
import json, os
import numpy as np
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.frame import Frame
from src import element as el
from src.bridge import Bridge, E, G, RHO, GRAV, DECK_MASS, Q_PED, SPAN, WIDTH

os.makedirs("results", exist_ok=True)
os.makedirs("assets/fig", exist_ok=True)

r = 0.05
A, I, J = [float(v) for v in el.section(r)]
rows = []


def line_model(L, n, direction=(1, 0, 0), origin=(0, 0, 0)):
    t = np.linspace(0, 1, n + 1)[:, None]
    X = np.array(origin) + t * L * np.array(direction, float)
    conn = np.array([(i, i + 1) for i in range(n)])
    return X, conn


def add(test, quantity, ours, exact):
    rows.append({"test": test, "quantity": quantity, "ours": float(ours),
                 "exact": float(exact), "rel_err": float(abs(ours - exact) / abs(exact))})


# ---- V1 cantilever: tip loads in both bending planes, tip torque ----------
L, P, T = 2.0, 1000.0, 500.0
X, conn = line_model(L, 4)
fr = Frame(X, conn, list(range(6)), (E, G, 0.0, GRAV))
Pe = fr.params(np.full(fr.ne, r))
tip = 6 * 4
f = np.zeros(fr.ndof); f[tip + 1] = P; f[tip + 2] = P; f[tip + 3] = T
u, *_ = fr.static(Pe, f)
add("V1 cantilever", "tip deflection, y-load (mm)", u[tip + 1] * 1e3, P * L**3 / (3 * E * I) * 1e3)
add("V1 cantilever", "tip deflection, z-load (mm)", u[tip + 2] * 1e3, P * L**3 / (3 * E * I) * 1e3)
add("V1 cantilever", "tip slope, y-load (mrad)", u[tip + 5] * 1e3, P * L**2 / (2 * E * I) * 1e3)
add("V1 cantilever", "tip twist (mrad)", u[tip + 3] * 1e3, T * L / (G * J) * 1e3)

# ---- V2 simply supported beam, uniform load, then an arbitrary rotation ----
L, w, n = 4.0, 2000.0, 8


def ss_beam(Q):
    X, conn = line_model(L, n)
    X = X @ Q.T
    mid = n // 2
    # translations fixed at both ends; rotations fixed at midspan (zero there
    # by symmetry) so that the model has no torsional mechanism in any frame
    fixed = [0, 1, 2, 6 * n, 6 * n + 1, 6 * n + 2, 6 * mid + 3, 6 * mid + 4, 6 * mid + 5]
    wext = np.tile(Q @ np.array([0, 0, -w]), (n, 1))
    fr = Frame(X, conn, fixed, (E, G, 0.0, GRAV), wext=wext)
    Pe = fr.params(np.full(n, r))
    u, K, F, _ = fr.static(Pe)
    umid = u[6 * mid:6 * mid + 3]
    return np.linalg.norm(umid), fr.stresses(Pe, u).max()


d0, s0 = ss_beam(np.eye(3))
rng = np.random.default_rng(42)
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
d1, s1 = ss_beam(Q)
add("V2 SS beam", "midspan deflection (mm)", d0 * 1e3, 5 * w * L**4 / (384 * E * I) * 1e3)
add("V2 SS beam", "midspan bending stress (MPa)", s0 / 1e6, w * L**2 / 8 * r / I / 1e6)
add("V2 SS beam, rotated", "midspan deflection (mm)", d1 * 1e3, d0 * 1e3)
add("V2 SS beam, rotated", "max stress (MPa)", s1 / 1e6, s0 / 1e6)

# ---- V3 beam frequency + mesh convergence ---------------------------------
L = 4.0
mbar = RHO * A
f_exact = np.pi / (2 * L**2) * np.sqrt(E * I / mbar)
conv = []
for n in (1, 2, 4, 8, 16):
    X, conn = line_model(L, n)
    fixed = [0, 1, 2, 3, 6 * n, 6 * n + 1, 6 * n + 2]
    fr = Frame(X, conn, fixed, (E, G, RHO, GRAV))
    Pe = fr.params(np.full(n, r))
    w2, _, _ = fr.modes(Pe, k=2)
    fn = np.sqrt(w2[0]) / (2 * np.pi)
    conv.append((L / n, abs(fn - f_exact) / f_exact))
    if n == 8:
        add("V3 beam frequency", "f1, 8 elements (Hz)", fn, f_exact)
h, err = np.array(conv).T
slope = np.polyfit(np.log(h[1:]), np.log(err[1:]), 1)[0]

fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.loglog(h, err, "o-", color="#1f4e79", label="our frame element")
ax.loglog(h, err[-1] * (h / h[-1])**4, "--", color="0.5", label="slope 4")
ax.set_xlabel("element length h (m)")
ax.set_ylabel("relative error in $f_1$")
ax.set_title(f"V3: first frequency, fitted slope {slope:.2f}", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig("assets/fig/v3_convergence.png", dpi=150); plt.close(fig)

# ---- V4 Euler column, pinned-pinned, 1/2/4 elements ------------------------
L = 3.0
Pcr = np.pi**2 * E * I / L**2
for n in (1, 2, 4):
    X, conn = line_model(L, n)
    fixed = [0, 1, 2, 3, 6 * n + 1, 6 * n + 2]
    fr = Frame(X, conn, fixed, (E, G, 0.0, GRAV))
    Pe = fr.params(np.full(n, r))
    f = np.zeros(fr.ndof); f[6 * n] = -1.0          # 1 N compression
    u, K, F, _ = fr.static(Pe, f)
    mu, _, _ = fr.buckling(Pe, u, K, k=1 if n > 1 else 1)
    add("V4 Euler column", f"P_cr, {n} element{'s' if n > 1 else ''} (kN)", 1.0 / mu[0] / 1e3, Pcr / 1e3)

# ---- V5 global checks on the bridge ----------------------------------------
b = Bridge()
dvec = b.initial_design()
Pe = b.P(dvec)
fr = b.frame
K, M = fr.K(Pe), fr.M(Pe)
w2, _ = spla.eigsh(K, k=10, M=M, sigma=-1.0, which="LM")
w2 = np.sort(w2)
nzero = int(np.sum(np.abs(w2) < 1e-6 * abs(w2).max()))
rows.append({"test": "V5 free-free bridge", "quantity": "number of zero-frequency modes",
             "ours": nzero, "exact": 6, "rel_err": float(abs(nzero - 6) / 6),
             "note": f"7th eigenvalue / 6th = {w2[6] / max(abs(w2[5]), 1e-30):.1e}"})
o = b.analyse(dvec, grads=False, buckling=False)
Rv = o["K"] @ o["u"] - o["F"]
total = o["mass_total"] * GRAV + Q_PED * SPAN * WIDTH
add("V5 supported bridge", "sum of vertical reactions (kN)", Rv[2::6].sum() / 1e3, total / 1e3)
rows.append({"test": "V5 supported bridge", "quantity": "sum of horizontal reactions (N)",
             "ours": float(np.hypot(Rv[0::6].sum(), Rv[1::6].sum())), "exact": 0.0,
             "rel_err": float(np.hypot(Rv[0::6].sum(), Rv[1::6].sum()) / total)})

json.dump({"rows": rows, "v3": {"h": h.tolist(), "err": err.tolist(), "slope": float(slope)},
           "free_free_eigs": w2.tolist()}, open("results/verification.json", "w"), indent=1)

for rw in rows:
    print(f"{rw['test']:22s} {rw['quantity']:38s} {rw['ours']:14.6g} {rw['exact']:14.6g} {rw['rel_err']:.2e}")
print("V3 slope", slope)
