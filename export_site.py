"""
Turns the solver output into everything the website reads:

  assets/results.json   geometry, fields and metrics for the 3D viewer
  _data/summary.json    numbers quoted in the report text (via Liquid)
  _includes/*.md        report tables
  assets/fig/*.png      convergence, radii and buckling-sweep figures

Nothing on the site is typed in by hand.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import src.bridge as B
from src.bridge import Bridge
from src import element as el

os.makedirs("assets/fig", exist_ok=True)
os.makedirs("_data", exist_ok=True)
os.makedirs("_includes", exist_ok=True)

b = Bridge()
fr = b.frame
NM = b.nm
load = lambda n: json.load(open(f"results/{n}.json"))
opt = load("opt_main")
uni = load("uniform")["best"]
ver = load("verification")
gc = load("gradcheck")

d_init = np.array(opt["d0"])
d_opt = np.array(opt["d"])
d_uni = b.initial_design(uni["r"], uni["H"], 0.0)


def nf_of(s):
    return 1.0 / (0.5 * s / B.SE + 0.5 * s / B.SUT)


def metrics(o, d):
    return {
        "mass_total": o["mass_total"], "mass_steel": o["mass_steel"],
        "H": float(d[NM]), "c": float(d[NM + 1]),
        "svm_max": o["svm_max"] / 1e6, "nf": nf_of(o["svm_max"]),
        "defl_max": o["defl_max"] * 1e3, "f1": float(o["freqs"][0]),
        "alpha_cr": o["alpha_cr"], "slender_max": float(o["slender"].max()),
    }


CHECKS = [  # key, label, unit, limit, sense
    ("svm_max", "Max von Mises stress (R1)", "MPa", 160.0, "le"),
    ("nf", "Fatigue factor of safety (R2)", "", 2.0, "ge"),
    ("defl_max", "Max deck deflection (R3)", "mm", 37.5, "le"),
    ("f1", "Lowest natural frequency (R4)", "Hz", 3.0, "ge"),
    ("alpha_cr", "Buckling load factor (R5)", "", 3.0, "ge"),
    ("slender_max", "Max slenderness L/r_g (R6)", "", 200.0, "le"),
]


def passes(m, key, lim, sense):
    v = m[key]
    return v <= lim * (1 + 1e-9) if sense == "le" else v >= lim * (1 - 1e-9)


# --- Hermite sampling of every element for the viewer ----------------------
NS = 7
xi = np.linspace(0, 1, NS)
H1, H2 = 1 - 3 * xi**2 + 2 * xi**3, xi - 2 * xi**2 + xi**3
H3, H4 = 3 * xi**2 - 2 * xi**3, -xi**2 + xi**3


def curves(X, vec):
    """Sample points (ne,NS,3) and the displacement field (ne,NS,3)."""
    pts = np.zeros((b.ne, NS, 3)); dis = np.zeros((b.ne, NS, 3))
    for e, (a, c) in enumerate(b.conn):
        xa, xb = X[a], X[c]
        L, R = el.frame_axes(xa, xb)
        L, R = float(L), np.asarray(R)
        ue = vec[fr.edofs[e]]
        u1, r1, u2, r2 = R @ ue[0:3], R @ ue[3:6], R @ ue[6:9], R @ ue[9:12]
        ax = (1 - xi) * u1[0] + xi * u2[0]
        v = H1 * u1[1] + H2 * L * r1[2] + H3 * u2[1] + H4 * L * r2[2]
        w = H1 * u1[2] - H2 * L * r1[1] + H3 * u2[2] - H4 * L * r2[1]
        loc = np.stack([ax, v, w], 1)
        dis[e] = loc @ R
        pts[e] = xa[None, :] + xi[:, None] * (xb - xa)[None, :]
    return pts, dis


def design_block(d, label):
    o = b.analyse(d, grads=False)
    X = b.coords(d)
    m = metrics(o, d)
    pts, us = curves(X, o["u"])
    # buckling and vibration modes, scaled to unit peak translation
    psi = o["Psi"][:, 0]; phi = o["Phi"][:, 0]
    _, ub = curves(X, psi); sb = np.abs(ub).max(); ub /= sb
    _, uv = curves(X, phi); sv_ = np.abs(uv).max(); uv /= sv_
    tr = lambda v: v.reshape(-1, 6)[:, :3]
    grid = [[int(b.node_names[("b", i, j)]) for j in range(5)] for i in range(B.NPANEL + 1)]
    util = o["svm"].max(1) / (B.SIG_FAT)
    svm_mem = np.zeros(NM)
    np.maximum.at(svm_mem, b.emem, o["svm"].max(1))
    Lm = b.member_lengths(d)
    members = [{"group": b.groups[k], "r_mm": round(float(d[k]) * 1e3, 2),
                "L": round(float(Lm[k]), 3), "slender": round(float(o["slender"][k]), 1),
                "svm": round(float(svm_mem[k]) / 1e6, 2)} for k in range(NM)]
    checks = []
    for key, lab, unit, lim, sense in CHECKS:
        checks.append({"label": lab, "value": m[key], "unit": unit, "limit": lim,
                       "sense": sense, "pass": bool(passes(m, key, lim, sense))})
    r3 = lambda a: np.round(a, 5).tolist()
    return {
        "label": label, "metrics": m, "checks": checks, "members": members,
        "elements": [{"m": int(b.emem[e]), "util": round(float(util[e]), 4)} for e in range(b.ne)],
        "pts": r3(pts), "u_static": r3(us), "u_buckle": r3(ub), "u_vib": r3(uv),
        "f1": m["f1"], "alpha_cr": m["alpha_cr"], "nodes": r3(X), "deck_grid": grid,
        "nu_static": r3(tr(o["u"])), "nu_buckle": r3(tr(psi) / sb), "nu_vib": r3(tr(phi) / sv_),
    }, o, m


blk_i, o_i, m_i = design_block(d_init, "Initial")
blk_o, o_o, m_o = design_block(d_opt, "Optimized")
_, o_u, m_u = design_block(d_uni, "Uniform")

supports = []
for j in range(5):
    supports.append({"type": "pin", "node": int(b.node_names[("b", 0, j)])})
    supports.append({"type": "roller", "node": int(b.node_names[("b", B.NPANEL, j)])})
viewer = {
    "span": B.SPAN, "width": B.WIDTH, "fatigue_limit_MPa": B.SIG_FAT / 1e6,
    "q_ped_kPa": B.Q_PED / 1e3, "supports": supports,
    "designs": [blk_i, blk_o],
}
json.dump(viewer, open("assets/results.json", "w"), separators=(",", ":"))

# --- figures ---------------------------------------------------------------
hist = opt["history"]
it = np.arange(1, len(hist) + 1)
mass = np.array([h["mass_total"] for h in hist])
gmax = np.array([max(max(h["g"].values()), h["slender_max"] / 200 - 1) for h in hist])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].plot(it, mass - B.DECK_MASS, color="#1f4e79")
ax[0].axhline(uni["mass_steel"], color="0.6", ls="--", lw=1)
ax[0].text(it[-1], uni["mass_steel"], "best uniform design", ha="right", va="bottom", fontsize=8, color="0.4")
ax[0].set_xlabel("SLSQP iteration"); ax[0].set_ylabel("steel mass (kg)")
ax[0].set_ylim(0, max(mass.max() - B.DECK_MASS, uni["mass_steel"]) * 1.1)
ax[1].semilogy(it, np.maximum(gmax, 1e-8), color="#943126")
ax[1].set_xlabel("SLSQP iteration"); ax[1].set_ylabel("max constraint violation  max(g, 0)")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("assets/fig/convergence.png", dpi=150); plt.close(fig)

groups = ["bottom chord", "top chord", "diagonal", "vertical", "stringer",
          "floor beam", "top strut", "top bracing", "bottom bracing"]
fig, ax = plt.subplots(figsize=(9, 3.2))
pos = 0; ticks = []
for g in groups:
    idx = [k for k in range(NM) if b.groups[k] == g]
    xs = pos + np.arange(len(idx))
    ax.bar(xs, d_opt[idx] * 1e3, width=0.8, color="#2e86c1")
    ticks.append((pos + len(idx) / 2 - 0.5, g)); pos += len(idx) + 2
ax.axhline(50, color="0.3", ls="--", lw=1); ax.text(pos - 2, 51, "start: 50 mm", ha="right", fontsize=8)
ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], rotation=25, fontsize=8, ha="right")
ax.set_ylabel("outer radius r (mm)"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("assets/fig/radii.png", dpi=150); plt.close(fig)

sweep = [("main", 3)] + [(f"alpha{a}", a) for a in (12, 15, 20)]
sv = [(a, load(f"opt_{n}")) for n, a in sweep]
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1))
ax[0].plot([a for a, _ in sv], [s["mass_steel"] for _, s in sv], "o-", color="#943126")
ax[0].set_xlabel(r"required $\alpha_{cr}$"); ax[0].set_ylabel("optimized steel mass (kg)")
ax[1].plot([a for a, _ in sv], [s["d"][NM] for _, s in sv], "o-", color="#1f4e79", label="depth H")
ax[1].plot([a for a, _ in sv], [s["f1"] for _, s in sv], "s--", color="#b9770e", label="lowest freq. (Hz)")
ax[1].set_xlabel(r"required $\alpha_{cr}$"); ax[1].legend(frameon=False, fontsize=8)
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("assets/fig/alpha_sweep.png", dpi=150); plt.close(fig)

# --- tables ----------------------------------------------------------------
def fmt(v, nd=2):
    if isinstance(v, (int, np.integer)): return f"{v:,}"
    return f"{v:,.{nd}f}"


def ok(p): return "✓" if p else "✗ **fails**"


L = ["| | Starting design (all r = 50 mm, H = 2 m) | Lightest uniform design "
     f"(all r = {uni['r']*1e3:.1f} mm, H = {uni['H']:.2f} m) | Optimized |",
     "|---|---|---|---|"]
L.append(f"| Total mass (steel + deck) | {fmt(m_i['mass_total'],0)} kg | {fmt(m_u['mass_total'],0)} kg | {fmt(m_o['mass_total'],0)} kg |")
L.append(f"| Steel mass | {fmt(m_i['mass_steel'],0)} kg | {fmt(m_u['mass_steel'],0)} kg | {fmt(m_o['mass_steel'],0)} kg |")
L.append(f"| Truss depth H at the ends / camber c | {m_i['H']:.2f} m / {m_i['c']:.2f} m | {m_u['H']:.2f} m / 0 m | {m_o['H']:.2f} m / {m_o['c']:.2f} m |")
for key, lab, unit, lim, sense in CHECKS:
    sym = "≤" if sense == "le" else "≥"
    nd = 0 if key == "slender_max" else 2
    cells = [f"{fmt(m[key], nd)} {unit} {ok(passes(m, key, lim, sense))}" for m in (m_i, m_u, m_o)]
    L.append(f"| {lab}, need {sym} {lim:g} {unit}".rstrip() + " | " + " | ".join(c.replace("  ", " ") for c in cells) + " |")
open("_includes/results_table.md", "w").write("\n".join(L) + "\n")

L = ["| Test | Quantity | Ours | Exact | Rel. error |", "|---|---|---|---|---|"]
for r in ver["rows"]:
    o_, e_ = r["ours"], r["exact"]
    fo = f"{o_:.0f}" if "modes" in r["quantity"] else (f"{o_:.2e}" if abs(o_) < 1e-3 and o_ != 0 else f"{o_:.5g}")
    fe_ = f"{e_:.0f}" if e_ == int(e_) and abs(e_) < 100 else f"{e_:.5g}"
    L.append(f"| {r['test']} | {r['quantity']} | {fo} | {fe_} | {r['rel_err']:.1e} |")
open("_includes/verification_table.md", "w").write("\n".join(L) + "\n")

L = ["| Response | Variables | Adjoint dg·v | Central FD (ε = 1e-4) | Rel. error |", "|---|---|---|---|---|"]
for r in gc["table"]:
    if r["direction"] != 1: continue
    L.append(f"| {r['response']} | {r['variables']} | {r['adjoint']:.6e} | {r['central_fd']:.6e} | {r['rel_err']:.1e} |")
worst = max(r["rel_err"] for r in gc["table"])
open("_includes/gradcheck_table.md", "w").write("\n".join(L) + "\n")

t = gc["timing"]
L = ["| | Wall time |", "|---|---|",
     f"| One analysis (static + 8 modes + 8 buckling modes) | {t['t_analysis']*1e3:.0f} ms |",
     f"| Analysis + adjoint gradients of all 5 responses | {t['t_analysis_plus_adjoint']*1e3:.0f} ms |",
     f"| Forward-difference Jacobian ({t['n_design']}+1 analyses) | {t['t_forward_fd']:.1f} s |",
     f"| Central-difference Jacobian (2×{t['n_design']} analyses) | {t['t_central_fd']:.1f} s |"]
open("_includes/timing_table.md", "w").write("\n".join(L) + "\n")

runs = [("main", "All requirements R1-R6 (the design on this page)"),
        ("no_R5", "Without R5 (buckling)"), ("no_R6", "Without R6 (slenderness)"),
        ("R6_210", "R6 relaxed to L/r ≤ 210"),
        ("start_A", "Start A: r = 40 mm, H = 1.5 m"), ("start_B", "Start B: r = 80 mm, H = 3 m, c = 0.5 m"),
        ("start_C", "Start C: r = 60 mm, H = 2.5 m, c = 1 m"),
        ("alpha12", "R5 tightened to α_cr ≥ 12"), ("alpha15", "R5 tightened to α_cr ≥ 15"),
        ("alpha20", "R5 tightened to α_cr ≥ 20")]
L = ["| Run | Steel mass | H | c | Max σ_vM | f₁ | α_cr | Max L/r_g | Iterations |",
     "|---|---|---|---|---|---|---|---|---|"]
allruns = {}
for n, lab in runs:
    s = load(f"opt_{n}"); allruns[n] = s
    L.append(f"| {lab} | {s['mass_steel']:,.0f} kg | {s['d'][NM]:.2f} m | {s['d'][NM+1]:.2f} m | "
             f"{s['svm_max']/1e6:.1f} MPa | {s['f1']:.2f} Hz | {s['alpha_cr']:.2f} | {s['slender_max']:.0f} | {s['nit']} |")
open("_includes/runs_table.md", "w").write("\n".join(L) + "\n")

# multipliers, grouped
k = opt["kkt"]; m0 = blk_i["metrics"]["mass_total"]
grp = {}
for lab, mu in zip(k["labels"], k["mu"]):
    if lab.startswith("R6"):
        key = "R6 slenderness: " + b.groups[int(lab.split()[-1])] + "s"
    elif "bound" in lab:
        j = int(lab.split()[-1])
        name = b.groups[j] + "s" if j < NM else ("depth H" if j == NM else "camber c")
        key = f"{lab.split()[0]} bound: {name}"
    else:
        key = {"stress": "R2 fatigue (KS aggregate)", "defl": "R3 deflection", "freq": "R4 frequency",
               "buck": "R5 buckling"}[lab]
    n_, s_ = grp.get(key, (0, 0.0)); grp[key] = (n_ + 1, s_ + mu)
L = ["| Active constraint or bound | How many | Σ multiplier (scaled) | Meaning |", "|---|---|---|---|"]
for key, (n_, s_) in sorted(grp.items(), key=lambda z: -z[1][1]):
    if key.startswith("R2"):
        mean = f"≈ {s_*m0*0.01:.0f} kg saved per 1 % increase in the fatigue limit"
    elif key.startswith("R6"):
        mean = f"≈ {s_*m0/200:.1f} kg per unit increase of the L/r limit"
    elif "camber" in key:
        mean = f"≈ {s_*m0:.0f} kg per extra metre of camber allowed"
    else:
        mean = f"≈ {s_*m0/50:.1f} kg per mm of radius (members that carry no load)"
    L.append(f"| {key} | {n_} | {s_:.4f} | {mean} |")
open("_includes/kkt_table.md", "w").write("\n".join(L) + "\n")

r6_mu = sum(s_ for key, (n_, s_) in grp.items() if key.startswith("R6"))
pred = r6_mu * m0 / 200 * 10
actual = allruns["main"]["mass_total"] - allruns["R6_210"]["mass_total"]

# where the radii ended up, per group
L = ["| Member group | Members | r range at optimum (mm) | What sizes it |", "|---|---|---|---|"]
act_R6 = {b.groups[int(l.split()[-1])] for l in k["labels"] if l.startswith("R6")}
lowb = {b.groups[int(l.split()[-1])] for l in k["labels"] if l.startswith("lower") and int(l.split()[-1]) < NM}
for g in groups:
    idx = [i for i in range(NM) if b.groups[i] == g]
    reason = []
    if g in act_R6: reason.append("slenderness (some members)")
    if g in lowb: reason.append("10 mm lower bound (some members)")
    ut = max(blk_o["members"][i]["svm"] for i in idx) / (B.SIG_FAT / 1e6)
    if ut > 0.9: reason.append(f"fatigue (peak utilization {ut:.2f})")
    L.append(f"| {g} | {len(idx)} | {d_opt[idx].min()*1e3:.1f} – {d_opt[idx].max()*1e3:.1f} | {', '.join(reason) or '—'} |")
open("_includes/groups_table.md", "w").write("\n".join(L) + "\n")

# --- numbers quoted in the prose ---------------------------------------------
c0 = lambda v: f"{v:,.0f}"
summ = {
    "n_members": NM, "n_elements": b.ne, "n_dof": fr.ndof, "n_design": b.n_design,
    "init": {k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in m_i.items()},
    "opt": {k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in m_o.items()},
    "uni": {"r_mm": round(uni["r"] * 1e3, 1), "H": uni["H"], "steel": c0(uni["mass_steel"])},
    "init_steel": c0(m_i["mass_steel"]), "opt_steel": c0(m_o["mass_steel"]),
    "opt_total": c0(m_o["mass_total"]), "init_total": c0(m_i["mass_total"]),
    "saving_vs_uniform_pct": round(100 * (1 - m_o["mass_steel"] / uni["mass_steel"])),
    "saving_vs_init_pct": round(100 * (1 - m_o["mass_steel"] / m_i["mass_steel"])),
    "nit": opt["nit"], "time_s": round(opt["time_s"]),
    "midspan_depth": round(m_o["H"] + m_o["c"], 2),
    "noR6_steel": c0(allruns["no_R6"]["mass_steel"]),
    "noR6_slender": round(allruns["no_R6"]["slender_max"]),
    "noR6_alpha": round(allruns["no_R6"]["alpha_cr"], 2),
    "R6_cost": c0(allruns["main"]["mass_steel"] - allruns["no_R6"]["mass_steel"]),
    "R6_210_pred": round(pred), "R6_210_actual": round(actual),
    "alpha20_extra": c0(allruns["alpha20"]["mass_steel"] - allruns["main"]["mass_steel"]),
    "alpha20_H": round(allruns["alpha20"]["d"][NM], 2),
    "amp_opt": round(1 / (1 - 1 / m_o["alpha_cr"]), 2),
    "kkt_residual": f"{k['residual']:.1e}", "kkt_gradnorm": f"{k['grad_norm']:.2f}",
    "worst_grad_err": f"{worst:.1e}",
    "t_an_ms": round(t["t_analysis"] * 1e3), "t_adj_ms": round(t["t_analysis_plus_adjoint"] * 1e3),
    "t_fd_s": round(t["t_central_fd"], 1),
    "speedup": round(t["t_central_fd"] / t["t_analysis_plus_adjoint"]),
    "v3_slope": round(ver["v3"]["slope"], 2),
    "plate_stress": round(0.75 * B.Q_TOT * B.S_STRINGER**2 / B.T_DECK**2 / 1e6, 1),
    "q_tot": round(B.Q_TOT / 1e3, 2), "deck_mass": c0(B.DECK_MASS),
    "stress_margin_pct": round(100 * (1 - m_o["svm_max"] / (B.SIG_FAT / 1e6)), 1),
    "camber_kg": int(round(grp.get("upper bound: camber c", (0, 0.0))[1] * m0, -1)),
    "alpha12_actual": round(allruns["alpha12"]["alpha_cr"], 2),
    "fb_rmin": round(min(d_opt[[i for i in range(NM) if b.groups[i] == "floor beam"]]) * 1e3),
    "fb_rmax": round(max(d_opt[[i for i in range(NM) if b.groups[i] == "floor beam"]]) * 1e3),
    "v4_err1": round(100 * ver["rows"][9]["rel_err"], 1), "v4_err2": round(100 * ver["rows"][10]["rel_err"], 2),
    "min_slender_ratio": round(float(min(np.array(b.member_lengths(d_opt)) / d_opt[:NM])), 1),
}
json.dump(summ, open("_data/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
