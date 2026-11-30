"""
Pratt-truss footbridge: geometry, loads, responses and adjoint gradients.

Design vector d = [r_1 ... r_nm (outer radii, m), H (truss depth, m),
                   c (top-chord camber at midspan, m)]
"""
import numpy as np
from . import element as el
from .frame import Frame

# ---- problem data (Project 4 spec) ----------------------------------------
SPAN, WIDTH = 15.0, 3.0
NPANEL = 6
E, NU, RHO, GRAV = 200e9, 0.3, 7850.0, 9.81
G = E / (2 * (1 + NU))
SY, SUT, SF = 250e6, 460e6, 86.2e6
KF = 0.7
SE = KF * SF
SIG_FAT = 1.0 / (2.0 * (1 / (2 * SE) + 1 / (2 * SUT)))     # 53.3 MPa
SIG_STATIC = 160e6
DEFL_LIM = SPAN / 400                                     # 37.5 mm
FREQ_LIM = 3.0
ALPHA_LIM = 3.0
SLEND_LIM = 200.0
RG_FAC = np.sqrt((1 + 0.9**2) / 4)                        # r_g = 0.673 r
R_MIN, R_MAX = 0.010, 0.150

T_DECK = 0.008
Q_PED = 5000.0
Q_DECK = T_DECK * RHO * GRAV                              # 616 Pa
Q_TOT = Q_PED + Q_DECK
DECK_MASS = SPAN * WIDTH * T_DECK * RHO                   # 2826 kg
Y_LINES = np.linspace(0, WIDTH, 5)                        # stringer spacing 0.75 m
S_STRINGER = Y_LINES[1] - Y_LINES[0]

MAT = (E, G, RHO, GRAV)

# KS parameters
RHO_KS_STRESS = 60.0
RHO_KS_DEFL = 60.0
RHO_KS_FREQ = 20.0
RHO_KS_BUCK = 30.0
NMODE = 8


def ks(a, rho):
    a = np.asarray(a)
    amax = a.max()
    w = np.exp(rho * (a - amax))
    s = w.sum()
    return amax + np.log(s) / rho, w / s        # value, d/da


class Bridge:
    def __init__(self, n_sub=2):
        self.n_sub = n_sub
        xs = np.linspace(0, SPAN, NPANEL + 1)
        nodes = {}          # name -> index
        base, dH, dc = [], [], []

        def add(name, x, y, top):
            nodes[name] = len(base)
            if top:
                xi = x / SPAN
                base.append([x, y, 0.0]); dH.append([0, 0, 1.0])
                dc.append([0, 0, 4 * xi * (1 - xi)])
            else:
                base.append([x, y, 0.0]); dH.append([0, 0, 0.0]); dc.append([0, 0, 0.0])

        for i, x in enumerate(xs):
            for j, y in enumerate(Y_LINES):
                add(("b", i, j), x, y, False)
            for j, y in ((0, 0.0), (4, WIDTH)):
                add(("t", i, j), x, y, True)

        members = []   # (nodeA, nodeB, group)
        def mem(a, b, grp):
            members.append((nodes[a], nodes[b], grp))

        for side in (0, 4):
            for i in range(NPANEL):
                mem(("b", i, side), ("b", i + 1, side), "bottom chord")
                mem(("t", i, side), ("t", i + 1, side), "top chord")
                if i < NPANEL // 2:        # Pratt: diagonals in tension
                    mem(("t", i, side), ("b", i + 1, side), "diagonal")
                else:
                    mem(("b", i, side), ("t", i + 1, side), "diagonal")
            for i in range(NPANEL + 1):
                mem(("b", i, side), ("t", i, side), "vertical")
        for i in range(NPANEL + 1):
            for j in range(4):
                mem(("b", i, j), ("b", i, j + 1), "floor beam")
            mem(("t", i, 0), ("t", i, 4), "top strut")
        for i in range(NPANEL):
            for j in (1, 2, 3):
                mem(("b", i, j), ("b", i + 1, j), "stringer")
            if i % 2 == 0:
                mem(("t", i, 0), ("t", i + 1, 4), "top bracing")
                mem(("b", i, 0), ("b", i + 1, 4), "bottom bracing")
            else:
                mem(("t", i, 4), ("t", i + 1, 0), "top bracing")
                mem(("b", i, 4), ("b", i + 1, 0), "bottom bracing")

        self.node_names = nodes
        self.n_primary = len(base)
        self.members = members
        self.nm = len(members)
        self.groups = [m[2] for m in members]

        # subdivide every member into n_sub elements (interior nodes interpolate)
        base, dH, dc = [np.array(a, float) for a in (base, dH, dc)]
        Xb, XH, Xc = list(base), list(dH), list(dc)
        conn, emem = [], []
        for m, (a, b, grp) in enumerate(members):
            chain = [a]
            for s in range(1, n_sub):
                t = s / n_sub
                Xb.append((1 - t) * base[a] + t * base[b])
                XH.append((1 - t) * dH[a] + t * dH[b])
                Xc.append((1 - t) * dc[a] + t * dc[b])
                chain.append(len(Xb) - 1)
            chain.append(b)
            for s in range(n_sub):
                conn.append((chain[s], chain[s + 1]))
                emem.append(m)
        self.Xb, self.XH, self.Xc = np.array(Xb), np.array(XH), np.array(Xc)
        self.conn = np.array(conn)
        self.emem = np.array(emem)
        self.ne = len(conn)

        # deck loads (option D2): tributary line loads + deck mass on the
        # members that carry the plate (edge bottom chords + stringers)
        trib = np.zeros(self.ne)
        for e, m in enumerate(self.emem):
            g = self.groups[m]
            if g == "stringer":
                trib[e] = S_STRINGER
            elif g == "bottom chord":
                trib[e] = S_STRINGER / 2
        self.trib = trib
        wext = np.zeros((self.ne, 3))
        wext[:, 2] = -Q_TOT * trib
        mext = T_DECK * RHO * trib

        # supports on the two deck end lines
        fixed = []
        for j in range(5):
            nl, nr = nodes[("b", 0, j)], nodes[("b", NPANEL, j)]
            fixed += [6 * nl + 0, 6 * nl + 1, 6 * nl + 2]
            fixed += [6 * nr + 1, 6 * nr + 2]
        self.frame = Frame(self.Xb, self.conn, fixed, MAT, wext, mext)

        # deck nodes for the deflection constraint: every node on a deck
        # support line (chords, stringers, floor beams), not bracing
        deck = set()
        for e, m in enumerate(self.emem):
            if self.groups[m] in ("bottom chord", "stringer", "floor beam"):
                deck.update(self.conn[e])
        self.deck_nodes = np.array(sorted(deck))
        self.deck_uz = 6 * self.deck_nodes + 2

        self.n_design = self.nm + 2
        self.alpha_lim = ALPHA_LIM

    # -----------------------------------------------------------------------
    def coords(self, d):
        H, c = d[self.nm], d[self.nm + 1]
        return self.Xb + H * self.XH + c * self.Xc

    def P(self, d):
        X = self.coords(d)
        return self.frame.params(d[:self.nm][self.emem], X)

    def member_lengths(self, d):
        X = self.coords(d)
        a = np.array([m[0] for m in self.members]); b = np.array([m[1] for m in self.members])
        return np.linalg.norm(X[b] - X[a], axis=1)

    def _chain(self, gP):
        """Map element-parameter gradients (ne,7) to design gradients."""
        g = np.zeros(self.n_design)
        np.add.at(g, self.emem, gP[:, 6])
        ca, cb = self.conn[:, 0], self.conn[:, 1]
        g[self.nm] = np.sum(gP[:, 0:3] * self.XH[ca]) + np.sum(gP[:, 3:6] * self.XH[cb])
        g[self.nm + 1] = np.sum(gP[:, 0:3] * self.Xc[ca]) + np.sum(gP[:, 3:6] * self.Xc[cb])
        return g

    # -----------------------------------------------------------------------
    def analyse(self, d, grads=True, buckling=True):
        fr = self.frame
        P = self.P(d)
        u, K, F, lu = fr.static(P)
        ue = u[fr.edofs]
        wx, mx = fr.wext, fr.mext
        out = {"u": u}

        def adjoint(rhs_u):
            # K lam = -df/du ;  returns lam^T (dK/dd u - dF/dd) mapped to d
            lam = np.zeros(fr.ndof)
            lam[fr.free] = lu.solve(-rhs_u[fr.free])
            gP = np.asarray(el.res_dp_all(P, fr.mat, wx, mx, ue, lam[fr.edofs]))
            return gP

        # mass ------------------------------------------------------------
        msteel = float(np.sum(el.mass_all(P, RHO)))
        out["mass_steel"] = msteel
        out["mass_total"] = msteel + DECK_MASS
        if grads:
            out["dmass"] = self._chain(np.asarray(el.mass_dp_all(P, RHO)))

        # stress (R1/R2) ----------------------------------------------------
        svm = fr.stresses(P, u)                     # (ne, 2)
        out["svm"] = svm
        out["svm_max"] = float(svm.max())
        a = (svm / SIG_FAT).ravel()
        val, w = ks(a, RHO_KS_STRESS)
        out["g_stress"] = val - 1.0
        if grads:
            W = (w / SIG_FAT).reshape(svm.shape)
            gPe, gU = el.vm_d_all(P, fr.mat, wx, mx, ue, W)
            gPe, gU = np.asarray(gPe), np.asarray(gU)
            dfdu = np.zeros(fr.ndof); np.add.at(dfdu, fr.edofs, gU)
            out["dg_stress"] = self._chain(gPe + adjoint(dfdu))

        # deflection (R3) ---------------------------------------------------
        uz = u[self.deck_uz]
        out["defl_max"] = float(-uz.min())
        a = -uz / DEFL_LIM
        val, w = ks(a, RHO_KS_DEFL)
        out["g_defl"] = val - 1.0
        if grads:
            dfdu = np.zeros(fr.ndof); dfdu[self.deck_uz] = -w / DEFL_LIM
            out["dg_defl"] = self._chain(adjoint(dfdu))

        # vibration (R4) ----------------------------------------------------
        w2, Phi, M = fr.modes(P, K, k=NMODE)
        out["freqs"] = np.sqrt(np.maximum(w2, 0)) / (2 * np.pi)
        out["Phi"] = Phi
        lim = (2 * np.pi * FREQ_LIM) ** 2
        val, w = ks(-w2 / lim, RHO_KS_FREQ)        # smooth max of -lambda
        out["g_freq"] = 1.0 + val                  # = 1 - smoothmin(lambda)/lim
        if grads:
            gP = np.zeros_like(P)
            for i in range(NMODE):
                ph = Phi[:, i][fr.edofs]
                dk = np.asarray(el.kquad_dp_all(P, fr.mat, wx, mx, ph))
                dm = np.asarray(el.mquad_dp_all(P, fr.mat, wx, mx, ph))
                gP += w[i] * (-(dk - w2[i] * dm) / lim)
            out["dg_freq"] = self._chain(gP)

        # buckling (R5, route S1) -------------------------------------------
        if buckling:
            mu, Psi, KG = fr.buckling(P, u, K, k=NMODE)
            out["alpha_cr"] = float(1.0 / mu[0])
            out["mu"] = mu
            out["Psi"] = Psi
            val, w = ks(self.alpha_lim * mu, RHO_KS_BUCK)
            out["g_buck"] = val - 1.0
            if grads:
                gP = np.zeros_like(P)
                dfdu = np.zeros(fr.ndof)
                for i in range(NMODE):
                    ps = Psi[:, i][fr.edofs]
                    gkgP, gkgU = el.kgquad_d_all(P, fr.mat, wx, mx, ue, ps)
                    dk = np.asarray(el.kquad_dp_all(P, fr.mat, wx, mx, ps))
                    c = w[i] * self.alpha_lim
                    # dmu = psi^T(-dKG - mu dK)psi
                    gP += c * (-np.asarray(gkgP) - mu[i] * dk)
                    np.add.at(dfdu, fr.edofs, -c * np.asarray(gkgU))
                out["dg_buck"] = self._chain(gP + adjoint(dfdu))

        # slenderness (R6): explicit, one per member ------------------------
        Lm = self.member_lengths(d)
        r = d[:self.nm]
        out["slender"] = Lm / (RG_FAC * r)
        out["g_slender"] = out["slender"] / SLEND_LIM - 1.0
        if grads:
            J = np.zeros((self.nm, self.n_design))
            J[np.arange(self.nm), np.arange(self.nm)] = -Lm / (RG_FAC * r**2) / SLEND_LIM
            X = self.coords(d)
            for m, (a_, b_, _) in enumerate(self.members):
                dv = (X[b_] - X[a_]) / Lm[m]
                dLdH = dv @ (self.XH[b_] - self.XH[a_])
                dLdc = dv @ (self.Xc[b_] - self.Xc[a_])
                J[m, self.nm] = dLdH / (RG_FAC * r[m]) / SLEND_LIM
                J[m, self.nm + 1] = dLdc / (RG_FAC * r[m]) / SLEND_LIM
            out["dg_slender"] = J

        out["K"], out["F"] = K, F
        return out

    def initial_design(self, r=0.050, H=2.0, c=0.0):
        d = np.full(self.n_design, r)
        d[self.nm] = H
        d[self.nm + 1] = c
        return d
