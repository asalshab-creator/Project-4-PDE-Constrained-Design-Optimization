"""
Global assembly and solvers for a 3D frame (sparse, scipy).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import element as el


class Frame:
    def __init__(self, X, conn, fixed_dofs, mat, wext=None, mext=None):
        self.X = np.asarray(X, float)
        self.conn = np.asarray(conn, int)
        self.nn = len(self.X)
        self.ne = len(self.conn)
        self.ndof = 6 * self.nn
        self.mat = tuple(float(v) for v in mat)
        self.wext = np.zeros((self.ne, 3)) if wext is None else np.asarray(wext, float)
        self.mext = np.zeros(self.ne) if mext is None else np.asarray(mext, float)

        # dof map for every element (ne, 12)
        dofs = np.zeros((self.ne, 12), int)
        for k in range(6):
            dofs[:, k] = 6 * self.conn[:, 0] + k
            dofs[:, 6 + k] = 6 * self.conn[:, 1] + k
        self.edofs = dofs
        self.rows = np.repeat(dofs, 12, axis=1).ravel()
        self.cols = np.tile(dofs, (1, 12)).ravel()

        fixed = np.zeros(self.ndof, bool)
        fixed[np.asarray(fixed_dofs, int)] = True
        self.fixed = fixed
        self.free = np.where(~fixed)[0]

    # --- element parameter array P (ne, 7) ---------------------------------
    def params(self, r_elem, X=None):
        X = self.X if X is None else X
        return np.hstack([X[self.conn[:, 0]], X[self.conn[:, 1]],
                          np.asarray(r_elem, float)[:, None]])

    def _assemble(self, blocks):
        return sp.coo_matrix((np.asarray(blocks).ravel(), (self.rows, self.cols)),
                             shape=(self.ndof, self.ndof)).tocsc()

    def K(self, P):
        return self._assemble(el.ke_all(P, self.mat, self.wext, self.mext))

    def M(self, P):
        return self._assemble(el.me_all(P, self.mat, self.wext, self.mext))

    def F(self, P, point_loads=None):
        f = np.zeros(self.ndof)
        np.add.at(f, self.edofs, np.asarray(el.fe_all(P, self.mat, self.wext, self.mext)))
        if point_loads is not None:
            f += point_loads
        return f

    def KG(self, P, u):
        ue = u[self.edofs]
        return self._assemble(el.kge_all(P, self.mat, self.wext, self.mext, ue))

    def reduce(self, A):
        fr = self.free
        return A[fr][:, fr]

    # --- analyses ----------------------------------------------------------
    def static(self, P, point_loads=None):
        K = self.K(P)
        F = self.F(P, point_loads)
        Kr = self.reduce(K)
        lu = spla.splu(Kr.tocsc())
        u = np.zeros(self.ndof)
        u[self.free] = lu.solve(F[self.free])
        return u, K, F, lu

    def modes(self, P, K=None, k=8):
        K = self.K(P) if K is None else K
        M = self.M(P)
        Kr, Mr = self.reduce(K), self.reduce(M)
        w2, V = spla.eigsh(Kr, k=k, M=Mr, sigma=0.0, which="LM")
        idx = np.argsort(w2)
        w2, V = w2[idx], V[:, idx]
        Phi = np.zeros((self.ndof, k))
        Phi[self.free] = V                     # M-orthonormal
        return w2, Phi, M

    def buckling(self, P, u, K=None, k=8):
        """(-KG) psi = mu K psi, mu = 1/alpha. Returns the largest mu's."""
        K = self.K(P) if K is None else K
        KG = self.KG(P, u)
        Kr, KGr = self.reduce(K), self.reduce(KG)
        n = Kr.shape[0]
        lu = spla.splu(Kr.tocsc())
        # standard form via K^-1 (-KG): Lanczos on the K-inner product
        op = spla.LinearOperator((n, n), matvec=lambda x: lu.solve(-(KGr @ x)))
        mu, V = spla.eigs(op, k=k, which="LR", ncv=max(4 * k, 40), tol=1e-12)
        mu, V = mu.real, V.real
        idx = np.argsort(-mu)
        mu, V = mu[idx], V[:, idx]
        for j in range(k):                     # normalise psi^T K psi = 1
            V[:, j] /= np.sqrt(V[:, j] @ (Kr @ V[:, j]))
        Psi = np.zeros((self.ndof, k))
        Psi[self.free] = V
        return mu, Psi, KG

    def stresses(self, P, u):
        return np.asarray(el.vm_all(P, self.mat, self.wext, self.mext, u[self.edofs]))

    def axial(self, P, u):
        return np.asarray(el.axial_all(P, self.mat, self.wext, self.mext, u[self.edofs]))

    def reactions(self, K, u, F):
        return K @ u - F
