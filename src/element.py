"""
3D Euler-Bernoulli frame element for circular hollow sections (CHS).

Everything that depends on the design (end coordinates xa, xb and the outer
radius r) lives in this file, so this is the only place we need autodiff.
The global assembly in frame.py is plain numpy/scipy.

Element parameter vector p = [xa(3), xb(3), r]   (SI units throughout)
Local DOF order per node: ux, uy, uz, rx, ry, rz
"""
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# wall thickness t = r/10  ->  inner radius 0.9 r
INNER = 0.9


def section(r):
    ri = INNER * r
    A = jnp.pi * (r**2 - ri**2)
    I = jnp.pi / 4.0 * (r**4 - ri**4)
    J = 2.0 * I
    return A, I, J


def frame_axes(xa, xb):
    d = xb - xa
    L = jnp.sqrt(jnp.dot(d, d))
    e1 = d / L
    # any reference vector not parallel to the member works, because the CHS
    # section has Iy = Iz (the stiffness does not care how y/z are oriented)
    ref = jnp.where(jnp.abs(e1[2]) < 0.9,
                    jnp.array([0.0, 0.0, 1.0]), jnp.array([1.0, 0.0, 0.0]))
    e2 = jnp.cross(ref, e1)
    e2 = e2 / jnp.linalg.norm(e2)
    e3 = jnp.cross(e1, e2)
    R = jnp.stack([e1, e2, e3])          # rows = local axes in global coords
    return L, R


def _T(R):
    Z = jnp.zeros((3, 3))
    return jnp.block([[R, Z, Z, Z], [Z, R, Z, Z], [Z, Z, R, Z], [Z, Z, Z, R]])


def _put(M, idx, B):
    return M.at[jnp.ix_(jnp.array(idx), jnp.array(idx))].add(B)


def k_local(L, E, G, A, I, J):
    k = jnp.zeros((12, 12))
    a = E * A / L
    k = _put(k, [0, 6], a * jnp.array([[1., -1.], [-1., 1.]]))
    t = G * J / L
    k = _put(k, [3, 9], t * jnp.array([[1., -1.], [-1., 1.]]))
    c = E * I / L**3
    bz = c * jnp.array([[12, 6 * L, -12, 6 * L],
                        [6 * L, 4 * L**2, -6 * L, 2 * L**2],
                        [-12, -6 * L, 12, -6 * L],
                        [6 * L, 2 * L**2, -6 * L, 4 * L**2]])
    by = c * jnp.array([[12, -6 * L, -12, -6 * L],
                        [-6 * L, 4 * L**2, 6 * L, 2 * L**2],
                        [-12, 6 * L, 12, 6 * L],
                        [-6 * L, 2 * L**2, 6 * L, 4 * L**2]])
    k = _put(k, [1, 5, 7, 11], bz)
    k = _put(k, [2, 4, 8, 10], by)
    return k


def m_local(L, mbar, rhoJ):
    m = jnp.zeros((12, 12))
    m = _put(m, [0, 6], mbar * L / 6 * jnp.array([[2., 1.], [1., 2.]]))
    m = _put(m, [3, 9], rhoJ * L / 6 * jnp.array([[2., 1.], [1., 2.]]))
    c = mbar * L / 420
    bz = c * jnp.array([[156, 22 * L, 54, -13 * L],
                        [22 * L, 4 * L**2, 13 * L, -3 * L**2],
                        [54, 13 * L, 156, -22 * L],
                        [-13 * L, -3 * L**2, -22 * L, 4 * L**2]])
    by = c * jnp.array([[156, -22 * L, 54, 13 * L],
                        [-22 * L, 4 * L**2, -13 * L, -3 * L**2],
                        [54, -13 * L, 156, 22 * L],
                        [13 * L, -3 * L**2, 22 * L, 4 * L**2]])
    m = _put(m, [1, 5, 7, 11], bz)
    m = _put(m, [2, 4, 8, 10], by)
    return m


def kg_local(L, N):
    """Geometric stiffness, N = axial force (tension positive)."""
    k = jnp.zeros((12, 12))
    c = N / (30 * L)
    bz = c * jnp.array([[36, 3 * L, -36, 3 * L],
                        [3 * L, 4 * L**2, -3 * L, -L**2],
                        [-36, -3 * L, 36, -3 * L],
                        [3 * L, -L**2, -3 * L, 4 * L**2]])
    by = c * jnp.array([[36, -3 * L, -36, -3 * L],
                        [-3 * L, 4 * L**2, 3 * L, -L**2],
                        [-36, 3 * L, 36, 3 * L],
                        [-3 * L, -L**2, 3 * L, 4 * L**2]])
    k = _put(k, [1, 5, 7, 11], bz)
    k = _put(k, [2, 4, 8, 10], by)
    return k


def f_local(L, q):
    """Consistent nodal loads for a uniform load q (local components, N/m)."""
    qx, qy, qz = q[0], q[1], q[2]
    return jnp.array([qx * L / 2, qy * L / 2, qz * L / 2, 0.0,
                      -qz * L**2 / 12, qy * L**2 / 12,
                      qx * L / 2, qy * L / 2, qz * L / 2, 0.0,
                      qz * L**2 / 12, -qy * L**2 / 12])


# ---------------------------------------------------------------------------
# The element function. mat = (E, G, rho, g); extra = per-length load (3,) in
# global axes and per-length non-structural mass (scalar), both fixed.
# ---------------------------------------------------------------------------
def element(p, mat, wext, mext):
    xa, xb, r = p[0:3], p[3:6], p[6]
    E, G, rho, g = mat
    L, R = frame_axes(xa, xb)
    T = _T(R)
    A, I, J = section(r)
    kl = k_local(L, E, G, A, I, J)
    ml = m_local(L, rho * A + mext, rho * J)
    qg = wext + jnp.array([0.0, 0.0, -rho * A * g])
    fl = f_local(L, R @ qg)
    return kl, ml, fl, T, L, (A, I, J)


def ke(p, mat, wext, mext):
    kl, _, _, T, _, _ = element(p, mat, wext, mext)
    return T.T @ kl @ T


def me(p, mat, wext, mext):
    _, ml, _, T, _, _ = element(p, mat, wext, mext)
    return T.T @ ml @ T


def fe(p, mat, wext, mext):
    _, _, fl, T, _, _ = element(p, mat, wext, mext)
    return T.T @ fl


def end_forces(p, mat, wext, mext, ue):
    """Local end forces the nodes apply to the element."""
    kl, _, fl, T, _, _ = element(p, mat, wext, mext)
    return kl @ (T @ ue) - fl


def axial_force(p, mat, wext, mext, ue):
    f = end_forces(p, mat, wext, mext, ue)
    return 0.5 * (-f[0] + f[6])          # tension positive, averaged over ends


def kge(p, mat, wext, mext, ue):
    _, _, _, T, L, _ = element(p, mat, wext, mext)
    N = axial_force(p, mat, wext, mext, ue)
    return T.T @ kg_local(L, N) @ T


def vm_stress(p, mat, wext, mext, ue):
    """von Mises stress at both element ends (outer fibre, CHS)."""
    _, _, _, _, _, (A, I, J) = element(p, mat, wext, mext)
    r = p[6]
    f = end_forces(p, mat, wext, mext, ue)
    eps = 1e-6                     # keeps sqrt differentiable at zero force
    out = []
    for o in (0, 6):
        N, Tq, My, Mz = f[o], f[o + 3], f[o + 4], f[o + 5]
        sig = jnp.sqrt(N**2 + eps) / A + jnp.sqrt(My**2 + Mz**2 + eps) * r / I
        tau = jnp.sqrt(Tq**2 + eps) * r / J
        out.append(jnp.sqrt(sig**2 + 3 * tau**2))
    return jnp.stack(out)


# ---------------------------------------------------------------------------
# vectorised versions + the vector-Jacobian products used by the adjoint
# ---------------------------------------------------------------------------
_ax = (0, None, 0, 0)
_axu = (0, None, 0, 0, 0)

ke_all = jax.jit(jax.vmap(ke, _ax))
me_all = jax.jit(jax.vmap(me, _ax))
fe_all = jax.jit(jax.vmap(fe, _ax))
kge_all = jax.jit(jax.vmap(kge, _axu))
vm_all = jax.jit(jax.vmap(vm_stress, _axu))
axial_all = jax.jit(jax.vmap(axial_force, _axu))


def _res_dot(p, mat, wext, mext, ue, lam):
    # lam . (k u - f): derivative wrt p gives lam^T (dK/dp u - dF/dp)
    return lam @ (ke(p, mat, wext, mext) @ ue - fe(p, mat, wext, mext))


def _quad(fun):
    def q(p, mat, wext, mext, phi):
        return phi @ fun(p, mat, wext, mext) @ phi
    return q


def _kg_quad(p, mat, wext, mext, ue, psi):
    return psi @ kge(p, mat, wext, mext, ue) @ psi


_ax6 = (0, None, 0, 0, 0, 0)
res_dp_all = jax.jit(jax.vmap(jax.grad(_res_dot), _ax6))
kquad_dp_all = jax.jit(jax.vmap(jax.grad(_quad(ke)), _axu))
mquad_dp_all = jax.jit(jax.vmap(jax.grad(_quad(me)), _axu))
kgquad_d_all = jax.jit(jax.vmap(jax.grad(_kg_quad, argnums=(0, 4)), _ax6))


def _vm_weighted(p, mat, wext, mext, ue, w):
    return w @ vm_stress(p, mat, wext, mext, ue)


vm_d_all = jax.jit(jax.vmap(jax.grad(_vm_weighted, argnums=(0, 4)), _ax6))


def _mass(p, rho):
    L = jnp.linalg.norm(p[3:6] - p[0:3])
    A, _, _ = section(p[6])
    return rho * A * L


mass_all = jax.jit(jax.vmap(_mass, (0, None)))
mass_dp_all = jax.jit(jax.vmap(jax.grad(_mass), (0, None)))
