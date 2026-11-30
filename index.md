---
layout: default
title: "Project 4: A lighter steel footbridge"
---
{% assign s = site.data.summary %}

# A lighter steel footbridge: sizing and shaping a Pratt truss with adjoint gradients

<p class="byline">Project 4, PDE-constrained design optimization · Team: <i>[Ali AL Shabibi, Ali Al Eidi, Omar Al Hinai, Fouad Al Qarrash]</i></p>

## 1. Summary

We selected the worked-example footbridge (15 m span, 3 m wide, 8 mm steel deck) and developed a computational approach that includes a 3D frame finite element code, adjoint gradients for every constraint, and a gradient-based optimizer. The design variables are the outer radii of all
{{ s.n_members }} tubes, the truss depth at the ends, and the camber of the top chord.

<div class="headline">
  <div><b>{{ s.opt_steel }} kg</b>steel in the optimized bridge</div>
  <div><b>{{ s.saving_vs_uniform_pct }} %</b>less steel than the lightest feasible uniform design found in our parameter scan ({{ s.uni.steel }} kg)</div>
  <div><b>{{ s.opt.nf }}</b>fatigue factor of safety (the starting design had {{ s.init.nf }})</div>
  <div><b>{{ s.nit }} iterations</b>SLSQP, {{ s.n_design }} variables, about {{ s.time_s }} s on a laptop</div>
</div>

The starting design (every tube 50 mm, 2 m deep) is actually slightly *lighter* than our
optimum, but it is not a bridge you could build: its peak stress is {{ s.init.svm_max }} MPa against a
fatigue limit of 53.3 MPa, so it fails both the static and the fatigue checks. The fair comparison is the
lightest feasible uniform design found in our parameter scan: {{ s.uni.steel }} kg of
steel. The optimized design satisfies all six requirements with {{ s.opt_steel }} kg.

Two requirements set the design. **Fatigue (R2)** sizes the chords, diagonals, verticals and the
floor system, and **slenderness (R6)** sizes the lightly loaded bracing and top struts. The
camber also ends up at its upper bound, so the top chord becomes an arch that is
{{ s.midspan_depth }} m deep at midspan and {{ s.opt.H }} m at the ends. Buckling (R5, our
nonlinear component) is not active: $$\alpha_{cr} = {{ s.opt.alpha_cr }}$$ against a required 3.

<div id="bridge-viewer" data-src="assets/results.json"></div>
<script type="module" src="assets/viewer.js"></script>

{% include results_table.md %}

## 2. Structure and formulation

### Why this structure

A footbridge is a good test case because the requirement that governs it is not the obvious one.
Pedestrian loading is applied and removed millions of times over the bridge's life, so fatigue
gives a much tighter stress limit than static strength. A light steel deck also brings the
natural frequencies down toward the range people walk at. A design that only checks static stress
ends up either too heavy (if you size everything by hand for the worst member) or unsafe (if you
optimize without the fatigue limit).

### Structural concept

We used a through **Pratt truss**: two vertical trusses 3 m apart, six panels of 2.5 m, with the
diagonals sloping down toward midspan so that they carry tension under gravity. The deck system
is a floor beam at every panel point plus three interior stringers, giving five longitudinal
support lines at 0.75 m spacing (the two bottom chords act as the edge stringers). For lateral
stability there is a top strut at every panel point and one diagonal brace per panel in both the top
and bottom planes, with the directions alternating so the layout is symmetric about midspan.

| Member group | Count | Role |
|---|---|---|
| Bottom chords, top chords | 12 + 12 | Bending of the whole span (tension / compression) |
| Diagonals, verticals | 12 + 14 | Shear transfer in each truss |
| Floor beams (4 segments per line) | 28 | Carry stringer loads to the trusses |
| Stringers | 18 | Carry the deck plate between floor beams |
| Top struts, top and bottom bracing | 7 + 6 + 6 | Lateral stability, portal frames |
| **Total** | **{{ s.n_members }}** | |

### Design variables

| Variable | Count | Bounds | Notes |
|---|---|---|---|
| Outer radius $$r_m$$ of member $$m$$ | {{ s.n_members }} | 10 – 150 mm | CHS with wall $$t = r/10$$, one variable per member (no grouping) |
| Truss depth at the ends, $$H$$ | 1 | 1.0 – 4.0 m | moves every top-chord node |
| Top-chord camber at midspan, $$c$$ | 1 | 0 – 1.5 m | top chord height $$z(x) = H + 4c\,\xi(1-\xi)$$, $$\xi = x/L$$ |

The 1.5 m camber limit is our own choice, not from a code: it caps the overall midspan depth at
about 5.5 m above the deck for $$H$$ at its maximum, and in practice keeps the bridge looking like a
footbridge rather than a roof truss. Section 6 shows how much this bound costs.

### Objective and constraints

Minimize the total mass (steel + deck). The deck plate is fixed at {{ s.deck_mass }} kg, so in
practice we are minimizing steel. The requirements are exactly those of the project spec,
all under the single load case: self-weight of all steel plus 5 kPa pedestrian pressure.

| # | Requirement | Formula | Source of the limit |
|---|---|---|---|
| R1 | Static strength | $$\max \sigma_{vM} \le 160$$ MPa | $$S_y/1.56$$ (project spec) |
| R2 | Fatigue | Goodman $$n_f \ge 2$$, i.e. $$\max\sigma_{vM} \le 53.3$$ MPa | S–N curve of structural steel at $$10^6$$ cycles |
| R3 | Deflection | max vertical deck deflection $$\le L/400 = 37.5$$ mm | serviceability (spec) |
| R4 | Vibration | lowest natural frequency $$\ge 3$$ Hz (any mode) | above walking pace (spec) |
| R5 | Stability | linear buckling load factor $$\alpha_{cr} \ge 3$$ | covers imperfections, residual stress |
| R6 | Slenderness | $$L_m / r_g \le 200$$ for every member, $$r_g = 0.673\,r$$ | AISC 360 recommendation |

The stress at both ends of every element comes from the end forces
$$(N, T, M_y, M_z)$$:

$$
\sigma = \frac{\lvert N\rvert}{A} + \frac{\sqrt{M_y^2 + M_z^2}}{I/r}, \qquad
\tau = \frac{\lvert T\rvert\, r}{J}, \qquad
\sigma_{vM} = \sqrt{\sigma^2 + 3\tau^2},
$$

with $$r_i = 0.9r$$, $$A = \pi(r^2 - r_i^2)$$, $$I = \tfrac{\pi}{4}(r^4 - r_i^4)$$, $$J = 2I$$.

**Where 53.3 MPa comes from.** The load cycles between zero and the full value, so
$$\sigma_a = \sigma_m = \sigma_{max}/2$$. With $$K_f = 0.7$$, the endurance strength is
$$S_e = 0.7 \times 86.2 = 60.34$$ MPa. The ultimate tensile strength is $$S_{ut} = 460$$ MPa. Using the Goodman fatigue criterion,

$$
n_f = \left(\frac{\sigma_a}{S_e} + \frac{\sigma_m}{S_{ut}}\right)^{-1} \ge 2
\iff \sigma_{max} \le \frac{1}{2}\left(\frac{1}{2S_e} + \frac{1}{2S_{ut}}\right)^{-1} = 53.3 \text{ MPa}.
$$

So once R2 holds, R1 (160 MPa) cannot be active. We still report both.

## 3. Analysis model

### From the PDE to the frame model

Each tube obeys 3D linear elasticity. For a slender member, Euler–Bernoulli beam theory reduces
that to ODEs along the member axis $$s$$:

$$
EA\,u'' + q_s = 0, \qquad GJ\,\phi'' = 0, \qquad EI\,v'''' = q_y, \qquad EI\,w'''' = q_z .
$$

We discretize them with the standard 12-DOF 3D frame element (linear axial and torsion,
cubic Hermite bending in both planes). Because the CHS section has $$I_y = I_z$$, the orientation
of the local $$y$$–$$z$$ axes does not matter, which removes one classic source of bugs (the
"vertical member" rotation matrix). Each element gives:

- stiffness $$\mathbf{k}_e$$ (exact for the beam ODEs with end loads),
- consistent mass $$\mathbf{m}_e$$ with translational mass $$\rho A + m_{deck}$$ per length and torsional inertia $$\rho J$$,
- geometric stiffness $$\mathbf{k}_{G,e}(N)$$ from the axial force $$N$$ (tension positive),
- consistent loads for a uniform line load (self-weight $$\rho A g$$ plus the deck load).

Every member is split into **two elements**, giving {{ s.n_elements }} elements and
{{ s.n_dof }} DOFs. Section 4 (test V4) shows why one element per member is not enough. The three
analyses all use the same matrices:

$$
\mathbf{K}(\mathbf{d})\,\mathbf{u} = \mathbf{F}(\mathbf{d}), \qquad
\mathbf{K}\boldsymbol{\phi} = \omega^2 \mathbf{M}\boldsymbol{\phi}, \qquad
(\mathbf{K} + \alpha\,\mathbf{K}_G(\mathbf{u}))\boldsymbol{\psi} = \mathbf{0}.
$$

### Deck (option D2)

We did not model the plate's stiffness. The deck pressure and the plate's own weight,
$$q_{tot} = 5.0 + 0.62 = {{ s.q_tot }}$$ kPa, go onto the five support lines as uniform line loads
with tributary widths of 0.75 m (stringers) and 0.375 m (bottom chords). The plate mass goes onto
the same elements as non-structural mass. Because the loads are applied along the stringer
elements and not lumped at the floor-beam nodes, the stringers carry bending and cannot be
"optimized away".

Plate check by hand: a simply supported strip of span $$s = 0.75$$ m,

$$
\sigma_{plate} = 0.75\,\frac{q_{tot}\,s^2}{t^2} = 0.75 \times \frac{5616 \times 0.75^2}{0.008^2} = {{ s.plate_stress }} \text{ MPa} \le 53.3 \text{ MPa}. \;✓
$$

### Supports and loads

All five nodes on the left deck end line are pinned ($$u_x = u_y = u_z = 0$$). All five on the right end
line sit on rollers ($$u_y = u_z = 0$$, $$u_x$$ free). Gravity is $$-z$$, and the self-weight of
every tube is part of $$\mathbf{F}$$, so the load vector depends on the design.

### Assumptions

- Rigid joints at member centrelines, no joint flexibility or eccentricity.
- Euler–Bernoulli beams (no shear deformation). This is fine for almost every member. The exception is the stubbiest floor-beam segments (0.75 m long, with $$L/r$$ down to {{ s.min_slender_ratio }}), where shear would add a few percent to their own deflection.
- The bottom lateral bracing lies in the deck plane and is not connected to the stringers it crosses in plan.
- The deck adds mass but no stiffness. This is conservative for deflection and for stresses in the stringers.
- $$\mathbf{K}_G$$ includes only the axial-force terms (no Wagner or torsion–moment coupling). This is standard for tubes.
- One symmetric load case, as specified. Wind, unbalanced crowd loading and dynamic amplification are not modelled (see limitations).

## 4. Verification

We wrote down the exact answers from textbook formulas before running any test.
`verify.py` reproduces this table.

{% include verification_table.md %}

A few notes on what each test caught or confirmed:

- **V1** checks both bending planes and torsion separately. Getting the $$y$$ and $$z$$ planes right
  at the same time matters because the sign of the $$L$$-coupling terms is different in the two
  planes. Euler–Bernoulli elements reproduce these nodal values exactly, so errors near
  $$10^{-15}$$ are expected.
- **V2** rotates the whole simply supported beam by a random 3D rotation. To keep the model
  well posed in any orientation we fixed the translations at both ends and the rotations at midspan
  (which are zero by symmetry). Deflection and stress are unchanged, so the element
  transformation is consistent.
- **V3** refines the mesh on a simply supported beam. The first frequency converges at a fitted
  slope of **{{ s.v3_slope }}**, which matches the $$O(h^4)$$ expected for cubic Hermite elements with a consistent mass matrix.
- **V4** is the reason for two elements per member: with a single element per column the
  buckling load is {{ s.v4_err1 }} % too high (exactly $$12/\pi^2 - 1$$). Two elements bring it down to {{ s.v4_err2 }} %.
- **V5** On the free–free bridge we got exactly 6 rigid-body modes, which means no missing
  connections and no spurious mechanisms. The support reactions balance the total applied load to
  machine precision.

<figure><img src="assets/fig/v3_convergence.png" alt="V3 convergence plot" width="420">
<figcaption>V3: relative error in the first natural frequency against element length.</figcaption></figure>

The gradient check (V6) is in the next section.

## 5. Sensitivities

### The adjoint method

With state equation $$\mathbf{h}(\mathbf{d},\mathbf{u}) = \mathbf{K}(\mathbf{d})\mathbf{u} - \mathbf{F}(\mathbf{d}) = \mathbf{0}$$,
any response $$f(\mathbf{d},\mathbf{u})$$ has

$$
\mathbf{K}\boldsymbol{\lambda} = -\left(\frac{\partial f}{\partial \mathbf{u}}\right)^{\!\top}, \qquad
\frac{df}{dd_j} = \frac{\partial f}{\partial d_j} + \boldsymbol{\lambda}^{\top}\!\left(\frac{\partial \mathbf{K}}{\partial d_j}\mathbf{u} - \frac{\partial \mathbf{F}}{\partial d_j}\right).
$$

$$\mathbf{K}$$ is symmetric, so we reuse the LU factorization from the static solve, and each adjoint
costs only one extra back-substitution. We never form $$\partial\mathbf{K}/\partial d_j$$. The product
$$\boldsymbol{\lambda}^\top(\partial\mathbf{K}/\partial d_j)\mathbf{u}$$ is a sum of element terms
$$\boldsymbol{\lambda}_e^\top(\partial \mathbf{k}_e/\partial \mathbf{p}_e)\mathbf{u}_e$$.

**Implementation (option ii).** The element function
$$\mathbf{p}_e = (\mathbf{x}_a, \mathbf{x}_b, r) \mapsto (\mathbf{k}_e, \mathbf{m}_e, \mathbf{k}_{G,e}, \mathbf{f}_e, \sigma_{vM,e})$$
is written in JAX. We use `jax.grad` only on scalar element contractions such as
$$\boldsymbol{\lambda}_e^\top(\mathbf{k}_e\mathbf{u}_e - \mathbf{f}_e)$$, vectorized over elements with `vmap`.
Assembly and solves are ordinary `scipy.sparse`. The element derivatives are then
chained to the design variables: a radius affects only its own two elements, and $$H$$ and $$c$$
move node coordinates linearly ($$\partial\mathbf{x}/\partial H$$ and $$\partial\mathbf{x}/\partial c$$
are fixed arrays), so shape gradients come almost for free.

### Each constraint

**Stress (R1/R2).** The 460 end stresses are aggregated with a KS function,

$$
g_{\sigma} = \mathrm{KS}_{\rho}\!\left(\frac{\sigma_{vM,i}}{53.3\ \text{MPa}}\right) - 1, \qquad
\mathrm{KS}_\rho(\mathbf{a}) = a_{max} + \frac{1}{\rho}\ln\sum_i e^{\rho(a_i - a_{max})},
$$

with $$\rho = 60$$. This depends on $$\mathbf{d}$$ directly (section properties, fixed-end forces from
self-weight) and through $$\mathbf{u}$$, so it needs one adjoint solve. The KS value overestimates the
true maximum by at most $$\ln 460/60 \approx 10\%$$. At the optimum the true peak is
{{ s.opt.svm_max }} MPa.

**Deflection (R3).** KS over $$-u_z/37.5$$ mm at every deck node: one adjoint solve, and no
explicit $$\mathbf{d}$$ term.

**Frequency (R4).** For $$\mathbf{K}\boldsymbol\phi = \omega^2\mathbf{M}\boldsymbol\phi$$ with
$$\boldsymbol\phi^\top\mathbf{M}\boldsymbol\phi = 1$$,

$$
\frac{d(\omega^2)}{dd_j} = \boldsymbol\phi^\top\left(\frac{\partial \mathbf{K}}{\partial d_j} - \omega^2\frac{\partial \mathbf{M}}{\partial d_j}\right)\boldsymbol\phi ,
$$

which needs no extra solve. We constrain a smooth minimum (KS, $$\rho = 20$$) of the lowest
8 eigenvalues, because the bridge has close pairs of modes that swap order.

**Buckling (R5).** Written as $$(-\mathbf{K}_G)\boldsymbol\psi = \mu\mathbf{K}\boldsymbol\psi$$ with
$$\mu = 1/\alpha$$ and $$\boldsymbol\psi^\top\mathbf{K}\boldsymbol\psi = 1$$:

$$
\frac{d\mu}{dd_j} = \boldsymbol\psi^\top\left(-\frac{d\mathbf{K}_G}{dd_j} - \mu\frac{\partial \mathbf{K}}{\partial d_j}\right)\boldsymbol\psi .
$$

$$\mathbf{K}_G$$ is built from the axial forces, which depend on $$\mathbf{u}(\mathbf{d})$$. So the term
$$\boldsymbol\psi^\top(\partial\mathbf{K}_G/\partial\mathbf{u})\boldsymbol\psi$$ becomes the right-hand side of one
adjoint solve, exactly like a stress constraint. We take KS ($$\rho = 30$$) of $$3\mu_i$$ over the 8
largest $$\mu$$. The eigenpairs come from SciPy (not differentiated). The formula is applied to the
converged pairs.

**Slenderness (R6).** These are explicit, $$L_m(H,c)/(0.673\,r_m) \le 200$$, so they need no adjoint.
We keep them as {{ s.n_members }} separate constraints with analytic gradients.

**Self-weight.** Because $$\partial\mathbf{F}/\partial r \ne 0$$, making a tube thicker also loads the
structure more. The adjoint term $$-\boldsymbol\lambda^\top\partial\mathbf{F}/\partial d_j$$ takes care of this. If we
had left it out, the gradient check for the stress constraint would have failed.

### Gradient check (V6)

Adjoint vs. central differences along random directions, separately for size and shape variables.
`gradcheck.py` tests three directions of each kind. The table shows the first; the worst error over all
of them is {{ s.worst_grad_err }}.

{% include gradcheck_table.md %}

<figure><img src="assets/fig/v6_taylor.png" alt="Taylor test">
<figcaption>Taylor test: the finite-difference error falls as ε² until round-off takes over below about
ε = 10⁻⁴. The V shape is what a correct gradient looks like. (For the mass in the size direction,
central differences are exact, because the mass is quadratic in r, so only round-off shows.)</figcaption></figure>

### Cost

{% include timing_table.md %}

All five gradients cost less than two analyses. A central-difference Jacobian is about
**{{ s.speedup }}× slower**, and it would get worse as we add members, because the adjoint cost
depends on the number of responses, not the number of variables.

## 6. Optimization

**Algorithm.** SciPy SLSQP with the analytic gradients. There are {{ s.n_design }} variables, 4 aggregated PDE
constraints (R2–R5; R1 is implied by R2) and {{ s.n_members }} explicit slenderness constraints.

**Scaling.** Variables are scaled as $$x = d/d_{ref}$$ and constraints are written as $$g/g_{lim} - 1 \le 0$$.
The objective is divided by the starting mass. Our first runs used $$d_{ref} = d_0$$ for every variable.
Since the camber starts at $$c = 0$$, its scale was zero, so the optimizer could never move it. Nothing
crashed: the run converged happily with $$c = 0$$ at 3,486 kg of steel. We spotted it because the camber
column of the history never changed. The camber now uses a 1 m scale, and the same problem goes to
{{ s.opt_steel }} kg.

<figure><img src="assets/fig/convergence.png" alt="convergence history">
<figcaption>Convergence of the main run: steel mass (left) and largest constraint violation (right).
In the first ~60 iterations SLSQP trades feasibility for mass, so the mass dips below the start. It then climbs back as the fatigue violation is removed, and it settles once every constraint is satisfied.</figcaption></figure>

**Several starts.** The problem is nonconvex in $$H$$ and $$c$$, so we ran four very different starting
designs. All four reached the same optimum to the kilogram (table below), which increases confidence in the optimized solution. However, global optimality cannot be guaranteed for this parameterization.

{% include runs_table.md %}

### Active constraints and multipliers

SLSQP in SciPy does not return multipliers, so we recovered them after convergence. We take the
active set (constraints with $$g > -2\times10^{-4}$$, plus bounds that are hit) and solve the
stationarity condition $$\nabla f + \sum_i \mu_i \nabla g_i = 0$$ with non-negative least squares. The
residual is {{ s.kkt_residual }}, compared with $$\lVert\nabla f\rVert = {{ s.kkt_gradnorm }}$$. The small residual indicates that the KKT stationarity condition is approximately satisfied. The recovered multipliers are non-negative.


{% include kkt_table.md %}

By the sensitivity interpretation of the multipliers, the slenderness multipliers add up to an estimated
saving of **{{ s.R6_210_pred }} kg** if the limit were relaxed from 200 to 210. We checked this by
re-optimizing with $$L/r_g \le 210$$, which saved **{{ s.R6_210_actual }} kg**. Dropping R6 altogether
saves {{ s.R6_cost }} kg, but then the bracing ends up with $$L/r_g = $$ {{ s.noR6_slender }}, which
nobody would build.

<figure><img src="assets/fig/radii.png" alt="optimized radii">
<figcaption>Optimized radius of every member, grouped. The dashed line is the 50 mm starting size.</figcaption></figure>

{% include groups_table.md %}

**Engineering reading.**

- Fatigue governs almost all load-carrying members, each within a few percent of 53.3 MPa. That is
  what a fully stressed design looks like.
- The **floor beams** have the widest spread of sizes, {{ s.fb_rmin }} to {{ s.fb_rmax }} mm. The segments under the
  middle stringers carry the largest bending moments in the whole structure. The 8 segments at the two
  end lines sit directly on the supports, carry no load, and drop to the 10 mm lower bound.
- **Bracing and top struts** carry under a few kN. Without R6 the optimizer shrinks them to almost
  nothing. With R6 their size is set purely by their length, which is the classic lesson that an optimizer
  removes whatever the load cases do not ask for.
- The **camber goes to its 1.5 m bound**. A deeper truss at midspan, where the bending moment is
  largest, lowers the chord forces there. Shallow ends keep the end verticals short, so they stay
  stocky. The multiplier says each extra metre of camber would save roughly {{ s.camber_kg }} kg, so the bound is
  a real (aesthetic) cost.
- The **lowest frequency drops** from {{ s.init.f1 }} Hz to {{ s.opt.f1 }} Hz but stays well above the 3 Hz
  limit. It never became active.

## 7. Nonlinear component: linear buckling (N1, route S1)

We used route S1. First we compute the static solution under the full design load and the axial
force in every element. From those we assemble $$\mathbf{K}_G$$ and find the largest $$\mu$$ of
$$(-\mathbf{K}_G)\boldsymbol\psi = \mu\mathbf{K}\boldsymbol\psi$$ (Arnoldi on $$\mathbf{K}^{-1}\mathbf{K}_G$$,
reusing the LU factors). The requirement is $$\alpha_{cr} = 1/\mu_{max} \ge 3$$. The gradients follow
section 5, including the adjoint through $$\mathbf{u}$$. The buckling formulation is checked by
V4, and its gradient by V6.

**With vs. without R5.** The two optimizations ("All requirements" and "Without R5" in the table above)
give the *same* design, {{ s.opt_steel }} kg with $$\alpha_{cr} = {{ s.opt.alpha_cr }}$$. R5 is not active.

**Why not?** The critical mode is a sideways bow of the compressed verticals one panel in from each
support (switch the viewer to *Buckling mode 1*). Those members are already held stocky by fatigue
and by R6. Even with R6 removed, $$\alpha_{cr}$$ only drops to {{ s.noR6_alpha }}. Physically, panel B
of the project notes says a member with a small initial bow sees it amplified by
$$1/(1 - P/P_{cr}) = 1/(1 - 1/\alpha_{cr})$$. At our optimum that is only **{{ s.amp_opt }}×**, so the
linear analysis is trustworthy and no geometrically nonlinear check is needed at the design load.

**Showing the component does work.** A requirement that is never active could hide a broken
implementation, so we tightened R5 to see whether the optimizer responds:

<figure><img src="assets/fig/alpha_sweep.png" alt="buckling sweep">
<figcaption>Optimized steel mass, end depth H and lowest frequency as the buckling requirement is tightened.</figcaption></figure>

Above $$\alpha_{cr} \approx 10$$ the requirement becomes active. The optimizer answers mainly by making
the truss **shallower** ($$H$$ = {{ s.alpha20_H }} m at $$\alpha_{cr} \ge 20$$), which shortens the critical
verticals, and the extra steel is modest ({{ s.alpha20_extra }} kg at $$\alpha_{cr} \ge 20$$). This also shows the
KS aggregate at work: for $$\alpha_{cr} \ge 12$$ the true value is {{ s.alpha12_actual }}, slightly conservative, because
several buckling modes are almost equal.

## 8. Results

The full comparison is the table under the viewer in section 1. In short: the optimized bridge
passes all six requirements. Fatigue (R2) and slenderness (R6) are active, together with the
camber bound. R1, R3, R4 and R5 have margin.

## 9. Bonus

We did not attempt the bonus items.

## 10. Limitations, reproducibility and AI use

### Limitations

- **One load case.** Wind, half-span crowd loading and vertical/lateral pedestrian dynamics are not
  included. The lightly sized bracing is only as good as R6. A real design would add these cases,
  and the bracing would probably grow.
- **Joints are idealized** as rigid points at centreline intersections. Real CHS joints have
  eccentricity and much lower fatigue detail categories than the parent tube, so 53.3 MPa is
  optimistic for the welds.
- **Continuous radii.** Real tubes come in catalogue sizes. Rounding each radius up would cost
  some mass, and we did not do that step.
- **The deck adds no stiffness** (option D2). Modelling it with shells (D1) would reduce
  deflections, and it might let the stringers shrink.
- **Linear buckling only.** We justified this above with the amplification factor, but did not run
  route S2.
- **The KS aggregation is conservative**, by up to about 10 % on stress. The true peak stress at the optimum is {{ s.stress_margin_pct }} % below the limit, so a few percent of
  mass is left on the table. A continuation in $$\rho$$ would recover part of it.

### Reproducibility

```
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the verification ladder, the gradient check, all optimizations and
`export_site.py`. That last step writes `assets/results.json` (for the viewer),
`_data/summary.json` (every number quoted in the text) and the tables in `_includes/`. Results on
this page are never typed in by hand. The only exception is the 3,486 kg in the camber-bug story, which
comes from the broken early run. The full run takes about 15 minutes on a laptop.

| File | What it does |
|---|---|
| `src/element.py` | Frame element in JAX: stiffness, mass, geometric stiffness, loads, stress, and the element-level vector–Jacobian products |
| `src/frame.py` | Sparse assembly, static / modal / buckling solves |
| `src/bridge.py` | Geometry, loads, constraints and adjoint gradients |
| `verify.py`, `gradcheck.py` | Ladder V1–V5, gradient check V6 |
| `optimize.py` | SLSQP runs, uniform-design scan, KKT multipliers |
| `export_site.py` | Viewer data, figures and report tables |
| `assets/viewer.js` | three.js comparison viewer |

### AI-use statement

We used a coding agent (Claude) to write
first drafts of the element routines, the assembly and solver code, the optimization scripts and
the three.js viewer. We did not take its numbers on trust. The expected values in the verification
ladder are textbook closed-form results, and every gradient is checked against finite differences
(V6). The bug that slipped through at first was the camber scaling described in section 6: the optimizer ran
and "converged", but the camber variable could not move. It was caught by checking the optimization
history, not by the ladder. We also had to think about how to set up V2 in a rotated frame, because
fixing global $$u_y, u_z$$ at a roller is not rotation-invariant. The supports we chose mean the
same thing in any orientation.

## References

- Project 4 notes, *An Introduction to Optimization for Mechanical Engineers* (2025), including the footbridge specification.
- Przemieniecki, J. S. (1968). *Theory of Matrix Structural Analysis*. McGraw-Hill. (frame stiffness, mass and geometric stiffness matrices)
- Kreisselmeier, G., & Steinhauser, R. (1979). Systematic control design by optimizing a vector performance index. *IFAC Proceedings*, 12(7), 113–117.
- Seyranian, A. P., Lund, E., & Olhoff, N. (1994). Multiple eigenvalues in structural optimization problems. *Structural Optimization*, 8, 207–227.
- Bruyneel, M., & Duysinx, P. (2005). Note on topology optimization of continuum structures including self-weight. *Structural and Multidisciplinary Optimization*, 29, 245–256.
- Kraft, D. (1988). A software package for sequential quadratic programming. DFVLR-FB 88-28. (SLSQP)
- AISC 360-16, *Specification for Structural Steel Buildings*, Section E2 (slenderness limits).
