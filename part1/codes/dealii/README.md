# ldg1d: LDG schemes for the Airy and KdV equations in deal.II

**Author:** Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)

This folder holds an independent finite-element implementation, written with deal.II 9.7.1, of the local
discontinuous Galerkin (LDG) schemes of the Airy project. Its purpose is to cross-validate the Julia
implementation with a code that shares nothing with it except the conventions of `CONVENTIONS.md`: the
periodic mesh, the finite elements, the quadratures and the assembly of the face terms are those of deal.II,
the eigenvalues come from LAPACK, the sparse solves from UMFPACK and the KdV time integration from SUNDIALS
ARKODE. The single program `ldg1d` does three things. It compares the spectrum of the assembled Airy operator
with the Bloch symbol of the conventions, it integrates the Airy equation in time against exact solutions,
and it follows a KdV solitary wave once around a periodic domain while recording its error and its invariants.

## The scheme

The mesh is a uniform periodic partition of `[0, L)` into `m` cells of length `h = L/m`, and the discrete space
consists of the polynomials of degree at most `n` on every cell. The basis is `FE_DGQLegendre(n)`, the Legendre
polynomials orthonormal on each cell; the Lagrange basis at the Gauss–Lobatto points serves only to check that
nothing depends on the basis. In the notation of the conventions, the program assembles the following objects
(rows of the matrices are test functions, columns are trial functions).

```text
trace           χ*(δ) = (1 − δ) χ⁻ + δ χ⁺        χ⁻ from the left cell, χ⁺ from the right cell
jump            [χ] = χ⁻ − χ⁺
DG derivative   ∫_K q v = −∫_K u v' + u*(x_{K+1}) v(x_{K+1}⁻) − u*(x_K) v(x_K⁺)   for every cell K
matrices        M q = G_δ u,    D_δ = M⁻¹ G_δ
Airy            u_t + u_xxx = 0,   u_t = −L u,   L = D_α D_β D_γ    (traces p*(α), q*(β), u*(γ))
KdV             u_t + 6 u u_x + u_xxx = 0,   M u_t = −G_α p − N(u),   p = D_β q,   q = D_γ u
                N(u)_i = −Σ_K ∫_K 3 u² φ_i' + Σ_interfaces f̂ [φ_i],   f̂ = (u⁻)² + u⁻ u⁺ + (u⁺)²
```

The trace `f̂` is the energy-conservative trace of the flux `f(u) = 3u²`: the cell integrals and the face terms of
`N(u)` cancel exactly in `uᵀ N(u)`, so the nonlinear term neither creates nor destroys the L² norm.

## Building

The program needs deal.II 9.7 or later configured with LAPACK, UMFPACK and SUNDIALS. The recorded results were
computed with deal.II 9.7.1 and SUNDIALS 7.1.1, and the program also builds with deal.II 9.8.0 (pass
`-DDEAL_II_DIR=...` to `cmake` when deal.II is not installed in a standard place). The layout is that of the
tutorial programs of deal.II: one `CMakeLists.txt` that calls the deal.II autopilot, the sources in `src/`, and an
out-of-source build in `build/`, which git ignores.

```sh
cd codes/dealii
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

A Debug build (`-DCMAKE_BUILD_TYPE=Debug`) runs with every internal assertion of deal.II switched on, which
catches, for instance, a matrix entry missing from the sparsity pattern; the assembly was validated this way. It
is ten to thirty times slower than the Release build.

## Running

```sh
build/ldg1d                  # the three parts in turn, about three and a half minutes
build/ldg1d spectrum         # one part only: spectrum, airy or kdv
build/ldg1d --quick          # reduced lists of cases, a smoke test
build/ldg1d --results DIR    # write the CSV files to DIR instead of results/
```

By default the CSV files go to the `results/` folder of the project, whose path is fixed when `cmake` configures
the build; `make run` inside `build/` runs the full program. Each spectral case prints PASS or FAIL, a failed
check of the time integrations prints a FAIL line under its case, and the exit status is 0 only when every check
passes. The program is serial: it uses one thread and does not initialise MPI, since it needs no MPI and no PETSc
object, and since the MPI start-up without `mpirun` blocked on this machine.

## The three parts and their files

**Spectrum.** For the degrees `n = 1, ..., 4`, the trace triples `(α, β, γ) = (1, 1, 0)`, `(1/2, 1/2, 1/2)`,
`(3/4, 3/4, 1/4)`, `(1, 0, 1)` and `m = 8, 12, 16` cells on `[0, 2π)`, the program assembles `L`, computes all its
`m(n + 1)` eigenvalues with LAPACK, and computes, from the cell matrices of the same assembly, the eigenvalues of
the Bloch symbol at the phases `θ_l = 2πl/m`:

```text
L(θ) = A_α(θ) A_β(θ) A_γ(θ),    A_δ(θ) = M_K⁻¹ B_δ(θ),    z = e^{iθ},
B_δ(θ) = −Dᵀ + ρ ((1 − δ) ρᵀ + δ z ℓᵀ) − ℓ ((1 − δ) z⁻¹ ρᵀ + δ ℓᵀ).
```

The two sets are matched one to one, pairs being taken in order of increasing distance, and the largest distance,
divided by the spectral radius, must stay below `1e-10`. Three further checks run on every case. Each entry of
`G_δ` is compared with its block-circulant form, the diagonal block `−Dᵀ + (1 − δ) ρρᵀ − δ ℓℓᵀ`, the block of the
right neighbour `δ ρℓᵀ` and that of the left neighbour `−(1 − δ) ℓρᵀ`, the periodic neighbours included. The
global spectrum is recomputed in the Gauss–Lobatto Lagrange basis. Finally, the number of stationary modes
(eigenvalues with `|λ| < 1e-8 ρ(L)`) and the smallest real part are recorded; stability requires `Re λ ⩾ 0`.

| File | Content |
| --- | --- |
| `dealii_spectrum_n<n>_m<m>_<traces>.csv` | All eigenvalues `λ` of `L` for one case, with `ω = −iλ`, each matched with its Bloch eigenvalue. Columns `l, theta, k, re_lambda, im_lambda, re_omega, im_omega, re_lambda_bloch, im_lambda_bloch, abs_diff`, where `θ = 2πl/m` is mapped to `(−π, π]` and `k = θ/h`; the comment lines give `n, m, L, h` and the traces. The tag `<traces>` is `a1_b1_g0`, `a0p5_b0p5_g0p5`, `a0p75_b0p75_g0p25` or `a1_b0_g1`. |
| `dealii_spectrum_check.csv` | One line per case: spectral radius, largest matching distance (absolute and relative), Hausdorff distance, block-structure defect, distance to the spectrum in the Lobatto basis, `min Re λ / ρ(L)`, number of stationary modes, pass. |
| `dealii_cell_matrices.csv` | The reference matrices `M, D, ρ, ℓ` on `[0, 1]` in the basis `φ_l(ξ) = P_l(2ξ − 1)` of the conventions, obtained by rescaling the orthonormal Legendre basis of deal.II, beside their exact values `M = diag(1/(2l + 1))`, `D(l, r) = 2` for `r > l` with `r − l` odd, `ρ = 1`, `ℓ(l) = (−1)^l`, for `n = 1, ..., 4`. |

**Airy.** The linear system `u_t = −L u` is integrated by two A-stable implicit methods whose matrices are
factorised once by UMFPACK: the Crank–Nicolson method, `(I + Δt L/2) u^{k+1} = (I − Δt L/2) u^k`, and the
two-stage Gauss method of order four, whose two stages are solved together as one sparse system of size `2N`.
Both preserve `uᵀMu` exactly when `L` is skew-adjoint in the `M` inner product (the conservative traces
`β = 1/2`, `α + γ = 1`), so that the drift of the norm measures the dissipation of the space discretisation
alone. The spatial study uses the Gauss method with a step too small for its error to matter (`Δt = 1e-3` for the
sine, `1e-4` for the Gaussian), on two data: `u0 = sin x` with the exact solution `sin(x + t)` at `T = 1`, and the
periodised Gaussian `u0 = Σ_j exp(−(x − π − 2πj)²)`, evolved exactly through its Fourier series, at `T = 1`. The
temporal study takes `u0 = sin x`, `n = 4`, `m = 128` and the traces `(1, 1, 0)`, and halves the step for each
method.

| File | Content |
| --- | --- |
| `dealii_airy_errors.csv` | Columns `datum, integrator, n, alpha, beta, gamma, m, h, dt, steps, T, l2_error, rate, mass_change, l2_norm_rel_change`; `rate` is the base-2 logarithm of the error ratio between `m/2` and `m`, `mass_change` is `∫u_h(T) − ∫u_h(0)` and `l2_norm_rel_change` is `‖u_h(T)‖/‖u_h(0)‖ − 1`. |
| `dealii_airy_time_order.csv` | Columns `datum, integrator, n, alpha, beta, gamma, m, dt, steps, T, l2_error, rate`, the rate now between `Δt` and `Δt/2`. |

**KdV.** The solitary wave `u = (c/2) sech²((√c/2)(x − ct − x0))`, with `c = 1` and `x0 = 20`, travels once around
the periodic interval `[0, 40)` (`T = 40`). ARKODE integrates the semi-discrete system with the additive
Runge–Kutta pair ARK4(3)6L[2]SA of Kennedy and Carpenter, implicit in the dispersive part `f_I(u) = −L u` and
explicit in the nonlinear part `f_E(u) = −M⁻¹ N(u)`. The implicit stages require the solution of
`(I + γ L) x = b`, with `γ = Δt a_ii` chosen by ARKODE; the program receives `γ` through the preconditioner
callbacks of deal.II's `SUNDIALS::ARKode`, factorises `I + γL` with UMFPACK whenever `γ` changes by more than a
relative `1e-9` (so that a step shortened by round-off at an output time reuses the factorisation), and its custom
linear solver applies this inverse followed by one step of iterative refinement against the operator passed by
ARKODE, which reduces the effect of such a mismatch to its square. The main runs use a fixed
step `Δt = 0.5 / ceil(0.5 (2n + 1) / (0.2 h))`, a CFL condition for the explicit flux term (`|f'(u)| = 6|u| ⩽ 3`)
under which the output interval `0.5` is a whole number of steps. Halving this step changes the final errors by
`4e-3` relative for `n = 3`, `m = 400`, and by less than `3e-4` relative in the other cases tried. Adaptive steps
with tight tolerances would be far more expensive: the error controller then resolves the stiff and purely
dispersive spurious modes, whose amplitude is of the order of the projection error and whose frequencies grow like
`h⁻³`. Two short adaptive runs (`T = 5`, `rtol = 1e-9`, `atol = 1e-11`, `m = 50`) are kept as controls, because
they integrate the semi-discrete system itself and so show its own invariants. The reference solution is the
solitary wave periodised over its images `x0 + 40j`; it differs from the periodic travelling wave by terms of the
order of `exp(−20) ≈ 2e-9`.

| File | Content |
| --- | --- |
| `dealii_kdv_n<n>_m<m>_<traces>_<stepping>.csv` | One run in time, every `0.5`: columns `t, l2_error, mass, l2_norm, mass_drift, l2_norm_drift, steps`, the drifts being relative to `t = 0`; `<stepping>` is `fixed` or `adaptive`. |
| `dealii_kdv_summary.csv` | One line per run: final and largest error, rate between `m/2` and `m`, largest mass and norm drifts, final norm drift, and the ARKODE counts (steps, attempts, failed error tests, evaluations of `f_E` and `f_I`, preconditioner solves), the number of UMFPACK factorisations and the run time. |

## Periodicity and the face terms

The mesh comes from `GridGenerator::subdivided_hyper_cube` with `colorize = true`, so the point `x = 0` carries
boundary id 0 and the point `x = L` boundary id 1. The function `GridTools::collect_periodic_faces` matches the
two points, and `Triangulation::add_periodicity` registers the pair; both work in one dimension, after which every
cell has a left and a right neighbour through `cell->neighbor_or_periodic_neighbor(f)`, face 0 being the left end
of the cell and face 1 its right end. The face terms are assembled as in step-12, with `MeshWorker::mesh_loop` and
`FEInterfaceValues`, and `mesh_loop` treats the periodic face as an interior face. It visits every interior face
once, from the cell of smaller index, so the periodic face `x = 0 = L` is visited from the first cell, which lies
to the right of that interface, whereas every other face is visited from its left cell. The face workers therefore
never assume that the first cell of `FEInterfaceValues` is the left one: they read the orientation from the
outward normal of that cell, which points in the positive direction exactly when the cell carries `χ⁻`. With this
rule the periodic face needs no special treatment. The sparsity pattern is built explicitly from the neighbour
lists, so the periodic coupling is present by construction, and the block-structure check verifies the assembled
matrix entry by entry, the periodic blocks included.

## Round-off

The operator `L` has entries of the order of `h⁻³`, so that evaluating `L u` for a smooth `u` costs about
`ε ‖L‖ ‖u‖` in round-off, and the implicit solves amplify rounding errors by the condition number of `I + γL`,
about `γ ‖L‖`. Both grow by a factor of eight at each refinement of the mesh, and they set the floor of the time
integrations: mass, conserved exactly by the scheme, drifts by up to `1e-9` on the finest meshes, the Airy errors
stop decreasing between `1e-10` and `7e-10` depending on the case, and the KdV error on the finest mesh (`n = 3`, `m = 400`) grows from `1.65e-8` at
`t = 1` to `2.2e-8` at `T = 40`, while on the mesh `m = 200` it stays at `2.64e-7` throughout. The checks of mass
and norm conservation therefore use the tolerance `1e-8`, above the round-off and far below any defect of the
discretisation.

## Results of the run of 10 October 2026

The spectral cross-check passes in all 48 cases. The largest relative distance between the global spectrum and
the Bloch spectra is `4.4e-15` (the Hausdorff distance is the same), the block structure of `G_δ` holds to
`1.8e-15` relative to its largest entry, and the spectrum in the Lobatto basis agrees to `4.8e-15`. A separate
NumPy computation of the Bloch symbol from the exact matrices of the conventions, with no deal.II involved,
reproduces all 48 spectra to `4.3e-15`, and the cell matrices agree with the conventions to `2.7e-15`. All four
trace triples are spectrally stable (`min Re λ / ρ(L) ⩾ −7e-17`). The central triple `(1/2, 1/2, 1/2)` has two
stationary modes for every `n` (the constant and one spurious mode, at `θ = π` for even `n` and at `θ = 0` for odd
`n`), and the other three triples have only the constant, in agreement with the characterisation of the stationary modes in the article. The triples `(1, 1, 0)`
and `(1, 0, 1)` have the same spectrum, to `4.1e-15`, as the cyclic invariance of the dispersion relation requires.

In the Airy runs, the traces `(1, 1, 0)`, `(1, 0, 1)` and `(3/4, 3/4, 1/4)` converge at the optimal order `n + 1`
(for instance `n = 4`, sine, `m = 64`: error `2.4e-10`, rate 5.02); for `n = 1` the Gaussian converges faster, at
rates between 2.2 and 2.7, because over the time `T = 1` the dispersion error of its short waves, of higher order
in `h`, still dominates. The central traces are optimal for even `n` (rates approaching 3 for `n = 2` and 5 for `n = 4`) and
lose accuracy for odd `n`, with rates between 0.6 and 1.7 for `n = 1` and irregular rates between 0.8 and 4.5 for
`n = 3`. Mass is conserved to round-off in every run. The L² norm is conserved to round-off (at most `6e-11`) by
the conservative traces `(1/2, 1/2, 1/2)`, and it decreases for the traces `(1, 1, 0)` and `(3/4, 3/4, 1/4)`,
which dissipate energy by the energy identity of the scheme, until the decrease falls below the round-off on the finest meshes. The
Crank–Nicolson method shows order 2.000 and the Gauss method order 4.0 (from 3.98 to 4.03).

In the KdV runs with fixed steps (`T = 40`), the final errors for the traces `(1, 1, 0)` are, for `m = 100, 200,
400`: `6.3e-2, 8.2e-3, 1.0e-3` for `n = 1`; `2.6e-4, 1.6e-5, 1.8e-6` for `n = 2`; `4.3e-6, 2.6e-7, 2.2e-8` for
`n = 3`. Over this long time the error of the physical branch, of relative order `h^{2n+1}` per unit time (Theorem A
of the article), dominates on the coarse meshes (rate 2.95 for `n = 1`, 4.02 for `n = 2`), until the projection error, of
order `h^{n+1}`, takes over; on the finest mesh for `n = 3` the round-off described above lowers the rate to 3.57.
The central traces give `7.9e-5, 9.3e-6, 1.2e-6` for `n = 2`. Mass is conserved to round-off (relative drift at
most `1.5e-9`, growing like `h⁻³`). The L² norm decreases for `(1, 1, 0)`, by `6.8e-3` (`n = 1`, `m = 100`) down to
`8e-10` (`n = 3`, `m = 200`), which is the dissipation of the scheme. For `(1/2, 1/2, 1/2)` it changes by
`1.2e-8, 4.3e-10, 1.2e-10` only. On the two coarser meshes this change comes from the time integration, the
L-stable implicit stages damping the stiff modes that the step does not resolve, and halving the step reduces it
to `8.7e-10` and `2.9e-11`; on the finest mesh it is at the level of the round-off, which there also shows in the
mass (`1.1e-10`). The adaptive control runs confirm that the semi-discrete scheme with the traces
`(1/2, 1/2, 1/2)` conserves the L² norm, to `9e-13` at `T = 5`, while the traces `(1, 1, 0)` dissipate it
(`9.3e-5` at `T = 5`, `m = 50`).
