**Author:** Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)

# Julia solvers and experiments for LDG schemes of the Airy and KdV equations

The module `AiryDG.jl` implements, in the conventions of `CONVENTIONS.md`, the local
discontinuous Galerkin (LDG) discretisation of the Airy equation `u_t + u_xxx = 0` and of the
KdV-type equation `u_t + (a u²)_x + ε u_xxx = 0` (KdV: `a = 3`, `ε = 1`) on a uniform periodic mesh of
`m` cells of size `h`, polynomial degree `n`, shifted Legendre basis `φ_l(ξ) = P_l(2ξ − 1)` on `[0, 1]`
and traces `χ* = (1 − δ)χ⁻ + δχ⁺`. A DG function is stored as an `(n+1) × m` matrix of Legendre
coefficients, one column per cell. The module provides the exact cell matrices, the DG derivative
`𝒟_δ` and products of DG derivatives as sparse matrices (the Airy operator is `L = 𝒟_α 𝒟_β 𝒟_γ`, the
scheme `u_t = −L u`), the Bloch symbols `A_δ(θ) = (1/h) M⁻¹ B_δ(θ)` and their products, the exact linear
evolution `exp(−tL)` by an FFT over the cells and one matrix exponential per Bloch block, the exact
Fourier solution of the Airy equation, the nonlinear term with the energy-conservative flux
`(a/3)((u⁻)² + u⁻u⁺ + (u⁺)²)` or the local Lax–Friedrichs flux, the integrators ETDRK4 (dispersion
exact per Bloch block, φ-matrices in 128-bit arithmetic), KenCarp4 (IMEX, from OrdinaryDiffEqSDIRK),
two-stage Gauss–Legendre, RK4, SSPRK3, backward Euler and BDF2, the exact one- and two-soliton
solutions, and the invariants mass, `∫u²` and `H = ∫(ε q²/2 − (a/3)u³)` with `q = 𝒟_γ u`.

The packages are pinned, with all their dependencies, in `Project.toml` and `Manifest.toml` of this
folder: FFTW 1.10.0, OrdinaryDiffEq 7.8.2 with OrdinaryDiffEqSDIRK 2.9.11 (KenCarp4), LinearSolve 5.21.0
(KLU) and GenericSchur 0.6.0, which supplies the eigenvalues of BigFloat matrices. The command
`julia --project=. -e 'using Pkg; Pkg.instantiate()'` installs them.

## Running

From this folder, in its environment and with as many threads as cores:

```text
julia --project=. -t auto run_tests.jl                 29 checks, prints "k/k checks passed"
julia --project=. -t auto run_e1_fourier_mode.jl       E1, about 5 s
julia --project=. -t auto run_e2_wave_packet.jl        E2, about 10 s
julia --project=. -t auto run_e3_stationary_modes.jl   E3, about 6 s
julia --project=. -t auto run_e4_energy.jl             E4, about 7 s
julia --project=. -t auto run_e5_transient_growth.jl   E5, about 10 s
julia --project=. -t auto run_e6_kdv.jl                E6, about 1.5 min; parts: soliton invariants collision zk zkrec
julia --project=. -t auto run_e7_time_stepping.jl      E7, about 25 s
julia --project=. -t auto run_e8_transport.jl          E8, about 1.5 min; parts: a b c
julia --project=. -t auto run_pedagogy.jl              data of the pedagogical figures, about 10 s
julia --project=. -t auto run_e9_ghost.jl              E9, the ghost Airy wave of the central scheme, about 6 s
```

Every driver writes its CSV files to `../../results/` (one header line, comma separated) and prints a
summary. `fig_data_theory.jl` in this folder prepares figure data from the same module and is
documented in its own header.

## Outputs

| Driver | File | Content |
| --- | --- | --- |
| `run_tests.jl` | `spectrum_check.csv` | global m-cell spectrum against the union of the Bloch spectra at `θ = 2πl/m`, Float64 and 128-bit, per trace set, `n`, `m`: largest normwise and relative eigenvalue error |
| `run_e1_fourier_mode.jl` | `e1_fourier_mode.csv` | `cos x` under traces (1, 1, 0), `n = 1..4`, `m = 4..128`: measured decay `−Im ω_h/k³` and phase error `Re ω_h/(−k³) − 1`, from the eigenvalue, from the asymptotic formula, and the double-precision whole-mesh measurement |
| `run_e2_wave_packet.jl` | `e2_dispersion.csv`, `e2_wave_packet.csv`, `e2_speeds.csv`, `e2_spacetime.csv`, `e2_snapshots.csv` | physical branch (frequency, damping, group velocity, overlap) for `n = 1..4`; packet centroid, ray prediction, peak envelope and `L²` norm in time; fitted speeds; envelope on a space–time grid; `u` at three times |
| `run_e3_stationary_modes.jl` | `e3_stationary_modes.csv`, `e3_kernels.csv`, `e3_snapshots.csv` | grid-scale Bloch content at `θ* = π` (`n` even) or `θ* = 0` (`n` odd) in time, its coefficient on the stationary modes; kernel dimensions and slowest decay rates; `u_h − Π u_exact` at four times |
| `run_e4_energy.jl` | `e4_energy.csv`, `e4_summary.csv` | `‖u(t)‖/‖u(0)‖` for six trace sets and three data; spectral abscissa, worst-case growth, energy identity at `t = 0` |
| `run_e5_transient_growth.jl` | `e5_transient_growth.csv`, `e5_summary.csv` | `G(θ) = max_t ‖exp(−tL(θ))‖` and the maximising `t/h³` for (1, 1, 0), (0, 1, 1), (1, 0, 1), `n = 1..3`; supremum, mesh maxima, dense 16-cell check |
| `run_e6_kdv.jl` | `e6_soliton.csv`, `e6_soliton_summary.csv`, `e6_invariants.csv`, `e6_collision.csv`, `e6_collision_spacetime.csv`, `e6_zk.csv`, `e6_zk_spacetime.csv`, `e6_zk_recurrence.csv`, `e6_zk_recurrence_spacetime.csv` | KdV soliton under refinement (error, phase, amplitude, drifts of the invariants); three schemes by three integrators; two-soliton collision; Zabusky–Kruskal invariants, space–time samples, and the run to `32 t_B` with the share of energy in the first Fourier mode and the distance to the best translate of the initial state |
| `run_e7_time_stepping.jl` | `e7_spectral_radius.csv`, `e7_stability_limits.csv`, `e7_amplitude_loss.csv` | `ρ(L)h³`; measured and predicted explicit limits of RK4 and SSPRK3; amplitude loss and frequency of the physical mode under backward Euler, BDF2 and Gauss–Legendre |
| `run_pedagogy.jl` | `ped_kernel_modes.csv`, `ped_parity.csv`, `ped_folded.csv`, `ped_unfolded.csv`, `ped_jumps_profile.csv`, `ped_jumps_nodes.csv`, `ped_jumps_theta.csv` | the kernel vector of `A_δ(z*)` continued by `z*` over six cells (`n = 2`, `δ = 1/4, 1/2, 3/4`); the frequencies of the central scheme for `n = 1, 2`; the five branches of `(1,1,0)`, `n = 4`, folded and unfolded with the share and rank of the physical mode; the physical eigenvector of `(1,1,0)`, `n = 1`, its images `q`, `p` and their jumps, and the relative jumps against `θ` for `n = 1, 2` |
| `run_e8_transport.jl` | `e8_spectral.csv`, `e8_growth.csv`, `e8_growth_summary.csv`, `e8_kdv_background.csv` | `u_t + c1 u_x + c3 u_xxx = 0` with a transport trace `η`: spectral abscissa `sup Im ω` against `h` (physical and computational branches, order, ratio to the prediction); norm histories against the abscissa of the mesh; KdV on the background `u = 1` with the LLF and the conservative flux against the linear evolutions with `η = 0` and `η = 1/2` |
| `run_e9_ghost.jl` | `e9_ghost_branches.csv`, `e9_ghost_spacetime.csv`, `e9_ghost_snapshot.csv`, `e9_ghost_cells.csv`, `e9_ghost_convergence.csv` | the central scheme `(1/2,1/2,1/2)`: the branch through `φ_n` near `θ₀` for `n = 1, 2, 3` against `(2n+1)³ s³`; a grid-scale packet `v₀(x)(−1)^j φ₂`, `n = 2`, `h = 1/8`, evolved exactly to `t = 4`, its envelope in space and time, at `t = 4` against `v_t − 125 v_xxx = 0` and the Airy equation, `u_h` on fourteen cells about the crest, and the gap to the ghost equation for `h = 1/4, 1/8, 1/16` |

Rates and errors in E1 are relative to `k³`; times in E3 to E5 are also given in units of `h³`, the
natural time scale of the computational modes. The space–time files of E6 are in wide format: the
leading columns name the instant (and the field or the mesh), and each further column, headed `x=...`,
holds the solution at that abscissa. The figures of the numerical section are drawn from these files by
`figures/scripts/fig_numerics.py`, and the pedagogical figures from the `ped_*.csv` files by
`figures/scripts/fig_pedagogy.py`.
