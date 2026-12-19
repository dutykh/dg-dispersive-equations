<!-- Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE) -->

# Part I: spurious modes, dissipation and stability of LDG schemes for dispersive equations

![On the left, a discontinuous piecewise polynomial on three cells with its two values at a node and the numerical trace between them; on the right, the LDG scheme for the Airy equation drawn as a cascade of three discrete derivatives with the traces gamma, beta and alpha, each receiving the jump of its input](../docs/scheme.svg)

The objects of the article (the figure `figures/fig_scheme.pdf`). On the left, a discontinuous function of degree two on three cells: at the node `x_{j+1}` it has the value `u⁻` from the left and the value `u⁺` from the right, and the numerical trace `u*(δ) = (1 − δ) u⁻ + δ u⁺` lies between them. On the right, the local discontinuous Galerkin (LDG) scheme for the Airy equation as a cascade of three discrete derivatives with the traces `γ`, `β` and `α`: each of them differs from the upwind derivative by a multiple of the jump `J` of its input, and the error of the scheme is decided by how these three jumps are passed along the cascade.

This folder holds the code and the recorded results of the article *Spurious modes, dissipation and stability of local discontinuous Galerkin schemes for dispersive equations* by Denys Dutykh (Khalifa University of Science and Technology, 2026, submitted for publication). It redraws the 16 figures of the article from the recorded results, repeats every computation behind them with a Julia solver and, for the cross-validation, with a second code written with the finite element library deal.II, and holds the verifications in exact arithmetic of the statements that the article proves with the help of a computer. Every assertion that the article says was verified twice is computed here by two separate programs.

## The schemes and the results

The article studies the LDG schemes for the linearised Korteweg–de Vries equation and for its relatives of every odd order, on a uniform periodic mesh of cells of size `h`, with the polynomials of degree `n` on each cell:

```text
u_t + a u_x + b u_xxx = 0,          u_t + ∂ₓᴺ u = 0   (N odd).
```

Each derivative is discretised separately. The DG derivative with trace `δ` maps `u` to the discontinuous function `q` such that, on every cell `I_j = (x_j, x_{j+1})` and for every polynomial `v` of degree `n`,

```text
∫ q v dx  =  − ∫ u v′ dx  +  u*(x_{j+1}) v(x_{j+1}⁻)  −  u*(x_j) v(x_j⁺),          u* = (1 − δ) u⁻ + δ u⁺,
```

the integrals running over `I_j`, and the Airy scheme with the traces `(α, β, γ)` reads `q = 𝒟_γ u`, `p = 𝒟_β q`, `u_t = −𝒟_α p`. On a Bloch wave of phase `θ = kh`, with `z = e^{iθ}`, the DG derivative acts through a matrix `A_δ(θ)` of size `n + 1`, and the Airy scheme through the product `L(θ) = A_α A_β A_γ`; the conventions shared by all the codes are those of `CONVENTIONS.md`.

The structure behind every result is that two DG derivatives with different traces differ by an operator of rank one that sees only the jump at the node, `A_δ = A_0 − δ j ⊗ J`. Its first consequence is the determinant of one DG derivative, here on cells of size one,

```text
det A_δ(z)  =  κ_n (1 − z⁻¹) ((1 − δ) + (−1)ⁿ δ z),          κ_n = (2n + 1)!/n!,
```

whose second zero `z* = −(−1)ⁿ (1 − δ)/δ` lies on the unit circle only for the central trace `δ = 1/2`. A scheme for the Airy equation therefore has a spurious stationary mode exactly when one of its traces is central. With `c_n(δ) = (1 − 2δ)^((−1)ⁿ)` and `C_n = (1/2) [n!/(2n + 1)!]²`, the error calculus (Theorem A of the article) gives the physical eigenvalue `λ_h` of a product of `N` DG derivatives with the traces `δ_1, …, δ_N`, none of them central when `n` is odd:

```text
λ_h(θ)/(iθ)ᴺ − 1  =  − i C_n S₁ θ^(2n+1)  +  C_n S₂ θ^(2n+2)  +  O(θ^(2n+3)),

S₁ = Σ c_k,          S₂ = − N(n + 1)/(2n + 3) + (1/2) Σ c_k² + (1/(2(2n + 1))) Σ c_k c_{k−1},
```

where `c_k = c_n(δ_k)` and the sums run over `k = 1, …, N` with the indices taken modulo `N`. A transport term with trace `η` (Theorem B) is seen through the eigenvectors of the dispersive part: its relative error at first order is `−i C_n c_T (kh)^(2n+1)`, with

```text
c_T = 1 − 2η   (n even),          c_T = (1 − 2δ_1 − 2δ_N + 2η)/((1 − 2δ_1)(1 − 2δ_N))   (n odd).
```

For odd degrees the word `(1, 0, 1)`, which has the same spectrum as the stable Yan–Shu word `(1, 1, 0)` for the Airy equation, thus becomes unstable with the upwind transport trace, for which `c_T = −3`.

## Quick start

From this folder, with Python 3 (SymPy, mpmath, NumPy, Matplotlib), Julia 1.13 and PARI/GP:

```sh
make figures       # the 16 figures of the article, from the recorded results, into figures/
make checks        # the exact checks c01-c13 (SymPy) and g01 (PARI/GP)
make second        # the second computations of checks/second/
make maple         # the independent checks m01-m07, for those who have Maple
make instantiate   # the Julia packages pinned in codes/julia/Project.toml and Manifest.toml
make tests         # the 29 tests of the Julia solver
make julia         # every simulation of the article again, into results/
make dealii        # build the deal.II code and run its three parts, into results/
```

On a desktop computer (Ubuntu 26.04, AMD Ryzen 9 9950X3D), the figures take about a minute, the exact checks two and a half minutes, the second computations five minutes (most of it for the series of the published formula up to the degree sixteen), the Maple checks a few seconds, the Julia tests forty seconds, the simulations six minutes with four threads, and the deal.II code three minutes once built.

## Contents

| Path | What it holds |
| --- | --- |
| `codes/julia/` | The Julia module `AiryDG.jl` (cell matrices, DG derivatives and their products, Bloch symbols, the exact linear evolution, the nonlinear KdV term with two fluxes, time integrators, exact solutions, invariants), its 29 tests, the drivers of the experiments E1 to E9 and of the data of the theoretical figures, and the pinned environment; its README describes each driver and each file it writes |
| `codes/dealii/` | The independent finite element code `ldg1d`, written with deal.II: the spectrum of the assembled Airy operator against the Bloch symbol, the Airy equation against exact solutions, and a KdV solitary wave once around the periodic domain; its README gives the build, the runs and the results |
| `checks/` | The verifications in exact arithmetic: `c01` to `c13` in Python with SymPy, built on the exact Bloch symbols of `ldg_symbol.py`, each printing "k/k checks passed"; `m01` to `m07`, the same statements again in Maple; `g01_gaps.gp`, the spectral gaps in PARI/GP; and `second/`, the second computations described below |
| `results/` | The recorded output of every computation, as CSV files with one header line (13 MB) |
| `figures/` | The 16 figures of the article, as vector PDF, and in `figures/scripts/` the scripts that draw them from the recorded results, with the figure style in `manuscript_style.py` |
| `CONVENTIONS.md` | The conventions shared by all the codes: mesh, basis, traces, DG derivative, Bloch symbol, equations, units |
| `Makefile` | The targets of the quick start |

## Figures

Each figure of the article is drawn by one script of `figures/scripts/` from the CSV files of `results/`, written by the computation named beside it; the files of each driver are listed in `codes/julia/README.md`.

| Figure | What it shows | Computed by | Drawn by |
| --- | --- | --- | --- |
| `fig_scheme.pdf` | A discontinuous function with its trace, and the Airy scheme as a cascade of three DG derivatives | (a schematic) | `fig_scheme.py` |
| `fig_kernel.pdf` | The second zero `z*(δ)` of the determinant of one DG derivative, and the kernel vector continued from cell to cell by it | `codes/julia/run_pedagogy.jl` | `fig_pedagogy.py` |
| `fig_parity.pdf` | The parity obstruction: the forced zero in the frequencies of the central scheme, for `n = 2` and `n = 1` | `codes/julia/run_pedagogy.jl` | `fig_pedagogy.py` |
| `fig_ghost.pdf` | The ghost Airy wave of the central scheme, a grid-scale packet that travels like `v_t − (2n + 1)³ v_xxx = 0` | `codes/julia/run_e9_ghost.jl` | `fig_pedagogy.py` |
| `fig_constants.pdf` | The dissipation `c_n(δ)` of one DG derivative, and the transport constant `c_T` of the three stable corner words | (closed forms) | `fig_pedagogy.py` |
| `fig_jumps.pdf` | The cascade of the Yan–Shu scheme `(1, 1, 0)` for `n = 1`: the physical eigenvector, its images and their jumps | `codes/julia/run_pedagogy.jl` | `fig_pedagogy.py` |
| `fig_calculus.pdf` | The relative error of the physical eigenvalue against the two terms of Theorem A, for five words and `n = 2, 3` | `codes/julia/fig_data_theory.jl` | `fig_theory.py` |
| `fig_corners.pdf` | The eight corner choices of traces and their stability, and an anti-palindromic word of length seven | (closed forms) | `fig_pedagogy.py` |
| `fig_stability.pdf` | The stable traces in three slices of the cube of traces, for `n = 1, 2` | `codes/julia/fig_data_theory.jl` | `fig_theory.py` |
| `fig_transport.pdf` | The instability caused by transport: the growth rate of `(1, 0, 1)` against `h`, the norm over long times, and the nonlinear KdV equation | `codes/julia/run_e8_transport.jl` | `fig_numerics.py` |
| `fig_unfolded.pdf` | The physical mode of `(1, 1, 0)` over the unfolded range of phases, for `n = 1, …, 6` | `codes/julia/fig_data_theory.jl` | `fig_theory.py` |
| `fig_folding.pdf` | The five branches of `(1, 1, 0)` for `n = 4`, folded and unfolded | `codes/julia/run_pedagogy.jl` | `fig_pedagogy.py` |
| `fig_packet.pdf` | A wave packet under `(1, 1, 0)`: its envelope, its centroid against the ray prediction, its norm | `codes/julia/run_e2_wave_packet.jl` | `fig_numerics.py` |
| `fig_stationary.pdf` | The spurious stationary mode in the computed solutions | `codes/julia/run_e3_stationary_modes.jl` | `fig_numerics.py` |
| `fig_growth.pdf` | Energy and transient growth for the Airy equation | `codes/julia/run_e4_energy.jl`, `codes/julia/run_e5_transient_growth.jl` | `fig_numerics.py` |
| `fig_kdv.pdf` | The KdV equation with `(1, 1, 0)`: two solitons, the experiment of Zabusky and Kruskal, and the phase error of a soliton | `codes/julia/run_e6_kdv.jl` | `fig_numerics.py` |

## The exact verifications

The checks `c01` to `c13` decide, in exact rational arithmetic and with symbolic traces where the statement has them, the finite assertions on which the proofs of the article rest or which confirm them: the rank-one structure of the symbol and its independence of the basis (`c01`), the determinant of one DG derivative and its stationary modes (`c02`, `c03`), the energy identity of the Airy scheme (`c04`), the cyclic invariance of the dispersion relation, which holds for the spectra and not for the operators (`c05`), the cubic dispersion relations of the corner words (`c06`), the exact series of the physical branch of `(1, 1, 0)` up to `n = 16` (`c07`), the error calculus of Theorem A for words of length up to four and `n ⩽ 3` (`c08`), the kernel vector and the alternative proofs of the determinant and of the error of one derivative (`c09`), the second-order transport law, lemma by lemma along its two proofs (`c10`, `c12`), the ghost wave of the central scheme and the strict dissipation of the traces `(α, α, 1 − α)` with `α > 1/2` (`c11`), and the middle trace of the fifth-order scheme (`c13`). The Maple checks `m01` to `m07` decide the same statements a second time, from cell matrices of their own.

The article says of five results that the finite computation behind them was carried out twice, and each of the two computations is here. The spectral gaps of the damping rates of `(1, 1, 0)` for `n = 4, 5, 6` are decided by resultants and root counts in PARI/GP (`g01_gaps.gp`) and again in SymPy (`second/resultants.py`); for `n = 4`, for instance, no eigenvalue has a real part between about 5473 and 10080, in units of `1/h³`, at any phase. The four terms of the asymptotic formula (69) of Le Roux (2022) are compared, for both quadruplets of traces and every degree `2 ⩽ n ⩽ 16`, with exact series of the physical frequency computed in the nodal conventions of that article (`second/nodal_series.py`, with the matrices of the scheme in `second/nodal.py`) and from the weak form in the Legendre basis (`second/jets.py`); both find the four terms right. For `n = 1` both find the last term wrong, and the true series of the proposition on linear elements is computed by `second/nodal_series.py` and again from the closed-form root of the quadratic dispersion relation (`second/nodal_degree_one.py`). The matrix at the phase π of the unstable word `110100010` for `n = 1` is computed by `second/nine_letter_word.py` and again by `second/resultants.py`, which also count the words of length nine without an anti-palindromic rotation. The exact series of the error calculus, for words of length up to four with `n ⩽ 3` and for `(1, 1, 0)` up to `n = 8`, are the checks `c07` and `c08` and their Maple twins `m04` and `m05`, and `second/jets.py` computes them a third time for further words.

## The simulations

The Julia solver `codes/julia/AiryDG.jl` computes every simulation of the article: the decay and the phase error of a Fourier mode (E1), a wave packet against its ray prediction (E2), the spurious stationary modes (E3), the energy (E4), the transient growth (E5), the KdV equation with one and two solitons and the experiment of Zabusky and Kruskal (E6), explicit and implicit time stepping (E7), the instability caused by transport, for the linear and the nonlinear equation (E8), and the ghost wave of the central scheme (E9). The linear evolutions are exact, by a Fourier transform over the cells and one matrix exponential per Bloch block; the KdV equation is integrated by ETDRK4 with the dispersion exact on each block, by the implicit-explicit KenCarp4 method, or by the two-stage Gauss–Legendre method. The deal.II code `codes/dealii/` shares nothing with the Julia solver but the conventions: it assembles the global operators from the finite elements of deal.II, compares their spectra with the Bloch symbols, integrates the Airy equation against exact solutions and follows a KdV solitary wave with the ARKODE integrator of SUNDIALS. The READMEs of the two folders describe each run and each file of results.

## Reproducing the results

The recorded results were computed in October 2026. With the pinned packages, the simulations give them back on the computer named above: of the 44 files written by the Julia drivers, 34 come out with every number identical, and in the other ten only quantities at the level of the rounding errors differ (drifts of the mass of order 10⁻¹⁶, a rate of change of the energy of order 10⁻¹¹ that vanishes in exact arithmetic, a distance at the floor 10⁻⁸ of its minimisation, deviations of order 10⁻⁵⁶ and errors of order 10⁻¹²⁰ in high precision), while one measured loss rate, of order 10⁻⁹, agrees to five digits. The deal.II program, built with deal.II 9.8.0, gives back its recorded results, computed with deal.II 9.7.1, to the level of the rounding errors, with one exception close to the rounding floor: in the study of the temporal order, the error of the Gauss method at the smallest time step, 2.3·10⁻⁹ in the recorded results, comes out as 2.9·10⁻⁹, so that the order observed on that last step falls from 4.0 to 3.7 and the program reports that one of its checks failed. The 16 figures drawn again from the recorded results by `make figures` are identical, byte for byte, to those of `figures/`. The tests of `make tests` rewrite `results/spectrum_check.csv`, whose numbers then change at the level of the rounding errors only.

## Requirements

Julia 1.13 with FFTW 1.10.0, OrdinaryDiffEq 7.8.2, OrdinaryDiffEqSDIRK 2.9.11, LinearSolve 5.21.0 and GenericSchur 0.6.0, pinned with all their dependencies in `codes/julia/Project.toml` and `codes/julia/Manifest.toml` and installed by `make instantiate`; Python 3.14 with SymPy 1.14.0, mpmath 1.3.0, NumPy 2.3.5 and Matplotlib 3.10.7; PARI/GP 2.19; for the deal.II code, deal.II 9.7 or later configured with LAPACK, UMFPACK and SUNDIALS, and CMake; for the checks `m01` to `m07`, Maple (they were run with Maple 2022). The figure scripts set their labels with LaTeX when a LaTeX installation with the Latin Modern fonts is found, and with the fonts of Matplotlib otherwise, or when `NLS_FIGURE_USETEX=0` is set.

## Reference

D. Y. Le Roux, Fourier analysis of the local discontinuous Galerkin method for the linearized KdV equation (2022), https://doi.org/10.1007/s13137-022-00209-2

## Licence

Copyright (C) 2026 Denys Dutykh. The code and the data are distributed under the GNU Lesser General Public License, version 2.1 (see `../LICENSE`).
