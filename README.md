<!-- Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE) -->

# dg-dispersive-equations: discontinuous Galerkin methods for dispersive equations

![The real frequencies of the central LDG scheme for the Airy equation against the phase of a Bloch wave: for the degree two the physical branch is forced back to zero at the phase π, and for the degree one a second branch passes through zero with the physical one at the phase 0](docs/parity.svg)

A scheme that dissipates no wave cannot avoid a spurious mode. The picture shows the real frequencies `ω h³` of the central local discontinuous Galerkin (LDG) scheme for the Airy equation `u_t + u_xxx = 0`, a scheme that dissipates no wave, against the phase `θ = kh` of a Bloch wave, beside the exact frequency `−θ³` (the figure `part1/figures/fig_parity.pdf` of Part I). For the polynomial degree `n = 2` (left) the scheme has three branches, and the physical one, which follows `−θ³` for small phases, is forced back to zero at `θ = ±π`; for `n = 1` (right) a second branch passes through zero together with the physical one at `θ = 0`. Part I proves that this happens to every scheme with real coefficients and without numerical dissipation for an equation of odd order: with an odd number of unknowns per cell the scheme has a stationary wave of phase π, and with an even number it has a non-constant mode of phase 0 that is stationary or grows linearly in time.

This repository holds the code, the exact verifications, the recorded results and the figures of a series of articles by Denys Dutykh on discontinuous Galerkin discretisations of dispersive equations. The aim of the series is a complete understanding, with theorems for every polynomial degree, of how these discretisations disperse, dissipate and create spurious modes, and the use of that understanding to choose and design schemes for the Korteweg–de Vries (KdV) equation and its relatives, in one and then in two space dimensions. Each article has a folder of its own, with its own README.

## The articles

**Part I**, in `part1/`: *Spurious modes, dissipation and stability of local discontinuous Galerkin schemes for dispersive equations*, by Denys Dutykh, submitted for publication (2026). Local discontinuous Galerkin methods discretise each derivative of a dispersive equation separately, with its own numerical trace. On a uniform periodic mesh, for every polynomial degree and every choice of the traces, one structure decides their behaviour: two discrete derivatives with different traces differ by an operator of rank one that sees only the jumps at the nodes. The article draws three consequences from it. A scheme for the Airy equation has a spurious stationary mode exactly when one of its traces is central, and every scheme without numerical dissipation for an equation of odd order has a spurious mode. The error of the computed frequency obeys a simple calculus: the errors of the individual derivatives, known from Ainsworth's analysis of the transport equation, add up, with a correction between neighbouring derivatives at the next order. A transport term is seen through the eigenvectors of the dispersive part, so that for odd degrees it turns one of two arrangements of traces that are equivalent for the Airy equation into an unstable scheme, for the linear and for the nonlinear equation. The results correct several statements of an earlier Fourier analysis of these schemes, and simulations of the Airy and KdV equations, with a second, independent finite element code, show each of them at work.

The later parts, in preparation, treat two space dimensions (tensor-product and triangular meshes, with the Zakharov–Kuznetsov, two-dimensional Schrödinger and Kadomtsev–Petviashvili equations), the harmonic analysis of the discrete flows (dispersive decay and smoothing estimates uniform in the mesh size), and initial–boundary value problems on bounded domains; each will add its folder here.

## Quick start

From the folder of Part I, with Python 3 (SymPy, mpmath, NumPy, Matplotlib), Julia 1.13 and PARI/GP:

```sh
cd part1
make figures       # the 16 figures of the article, from the recorded results
make checks        # the exact verifications in SymPy and PARI/GP
make second        # the second, independent computations of the statements verified twice
make instantiate   # the Julia packages pinned in codes/julia/Project.toml and Manifest.toml
make julia         # every simulation of the article again, into results/
```

The README of `part1/` lists every figure with the computation behind it, describes the exact verifications and the two codes, and gives the requirements and the running times.

## How to cite

The article is submitted for publication. Until it is published, please cite the software:

D. Dutykh, Discontinuous Galerkin methods for dispersive equations: code and data, software, version 1.0.0 (2026).

https://github.com/dutykh/dg-dispersive-equations

The button "Cite this repository" in the right-hand column of this page gives the same reference, read from `CITATION.cff`.

## Licence

Copyright (C) 2026 Denys Dutykh. The code and the data are distributed under the GNU Lesser General Public License, version 2.1 (see `LICENSE`).

## Author

Denys Dutykh, Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE.

https://www.denys-dutykh.com/
