<!-- Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE) -->

# Conventions of the codes of Part I

Every code, exact check and figure script of this folder follows these conventions, which are also those of the article.

## Mesh, space, traces

Uniform periodic mesh of m cells I_j = (x_j, x_{j+1}), x_j = jh, on [0, L), L = mh. Discrete space: on every
cell, polynomials of degree at most n, no continuity across cells. On the reference cell [0, 1] the basis is
the shifted Legendre polynomials φ_l(ξ) = P_l(2ξ − 1), l = 0, ..., n, so φ_l(1) = 1 and φ_l(0) = (−1)^l.
Cell matrices on [0, 1]: M_{lr} = ∫ φ_l φ_r dξ = δ_{lr}/(2l + 1); D_{lr} = ∫ φ_l φ_r' dξ; boundary vectors
ρ_l = φ_l(1), ℓ_l = φ_l(0). On a cell of size h the mass matrix is hM and D is unchanged.

At the interface x_{j+1}, χ⁻ is the value from the left cell I_j, χ⁺ from the right cell I_{j+1}. A trace
with parameter δ is χ*(δ) = (1 − δ)χ⁻ + δχ⁺. So δ = 0 takes the left value, δ = 1 the right value, δ = 1/2
is central. The jump is [χ] = χ⁻ − χ⁺.

## The DG derivative

Given u in the DG space and a trace parameter δ, the DG derivative q = 𝒟_δ u is the DG function such that,
on every cell and for every test polynomial v,

    ∫_{I_j} q v dx = −∫_{I_j} u v' dx + u*(x_{j+1}) v(x_{j+1}⁻) − u*(x_j) v(x_j⁺).

## Bloch symbol

A Bloch wave has u|_{I_{j+1}}(x + h) = z u|_{I_j}(x), z = e^{iθ}, θ = kh in (−π, π]. On the reference cell,
the coefficient vector û of u in the basis φ_l obeys q̂ = A_δ(θ) û with A_δ = (1/h) M⁻¹ B_δ and

    B_δ(θ) = −Dᵀ + ρ ((1 − δ) ρᵀ + δ z ℓᵀ) − ℓ ((1 − δ) z⁻¹ ρᵀ + δ ℓᵀ).

Structure: B_δ = S + (1/2 − δ) w wᴴ with S = B_{1/2} skew-Hermitian and w = ρ − z⁻¹ ℓ (for |z| = 1);
B_{1−δ} = −B_δᴴ. Exact Bloch waves e^{ikx} correspond to the eigenvalue ik of ∂_x.

## Equations

Airy: u_t + u_xxx = 0, written u_t + p_x = 0, p = q_x, q = u_x, with traces p*(α), q*(β), u*(γ); thus
q = 𝒟_γ u, p = 𝒟_β q, u_t = −𝒟_α p, and in Bloch form u_t = −L u, L = A_α A_β A_γ. For a mode
u ∝ e^{−iωt}, ω = −iλ for each eigenvalue λ of L; the exact relation is ω = −k³ (λ = (ik)³). Stability
means Im ω ⩽ 0, that is Re λ ⩾ 0, for every θ and every branch.

General order N: u_t + ∂_x^N u = 0 with traces δ_1, ..., δ_N applied right to left (the first derivative
taken uses δ_N): u_t = −A_{δ_1} ⋯ A_{δ_N} u; exact λ = (ik)^N, ω = −iλ.

KdV: u_t + 6 u u_x + u_xxx = 0, written u_t + (3u² + p)_x = 0, p = q_x, q = u_x; nonlinear flux either the
energy-conservative f̂ = (u⁻)² + u⁻u⁺ + (u⁺)² or local Lax–Friedrichs; solitary wave
u = (c/2) sech²((√c/2)(x − ct − x_0)).

## Units and normalisations

Errors of the physical branch are reported as relative errors of λ: λ_h/(ik)^N − 1 as a series in θ = kh,
with C_n = (1/2)[n!/(2n + 1)!]². Le Roux (2022) uses the nodal spacing h/n, a Lagrange basis at equally spaced
nodes and trace parameters that weight the left value (the scheme in its conventions is built in
`checks/second/nodal.py`); convert before comparing.
