# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# AiryDG.jl
# Local discontinuous Galerkin (LDG) discretisation of the Airy equation u_t + u_xxx = 0 and of the
# KdV-type equation u_t + (a u²)_x + ε u_xxx = 0 on a uniform periodic mesh, in the conventions of
# CONVENTIONS.md: m cells I_j = (x_j, x_{j+1}), x_j = jh; shifted Legendre basis
# φ_l(ξ) = P_l(2ξ − 1) on the reference cell [0, 1]; traces χ* = (1 − δ)χ⁻ + δχ⁺; DG derivative 𝒟_δ;
# Bloch symbol A_δ(θ) = (1/h) M⁻¹ B_δ(θ); Airy operator L = 𝒟_α 𝒟_β 𝒟_γ with u_t = −L u.
#
# Contents: quadrature, basis and exact cell matrices; global DG derivatives and their products as
# sparse matrices; Bloch blocks, their derivatives and spectra; exact linear evolution by FFT over the
# cells and exp(−t L(θ_l)) per Bloch block; exact Fourier solution of the Airy equation; L² projection
# and point evaluation; KdV nonlinear term with the energy-conservative or the local Lax–Friedrichs
# flux, and its Jacobian; ETDRK4 (exact per-block φ-functions), two-stage Gauss–Legendre, KenCarp4
# IMEX (OrdinaryDiffEq), RK4, SSPRK3, backward Euler and BDF2; exact one- and two-soliton solutions;
# mass, L² norm and Hamiltonian; CSV output.
#
# Storage: a DG function is an (n+1)×m real matrix U, U[l+1, j+1] the coefficient of φ_l on cell j.
# The global vector is vec(U): coefficient l of cell j at position j(n+1) + l + 1.

module AiryDG

using LinearAlgebra, SparseArrays, FFTW, Printf, Random
using OrdinaryDiffEq: SplitODEProblem, SplitFunction, ODEFunction, solve
using OrdinaryDiffEqSDIRK: KenCarp4
using LinearSolve: KLUFactorization

# GenericSchur supplies eigvals, eigen and schur for BigFloat and Complex{BigFloat}.
import GenericSchur

export gauss_legendre, legendre01, basis_matrices, cell_matrices,
       bloch_B, bloch_dB, symbol, dsymbol, dg_derivative, product_operator, airy_operator,
       bloch_blocks, expm_taylor, expm_M, mnorm_block, evolve_exact, bloch_component, transient_growth,
       bloch_wave_projection, physical_branch, match_spectra, global_eigvals,
       project, evaluate, cell_values, mass, l2norm2, l2norm, l2_error, mnorm_global,
       FourierSolution, evaluate_exact, soliton, soliton_d1, soliton_d2, two_soliton,
       KdVNonlinear, nonlinear!, nonlinear_jacobian,
       ETDRK4Stepper, etdrk4_step!, etdrk4_solution,
       GaussStepper, gauss_step!, kdv_rhs!, solve_kencarp4,
       rk4_step!, ssprk3_step!, R_rk4, R_ssprk3, R_gauss2, g_be, g_bdf2,
       hamiltonian, Cn1, Cn2, write_csv, fmtnum, linfit, local_slopes

# ======================================================================================================
# Quadrature, basis, cell matrices
# ======================================================================================================

"""
    gauss_legendre(Q, T=Float64) -> (ξ, w)

Gauss–Legendre nodes and weights on [0, 1] (Newton iteration on P_Q in type T); exact for
polynomials of degree 2Q − 1.
"""
function gauss_legendre(Q::Integer, ::Type{T}=Float64) where {T<:AbstractFloat}
    x = Vector{T}(undef, Q)
    w = Vector{T}(undef, Q)
    legPQ(z) = begin
        p0, p1 = one(T), z
        for k in 2:Q
            p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
        end
        p1, Q * (z * p1 - p0) / (z^2 - 1)
    end
    for i in 1:Q
        z = T(cos(π * (i - 0.25) / (Q + 0.5)))
        for it in 1:200
            p, dp = legPQ(z)
            dz = p / dp
            z -= dz
            (it > 2 && abs(dz) <= 4 * eps(T)) && break
        end
        _, dp = legPQ(z)
        x[i] = z
        w[i] = 2 / ((1 - z^2) * dp^2)
    end
    p = sortperm(x)
    return (x[p] .+ 1) ./ 2, w[p] ./ 2
end

"""
    legendre01(n, ξ) -> (φ, dφ)

Values φ_l(ξ) = P_l(2ξ − 1) and ξ-derivatives φ_l'(ξ), l = 0..n (recurrences
(k)P_k = (2k − 1)xP_{k−1} − (k − 1)P_{k−2} and P_k' = P_{k−2}' + (2k − 1)P_{k−1}).
"""
function legendre01(n::Integer, ξ::T) where {T<:Number}
    x = 2ξ - 1
    P = zeros(T, n + 1)
    dP = zeros(T, n + 1)
    P[1] = one(T)
    if n >= 1
        P[2] = x
        dP[2] = one(T)
    end
    for k in 2:n
        P[k+1] = ((2k - 1) * x * P[k] - (k - 1) * P[k-1]) / k
        dP[k+1] = dP[k-1] + (2k - 1) * P[k]
    end
    return P, 2 .* dP
end

"""
    basis_matrices(n, ξ) -> (Φ, dΦ), Φ[q, l+1] = φ_l(ξ_q), dΦ[q, l+1] = φ_l'(ξ_q)
"""
function basis_matrices(n::Integer, ξ::AbstractVector{T}) where {T}
    Q = length(ξ)
    Φ = zeros(T, Q, n + 1)
    dΦ = zeros(T, Q, n + 1)
    for q in 1:Q
        P, dP = legendre01(n, ξ[q])
        Φ[q, :] .= P
        dΦ[q, :] .= dP
    end
    return Φ, dΦ
end

"""
    cell_matrices(n, T=Float64) -> (M, D, ρ, ℓ)

Exact reference-cell matrices on [0, 1]: M = diag(1/(2l + 1)); D[l, r] = ∫ φ_l φ_r' dξ, equal to 2
when l < r and r − l is odd and to 0 otherwise (from P_r' = Σ_{l<r, r−l odd} (2l + 1)P_l);
ρ_l = φ_l(1) = 1; ℓ_l = φ_l(0) = (−1)^l.
"""
function cell_matrices(n::Integer, ::Type{T}=Float64) where {T<:Number}
    M = Diagonal([one(T) / (2l + 1) for l in 0:n])
    D = zeros(T, n + 1, n + 1)
    for l in 0:n, r in 0:n
        if l < r && isodd(r - l)
            D[l+1, r+1] = 2
        end
    end
    ρ = ones(T, n + 1)
    ℓ = T[isodd(l) ? -1 : 1 for l in 0:n]
    return M, D, ρ, ℓ
end

minv_diag(n, ::Type{T}=Float64) where {T} = T[2l + 1 for l in 0:n]

# ======================================================================================================
# Bloch symbols
# ======================================================================================================

"""
    bloch_B(n, δ, θ) -> B_δ(θ)

B_δ(θ) = −Dᵀ + ρ((1 − δ)ρᵀ + δ z ℓᵀ) − ℓ((1 − δ) z⁻¹ ρᵀ + δ ℓᵀ), z = e^{iθ}. The precision follows
the type of θ; δ may be an integer, a rational or a float.
"""
function bloch_B(n::Integer, δ, θ::T) where {T<:AbstractFloat}
    _, D, ρ, ℓ = cell_matrices(n, T)
    z = cis(θ)
    d = T(δ)
    return -transpose(D) .+ ρ * ((1 - d) .* transpose(ρ) .+ (d * z) .* transpose(ℓ)) .-
           ℓ * (((1 - d) / z) .* transpose(ρ) .+ d .* transpose(ℓ))
end

"""
    bloch_dB(n, δ, θ) -> dB_δ/dθ = i δ z ρℓᵀ + i (1 − δ) z⁻¹ ℓρᵀ
"""
function bloch_dB(n::Integer, δ, θ::T) where {T<:AbstractFloat}
    _, _, ρ, ℓ = cell_matrices(n, T)
    z = cis(θ)
    d = T(δ)
    return (im * d * z) .* (ρ * transpose(ℓ)) .+ (im * (1 - d) / z) .* (ℓ * transpose(ρ))
end

"""
    symbol(n, deltas, θ) -> P(θ) = Ã_{δ_1} Ã_{δ_2} ⋯ Ã_{δ_N}, Ã_δ = M⁻¹ B_δ(θ)

Dimensionless Bloch symbol of the product of N DG derivatives (unit cell size); on cells of size h the
symbol is P(θ)/h^N. The trace δ_N belongs to the first derivative applied (CONVENTIONS.md); for Airy,
deltas = (α, β, γ) and L(θ) = P(θ)/h³.
"""
function symbol(n::Integer, deltas, θ::T) where {T<:AbstractFloat}
    Minv = Diagonal(minv_diag(n, T))
    P = Matrix{Complex{T}}(I, n + 1, n + 1)
    for δ in deltas
        P = P * (Minv * bloch_B(n, δ, θ))
    end
    return P
end

"""
    dsymbol(n, deltas, θ) -> dP/dθ (product rule on the factors Ã_δ)
"""
function dsymbol(n::Integer, deltas, θ::T) where {T<:AbstractFloat}
    Minv = Diagonal(minv_diag(n, T))
    As = [Minv * bloch_B(n, δ, θ) for δ in deltas]
    dAs = [Minv * bloch_dB(n, δ, θ) for δ in deltas]
    N = length(As)
    dP = zeros(Complex{T}, n + 1, n + 1)
    for i in 1:N
        term = Matrix{Complex{T}}(I, n + 1, n + 1)
        for j in 1:N
            term = term * (j == i ? dAs[j] : As[j])
        end
        dP .+= term
    end
    return dP
end

"""
    bloch_wave_projection(n, θ; Q=40) -> Û, Û_l = (2l + 1) ∫₀¹ φ_l(ξ) e^{iθξ} dξ

Coefficients on the reference cell of the L² projection of the Bloch wave e^{ikx}, θ = kh (the cell
factor e^{ikx_j} omitted).
"""
function bloch_wave_projection(n::Integer, θ::T; Q::Integer=40) where {T<:AbstractFloat}
    ξ, w = gauss_legendre(Q, T)
    Φ, _ = basis_matrices(n, ξ)
    Û = zeros(Complex{T}, n + 1)
    for l in 0:n
        Û[l+1] = (2l + 1) * sum(w[q] * Φ[q, l+1] * cis(θ * ξ[q]) for q in 1:Q)
    end
    return Û
end

"""
    mnorm_block(v) -> sqrt(Σ_l |v_l|²/(2l + 1)), the reference-cell M-norm of a coefficient vector
"""
mnorm_block(v::AbstractVector) = sqrt(sum(abs2(v[l+1]) / (2l + 1) for l in 0:length(v)-1))

"""
    physical_branch(P, θ) -> (b, λ, V)

Eigen-decomposition of the dimensionless symbol P(θ) and the index b of the physical branch: the
eigenvector that carries the largest M-norm share of the projected Bloch wave e^{iθξ} (overlap
criterion; for θ beyond π this follows the unfolded physical mode).
"""
function physical_branch(P::AbstractMatrix{Complex{T}}, θ::T) where {T<:AbstractFloat}
    n = size(P, 1) - 1
    F = eigen(P)
    V = F.vectors
    c = V \ bloch_wave_projection(n, θ)
    wts = [abs(c[b]) * mnorm_block(V[:, b]) for b in 1:n+1]
    return argmax(wts), F.values, V
end

# ======================================================================================================
# Global periodic operators
# ======================================================================================================

"""
    dg_derivative(n, m, h, δ; T=Float64) -> sparse matrix of 𝒟_δ acting on vec(U)

(𝒟_δ U)_j = (1/h) M⁻¹ [C₀ U_j + C₊ U_{j+1} + C₋ U_{j−1}] (indices modulo m) with
C₀ = −Dᵀ + (1 − δ)ρρᵀ − δℓℓᵀ, C₊ = δρℓᵀ, C₋ = −(1 − δ)ℓρᵀ; this is the definition
∫_{I_j} q v = −∫_{I_j} u v' + u*(x_{j+1}) v(x_{j+1}⁻) − u*(x_j) v(x_j⁺) written in the basis φ_l,
and C₀ + zC₊ + z⁻¹C₋ = B_δ(θ).
"""
function dg_derivative(n::Integer, m::Integer, h, δ; T::Type=Float64)
    _, D, ρ, ℓ = cell_matrices(n, T)
    d = T(δ)
    hh = T(h)
    Minv = Diagonal(minv_diag(n, T))
    C0 = Minv * (-transpose(D) .+ (1 - d) .* (ρ * transpose(ρ)) .- d .* (ℓ * transpose(ℓ))) ./ hh
    Cp = Minv * (d .* (ρ * transpose(ℓ))) ./ hh
    Cm = Minv * (-(1 - d) .* (ℓ * transpose(ρ))) ./ hh
    nb = n + 1
    Is = Int[]
    Js = Int[]
    Vs = T[]
    for j in 0:m-1
        for (C, jj) in ((C0, j), (Cp, mod(j + 1, m)), (Cm, mod(j - 1, m)))
            for a in 1:nb, b in 1:nb
                v = C[a, b]
                iszero(v) && continue
                push!(Is, j * nb + a)
                push!(Js, jj * nb + b)
                push!(Vs, v)
            end
        end
    end
    return sparse(Is, Js, Vs, m * nb, m * nb)
end

"""
    product_operator(n, m, h, deltas; T=Float64) -> 𝒟_{δ_1} 𝒟_{δ_2} ⋯ 𝒟_{δ_N} (sparse)
"""
function product_operator(n::Integer, m::Integer, h, deltas; T::Type=Float64)
    Lg = dg_derivative(n, m, h, deltas[end]; T=T)
    for δ in reverse(collect(deltas)[1:end-1])
        Lg = dg_derivative(n, m, h, δ; T=T) * Lg
    end
    return Lg
end

"""
    airy_operator(n, m, h, (α, β, γ)) -> L = 𝒟_α 𝒟_β 𝒟_γ, so that the LDG scheme is u_t = −L u
"""
airy_operator(n::Integer, m::Integer, h, abc; T::Type=Float64) = product_operator(n, m, h, abc; T=T)

"""
    bloch_blocks(n, m, h, deltas; T=Float64, half=false) -> Ls[:, :, l+1] = P(θ_l)/h^N

θ_l = 2πl/m for l = 0..m−1, or l = 0..m÷2 with half = true (real FFT over the cells).
"""
function bloch_blocks(n::Integer, m::Integer, h, deltas; T::Type=Float64, half::Bool=false)
    N = length(deltas)
    nl = half ? (m ÷ 2 + 1) : m
    Ls = zeros(Complex{T}, n + 1, n + 1, nl)
    for l in 0:nl-1
        θ = 2 * T(π) * l / m
        Ls[:, :, l+1] .= symbol(n, deltas, θ) ./ T(h)^N
    end
    return Ls
end

"""
    match_spectra(λa, λb) -> vector of |λa_i − λb_π(i)| for a greedy minimum-distance matching

Pairs are taken in increasing distance; with errors much smaller than the separations this is the
correct one-to-one matching of two multisets of eigenvalues.
"""
function match_spectra(λa::AbstractVector, λb::AbstractVector)
    n = length(λa)
    @assert n == length(λb)
    pairs = [(abs(λa[i] - λb[j]), i, j) for i in 1:n for j in 1:n]
    sort!(pairs; by=first)
    ua = falses(n)
    ub = falses(n)
    err = zeros(Float64, n)
    partner = zeros(Int, n)
    cnt = 0
    for (d, i, j) in pairs
        (ua[i] || ub[j]) && continue
        ua[i] = true
        ub[j] = true
        err[i] = Float64(d)
        partner[i] = j
        cnt += 1
        cnt == n && break
    end
    return err, partner
end

"""
    global_eigvals(Lg) -> eigenvalues of the dense global matrix (any element type)
"""
global_eigvals(Lg::AbstractMatrix) = eigvals(Matrix(Lg))

# ======================================================================================================
# Matrix exponentials and the exact linear evolution
# ======================================================================================================

"""
    expm_taylor(A) -> exp(A) by scaling and squaring with a Taylor series (any element type)
"""
function expm_taylor(A::AbstractMatrix{T}) where {T}
    R = real(T)
    nrm = opnorm(A, 1)
    s = nrm > 0.25 ? ceil(Int, log2(nrm / 0.25)) : 0
    B = A ./ R(2)^s
    E = Matrix{T}(I, size(A)...)
    term = Matrix{T}(I, size(A)...)
    for k in 1:1000
        term = term * B ./ k
        E .+= term
        opnorm(term, 1) <= eps(R) * opnorm(E, 1) && break
    end
    for _ in 1:s
        E = E * E
    end
    return E
end

_expm(A::AbstractMatrix{<:Union{Float64,ComplexF64}}) = exp(A)
_expm(A::AbstractMatrix) = expm_taylor(A)

"""
    expm_M(Lb, t) -> exp(−t Lb), computed in the M^{1/2}-scaled basis

With S = M^{1/2} = diag((2l + 1)^{−1/2}), exp(−tL) = S⁻¹ exp(−t S L S⁻¹) S; the scaled matrix is the
operator in an orthonormal basis, in which contractive semigroups have 2-norm at most one.
"""
function expm_M(Lb::AbstractMatrix{Complex{T}}, t) where {T}
    nb = size(Lb, 1)
    s = [sqrt(T(2l + 1)) for l in 0:nb-1]
    Ls = [Lb[a, b] * s[b] / s[a] for a in 1:nb, b in 1:nb]
    E = _expm(-T(t) .* Ls)
    return [E[a, b] * s[a] / s[b] for a in 1:nb, b in 1:nb]
end

"""
    transient_growth(n, deltas, θ; τmin=1e-4, τmax=1e4, nτ=400) -> (G, τ*)

G = max_τ ‖exp(−τ P(θ))‖_M for the dimensionless symbol P (τ = t/h^N): the M-norm of the Bloch block of
the semigroup, maximised over a logarithmic τ grid and refined by golden-section search in log τ.
For a spectrally unstable block the value at τmax is returned.
"""
function transient_growth(n::Integer, deltas, θ::Real; τmin=1e-4, τmax=1e4, nτ::Integer=400)
    P = symbol(n, deltas, Float64(θ))
    s = [sqrt(2.0l + 1) for l in 0:n]
    Ps = [P[a, b] * s[b] / s[a] for a in 1:n+1, b in 1:n+1]
    f(lτ) = opnorm(exp(-exp(lτ) .* Ps), 2)
    lτs = collect(range(log(τmin), log(τmax); length=nτ))
    vals = f.(lτs)
    i = argmax(vals)
    (i == 1 || i == nτ) && return vals[i], exp(lτs[i])
    a, b = lτs[i-1], lτs[i+1]
    g = (sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in 1:80
        if fc > fd
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
        end
    end
    lbest = (a + b) / 2
    return max(f(lbest), vals[i]), exp(lbest)
end

"""
    evolve_exact(U0, Ls, t) -> U(t) = exp(−tL) U0, exactly

U0 is the (n+1)×m coefficient matrix and Ls the Bloch blocks from bloch_blocks(...; half=true): real
FFT over the cells, exp(−t L(θ_l)) on each Bloch block, inverse real FFT.
"""
function evolve_exact(U0::AbstractMatrix{Float64}, Ls::Array{ComplexF64,3}, t)
    nb, m = size(U0)
    V = rfft(U0, 2)
    for l in 1:size(V, 2)
        V[:, l] = expm_M(Ls[:, :, l], t) * V[:, l]
    end
    return irfft(V, m, 2)
end

"""
    bloch_component(U, l) -> Û_l = (1/m) Σ_j U_j e^{−iθ_l j}, θ_l = 2πl/m
"""
function bloch_component(U::AbstractMatrix, l::Integer)
    nb, m = size(U)
    θ = 2π * l / m
    return [sum(U[a, j+1] * cis(-θ * j) for j in 0:m-1) / m for a in 1:nb]
end

# ======================================================================================================
# Projection, evaluation, norms, exact solutions
# ======================================================================================================

"""
    project(f, n, m, h; Q=n+10, x0=0) -> U, the L² projection of f (Gauss–Legendre, Q points per cell)
"""
function project(f, n::Integer, m::Integer, h; Q::Integer=n + 10)
    ξ, w = gauss_legendre(Q)
    Φ, _ = basis_matrices(n, ξ)
    U = zeros(n + 1, m)
    fx = zeros(Q)
    for j in 0:m-1
        for q in 1:Q
            fx[q] = f(j * h + h * ξ[q])
        end
        for l in 0:n
            U[l+1, j+1] = (2l + 1) * sum(w[q] * fx[q] * Φ[q, l+1] for q in 1:Q)
        end
    end
    return U
end

"""
    project_values(fq, n, ξ, w) -> U from values fq[q, j] at the Gauss points ξ of every cell
"""
function project_values(fq::AbstractMatrix, n::Integer, ξ, w)
    Φ, _ = basis_matrices(n, ξ)
    return Diagonal(minv_diag(n)) * (transpose(Φ) * (w .* fq))
end

"""
    evaluate(U, h, x) -> values of the DG function at the points x (periodic, x taken modulo mh)
"""
function evaluate(U::AbstractMatrix, h, x::AbstractVector)
    nb, m = size(U)
    n = nb - 1
    L = m * h
    out = zeros(eltype(U), length(x))
    for (i, xi) in enumerate(x)
        s = mod(xi, L) / h
        j = clamp(floor(Int, s), 0, m - 1)
        P, _ = legendre01(n, s - j)
        out[i] = sum(P[l] * U[l, j+1] for l in 1:nb)
    end
    return out
end

"""
    cell_values(U, Φ) -> Φ U, the values at the quadrature points of every cell
"""
cell_values(U::AbstractMatrix, Φ::AbstractMatrix) = Φ * U

"""
    mass(U, h) -> ∫ u dx = h Σ_j U[1, j]
"""
mass(U::AbstractMatrix, h) = h * sum(@view U[1, :])

"""
    l2norm2(U, h) -> ∫ |u|² dx = h Σ_j Σ_l |U[l+1, j]|²/(2l + 1)
"""
function l2norm2(U::AbstractMatrix, h)
    nb, m = size(U)
    s = 0.0
    for j in 1:m, l in 1:nb
        s += abs2(U[l, j]) / (2l - 1)
    end
    return h * s
end
l2norm(U::AbstractMatrix, h) = sqrt(l2norm2(U, h))
mnorm_global(U::AbstractMatrix, h) = l2norm(U, h)

"""
    l2_error(U, h, f; Q=n+6) -> ‖u_h − f‖_{L²} by Gauss–Legendre quadrature (f a function of x)
"""
function l2_error(U::AbstractMatrix, h, f; Q::Integer=size(U, 1) + 6)
    nb, m = size(U)
    ξ, w = gauss_legendre(Q)
    Φ, _ = basis_matrices(nb - 1, ξ)
    uq = Φ * U
    s = 0.0
    for j in 0:m-1, q in 1:Q
        s += w[q] * (uq[q, j+1] - f(j * h + h * ξ[q]))^2
    end
    return sqrt(h * s)
end

"""
    FourierSolution(f, L; NF=4096, tol=1e-17, eps=1)

Exact solution of u_t + ε u_xxx = 0 on [0, L) for smooth periodic data f: Fourier coefficients
f̂_κ from NF samples, û_κ(t) = f̂_κ exp(i ε k³ t), k = 2πκ/L; coefficients below tol·max are dropped,
and so is the Nyquist mode.
"""
struct FourierSolution
    k::Vector{Float64}
    c::Vector{ComplexF64}
    L::Float64
    eps::Float64
end

function FourierSolution(f, L; NF::Integer=4096, tol=1e-17, eps=1.0)
    x = (0:NF-1) .* (L / NF)
    fh = fft(f.(x)) ./ NF
    κ = [0:(NF÷2-1); (-NF÷2):-1]
    keep = abs.(fh) .> tol * maximum(abs.(fh))
    keep[NF÷2+1] = false
    return FourierSolution(2π .* κ[keep] ./ L, fh[keep], Float64(L), Float64(eps))
end

"""
    evaluate_exact(S, x, t) -> u(x, t) = Re Σ_κ û_κ(0) e^{i k x + i ε k³ t}
"""
function evaluate_exact(S::FourierSolution, x::AbstractVector, t)
    ct = S.c .* cis.(S.eps .* S.k .^ 3 .* t)
    out = zeros(length(x))
    Threads.@threads for i in eachindex(x)
        s = zero(ComplexF64)
        @inbounds for q in eachindex(S.k)
            s += ct[q] * cis(S.k[q] * x[i])
        end
        out[i] = real(s)
    end
    return out
end
(S::FourierSolution)(x::Real, t) = evaluate_exact(S, [x], t)[1]

"""
    soliton(x, t; c=1, x0=0, L=Inf) -> (c/2) sech²((√c/2)(x − ct − x0)), nearest periodic image
"""
function soliton(x, t; c=1.0, x0=0.0, L=Inf)
    ξ = x - x0 - c * t
    isfinite(L) && (ξ = mod(ξ + L / 2, L) - L / 2)
    return (c / 2) * sech(sqrt(c) / 2 * ξ)^2
end
function soliton_d1(x, t; c=1.0, x0=0.0, L=Inf)
    ξ = x - x0 - c * t
    isfinite(L) && (ξ = mod(ξ + L / 2, L) - L / 2)
    s = sqrt(c) / 2
    return -c * s * sech(s * ξ)^2 * tanh(s * ξ)
end
function soliton_d2(x, t; c=1.0, x0=0.0, L=Inf)
    ξ = x - x0 - c * t
    isfinite(L) && (ξ = mod(ξ + L / 2, L) - L / 2)
    s = sqrt(c) / 2
    sh2 = sech(s * ξ)^2
    th2 = tanh(s * ξ)^2
    return -c * s^2 * sh2 * (sh2 - 2th2)
end

"""
    two_soliton(x, t; k1, k2, x1, x2) -> exact two-soliton solution of u_t + 6uu_x + u_xxx = 0

u = 2 ∂²ₓ log τ, τ = 1 + e^{η₁} + e^{η₂} + A₁₂ e^{η₁+η₂}, η_i = k_i(x − x_i) − k_i³ t,
A₁₂ = ((k₁ − k₂)/(k₁ + k₂))². Evaluated stably as twice the variance of the wavenumbers (0, k₁, k₂,
k₁ + k₂) under the normalised weights of the four terms of τ.
"""
function two_soliton(x, t; k1, k2, x1, x2)
    η1 = k1 * (x - x1) - k1^3 * t
    η2 = k2 * (x - x2) - k2^3 * t
    lA = 2 * log(abs((k1 - k2) / (k1 + k2)))
    E = (0.0, η1, η2, η1 + η2 + lA)
    K = (0.0, k1, k2, k1 + k2)
    Em = maximum(E)
    w = map(e -> exp(e - Em), E)
    s = sum(w)
    μ = sum(w .* K) / s
    return 2 * sum(w .* (K .- μ) .^ 2) / s
end

# ======================================================================================================
# KdV nonlinear term
# ======================================================================================================

"""
    KdVNonlinear(n, m, h; a=3, flux=:ec, Q=2n+2)

Discretisation N(u) of −(a u²)_x:
    ∫_{I_j} N v dx = ∫_{I_j} a u² v' dx − f̂(x_{j+1}) v(x_{j+1}⁻) + f̂(x_j) v(x_j⁺),
the volume integral exact by Gauss–Legendre quadrature (Q points; the integrand has degree 3n − 1),
the interface flux f̂ = (a/3)((u⁻)² + u⁻u⁺ + (u⁺)²) (:ec, energy conservative: ⟨N(u), u⟩ = 0) or the
local Lax–Friedrichs flux (a/2)((u⁻)² + (u⁺)²) + (λ/2)(u⁻ − u⁺), λ = 2|a| max(|u⁻|, |u⁺|) (:llf).
The volume term equals that of the DG derivative of the L² projection of a u², since v' ∈ P_{n−1}.
"""
struct KdVNonlinear
    n::Int
    m::Int
    h::Float64
    a::Float64
    flux::Symbol
    w::Vector{Float64}
    Φ::Matrix{Float64}
    dΦt::Matrix{Float64}
    sc::Vector{Float64}
    Uq::Matrix{Float64}
    um::Vector{Float64}
    up::Vector{Float64}
    F::Vector{Float64}
end

function KdVNonlinear(n::Integer, m::Integer, h; a=3.0, flux::Symbol=:ec, Q::Integer=2n + 2)
    @assert flux in (:ec, :llf)
    ξ, w = gauss_legendre(Q)
    Φ, dΦ = basis_matrices(n, ξ)
    return KdVNonlinear(n, m, Float64(h), Float64(a), flux, w, Φ, Matrix(transpose(dΦ)),
                        [(2l + 1) / h for l in 0:n], zeros(Q, m), zeros(m), zeros(m), zeros(m))
end

Base.copy(NL::KdVNonlinear) = KdVNonlinear(NL.n, NL.m, NL.h; a=NL.a, flux=NL.flux, Q=length(NL.w))

@inline function numflux(flux::Symbol, a, um, up)
    if flux === :ec
        return (a / 3) * (um^2 + um * up + up^2)
    else
        λ = 2 * abs(a) * max(abs(um), abs(up))
        return (a / 2) * (um^2 + up^2) + (λ / 2) * (um - up)
    end
end

"""
    nonlinear!(dU, NL, U) -> dU = N(U)
"""
function nonlinear!(dU::AbstractMatrix, NL::KdVNonlinear, U::AbstractMatrix)
    nb = NL.n + 1
    m = NL.m
    Q = length(NL.w)
    mul!(NL.Uq, NL.Φ, U)
    @inbounds for j in 1:m, q in 1:Q
        NL.Uq[q, j] = NL.a * NL.w[q] * NL.Uq[q, j]^2
    end
    mul!(dU, NL.dΦt, NL.Uq)
    @inbounds for j in 1:m
        s1 = 0.0
        s2 = 0.0
        for l in 1:nb
            s1 += U[l, j]
            s2 += isodd(l) ? U[l, j] : -U[l, j]
        end
        NL.um[j] = s1
        NL.up[j] = s2
    end
    @inbounds for j in 1:m
        jp = j == m ? 1 : j + 1
        NL.F[j] = numflux(NL.flux, NL.a, NL.um[j], NL.up[jp])
    end
    @inbounds for j in 1:m
        jm = j == 1 ? m : j - 1
        Fr = NL.F[j]
        Fl = NL.F[jm]
        for l in 1:nb
            sg = isodd(l) ? 1.0 : -1.0
            dU[l, j] = NL.sc[l] * (dU[l, j] - Fr + sg * Fl)
        end
    end
    return dU
end

"""
    nonlinear_jacobian(NL, U) -> sparse Jacobian of N at U (the LLF dissipation coefficient frozen)
"""
function nonlinear_jacobian(NL::KdVNonlinear, U::AbstractMatrix)
    n = NL.n
    nb = n + 1
    m = NL.m
    a = NL.a
    uq = NL.Φ * U
    ρ = ones(nb)
    ℓ = [isodd(l) ? -1.0 : 1.0 for l in 0:n]
    um = vec(sum(U; dims=1))
    up = vec(transpose(ℓ) * U)
    gm = zeros(m)
    gp = zeros(m)
    for j in 1:m
        jp = j == m ? 1 : j + 1
        x, y = um[j], up[jp]
        if NL.flux === :ec
            gm[j] = (a / 3) * (2x + y)
            gp[j] = (a / 3) * (x + 2y)
        else
            λ = 2 * abs(a) * max(abs(x), abs(y))
            gm[j] = a * x + λ / 2
            gp[j] = a * y - λ / 2
        end
    end
    Is = Int[]
    Js = Int[]
    Vs = Float64[]
    ρρ = ρ * transpose(ρ)
    ℓℓ = ℓ * transpose(ℓ)
    ρℓ = ρ * transpose(ℓ)
    ℓρ = ℓ * transpose(ρ)
    for j in 1:m
        jm = j == 1 ? m : j - 1
        jp = j == m ? 1 : j + 1
        Vd = NL.dΦt * Diagonal(2a .* NL.w .* uq[:, j]) * NL.Φ
        Bjj = Vd .- gm[j] .* ρρ .+ gp[jm] .* ℓℓ
        Bjp = -gp[j] .* ρℓ
        Bjm = gm[jm] .* ℓρ
        for (B, col) in ((Bjj, j), (Bjp, jp), (Bjm, jm)), r in 1:nb, c in 1:nb
            push!(Is, (j - 1) * nb + r)
            push!(Js, (col - 1) * nb + c)
            push!(Vs, NL.sc[r] * B[r, c])
        end
    end
    return sparse(Is, Js, Vs, nb * m, nb * m)
end

"""
    hamiltonian(U, h, Dq, NL; eps=1) -> H = ∫ (ε q²/2 − (a/3) u³) dx, q = 𝒟 u (the sparse matrix Dq)

For KdV (a = 3, ε = 1) H = ∫ (u_x²/2 − u³); for u_t + (a u²)_x + ε u_xxx = 0 in general,
u_t = ∂ₓ δH/δu with this H. The cubic term is integrated exactly (Q ⩾ (3n + 1)/2).
"""
function hamiltonian(U::AbstractMatrix, h, Dq::AbstractMatrix, NL::KdVNonlinear; eps=1.0)
    q = reshape(Dq * vec(U), size(U))
    uq = NL.Φ * U
    cub = h * sum(NL.w .* uq .^ 3)
    return eps * 0.5 * l2norm2(q, h) - (NL.a / 3) * cub
end

# ======================================================================================================
# ETDRK4 with exact per-block φ-functions
# ======================================================================================================

"""
    phi_matrices(Z) -> (e^Z, φ₁(Z), φ₂(Z), φ₃(Z))

From the exponential of the augmented block matrix [[Z, I, 0, 0], [0, 0, I, 0], [0, 0, 0, I], 0]
(its first block row is [e^Z, φ₁, φ₂, φ₃], φ_k(Z) = ∫₀¹ e^{(1−s)Z} s^{k−1}/(k − 1)! ds), computed in
the M^{1/2}-scaled basis; no cancellation for small Z.
"""
function phi_matrices(Z::AbstractMatrix{ComplexF64}, p::Integer=3)
    N = size(Z, 1)
    s = [sqrt(2.0l + 1) for l in 0:N-1]
    Zs = [Z[a, b] * s[b] / s[a] for a in 1:N, b in 1:N]
    W = zeros(ComplexF64, (p + 1) * N, (p + 1) * N)
    W[1:N, 1:N] .= Zs
    for b in 1:p, i in 1:N
        W[(b-1)*N+i, b*N+i] = 1
    end
    X = exp(W)
    unscale(B) = [B[a, b] * s[a] / s[b] for a in 1:N, b in 1:N]
    return [unscale(X[1:N, (k*N+1):((k+1)*N)]) for k in 0:p]
end

"""
    phi_matrices_big(Z, p=3; prec=128) -> the matrices of phi_matrices computed in extended precision

The augmented exponential is evaluated by Taylor scaling and squaring in Complex{BigFloat} (prec bits)
and rounded once to double precision. In double precision the error of exp(Z) relative to the
physical (unit-modulus) eigenvalue is of order eps‖Z‖, with ‖Z‖ = dt‖L‖ ∝ dt/h³ for the dispersive
blocks; over a fixed time this acts as a spurious damping or growth of order eps‖L‖ per unit time,
independent of dt. Extended precision removes it.
"""
function phi_matrices_big(Z::AbstractMatrix{ComplexF64}, p::Integer=3; prec::Integer=128)
    N = size(Z, 1)
    return setprecision(BigFloat, prec) do
        s = [sqrt(BigFloat(2l + 1)) for l in 0:N-1]
        Zs = [Complex{BigFloat}(Z[a, b]) * s[b] / s[a] for a in 1:N, b in 1:N]
        W = zeros(Complex{BigFloat}, (p + 1) * N, (p + 1) * N)
        W[1:N, 1:N] .= Zs
        for b in 1:p, i in 1:N
            W[(b-1)*N+i, b*N+i] = 1
        end
        X = expm_taylor(W)
        unscale(B) = ComplexF64[B[a, b] * s[a] / s[b] for a in 1:N, b in 1:N]
        [unscale(X[1:N, (k*N+1):((k+1)*N)]) for k in 0:p]
    end
end

"""
    ETDRK4Stepper(NL, Ls, dt, U0; eps=1, precise=true)

Cox–Matthews ETDRK4 (Kassam–Trefethen form) for u_t = −ε L u + N(u): the linear part is integrated
exactly on every Bloch block (Ls from bloch_blocks(...; half=true)), the state is kept in the real
Fourier space of the cells, the nonlinear term is evaluated cellwise. With precise = true the
φ-matrices are computed in 128-bit arithmetic (phi_matrices_big).
"""
mutable struct ETDRK4Stepper
    NL::KdVNonlinear
    nb::Int
    m::Int
    dt::Float64
    t::Float64
    E::Array{ComplexF64,3}
    E2::Array{ComplexF64,3}
    Qh::Array{ComplexF64,3}
    F1::Array{ComplexF64,3}
    F2::Array{ComplexF64,3}
    F3::Array{ComplexF64,3}
    v::Matrix{ComplexF64}
    Nv::Matrix{ComplexF64}
    Na::Matrix{ComplexF64}
    Nb::Matrix{ComplexF64}
    Nc::Matrix{ComplexF64}
    va::Matrix{ComplexF64}
    vb::Matrix{ComplexF64}
    vc::Matrix{ComplexF64}
    scratch::Matrix{ComplexF64}
    U::Matrix{Float64}
    dU::Matrix{Float64}
    pf::Any
    pb::Any
end

function ETDRK4Stepper(NL::KdVNonlinear, Ls::Array{ComplexF64,3}, dt::Real, U0::AbstractMatrix; eps=1.0,
                       precise::Bool=true)
    nb, m = size(U0)
    nl = size(Ls, 3)
    @assert nl == m ÷ 2 + 1
    E = zeros(ComplexF64, nb, nb, nl)
    E2 = similar(E); Qh = similar(E); F1 = similar(E); F2 = similar(E); F3 = similar(E)
    phi = precise ? phi_matrices_big : phi_matrices
    Threads.@threads for l in 1:nl
        Z = -dt * eps .* Ls[:, :, l]
        eZ, φ1, φ2, φ3 = phi(Z, 3)
        eZ2, φ1h = phi(Z ./ 2, 1)
        E[:, :, l] .= eZ
        E2[:, :, l] .= eZ2
        Qh[:, :, l] .= (dt / 2) .* φ1h
        F1[:, :, l] .= dt .* (φ1 .- 3 .* φ2 .+ 4 .* φ3)
        F2[:, :, l] .= (2dt) .* (φ2 .- 2 .* φ3)
        F3[:, :, l] .= dt .* (4 .* φ3 .- φ2)
    end
    # θ = 0 block: the mean e_0 is a left null vector of every DG derivative (mass conservation), so the
    # first rows of the φ-matrices are exactly e_0ᵀ times 1, 1, dt/2, dt/6, dt/3, dt/6 (the classical RK4
    # weights); they are imposed to keep the mass free of the round-off of the matrix exponential.
    for (B, val) in ((E, 1.0), (E2, 1.0), (Qh, dt / 2), (F1, dt / 6), (F2, dt / 3), (F3, dt / 6))
        B[1, :, 1] .= 0
        B[1, 1, 1] = val
    end
    U = Matrix{Float64}(U0)
    pf = plan_rfft(U, 2)
    v = pf * U
    pb = plan_irfft(copy(v), m, 2)
    z() = zeros(ComplexF64, nb, nl)
    return ETDRK4Stepper(NL, nb, m, Float64(dt), 0.0, E, E2, Qh, F1, F2, F3, v, z(), z(), z(), z(),
                         z(), z(), z(), z(), copy(U), zeros(nb, m), pf, pb)
end

@inline function bmul!(out::Matrix{ComplexF64}, B::Array{ComplexF64,3}, v::Matrix{ComplexF64},
                       α::Number=1, add::Bool=false)
    nb, nl = size(v)
    @inbounds for l in 1:nl, a in 1:nb
        s = zero(ComplexF64)
        for b in 1:nb
            s += B[a, b, l] * v[b, l]
        end
        out[a, l] = add ? out[a, l] + α * s : α * s
    end
    return out
end

function _nl_fourier!(S::ETDRK4Stepper, out::Matrix{ComplexF64}, v::Matrix{ComplexF64})
    copyto!(S.scratch, v)
    mul!(S.U, S.pb, S.scratch)
    nonlinear!(S.dU, S.NL, S.U)
    mul!(out, S.pf, S.dU)
    return out
end

"""
    etdrk4_step!(S) -> advance the state by one step dt
"""
function etdrk4_step!(S::ETDRK4Stepper)
    _nl_fourier!(S, S.Nv, S.v)
    bmul!(S.va, S.E2, S.v)
    bmul!(S.va, S.Qh, S.Nv, 1, true)
    _nl_fourier!(S, S.Na, S.va)
    bmul!(S.vb, S.E2, S.v)
    bmul!(S.vb, S.Qh, S.Na, 1, true)
    _nl_fourier!(S, S.Nb, S.vb)
    @. S.scratch = 2 * S.Nb - S.Nv
    bmul!(S.vc, S.E2, S.va)
    bmul!(S.vc, S.Qh, S.scratch, 1, true)
    _nl_fourier!(S, S.Nc, S.vc)
    bmul!(S.va, S.E, S.v)
    bmul!(S.va, S.F1, S.Nv, 1, true)
    @. S.scratch = S.Na + S.Nb
    bmul!(S.va, S.F2, S.scratch, 1, true)
    bmul!(S.va, S.F3, S.Nc, 1, true)
    copyto!(S.v, S.va)
    S.t += S.dt
    return S
end

"""
    etdrk4_solution(S) -> the current coefficient matrix U
"""
function etdrk4_solution(S::ETDRK4Stepper)
    copyto!(S.scratch, S.v)
    U = zeros(S.nb, S.m)
    mul!(U, S.pb, S.scratch)
    return U
end

# ======================================================================================================
# Two-stage Gauss–Legendre (implicit, order four, quadratic invariants preserved)
# ======================================================================================================

"""
    GaussStepper(Lε, NL, dt; tol=1e-15, maxit=60)

Two-stage Gauss–Legendre method for u' = F(u) = N(u) − Lε u (NL === nothing for the linear problem).
Stage equations Z = dt (A ⊗ I) F(u + Z) solved by simplified Newton with the Jacobian at u_n and a
sparse LU of I − dt A ⊗ J; update u_{n+1} = u_n + √3 (Z₂ − Z₁) (= u_n + dt Σ b_i F(Y_i)).
"""
mutable struct GaussStepper
    Lε::SparseMatrixCSC{Float64,Int}
    NL::Union{KdVNonlinear,Nothing}
    dt::Float64
    nb::Int
    m::Int
    tol::Float64
    maxit::Int
    iters::Int
    fixedK::Any
end

function GaussStepper(Lε::SparseMatrixCSC, NL, dt::Real, nb::Integer, m::Integer; tol=1e-15, maxit=60)
    GS = GaussStepper(Lε, NL, Float64(dt), nb, m, tol, maxit, 0, nothing)
    if NL === nothing
        GS.fixedK = lu(_gauss_matrix(GS, -Lε))
    end
    return GS
end

function _gauss_matrix(GS::GaussStepper, J::SparseMatrixCSC)
    s3 = sqrt(3.0)
    a11 = 0.25; a12 = 0.25 - s3 / 6; a21 = 0.25 + s3 / 6; a22 = 0.25
    N = size(J, 1)
    Id = sparse(1.0I, N, N)
    dt = GS.dt
    return [Id-dt*a11*J -dt*a12*J; -dt*a21*J Id-dt*a22*J]
end

function kdv_rhs!(du::AbstractVector, u::AbstractVector, Lε::SparseMatrixCSC, NL, buf::AbstractVector)
    mul!(du, Lε, u, -1.0, 0.0)
    if NL !== nothing
        nb = NL.n + 1
        nonlinear!(reshape(buf, nb, NL.m), NL, reshape(u, nb, NL.m))
        du .+= buf
    end
    return du
end

"""
    gauss_step!(u, GS) -> advance the vector u = vec(U) by one step
"""
function gauss_step!(u::AbstractVector{Float64}, GS::GaussStepper)
    s3 = sqrt(3.0)
    a11 = 0.25; a12 = 0.25 - s3 / 6; a21 = 0.25 + s3 / 6; a22 = 0.25
    N = length(u)
    dt = GS.dt
    Kf = if GS.NL === nothing
        GS.fixedK
    else
        J = nonlinear_jacobian(GS.NL, reshape(u, GS.nb, GS.m)) - GS.Lε
        lu(_gauss_matrix(GS, J))
    end
    buf = zeros(N)
    f0 = zeros(N)
    kdv_rhs!(f0, u, GS.Lε, GS.NL, buf)
    Z1 = (0.5 - s3 / 6) * dt .* f0
    Z2 = (0.5 + s3 / 6) * dt .* f0
    F1 = zeros(N); F2 = zeros(N); R = zeros(2N)
    prev = Inf
    unorm = max(norm(u, Inf), 1e-300)
    it = 0
    for k in 1:GS.maxit
        it = k
        kdv_rhs!(F1, u .+ Z1, GS.Lε, GS.NL, buf)
        kdv_rhs!(F2, u .+ Z2, GS.Lε, GS.NL, buf)
        @views R[1:N] .= .-Z1 .+ dt .* (a11 .* F1 .+ a12 .* F2)
        @views R[N+1:2N] .= .-Z2 .+ dt .* (a21 .* F1 .+ a22 .* F2)
        Δ = Kf \ R
        @views Z1 .+= Δ[1:N]
        @views Z2 .+= Δ[N+1:2N]
        nd = norm(Δ, Inf)
        nd <= GS.tol * unorm && break
        (k > 2 && nd > 0.5 * prev && nd < 1e-11 * unorm) && break
        prev = nd
    end
    GS.iters += it
    u .+= s3 .* (Z2 .- Z1)
    return u
end

# ======================================================================================================
# KenCarp4 IMEX (OrdinaryDiffEq): implicit dispersion, explicit nonlinearity
# ======================================================================================================

"""
    solve_kencarp4(U0, Lε, NL, T, dt; saveat) -> ODE solution of u' = −Lε u + N(u)

SplitODEProblem: the linear stiff part −Lε u is implicit (ESDIRK stages), given as a function with its
constant sparse Jacobian so that the stage matrices are assembled and factorised sparsely (KLU); N is
explicit; fixed step dt.
"""
function solve_kencarp4(U0::AbstractMatrix, Lε::SparseMatrixCSC, NL::KdVNonlinear, T, dt; saveat)
    nb, m = size(U0)
    A = -Lε
    f1!(du, u, p, t) = (mul!(du, A, u); nothing)
    jac!(J, u, p, t) = (J .= A; nothing)
    f2!(du, u, p, t) = (nonlinear!(reshape(du, nb, m), NL, reshape(u, nb, m)); nothing)
    sf = SplitFunction(ODEFunction(f1!; jac=jac!, jac_prototype=copy(A)), f2!)
    prob = SplitODEProblem(sf, vec(Matrix{Float64}(U0)), (0.0, Float64(T)))
    return solve(prob, KenCarp4(; linsolve=KLUFactorization()); dt=dt, adaptive=false, saveat=saveat)
end

# ======================================================================================================
# Explicit and linear multistep integrators for u' = A u, and their amplification factors
# ======================================================================================================

function rk4_step!(u, A, dt, k1, k2, k3, k4, tmp)
    mul!(k1, A, u)
    @. tmp = u + (dt / 2) * k1
    mul!(k2, A, tmp)
    @. tmp = u + (dt / 2) * k2
    mul!(k3, A, tmp)
    @. tmp = u + dt * k3
    mul!(k4, A, tmp)
    @. u += (dt / 6) * (k1 + 2k2 + 2k3 + k4)
    return u
end

function ssprk3_step!(u, A, dt, k, u1, u2)
    mul!(k, A, u)
    @. u1 = u + dt * k
    mul!(k, A, u1)
    @. u2 = 0.75 * u + 0.25 * (u1 + dt * k)
    mul!(k, A, u2)
    @. u = u / 3 + (2 / 3) * (u2 + dt * k)
    return u
end

R_rk4(z) = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
R_ssprk3(z) = 1 + z + z^2 / 2 + z^3 / 6
R_gauss2(z) = (1 + z / 2 + z^2 / 12) / (1 - z / 2 + z^2 / 12)
g_be(z) = 1 / (1 - z)

"""
    g_bdf2(z) -> principal root of (3/2 − z)ζ² − 2ζ + 1/2 = 0 (the root tending to 1 as z → 0)
"""
function g_bdf2(z)
    a = 1.5 - z
    d = sqrt(complex(4 - 2a))
    r1 = (2 + d) / (2a)
    r2 = (2 - d) / (2a)
    return abs(r1 - exp(z)) < abs(r2 - exp(z)) ? r1 : r2
end

# ======================================================================================================
# Constants, fits, CSV
# ======================================================================================================

"""
    Cn1(n) = (1/2)(n!/(2n + 1)!)², Cn2(n) = 2n/((2n + 1)(2n + 3)) Cn1(n)
"""
Cn1(n::Integer) = 0.5 * (factorial(big(n)) / factorial(big(2n + 1)))^2 |> Float64
Cn2(n::Integer) = 2n / ((2n + 1) * (2n + 3)) * Cn1(n)

"""
    linfit(x, y) -> (slope, intercept) of the least-squares line
"""
function linfit(x::AbstractVector, y::AbstractVector)
    xm = sum(x) / length(x)
    ym = sum(y) / length(y)
    s = sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
    return s, ym - s * xm
end

"""
    local_slopes(h, e) -> log(e_i/e_{i+1})/log(h_i/h_{i+1})
"""
local_slopes(h::AbstractVector, e::AbstractVector) =
    [log(e[i] / e[i+1]) / log(h[i] / h[i+1]) for i in 1:length(h)-1]

fmtnum(x::Integer) = string(x)
fmtnum(x::AbstractFloat) = isnan(x) ? "NaN" : @sprintf("%.12e", Float64(x))
fmtnum(x::Rational) = string(numerator(x), "/", denominator(x))
fmtnum(x) = string(x)

"""
    write_csv(path, header, rows) -> CSV file with one header line
"""
function write_csv(path::AbstractString, header::Vector{String}, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(map(fmtnum, r), ","))
        end
    end
    return path
end

end # module
