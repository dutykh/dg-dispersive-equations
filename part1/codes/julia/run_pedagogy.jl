# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_pedagogy.jl
# Data of the pedagogical figures of the article (figures/scripts/fig_pedagogy.py), in the conventions of
# CONVENTIONS.md, unit cell size h = 1:
#   results/ped_kernel_modes.csv   the kernel vector of A_δ(z*) for n = 2, δ = 1/4, 1/2, 3/4, z* = −(1 − δ)/δ,
#                                  continued from cell to cell by the factor z* over six cells;
#   results/ped_parity.csv         the frequencies ω h³ = −iλ of the central scheme (1/2, 1/2, 1/2) for
#                                  n = 1 and n = 2 on θ ∈ [−π, π], sorted at every phase;
#   results/ped_folded.csv         the five frequencies of the scheme (1, 1, 0), n = 4, on θ ∈ (−π, π], sorted by
#                                  their real parts;
#   results/ped_unfolded.csv       the physical mode of the same scheme on kh ∈ (0, 5π], selected by the share of
#                                  the projected wave e^{ikx}, with its rank among the sorted frequencies;
#   results/ped_jumps_profile.csv  the physical eigenvector u of L = A_1 A_1 A_0 for n = 1 at θ = 0.9 and its
#                                  images q = A_0 u, p = A_1 q on four cells (real and imaginary parts);
#   results/ped_jumps_nodes.csv    their one-sided values at the nodes;
#   results/ped_jumps_theta.csv    the relative jumps |J(x)|/‖x‖ of x = u, q, p against θ, n = 1 and 2.
# Usage: julia -t auto run_pedagogy.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)

"""
B_δ(z) for an arbitrary nonzero complex multiplier z (the symbol of Theorem 3.1 off the unit circle).
"""
function B_of_z(n, δ, z::Number)
    _, D, ρ, ℓ = cell_matrices(n)
    d = Float64(δ)
    return -transpose(D) .+ ρ * ((1 - d) .* transpose(ρ) .+ (d * z) .* transpose(ℓ)) .-
           ℓ * (((1 - d) / z) .* transpose(ρ) .+ d .* transpose(ℓ))
end

legendre_eval(c, ξ) = (P = legendre01(length(c) - 1, ξ)[1]; sum(P[l] * c[l] for l in eachindex(c)))

# ---------------------------------------------------------------------------------------------------
# 1. The moving zero: kernel vectors continued by z* from cell to cell
# ---------------------------------------------------------------------------------------------------
let n = 2, ncell = 6, npts = 41
    rows = Vector{Any}[]
    coeffs = Dict{Any,Vector{Float64}}()
    for δ in (1 // 4, 1 // 2, 3 // 4)
        zs = -(-1)^n * (1 - δ) / δ
        K = nullspace(B_of_z(n, δ, Float64(zs)); atol=1e-10)
        @assert size(K, 2) == 1
        c = real.(K[:, 1])
        ξs = range(0, 1; length=npts)
        c ./= maximum(abs(legendre_eval(c, ξ)) for ξ in ξs)
        # orient: positive value at the left end of the first cell
        legendre_eval(c, 0.0) < 0 && (c .= -c)
        coeffs[δ] = c
        @printf("kernel n=%d δ=%s z*=%+.4f: Legendre coefficients %s, residual %.1e\n", n, string(δ), Float64(zs),
                join([@sprintf("%+.6f", x) for x in c], " "), norm(B_of_z(n, δ, Float64(zs)) * c))
    end
    for j in 0:ncell-1, ξ in range(0, 1; length=npts)
        r = Any[j + ξ, j]
        for δ in (1 // 4, 1 // 2, 3 // 4)
            zs = Float64(-(-1)^n * (1 - δ) / δ)
            push!(r, zs^j * legendre_eval(coeffs[δ], ξ))
        end
        push!(rows, r)
    end
    write_csv(joinpath(RESULTS, "ped_kernel_modes.csv"), ["x_over_h", "cell", "u_delta_1_4", "u_delta_1_2", "u_delta_3_4"], rows)
end

# ---------------------------------------------------------------------------------------------------
# 2. The parity obstruction: frequencies of the central scheme
# ---------------------------------------------------------------------------------------------------
let rows = Vector{Any}[]
    central = (1 // 2, 1 // 2, 1 // 2)
    worst = 0.0
    for n in (1, 2), θ in range(-π, π; length=1201)
        λ = eigvals(symbol(n, central, θ))
        ω = -im .* λ
        worst = max(worst, maximum(abs.(imag.(ω))) / max(1.0, maximum(abs.(ω))))
        w = sort(real.(ω))
        push!(rows, Any[n, θ, w..., (n == 1 ? [NaN] : Float64[])...])
    end
    write_csv(joinpath(RESULTS, "ped_parity.csv"), ["n", "theta", "omega_h3_1", "omega_h3_2", "omega_h3_3"], rows)
    @printf("parity: largest relative imaginary part of the central frequencies %.1e\n", worst)
    for n in (1, 2)
        ωπ = sort(real.(-im .* eigvals(symbol(n, central, Float64(π)))))
        ω0 = sort(real.(-im .* eigvals(symbol(n, central, 0.0))))
        @printf("  n=%d: frequencies at θ=0: %s; at θ=π: %s\n", n, join([@sprintf("%+.3e", x) for x in ω0], " "),
                join([@sprintf("%+.3e", x) for x in ωπ], " "))
    end
end

# ---------------------------------------------------------------------------------------------------
# 3. Folded and unfolded branches of (1, 1, 0), n = 4
# ---------------------------------------------------------------------------------------------------
let n = 4, ds = (1, 1, 0)
    rows = Vector{Any}[]
    for θ in range(-π, π; length=1201)[2:end]
        ω = -im .* eigvals(symbol(n, ds, θ))
        p = sortperm(real.(ω))
        push!(rows, Any[θ, real.(ω[p])..., imag.(ω[p])...])
    end
    write_csv(joinpath(RESULTS, "ped_folded.csv"),
              ["theta", ["re_omega_h3_$b" for b in 1:n+1]..., ["im_omega_h3_$b" for b in 1:n+1]...], rows)
    rows = Vector{Any}[]
    for kh in range(5π / 2000, 5π; length=2000)
        P = symbol(n, ds, kh)
        b, λ, V = physical_branch(P, kh)
        Û = bloch_wave_projection(n, kh)
        share = abs((V \ Û)[b]) * mnorm_block(V[:, b]) / mnorm_block(Û)
        ω = -im .* λ
        p = sortperm(real.(ω))
        rank = findfirst(==(b), p)
        θf = mod(kh + π, 2π) - π
        push!(rows, Any[kh, θf, real(ω[b]), imag(ω[b]), share, rank, real.(ω[p])...])
    end
    write_csv(joinpath(RESULTS, "ped_unfolded.csv"),
              ["kh", "theta_folded", "re_omega_h3_physical", "im_omega_h3_physical", "share", "rank_among_sorted",
               ["re_omega_h3_sorted_$b" for b in 1:n+1]...], rows)
    ranks = [r[6] for r in rows]
    zone = [ceil(Int, (r[1] / π - 1) / 2 + 1e-12) for r in rows]
    for zz in 0:2
        sel = [ranks[i] for i in eachindex(rows) if zone[i] == zz]
        isempty(sel) || @printf("unfolded n=4: zone %d (kh in (%d pi, %d pi]): physical mode on sorted branches %s\n",
                                zz, max(2zz - 1, 0), 2zz + 1, join(sort(unique(sel)), ","))
    end
    rel = [abs(r[3] / (-r[1]^3) - 1) for r in rows]
    i1 = findfirst(x -> x > 0.01, rel)
    @printf("unfolded n=4: relative frequency error first exceeds 1%% at kh = %.3f pi\n", rows[i1][1] / π)
end

# ---------------------------------------------------------------------------------------------------
# 4. The cascade of jumps for (1, 1, 0)
# ---------------------------------------------------------------------------------------------------
Mnorm(c) = sqrt(sum(abs2(c[l+1]) / (2l + 1) for l in 0:length(c)-1))
jumpJ(c, θ) = sum(c) - cis(θ) * sum((-1)^(l - 1) * c[l] for l in eachindex(c))

function cascade(n, θ)
    Minv = Diagonal(Float64[2l + 1 for l in 0:n])
    A0 = Minv * bloch_B(n, 0, θ)
    A1 = Minv * bloch_B(n, 1, θ)
    b, λ, V = physical_branch(A1 * A1 * A0, θ)
    u = V[:, b] ./ V[1, b]                  # normalised: mean of u equal to one
    q = A0 * u
    p = A1 * q
    return u, q, p, λ[b]
end

let θ = 0.9, n = 1, ncell = 4, npts = 61
    u, q, p, λ = cascade(n, θ)
    rows = Vector{Any}[]
    for j in 0:ncell-1, ξ in range(0, 1; length=npts)
        z = cis(θ * j)
        vals = [z * legendre_eval(c, ξ) for c in (u, q, p)]
        push!(rows, Any[j + ξ, j, real(vals[1]), imag(vals[1]), real(vals[2]), imag(vals[2]), real(vals[3]), imag(vals[3])])
    end
    write_csv(joinpath(RESULTS, "ped_jumps_profile.csv"),
              ["x_over_h", "cell", "re_u", "im_u", "re_q", "im_q", "re_p", "im_p"], rows)
    nodes = Vector{Any}[]
    for j in 1:ncell-1
        left = [cis(θ * (j - 1)) * legendre_eval(c, 1.0) for c in (u, q, p)]
        right = [cis(θ * j) * legendre_eval(c, 0.0) for c in (u, q, p)]
        push!(nodes, Any[j, real(left[1]), real(right[1]), real(left[2]), real(right[2]), real(left[3]), real(right[3])])
    end
    write_csv(joinpath(RESULTS, "ped_jumps_nodes.csv"),
              ["node_x_over_h", "re_u_left", "re_u_right", "re_q_left", "re_q_right", "re_p_left", "re_p_right"], nodes)
    @printf("cascade n=1 θ=%.2f: λ = %+.6f %+.6fi (exact (iθ)^3 = %+.6fi); relative jumps |J|/‖·‖: u %.4f, q %.4f, p %.4f\n",
            θ, real(λ), imag(λ), -θ^3, abs(jumpJ(u, θ)) / Mnorm(u), abs(jumpJ(q, θ)) / Mnorm(q), abs(jumpJ(p, θ)) / Mnorm(p))
    trows = Vector{Any}[]
    for nn in (1, 2), th in 10 .^ range(-2, log10(1.5); length=60)
        uu, qq, pp, _ = cascade(nn, th)
        push!(trows, Any[nn, th, abs(jumpJ(uu, th)) / Mnorm(uu), abs(jumpJ(qq, th)) / Mnorm(qq),
                         abs(jumpJ(pp, th)) / Mnorm(pp)])
    end
    write_csv(joinpath(RESULTS, "ped_jumps_theta.csv"), ["n", "theta", "jump_u_rel", "jump_q_rel", "jump_p_rel"], trows)
    for nn in (1, 2)
        sel = filter(r -> r[1] == nn, trows)
        sl = [log(sel[2][k] / sel[1][k]) / log(sel[2][2] / sel[1][2]) for k in 3:5]
        @printf("cascade n=%d: slopes of the relative jumps at small θ (u, q, p): %s (expected %d)\n", nn,
                join([@sprintf("%.3f", s) for s in sl], " "), nn + 1)
    end
end
