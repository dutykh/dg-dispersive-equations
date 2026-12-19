# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e9_ghost.jl  (experiment E9: the ghost Airy wave of the central scheme)
# Question. The proposition on the ghost wave in the article: for the central LDG scheme (1/2, 1/2, 1/2) the branch through the
# spurious stationary mode phi_n, at theta0 = pi (n even) or 0 (n odd), has the frequency
# Omega_s(theta0 + s) = (2n+1)^3 s^3 + O(s^5) in mesh units, so that the grid-scale envelope v of a computation,
# u = v(x) (-1)^{(n+1)j} phi_n(xi) on the cell j, obeys v_t - (2n+1)^3 v_xxx = 0, an equation independent of h.
# Is this what a computation shows?
# Method. (a) The ghost branch near theta0 for n = 1, 2, 3, from the eigenvalues of the symbol (closest to
# i (2n+1)^3 s^3). (b) A packet v0(x) = exp(-(x-x0)^2/(2 sigma^2)) cos(k1 (x - x0)) modulating the grid-scale
# pattern (-1)^j phi_2, n = 2, on a period of length 400 with h = 1/8, evolved exactly by the Bloch blocks; the
# envelope e_j(t) = (-1)^j times the phi_2 coefficient on the cell j is compared with the exact solution of
# v_t - 125 v_xxx = 0 and with that of the Airy equation v_t + v_xxx = 0 from the same datum. (c) The same
# comparison for h = 1/4, 1/8, 1/16: the gap between the envelope and the ghost equation should fall like h^2
# (the frequency of the branch is (2n+1)^3 s^3 (1 + O(s^2)), s = kh).
# Outputs: results/e9_ghost_branches.csv, results/e9_ghost_spacetime.csv, results/e9_ghost_snapshot.csv,
# results/e9_ghost_cells.csv (u_h itself on 14 cells about the crest at t = 0 and t = T),
# results/e9_ghost_convergence.csv.
# Usage: julia -t auto run_e9_ghost.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)
const CENTRAL = (0.5, 0.5, 0.5)

# ---------------------------------------------------------------------------------------------------
# (a) the ghost branch near theta0
# ---------------------------------------------------------------------------------------------------
rows_b = Vector{Vector{Any}}()
for n in 1:3
    θ0 = iseven(n) ? π : 0.0
    c3 = (2n + 1)^3
    for s in range(-0.6, 0.6; length=241)
        abs(s) < 1e-12 && continue
        P = symbol(n, CENTRAL, θ0 + s)
        λ = eigvals(P)
        target = im * c3 * s^3
        λs = λ[argmin(abs.(λ .- target))]
        Ω = real(-im * λs)
        push!(rows_b, [n, s, Ω, c3 * s^3])
    end
end
write_csv(joinpath(RESULTS, "e9_ghost_branches.csv"), ["n", "s", "Omega_s", "prediction"], rows_b)

# ---------------------------------------------------------------------------------------------------
# (b) a grid-scale packet, n = 2
# ---------------------------------------------------------------------------------------------------
const n = 2
const Lp = 400.0
const h = 0.125
const m = round(Int, Lp / h)
const x0 = 120.0
const σ = 20.0
const k1 = 0.2
const T = 4.0
v0(x) = exp(-(x - x0)^2 / (2σ^2)) * cos(k1 * (x - x0))

# initial coefficients: (-1)^j times the Legendre coefficients of v0(x_j + h xi) phi_2(xi) on the cell j
function ghost_datum(n, m, h)
    ξq, wq = gauss_legendre(n + 12)
    Φ, _ = basis_matrices(n, ξq)
    U0 = zeros(n + 1, m)
    for j in 0:m-1
        for l in 0:n
            U0[l+1, j+1] = (-1)^j * (2l + 1) * sum(wq[q] * v0(j * h + h * ξq[q]) * Φ[q, n+1] * Φ[q, l+1] for q in eachindex(ξq))
        end
    end
    return U0
end
U0 = ghost_datum(n, m, h)
Ls = bloch_blocks(n, m, h, CENTRAL; half=true)
envelope(U) = [(-1)^j * U[n+1, j+1] for j in 0:size(U, 2)-1]
xc = [(j + 0.5) * h for j in 0:m-1]

ghost = FourierSolution(v0, Lp; NF=8192, eps=-(2n + 1)^3)
airy = FourierSolution(v0, Lp; NF=8192, eps=1.0)

rows_st = Vector{Vector{Any}}()
times = range(0, T; length=81)
for t in times
    U = evolve_exact(U0, Ls, t)
    e = envelope(U)
    for j in 1:8:m
        push!(rows_st, [t, xc[j], e[j]])
    end
end
write_csv(joinpath(RESULTS, "e9_ghost_spacetime.csv"), ["t", "x", "envelope"], rows_st)

UT = evolve_exact(U0, Ls, T)
eT = envelope(UT)
vg = evaluate_exact(ghost, xc, T)
va = evaluate_exact(airy, xc, T)
rows_sn = [[xc[j], eT[j], vg[j], va[j]] for j in 1:m]
write_csv(joinpath(RESULTS, "e9_ghost_snapshot.csv"), ["x", "envelope_computed", "ghost_exact", "airy_exact"], rows_sn)

err = maximum(abs.(eT .- vg)) / maximum(abs.(vg))
cg = 3 * (2n + 1)^3 * k1^2
@printf("E9: n = %d, h = %.4f, m = %d, T = %.1f: max|e - v_ghost|/max|v_ghost| = %.3e; ghost group velocity %.2f, physical %.3f\n",
        n, h, m, T, err, cg, -3k1^2)

# u_h itself on 14 cells about the crest of the envelope, at t = 0 and t = T
rows_c = Vector{Vector{Any}}()
for (t, U, e) in ((0.0, U0, envelope(U0)), (T, UT, eT))
    jc = argmax(abs.(e)) - 1
    for j in jc-7:jc+6, ξ in range(0.0, 1.0; length=41)
        P, _ = legendre01(n, ξ)
        x = (j + ξ) * h
        uh = sum(P[l+1] * U[l+1, j+1] for l in 0:n)
        vx = t == 0 ? v0(x) : evaluate_exact(ghost, [x], t)[1]
        push!(rows_c, [t, j, ξ, x, uh, vx])
    end
end
write_csv(joinpath(RESULTS, "e9_ghost_cells.csv"), ["t", "cell", "xi", "x", "u_h", "ghost_envelope"], rows_c)

# the gap between the envelope and the ghost equation under mesh halving
rows_k = Vector{Vector{Any}}()
for hk in (0.25, 0.125, 0.0625)
    mk = round(Int, Lp / hk)
    Uk = evolve_exact(ghost_datum(n, mk, hk), bloch_blocks(n, mk, hk, CENTRAL; half=true), T)
    ek = envelope(Uk)
    xk = [(j + 0.5) * hk for j in 0:mk-1]
    gk = evaluate_exact(ghost, xk, T)
    ak = evaluate_exact(airy, xk, T)
    errk = maximum(abs.(ek .- gk)) / maximum(abs.(gk))
    erra = maximum(abs.(ek .- ak)) / maximum(abs.(ak))
    push!(rows_k, [hk, mk, errk, erra])
    @printf("   h = %.4f: gap to the ghost equation %.3e, gap to the Airy equation %.3e\n", hk, errk, erra)
end
write_csv(joinpath(RESULTS, "e9_ghost_convergence.csv"), ["h", "m", "gap_ghost", "gap_airy"], rows_k)
