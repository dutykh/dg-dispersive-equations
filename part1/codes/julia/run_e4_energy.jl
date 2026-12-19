# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e4_energy.jl  (experiment E4)
# L² norm histories of the LDG Airy scheme, n = 2, m = 64 cells on [0, 2π), exact evolution exp(−tL),
# for the traces (1, 1, 0), (0, 1, 1) and (3/4, 3/4, 1/4) (energy-stable family β ⩾ 1/2, α + γ = 1,
# dissipative), (1, 0, 1) (the cyclic partner of (1, 1, 0) outside the energy family),
# (1, 1/2, 0) (energy conserving), (1, 1, 1/4) and (0, 3/4, 3/4) (spectrally stable, outside the energy
# family) and (0, 0, 0) (unstable). Three data: random values at n + 1 points of every cell, the smooth
# exp(cos x), and the optimal datum of each stable triple (the real Bloch wave carried by the top right
# singular vector of exp(−τ* L(θ*)) at the Bloch block and time that realise the worst-case growth).
# For every triple: the spectral abscissa max(−Re λ) over the mesh, the worst-case growth
# max_t ‖exp(−tL)‖ over the mesh, the energy identity d/dt‖u‖² = (1 − 2β)Σ[q]² − 2(1 − α − γ)Σ[u][p]
# at t = 0 against the quadratic form −2⟨u, Lu⟩ of the operator, the maximum of ‖u(t)‖/‖u(0)‖ and, for the
# unstable triple, the measured exponential growth rate. Outputs: results/e4_energy.csv (histories),
# results/e4_summary.csv. Usage: julia -t auto run_e4_energy.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf, Random

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)

const n = 2
const m = 64
const Lp = 2π
const h = Lp / m
const TRIPLES = [("110", (1, 1, 0), "energy-stable"), ("011", (0, 1, 1), "energy-stable"),
                 ("101", (1, 0, 1), "outside energy family"), ("1_12_0", (1, 1 // 2, 0), "energy-conserving"),
                 ("34_34_14", (3 // 4, 3 // 4, 1 // 4), "energy-stable"),
                 ("1_1_14", (1, 1, 1 // 4), "outside energy family"),
                 ("0_34_34", (0, 3 // 4, 3 // 4), "outside energy family"), ("000", (0, 0, 0), "outside energy family")]
const TS = vcat(0.0, 10 .^ range(-7, 1; length=161))

function datum_random(seed)
    rng = MersenneTwister(seed)
    xs = range(0, 1; length=n + 1)
    V = 2 .* rand(rng, n + 1, m) .- 1
    A = hcat([legendre01(n, ξ)[1] for ξ in xs]...)'
    return A \ V
end

function energy_rate(U, ds)
    α, β, γ = Float64.(ds)
    Dα = dg_derivative(n, m, h, α)
    Dβ = dg_derivative(n, m, h, β)
    Dγ = dg_derivative(n, m, h, γ)
    u = vec(U)
    q = Dγ * u
    p = Dβ * q
    jump(v) = begin
        V = reshape(v, n + 1, m)
        um = vec(sum(V; dims=1))
        up = vec(transpose(Float64[(-1)^l for l in 0:n]) * V)
        [um[j] - up[mod1(j + 1, m)] for j in 1:m]
    end
    return (1 - 2β) * sum(jump(q) .^ 2) - 2 * (1 - α - γ) * sum(jump(u) .* jump(p))
end

"""
Optimal datum: the Bloch block l* and time τ* of the worst-case growth on the mesh, and the real Bloch
wave whose block vector is the top right singular vector of exp(−τ* P(θ_l*)) (M-scaled basis).
"""
function datum_optimal(ds)
    gl = [transient_growth(n, ds, 2π * l / m) for l in 0:m÷2]
    l = argmax(first.(gl)) - 1
    G, τ = gl[l+1]
    θ = 2π * l / m
    P = symbol(n, ds, θ)
    sc = [sqrt(2.0k + 1) for k in 0:n]
    Ps = [P[a, b] * sc[b] / sc[a] for a in 1:n+1, b in 1:n+1]
    F = svd(exp(-τ .* Ps))
    v = F.V[:, 1] .* sc                      # back to Legendre coefficients
    U = real.(hcat([cis(θ * j) .* v for j in 0:m-1]...))
    return U, G, τ * h^3, θ
end

rows = Vector{Any}[]
srows = Vector{Any}[]
lk = ReentrantLock()
t0 = time()
data = [("random", datum_random(11)), ("smooth", project(x -> exp(cos(x)), n, m, h))]
jobs = [(lab, ds, fam, dname, U0) for (lab, ds, fam) in TRIPLES for (dname, U0) in data]
for (lab, ds, fam) in TRIPLES
    lab == "000" && continue
    U, G, topt, θopt = datum_optimal(ds)
    push!(jobs, (lab, ds, fam, "optimal", U))
    @printf("  optimal datum for (%s): Bloch phase %.4f π, worst-case growth %.6f expected at t = %.4e\n",
            join(map(string, ds), " "), θopt / π, G, topt)
end
Threads.@threads for (lab, ds, fam, dname, U0) in jobs
    Ls = bloch_blocks(n, m, h, ds; half=true)
    λ = vcat([eigvals(Ls[:, :, l]) for l in 1:size(Ls, 3)]...)
    absc = maximum(-real.(λ))
    Gw = absc > 1e-8 * maximum(abs.(λ)) ? Inf : maximum(transient_growth(n, ds, 2π * l / m)[1] for l in 0:m÷2)
    N0 = l2norm(U0, h)
    hist = Float64[]
    tt = Float64[]
    tgrid = dname == "optimal" ? sort(vcat(TS, 10 .^ range(-9, -3; length=121))) : TS
    for t in tgrid
        U = evolve_exact(U0, Ls, t)
        r = l2norm(U, h) / N0
        push!(hist, r)
        push!(tt, t)
        (!isfinite(r) || r > 1e12) && break
    end
    # energy identity at t = 0 against the quadratic form −2⟨u, Lu⟩_M of the global operator
    Lg = airy_operator(n, m, h, ds)
    Mg = h .* repeat(Float64[1 / (2l + 1) for l in 0:n], m)
    fd = -2 * sum(Mg .* vec(U0) .* (Lg * vec(U0)))
    ei = energy_rate(U0, ds)
    # measured growth rate for the unstable triple: slope of log‖u‖ over the last decade
    grate = NaN
    if absc > 0 && length(tt) > 10
        k = length(tt)
        i0 = findfirst(t -> t >= tt[k] / 3, tt)
        grate, _ = linfit(tt[i0:k], log.(hist[i0:k]))
    end
    lock(lk) do
        for (i, t) in enumerate(tt)
            push!(rows, Any[lab, dname, t, t / h^3, hist[i]])
        end
        push!(srows, Any[lab, join(map(string, ds), " "), fam, dname, absc, Gw, maximum(hist), hist[end], tt[end],
                         ei, fd, grate])
    end
end
sort!(rows; by=r -> (r[1], r[2], r[3]))
sort!(srows; by=r -> (r[1], r[4]))
write_csv(joinpath(RESULTS, "e4_energy.csv"), ["triple", "datum", "t", "t_over_h3", "l2_rel"], rows)
write_csv(joinpath(RESULTS, "e4_summary.csv"),
          ["triple", "traces", "family", "datum", "spectral_abscissa_max_minus_Re_lambda", "worst_case_growth_mesh",
           "max_l2_rel", "final_l2_rel", "final_t", "dE_dt_energy_identity_t0", "dE_dt_operator_form_t0",
           "measured_growth_rate"], srows)

@printf("E4: L² norm histories, LDG Airy n = %d, m = %d on [0, 2π) (h³ = %.3e), exact evolution to t = 10\n", n, m, h^3)
for r in srows
    @printf("  %-9s (%-12s) %-22s %-6s: max(-Re λ) = %10.3e | worst-case growth %s | max ‖u‖/‖u0‖ = %.6f, at t = %.2e: %.3e | dE/dt(0): identity %.10e, -2<u,Lu> %.10e%s\n",
            r[1], r[2], r[3], r[4], r[5], isfinite(r[6]) ? @sprintf("%.6f", r[6]) : "unbounded", r[7], r[9], r[8], r[10], r[11],
            isnan(r[12]) ? "" : @sprintf(" | growth rate measured %.4e vs spectral abscissa %.4e", r[12], r[5]))
end
@printf("  elapsed %.1f s\n", time() - t0)
