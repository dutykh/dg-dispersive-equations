# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e5_transient_growth.jl  (experiment E5)
# Transient growth of the LDG Airy semigroup in the L² (M-) norm: G = max_t ‖exp(−tL)‖_M for the cyclic
# partners (1, 1, 0), (0, 1, 1), (1, 0, 1), n = 1..3. On a periodic mesh the norm is the maximum over
# the Bloch blocks θ_l = 2πl/m of ‖exp(−τ P(θ_l))‖_M, τ = t/h³, so G depends on the mesh only through the
# set of phases; its supremum over θ ∈ [0, π] is the mesh-independent bound. The value on a 16-cell mesh
# is also computed from the dense global matrix exponential as a check.
# Outputs: results/e5_transient_growth.csv (G(θ) and the maximising τ), results/e5_summary.csv.
# Usage: julia -t auto run_e5_transient_growth.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)

const TRIPLES = [("110", (1, 1, 0)), ("011", (0, 1, 1)), ("101", (1, 0, 1))]
const THETAS = collect(range(0, π; length=361))
const MESHES = [8, 16, 32, 64, 128]

curve = Dict{Any,Any}()
lk = ReentrantLock()
t0 = time()
jobs = [(lab, ds, n) for (lab, ds) in TRIPLES for n in 1:3]
Threads.@threads for (lab, ds, n) in jobs
    vals = [transient_growth(n, ds, θ) for θ in THETAS]
    lock(lk) do
        curve[(lab, n)] = vals
    end
end

rows = Vector{Any}[]
srows = Vector{Any}[]
println("E5: transient growth G = max_t ‖exp(-tL)‖ in L², LDG Airy, sup over the Bloch phase θ ∈ [0, π]")
for (lab, ds) in TRIPLES, n in 1:3
    vals = curve[(lab, n)]
    for (i, θ) in enumerate(THETAS)
        push!(rows, Any[lab, n, θ, vals[i][1], vals[i][2]])
    end
    G = [v[1] for v in vals]
    i = argmax(G)
    # refine the maximising phase by golden section
    a = THETAS[max(i - 1, 1)]
    b = THETAS[min(i + 1, length(THETAS))]
    g = (sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = transient_growth(n, ds, c)[1], transient_growth(n, ds, d)[1]
    for _ in 1:60
        if fc > fd
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = transient_growth(n, ds, c)[1]
        else
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = transient_growth(n, ds, d)[1]
        end
    end
    θmax = (a + b) / 2
    Gmax, τmax = transient_growth(n, ds, θmax)
    Gmax = max(Gmax, G[i])
    meshG = [maximum(transient_growth(n, ds, 2π * l / mm)[1] for l in 0:mm÷2) for mm in MESHES]
    # dense global check on a 16-cell mesh, h = 1: ‖exp(−t L)‖_M at the worst block's time
    mm = 16
    lbest = argmax([transient_growth(n, ds, 2π * l / mm)[1] for l in 0:mm÷2]) - 1
    Gb, τb = transient_growth(n, ds, 2π * lbest / mm)
    Lg = Matrix(airy_operator(n, mm, 1.0, ds))
    sM = repeat([sqrt(1.0 / (2l + 1)) for l in 0:n], mm)
    E = exp(-τb .* Lg)
    Gglob = opnorm(Diagonal(sM) * E * Diagonal(1 ./ sM), 2)
    push!(srows, Any[lab, n, Gmax, θmax, τmax, meshG..., Gb, Gglob])
    @printf("  (%s) n=%d: G = %.6f at θ = %.4f π, t = %.4f h³ | mesh maxima m = %s: %s | 16-cell dense check %.10f vs Bloch %.10f\n",
            join(collect(lab), ","), n, Gmax, θmax / π, τmax, join(MESHES, ","),
            join([@sprintf("%.4f", x) for x in meshG], " "), Gglob, Gb)
end
write_csv(joinpath(RESULTS, "e5_transient_growth.csv"), ["triple", "n", "theta", "G_theta", "tau_argmax_t_over_h3"], rows)
write_csv(joinpath(RESULTS, "e5_summary.csv"),
          ["triple", "n", "G_sup_theta", "theta_argmax", "tau_argmax", ["G_mesh_m$(mm)" for mm in MESHES]...,
           "G_bloch_m16", "G_dense_global_m16"], srows)
@printf("  elapsed %.1f s\n", time() - t0)
