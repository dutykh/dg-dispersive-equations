# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e3_stationary_modes.jl  (experiment E3)
# Spurious stationary modes of the LDG Airy scheme. On [0, 2π) with m = 64 cells, a rough datum (random
# values at n + 1 equispaced points of every cell) and a smooth datum carrying a grid-scale oscillation
# (cos x + 0.1 s, s = (−1)^{(n+1)j} φ_n(ξ) on cell j: the highest Legendre mode, alternating from cell to
# cell for even n and repeated in every cell for odd n) are evolved exactly by
# exp(−tL) for the traces (1/2, 1/2, 1/2), (1, 1/2, 0) (one central trace), (1, 1, 0) and
# (3/4, 3/4, 1/4), n = 2 and 3. The grid-scale content is the Bloch component at θ* = π (n even) or
# θ* = 0 (n odd, mean removed). Recorded in time: its M-norm g(t), its coefficient on the stationary mode
# of the central scheme (modulus and phase), and, for the schemes that have a stationary mode at θ*, the
# coefficient of the spectral projection on it. Outputs: results/e3_stationary_modes.csv (time series),
# results/e3_kernels.csv (kernel dimensions and the slowest decay rate at θ*), results/e3_snapshots.csv
# (u_h − Π u_exact at 16 points in each of the first 16 cells at four times, smooth datum with the
# grid-scale oscillation).
# Usage: julia -t auto run_e3_stationary_modes.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf, Random

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)

const m = 64
const Lp = 2π
const h = Lp / m
const SCHEMES = [("central", (1 // 2, 1 // 2, 1 // 2)), ("one_central", (1, 1 // 2, 0)),
                 ("upwind_110", (1, 1, 0)), ("noncentral_3414", (3 // 4, 3 // 4, 1 // 4))]
const TS = vcat(0.0, 10 .^ range(-7, 1; length=81))

Mw(n) = Float64[1 / (2l + 1) for l in 0:n]
mdot(a, b, n) = sum(conj(a[l+1]) * b[l+1] / (2l + 1) for l in 0:n)

"""
Kernel of L(θ*): a right basis Rb (M-orthonormal; at θ* = 0 the constant e_0 first, then the
stationary modes M-orthogonal to it), a left basis Y of the same dimension, and the column index of the
first stationary mode other than the constant. The coefficients of a block vector b on the kernel are
(YᴴRb)⁻¹ Yᴴ b (spectral projection); for a stationary mode this coefficient is invariant in time.
"""
function stationary_modes(n, ds, θs)
    Lb = symbol(n, ds, θs)
    tol = 1e-10 * opnorm(Lb)
    R = nullspace(Lb; atol=tol)
    Y = nullspace(Matrix(Lb'); atol=tol)
    @assert size(R, 2) == size(Y, 2)
    basis = Vector{Vector{ComplexF64}}()
    if θs == 0
        e0 = zeros(ComplexF64, n + 1)
        e0[1] = 1
        push!(basis, e0)
    end
    for j in 1:size(R, 2)
        v = ComplexF64.(R[:, j])
        for q in basis
            v .-= mdot(q, v, n) / mdot(q, q, n) .* q
        end
        nv = sqrt(real(mdot(v, v, n)))
        nv > 1e-8 && push!(basis, v ./ nv)
    end
    Rb = isempty(basis) ? zeros(ComplexF64, n + 1, 0) : hcat(basis...)
    return Rb, Y, θs == 0 ? 2 : 1
end

kernel_coefficients(Rb, Y, b) = size(Rb, 2) == 0 ? ComplexF64[] : (Y' * Rb) \ (Y' * b)

function datum_random(n, seed)
    rng = MersenneTwister(seed)
    xs = range(0, 1; length=n + 1)
    V = 2 .* rand(rng, n + 1, m) .- 1
    # interpolate the nodal values by the Legendre basis on every cell
    A = hcat([legendre01(n, ξ)[1] for ξ in xs]...)'   # A[i, l] = φ_l(ξ_i)
    return A \ V
end

function datum_grid(n)
    U = project(x -> cos(x), n, m, h)
    U[n+1, :] .+= 0.1 .* [(-1)^((n + 1) * j) for j in 0:m-1]
    return U
end

rows = Vector{Any}[]
krows = Vector{Any}[]
snaprows = Dict{Any,Any}()
lk = ReentrantLock()
t0 = time()
jobs = [(n, sname, ds, dname) for n in (2, 3) for (sname, ds) in SCHEMES for dname in ("random", "grid")]
Threads.@threads for (n, sname, ds, dname) in jobs
    θs = iseven(n) ? Float64(π) : 0.0
    lstar = iseven(n) ? m ÷ 2 : 0
    Ls = bloch_blocks(n, m, h, ds; half=true)
    Rc, _, ic = stationary_modes(n, (1 // 2, 1 // 2, 1 // 2), θs)
    vc = Rc[:, ic]
    Rs, Ys, is = stationary_modes(n, ds, θs)
    nstat = size(Rs, 2) - (is - 1)
    U0 = dname == "random" ? datum_random(n, 7 + n) : datum_grid(n)
    blk(U) = begin
        bf = bloch_component(U, lstar)
        b = copy(bf)
        θs == 0 && (b[1] = 0)
        b, bf
    end
    b0, _ = blk(U0)
    g0 = sqrt(real(mdot(b0, b0, n)))
    for t in TS
        U = evolve_exact(U0, Ls, t)
        b, bf = blk(U)
        g = sqrt(real(mdot(b, b, n)))
        pc = mdot(vc, b, n)
        ps = nstat > 0 ? abs(kernel_coefficients(Rs, Ys, bf)[is]) : 0.0
        lock(lk) do
            push!(rows, Any[n, sname, dname, t, t / h^3, g / g0, abs(pc) / g0, angle(pc), ps / g0, l2norm(U, h) / l2norm(U0, h)])
        end
    end
    λ = eigvals(Ls[:, :, lstar+1])
    nz = [abs(x) > 1e-9 * maximum(abs.(λ)) for x in λ]
    slow = minimum(real(λ[nz]))
    if dname == "grid"
        # snapshots of u_h − Π u_exact (smooth part) at 16 points in each of the first 16 cells
        xs = [j * h + h * (i + 0.5) / 16 for j in 0:15 for i in 0:15]
        snaps = []
        for t in (0.0, 0.01, 0.1, 1.0)
            U = evolve_exact(U0, Ls, t)
            Ue = project(x -> cos(x + t), n, m, h)
            push!(snaps, evaluate(U - Ue, h, xs))
        end
        lock(lk) do
            snaprows[(n, sname)] = (xs, snaps)
        end
    end
    lock(lk) do
        dname == "random" && push!(krows, Any[n, sname, join(map(string, ds), " "), θs, nstat, slow, slow * h^3])
    end
end
sort!(rows; by=r -> (r[1], r[2], r[3], r[4]))
sort!(krows; by=r -> (r[1], r[2]))
write_csv(joinpath(RESULTS, "e3_stationary_modes.csv"),
          ["n", "scheme", "datum", "t", "t_over_h3", "grid_content_rel", "central_kernel_coeff_rel",
           "central_kernel_coeff_phase", "own_kernel_projection_rel", "l2_rel"], rows)
write_csv(joinpath(RESULTS, "e3_kernels.csv"),
          ["n", "scheme", "traces", "theta_star", "stationary_modes_besides_constant",
           "slowest_decay_rate_nonzero_at_theta_star", "slowest_decay_rate_times_h3"], krows)
open(joinpath(RESULTS, "e3_snapshots.csv"), "w") do io
    names = [(n, s) for n in (2, 3) for (s, _) in SCHEMES]
    println(io, join(["x"; "cell"; ["err_n$(n)_$(s)_t$(t)" for (n, s) in names for t in ("0", "0.01", "0.1", "1")]], ","))
    xs = snaprows[(2, "central")][1]
    for i in eachindex(xs)
        vals = [snaprows[k][2][it][i] for k in names for it in 1:4]
        println(io, join([@sprintf("%.6e", xs[i]); string((i - 1) ÷ 16); [@sprintf("%.6e", v) for v in vals]], ","))
    end
end

println("E3: stationary grid-scale content, m = 64 on [0, 2π), θ* = π for n = 2, θ* = 0 for n = 3 (mean removed)")
for n in (2, 3), (sname, ds) in SCHEMES[1:2]
    Rb, _, i0 = stationary_modes(n, ds, iseven(n) ? Float64(π) : 0.0)
    v = Rb[:, i0]
    v = v ./ v[argmax(abs.(v))]
    @printf("  stationary mode of %-12s n=%d at θ* (Legendre coefficients, largest = 1): %s\n", sname, n,
            join([@sprintf("%.6f", real(x)) for x in v], " "))
end
for r in krows
    @printf("  n=%d %-16s traces (%s): stationary modes at θ* besides the constant: %d; slowest nonzero decay rate at θ*: %.3e (= %.4f/h³)\n",
            r[1], r[2], r[3], r[5], r[6], r[7])
end
for n in (2, 3), (sname, _) in SCHEMES, dname in ("random", "grid")
    sel = filter(r -> r[1] == n && r[2] == sname && r[3] == dname, rows)
    i1 = findfirst(r -> r[4] >= 0.01, sel)
    @printf("  n=%d %-16s %-6s: grid content g(t)/g(0) at t = 1e-3, 1e-2, 10: %.3e %.3e %.3e | coefficient on the stationary mode of the central scheme: %.4f -> %.4e (phase drift %.1e) | own stationary projection %.4f -> %.4f\n",
            n, sname, dname, sel[findfirst(r -> r[4] >= 1e-3, sel)][6], sel[i1][6], sel[end][6], sel[1][7], sel[end][7],
            abs(sel[end][8] - sel[1][8]), sel[1][9], sel[end][9])
end
@printf("  elapsed %.1f s\n", time() - t0)
