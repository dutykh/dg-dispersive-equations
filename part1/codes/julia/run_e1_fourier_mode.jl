# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e1_fourier_mode.jl  (experiment E1)
# A single Fourier mode u0 = cos(kx), k = 1, on [0, 2π), projected on the LDG space of degree n with
# traces (α, β, γ) = (1, 1, 0), evolved by the exact LDG exponential exp(−tL). The projection of e^{ikx}
# is a Bloch wave of phase θ = kh, so the evolution takes place in one Bloch block. The Fourier
# amplitude a(t) of u_h, divided by the exact amplitude e^{ik³t}/2, behaves after the transient of the
# computational modes as exp(−k³ d t + i k³ s t): d is the measured decay rate (−Im ω_h/k³) and s the
# measured phase-speed error (Re ω_h/(−k³) − 1), fitted on a window after the transient. Theory:
# d = C_n (kh)^{2n+1}, s = 2n/((2n+1)(2n+3)) C_n (kh)^{2n+2}, C_n = (1/2)(n!/(2n+1)!)².
# The single-block evolution is done in 256-bit arithmetic; the same measurement on the whole m-cell
# mesh in double precision (FFT over cells) is recorded where the decay is resolvable.
# Output: results/e1_fourier_mode.csv. Usage: julia -t auto run_e1_fourier_mode.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)

const TRACES = (1, 1, 0)
const MS = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
const NS = 1:4

"""
Measurement in one Bloch block, 256-bit arithmetic. Returns (d, s, d_eig, s_eig, t1, overlap).
"""
function measure_block(n, m)
    setprecision(BigFloat, 256) do
        θ = 2 * BigFloat(π) / m
        h = θ
        P = symbol(n, TRACES, θ)
        L = P ./ h^3
        b, λs, V = physical_branch(P, θ)
        λ = λs ./ h^3
        λp = λ[b]
        spur = [real(λ[k]) for k in eachindex(λ) if k != b]
        @assert minimum(spur) > 0
        t1 = 120 / minimum(spur)
        Û0 = bloch_wave_projection(n, θ)
        c = [Û0[l+1] / (2l + 1) for l in 0:n]
        ts = [t1 + (i - 1) * BigFloat(1) / 8 for i in 1:9]
        lr = BigFloat[]
        ar = BigFloat[]
        for t in ts
            a = dot(c, expm_M(L, t) * Û0) / 2
            r = a / (cis(t) / 2)
            push!(lr, log(abs(r)))
            push!(ar, angle(r))
        end
        for i in 2:length(ar)
            while ar[i] - ar[i-1] > π
                ar[i] -= 2 * BigFloat(π)
            end
            while ar[i] - ar[i-1] < -π
                ar[i] += 2 * BigFloat(π)
            end
        end
        sd, _ = linfit(ts, lr)
        ss, _ = linfit(ts, ar)
        resid = maximum(abs.(lr .- (lr[1] .+ sd .* (ts .- ts[1]))))
        ov = abs((V \ Û0)[b]) * mnorm_block(V[:, b]) / mnorm_block(Û0)
        devd = abs(-sd / real(λp) - 1)
        devs = abs(ss / (-imag(λp) - 1) - 1)
        return Float64(-sd), Float64(ss), Float64(real(λp)), Float64(-imag(λp) - 1), Float64(t1),
               Float64(ov), Float64(resid), Float64(devd), Float64(devs)
    end
end

"""
Measurement on the whole m-cell mesh in double precision (exact FFT evolution). NaN when the decay over
the window cannot be resolved.
"""
function measure_global(n, m, deig, t1)
    h = 2π / m
    τ = clamp(1e-3 / deig, 1.0, 1e4)
    deig * τ < 1e-4 && return NaN, NaN
    Ls = bloch_blocks(n, m, h, TRACES; half=true)
    U0 = project(x -> cos(x), n, m, h)
    ξ, w = gauss_legendre(n + 10)
    Φ, _ = basis_matrices(n, ξ)
    ts = [t1 + (i - 1) * τ / 8 for i in 1:9]
    lr = Float64[]
    ar = Float64[]
    for t in ts
        U = evolve_exact(U0, Ls, t)
        uq = Φ * U
        a = sum(w[q] * uq[q, j+1] * cis(-(j * h + h * ξ[q])) for q in eachindex(ξ), j in 0:m-1) * h / (2π)
        r = a / (cis(t) / 2)
        push!(lr, log(abs(r)))
        push!(ar, angle(r))
    end
    for i in 2:length(ar)
        while ar[i] - ar[i-1] > π
            ar[i] -= 2π
        end
        while ar[i] - ar[i-1] < -π
            ar[i] += 2π
        end
    end
    sd, _ = linfit(ts, lr)
    ss, _ = linfit(ts, ar)
    return -sd, ss
end

jobs = [(n, m) for n in NS for m in MS]
res = Dict{Tuple{Int,Int},Any}()
lk = ReentrantLock()
t0 = time()
Threads.@threads for (n, m) in jobs
    d, s, de, se, t1, ov, resid, devd, devs = measure_block(n, m)
    dg, sg = measure_global(n, m, de, t1)
    lock(lk) do
        res[(n, m)] = (d, s, de, se, t1, ov, resid, dg, sg, devd, devs)
    end
end

rows = Vector{Any}[]
println("E1: Fourier mode cos(x) under LDG Airy (1,1,0); decay d = -Im ω_h/k³, phase error s = Re ω_h/(-k³) - 1")
for n in NS
    C1 = Cn1(n)
    C2 = Cn2(n)
    khs = Float64[]
    ds = Float64[]
    ss = Float64[]
    for m in MS
        d, s, de, se, t1, ov, resid, dg, sg, devd, devs = res[(n, m)]
        kh = 2π / m
        push!(rows, Any[n, m, kh, d, de, C1 * kh^(2n + 1), s, se, C2 * kh^(2n + 2), dg, sg, t1, ov, devd, devs])
        push!(khs, kh)
        push!(ds, d)
        push!(ss, s)
    end
    sld = local_slopes(khs, ds)
    sls = local_slopes(khs, ss)
    fd, _ = linfit(log.(khs[end-3:end]), log.(ds[end-3:end]))
    fs, _ = linfit(log.(khs[end-3:end]), log.(ss[end-3:end]))
    @printf("n=%d  decay slope %.4f (theory %d), phase slope %.4f (theory %d); finest kh=%.4f: d/(C_n(kh)^%d) = %.6f, s/(C2(kh)^%d) = %.6f\n",
            n, fd, 2n + 1, fs, 2n + 2, khs[end], 2n + 1, ds[end] / (C1 * khs[end]^(2n + 1)), 2n + 2,
            ss[end] / (C2 * khs[end]^(2n + 2)))
    println("      local decay slopes  ", join([@sprintf("%.3f", x) for x in sld], " "))
    println("      local phase slopes  ", join([@sprintf("%.3f", x) for x in sls], " "))
end
maxdev = maximum(r[14] for r in rows)
maxdevs = maximum(r[15] for r in rows)
g = filter(r -> !isnan(r[10]), rows)
maxg = isempty(g) ? NaN : maximum(abs(r[10] / r[5] - 1) for r in g)
maxgs = isempty(g) ? NaN : maximum(abs(r[11] / r[8] - 1) for r in g if abs(r[8]) > 1e-12)
@printf("measured (time-window fit) vs eigenvalue of the physical branch, 256-bit block: max rel dev decay %.1e, phase %.1e\n",
        maxdev, maxdevs)
@printf("same measurement on the whole m-cell mesh in double precision (%d of %d cases resolvable): max rel dev decay %.1e, phase %.1e\n",
        length(g), length(rows), maxg, maxgs)
@printf("physical-branch overlap of the projected mode: min %.6f; elapsed %.1f s\n", minimum(r[13] for r in rows), time() - t0)

write_csv(joinpath(RESULTS, "e1_fourier_mode.csv"),
          ["n", "m", "kh", "decay_meas", "decay_eig", "decay_asym", "phase_meas", "phase_eig", "phase_asym",
           "decay_meas_global_f64", "phase_meas_global_f64", "t_window_start", "physical_overlap",
           "reldev_decay_meas_vs_eig", "reldev_phase_meas_vs_eig"], rows)
