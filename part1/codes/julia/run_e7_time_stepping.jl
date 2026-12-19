# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e7_time_stepping.jl  (experiment E7)
# Time stepping of the semi-discrete LDG Airy system u' = −L u on [0, 2π).
#  (a) Explicit limits. For RK4 and SSPRK3, traces (1, 1, 0) (dissipative) and (1, 1/2, 0) (spectrum on
#      the imaginary axis), n = 1..4, m = 16, 32, 64: the largest stable step measured by time stepping
#      (bisection on dt; unstable when ‖u‖ grows by 10³ within 5·10⁴ steps from random data), the exact
#      linear-stability limit max{dt : |R(−dt λ)| ⩽ 1 for every eigenvalue on the mesh}, the same over a
#      fine θ grid (mesh independent once scaled by h³), and the spectral-radius estimate R/ρ(L) with
#      R = 2√2 (RK4) and √3 (SSPRK3), the extents of the stability regions on the imaginary axis.
#      ρ(L) h³ is also tabulated for m = 16..128 to show ρ(L) ∝ h⁻³.
#  (b) Amplitude loss of the physical mode per unit time. Traces (1, 1, 0), n = 1..3, m = 16 (kh = π/8),
#      u0 = cos x, backward Euler, BDF2 (second value from the exact semi-discrete solution) and the
#      two-stage Gauss–Legendre method, dt from 0.003 to 1 (dt k³ = dt): measured decay rate and frequency
#      of the Fourier amplitude over the second half of [0, T], T = min(200, 20/predicted loss) so that the
#      amplitude stays far above round-off, against −log|g(−dt λ)|/dt and
#      arg g(−dt λ)/dt for the principal amplification factor g, and against the semi-discrete Re λ.
# Outputs: results/e7_stability_limits.csv, results/e7_spectral_radius.csv, results/e7_amplitude_loss.csv.
# Usage: julia -t auto run_e7_time_stepping.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, SparseArrays, Printf, Random

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)
const Lp = 2π

# ---------------------------------------------------------------------------------------------------
# (a) explicit stability limits
# ---------------------------------------------------------------------------------------------------
const RMETH = Dict("RK4" => (R_rk4, 2sqrt(2.0)), "SSPRK3" => (R_ssprk3, sqrt(3.0)))

"""
Largest dt with max_λ |R(−dt λ)| ⩽ 1 + tol, scanning from 0 and bisecting at the first crossing.
"""
function spectral_limit(R, λs, dtguess; tol=1e-12)
    f(dt) = maximum(abs(R(-dt * λ)) for λ in λs) - 1 - tol
    grid = range(0, 3dtguess; length=3001)[2:end]
    i = findfirst(dt -> f(dt) > 0, grid)
    i === nothing && return Inf
    a = i == 1 ? 0.0 : grid[i-1]
    b = grid[i]
    for _ in 1:100
        c = (a + b) / 2
        f(c) > 0 ? (b = c) : (a = c)
    end
    return a
end

function measured_limit(method, A, nb, m, dtguess; nsteps=50000, seed=1)
    N = size(A, 1)
    rng = MersenneTwister(seed)
    u0 = randn(rng, N)
    k1 = zeros(N); k2 = zeros(N); k3 = zeros(N); k4 = zeros(N); tmp = zeros(N)
    function unstable(dt)
        u = copy(u0)
        n0 = norm(u)
        for s in 1:nsteps
            if method == "RK4"
                rk4_step!(u, A, dt, k1, k2, k3, k4, tmp)
            else
                ssprk3_step!(u, A, dt, k1, k2, k3)
            end
            if s % 100 == 0
                nu = norm(u)
                (!isfinite(nu) || nu > 1e3 * n0) && return true
            end
        end
        return false
    end
    a, b = 0.5dtguess, 1.5dtguess
    while unstable(a)
        a /= 2
    end
    while !unstable(b)
        b *= 1.5
    end
    for _ in 1:40
        c = (a + b) / 2
        unstable(c) ? (b = c) : (a = c)
        (b - a) < 1e-7 * a && break
    end
    return (a + b) / 2
end

srows = Vector{Any}[]
for n in 1:4, (lab, ds) in (("110", (1, 1, 0)), ("1_12_0", (1, 1 // 2, 0)))
    θs = range(0, π; length=2001)
    ρ̃ = maximum(maximum(abs.(eigvals(symbol(n, ds, θ)))) for θ in θs)
    for m in (16, 32, 64, 128)
        h = Lp / m
        Ls = bloch_blocks(n, m, h, ds)
        ρ = maximum(maximum(abs.(eigvals(Ls[:, :, l]))) for l in 1:m)
        push!(srows, Any[lab, n, m, h, ρ, ρ * h^3, ρ̃])
    end
end
write_csv(joinpath(RESULTS, "e7_spectral_radius.csv"),
          ["traces", "n", "m", "h", "rho_L", "rho_L_times_h3", "rho_sup_theta_dimensionless"], srows)

jobs = [(lab, ds, n, m, meth) for n in 1:4 for (lab, ds) in (("110", (1, 1, 0)), ("1_12_0", (1, 1 // 2, 0)))
        for m in (16, 32, 64) for meth in ("RK4", "SSPRK3")]
lrows = Vector{Any}[]
lk = ReentrantLock()
t0 = time()
Threads.@threads for (lab, ds, n, m, meth) in jobs
    h = Lp / m
    R, Rim = RMETH[meth]
    Ls = bloch_blocks(n, m, h, ds)
    λmesh = vcat([eigvals(Ls[:, :, l]) for l in 1:m]...)
    ρ = maximum(abs.(λmesh))
    dtR = Rim / ρ
    dtmesh = spectral_limit(R, λmesh, dtR)
    λsup = vcat([eigvals(symbol(n, ds, θ)) ./ h^3 for θ in range(0, π; length=2001)]...)
    dtsup = spectral_limit(R, λsup, dtR)
    A = -airy_operator(n, m, h, ds)
    dtmeas = measured_limit(meth, A, n + 1, m, dtmesh)
    lock(lk) do
        push!(lrows, Any[lab, n, m, h, meth, ρ, dtmeas, dtmesh, dtsup, dtR, dtmeas / h^3, dtsup / h^3,
                         dtmeas / dtmesh, dtmeas / dtR])
    end
end
sort!(lrows; by=r -> (r[1], r[2], r[5], r[3]))
write_csv(joinpath(RESULTS, "e7_stability_limits.csv"),
          ["traces", "n", "m", "h", "method", "rho_L", "dt_measured", "dt_spectral_mesh", "dt_spectral_sup_theta",
           "dt_R_over_rho", "dt_measured_over_h3", "dt_sup_over_h3", "measured_over_spectral_mesh",
           "measured_over_R_over_rho"], lrows)

println("E7 (a): explicit stability limits for u' = -Lu, LDG Airy on [0, 2π)")
for r in srows
    r[3] == 128 && @printf("  ρ(L)h³ (%s) n=%d: m=16..128 → %s (sup over θ %.6f)\n", r[1], r[2],
                           join([@sprintf("%.6f", x[6]) for x in srows if x[1] == r[1] && x[2] == r[2]], " "), r[7])
end
for (lab, n, meth) in unique([(r[1], r[2], r[5]) for r in lrows])
    sel = filter(r -> r[1] == lab && r[2] == n && r[5] == meth, lrows)
    @printf("  (%s) n=%d %-6s: dt_max/h³ measured %s | spectral (mesh) %s | sup θ %.5f | measured/spectral %s | measured/(R/ρ) %s\n",
            lab, n, meth, join([@sprintf("%.5f", r[11]) for r in sel], " "), join([@sprintf("%.5f", r[8] / r[4]^3) for r in sel], " "),
            sel[1][12], join([@sprintf("%.5f", r[13]) for r in sel], " "), join([@sprintf("%.4f", r[14]) for r in sel], " "))
end
@printf("  elapsed %.1f s\n", time() - t0)

# ---------------------------------------------------------------------------------------------------
# (b) amplitude loss of the physical mode: backward Euler, BDF2, Gauss–Legendre
# ---------------------------------------------------------------------------------------------------
const T = 200.0
const DTS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
arows = Vector{Any}[]
t0 = time()
bjobs = [(n, meth, dt) for n in 1:3 for meth in ("BE", "BDF2", "Gauss") for dt in DTS]
Threads.@threads for (n, meth, dt) in bjobs
    m = 16
    h = Lp / m
    ds = (1, 1, 0)
    L = airy_operator(n, m, h, ds)
    N = size(L, 1)
    θ = h
    b, λs, _ = physical_branch(symbol(n, ds, θ), θ)
    λ = λs[b] / h^3
    U0 = project(x -> cos(x), n, m, h)
    ξ, w = gauss_legendre(n + 8)
    Φ, _ = basis_matrices(n, ξ)
    amp(u) = begin
        uq = Φ * reshape(u, n + 1, m)
        sum(w[q] * uq[q, j+1] * cis(-(j * h + h * ξ[q])) for q in eachindex(ξ), j in 0:m-1) * h / Lp
    end
    gpred = meth == "BE" ? g_be(-dt * λ) : meth == "BDF2" ? g_bdf2(-dt * λ) : R_gauss2(-dt * λ)
    Trun = min(T, 20 / max(-log(abs(gpred)) / dt, 1e-300))
    nst = max(4, round(Int, Trun / dt))
    u = vec(copy(U0))
    Id = sparse(1.0I, N, N)
    rec = Dict{Int,ComplexF64}()
    half = nst ÷ 2
    if meth == "BE"
        F = lu(Id + dt * L)
        for s in 1:nst
            u = F \ u
            (s == half || s == nst) && (rec[s] = amp(u))
        end
        g = g_be(-dt * λ)
    elseif meth == "BDF2"
        F = lu(1.5 * Id + dt * L)
        uold = copy(u)
        u = vec(evolve_exact(U0, bloch_blocks(n, m, h, ds; half=true), dt))
        for s in 2:nst
            unew = F \ (2 .* u .- 0.5 .* uold)
            uold = u
            u = unew
            (s == half || s == nst) && (rec[s] = amp(u))
        end
        g = g_bdf2(-dt * λ)
    else
        G = GaussStepper(L, nothing, dt, n + 1, m)
        for s in 1:nst
            gauss_step!(u, G)
            (s == half || s == nst) && (rec[s] = amp(u))
        end
        g = R_gauss2(-dt * λ)
    end
    τ = (nst - half) * dt
    loss = -(log(abs(rec[nst])) - log(abs(rec[half]))) / τ
    dph = angle(rec[nst] / rec[half])
    # unwrap the phase advance with the predicted one
    pred_ph = angle(g) / dt * τ
    dph += 2π * round((pred_ph - dph) / (2π))
    freq = dph / τ
    lock(lk) do
        push!(arows, Any[n, meth, dt, loss, -log(abs(g)) / dt, real(λ), freq, angle(g) / dt, -imag(λ), nst * dt])
    end
end
sort!(arows; by=r -> (r[1], r[2], r[3]))
write_csv(joinpath(RESULTS, "e7_amplitude_loss.csv"),
          ["n", "method", "dt", "loss_rate_measured", "loss_rate_predicted", "loss_rate_semidiscrete",
           "frequency_measured", "frequency_predicted", "frequency_semidiscrete", "run_length"], arows)
println("E7 (b): amplitude loss per unit time of the physical mode, LDG (1,1,0), cos x on 16 cells (kh = π/8), exact frequency 1")
for n in 1:3, meth in ("BE", "BDF2", "Gauss")
    sel = filter(r -> r[1] == n && r[2] == meth, arows)
    @printf("  n=%d %-5s dt = %s: loss measured %s | predicted %s | semi-discrete %.3e | frequency error measured %s\n",
            n, meth, join([@sprintf("%g", r[3]) for r in sel], ","), join([@sprintf("%.3e", r[4]) for r in sel], " "),
            join([@sprintf("%.3e", r[5]) for r in sel], " "), sel[1][6], join([@sprintf("%+.2e", r[7] - 1) for r in sel], " "))
end
@printf("  max rel. deviation measured vs predicted loss: %.1e (cases with loss > 1e-9)\n",
        maximum(abs(r[4] / r[5] - 1) for r in arows if r[5] > 1e-9))
@printf("  elapsed %.1f s\n", time() - t0)
