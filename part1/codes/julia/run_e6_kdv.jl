# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e6_kdv.jl  (experiment E6)
# LDG schemes for KdV, u_t + 6uu_x + u_xxx = 0, written u_t + (3u² + p)_x = 0, p = q_x, q = u_x, with
# the nonlinear flux f̂ = (u⁻)² + u⁻u⁺ + (u⁺)² (energy conservative, "ec") or local Lax–Friedrichs
# ("llf"). Five parts, selected by the command-line words soliton, invariants, collision, zk, zkrec (all
# by default).
#   soliton     solitary wave u = (c/2) sech²((√c/2)(x − ct − x0)) on [0, 80) (tails below 1e−17),
#               traces (1, 1, 0), ec flux, ETDRK4 with the dispersion exact per Bloch block;
#               c = 1, n = 1..3, m = 40..640, one transit (T = 80); c = 4, n = 2, T = 20. Recorded: L² error,
#               phase error (position by maximal correlation with the exact profile, measured on u_h and on
#               the projection of the exact solution and subtracted), amplitude error (same convention),
#               drifts of mass, ∫u² and H = ∫(q²/2 − u³), q = 𝒟_γ u. Time-step check by halving dt.
#   invariants  c = 1, n = 2, m = 160, T = 40, dt = 0.01: the schemes (1, 1/2, 0) + ec (conservative),
#               (1, 1, 0) + ec and (1, 1, 0) + llf, each with ETDRK4, KenCarp4 (IMEX: implicit dispersion,
#               explicit nonlinearity) and two-stage Gauss–Legendre.
#   collision   exact two-soliton solution, k = (2, 1), on [0, 110), T = 15, n = 2, 3, h = 1/4, traces
#               (1, 1, 0) + ec, ETDRK4: error, invariants, peak positions; space–time samples.
#   zk          Zabusky–Kruskal: u_t + uu_x + δ²u_xxx = 0, δ = 0.022, u(x, 0) = cos(πx) on [0, 2), to
#               t = 3.6/π, implemented directly (a = 1/2, ε = δ²), n = 3, m = 256 and 512, (1, 1, 0) + ec,
#               ETDRK4: invariants, the two resolutions compared, the crests at the final time, space–time
#               samples (73 instants, 256 points, both meshes).
#   zkrec       the same problem to t = 32 t_B (t_B = 1/π), m = 256 and 512: the share of the energy in the
#               first Fourier mode, the distance ‖u(t) − u(0)‖/‖u(0)‖ and the same distance after the best
#               translation of u(0), to locate the near-recurrence of the initial state (Zabusky and
#               Kruskal: t_R ≈ 30.4 t_B), and space–time samples (257 instants, 256 points, m = 512).
# Outputs: results/e6_soliton.csv, e6_soliton_summary.csv, e6_invariants.csv, e6_collision.csv,
# e6_collision_spacetime.csv, e6_zk.csv, e6_zk_spacetime.csv, e6_zk_recurrence.csv,
# e6_zk_recurrence_spacetime.csv. Usage: julia -t auto run_e6_kdv.jl [parts]

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf, SparseArrays

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)
const PARTS = isempty(ARGS) ? ["soliton", "invariants", "collision", "zk", "zkrec"] : ARGS

wrapd(d, L) = mod(d + L / 2, L) - L / 2

"""
Position of a solitary wave of speed c in u_h: the maximiser X of ∫ u_h(x) S(x − X) dx, S the exact
profile, by Newton's method from the guess Xg.
"""
function soliton_position(U, h, c, Xg, Lp, ξ, w, Φ)
    uq = Φ * U
    m = size(U, 2)
    X = Xg
    for _ in 1:60
        g = 0.0
        H = 0.0
        for j in 0:m-1, q in eachindex(ξ)
            x = j * h + h * ξ[q]
            g -= w[q] * uq[q, j+1] * soliton_d1(x, 0.0; c=c, x0=X, L=Lp)
            H += w[q] * uq[q, j+1] * soliton_d2(x, 0.0; c=c, x0=X, L=Lp)
        end
        ΔX = -g / H
        X += ΔX
        abs(ΔX) < 1e-13 && break
    end
    return mod(X, Lp)
end

"""
Local maxima of u on the uniform grid xs above the level lev, refined by a parabola through three samples.
"""
function crests(xs, u, lev)
    out = Tuple{Float64,Float64}[]
    N = length(u)
    dx = xs[2] - xs[1]
    for i in 1:N
        a, b, c = u[mod1(i - 1, N)], u[i], u[mod1(i + 1, N)]
        if b > a && b >= c && b > lev
            den = a - 2b + c
            s = den == 0 ? 0.0 : 0.5 * (a - c) / den
            push!(out, (xs[i] + s * dx, b - 0.25 * (a - c) * s))
        end
    end
    return out
end

# ======================================================================================================
# Part 1: solitary wave, mesh refinement
# ======================================================================================================
function run_soliton(n, m, c, Lp, T, dtt; ds=(1, 1, 0), flux=:ec, outevery=1.0)
    h = Lp / m
    x0 = Lp / 2
    nsub = max(1, round(Int, outevery / dtt))
    dt = outevery / nsub
    NL = KdVNonlinear(n, m, h; flux=flux)
    Ls = bloch_blocks(n, m, h, ds; half=true)
    exact(t) = x -> soliton(x, t; c=c, x0=x0, L=Lp)
    U0 = project(exact(0.0), n, m, h; Q=n + 12)
    S = ETDRK4Stepper(NL, Ls, dt, U0)
    Dq = dg_derivative(n, m, h, ds[3])
    ξ, w = gauss_legendre(n + 8)
    Φ, _ = basis_matrices(n, ξ)
    M0, E0, H0 = mass(U0, h), l2norm2(U0, h), hamiltonian(U0, h, Dq, NL)
    rows = Vector{Any}[]
    U = U0
    t = 0.0
    X = x0
    for k in 0:round(Int, T / outevery)
        if k > 0
            for _ in 1:nsub
                etdrk4_step!(S)
            end
            U = etdrk4_solution(S)
            t = k * outevery
        end
        # position and height measured identically on u_h and on the projection of the exact solution,
        # so that the bias of the estimator due to the projection error cancels
        X = soliton_position(U, h, c, mod(x0 + c * t, Lp), Lp, ξ, w, Φ)
        Ue = project(exact(t), n, m, h; Q=n + 12)
        Xe = soliton_position(Ue, h, c, mod(x0 + c * t, Lp), Lp, ξ, w, Φ)
        ph = wrapd(X - Xe, Lp)
        amp = evaluate(U, h, [X])[1] / evaluate(Ue, h, [Xe])[1] - 1
        push!(rows, Any[n, m, c, h, dt, t, l2_error(U, h, exact(t)), ph, amp, (mass(U, h) - M0) / M0,
                        (l2norm2(U, h) - E0) / E0, (hamiltonian(U, h, Dq, NL) - H0) / abs(H0),
                        wrapd(X - (x0 + c * t), Lp)])
    end
    return rows, U
end

if "soliton" in PARTS
    t0 = time()
    Lp = 80.0
    jobs = Any[(n, m, 1.0, 80.0) for n in 1:3 for m in (40, 80, 160, 320, 640)]
    append!(jobs, [(2, m, 4.0, 20.0) for m in (80, 160, 320)])
    dtof(n, m, c) = min(0.02, 0.25 * (Lp / m) / ((n + 1)^2 * max(1.0, c)))
    # time-step checks: the finest meshes again with dt/2
    checks = [(3, 640, 1.0, 80.0), (2, 320, 1.0, 80.0), (1, 640, 1.0, 80.0)]
    alljobs = vcat([(j..., 1.0) for j in jobs], [(j..., 0.5) for j in checks])
    sort!(alljobs; by=j -> -j[2] * (j[1] + 1)^3 / j[5])
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    Threads.@threads for (n, m, c, T, fac) in alljobs
        rows, U = run_soliton(n, m, c, Lp, T, fac * dtof(n, m, c))
        lock(lk) do
            res[(n, m, c, fac)] = (rows, U)
        end
    end
    rows = Vector{Any}[]
    for j in jobs
        append!(rows, res[(j[1], j[2], j[3], 1.0)][1])
    end
    write_csv(joinpath(RESULTS, "e6_soliton.csv"),
              ["n", "m", "c", "h", "dt", "t", "l2_error", "phase_error", "amplitude_rel_error", "mass_rel_drift",
               "l2sq_rel_drift", "hamiltonian_rel_drift", "phase_error_raw_vs_x0_plus_ct"], rows)
    srows = Vector{Any}[]
    println("E6 soliton: KdV solitary wave, LDG (1,1,0) + ec flux, ETDRK4, domain [0, 80)")
    for c in (1.0, 4.0), n in 1:3
        ms = [j[2] for j in jobs if j[1] == n && j[3] == c]
        isempty(ms) && continue
        T = c == 1.0 ? 80.0 : 20.0
        hs = Lp ./ ms
        e10 = [res[(n, mm, c, 1.0)][1][findfirst(r -> r[6] >= 10 - 1e-9 || r[6] >= T - 1e-9, res[(n, mm, c, 1.0)][1])][7] for mm in ms]
        eT = [res[(n, mm, c, 1.0)][1][end][7] for mm in ms]
        pT = [abs(res[(n, mm, c, 1.0)][1][end][8]) for mm in ms]
        aT = [res[(n, mm, c, 1.0)][1][end][9] for mm in ms]
        dE = [res[(n, mm, c, 1.0)][1][end][11] for mm in ms]
        dM = [maximum(abs(r[10]) for r in res[(n, mm, c, 1.0)][1]) for mm in ms]
        dH = [res[(n, mm, c, 1.0)][1][end][12] for mm in ms]
        @printf("  c=%.0f n=%d, m = %s (T = %.0f)\n", c, n, join(ms, ","), T)
        @printf("      L2 error at t=10: %s   orders %s\n", join([@sprintf("%.3e", x) for x in e10], " "),
                join([@sprintf("%.2f", x) for x in local_slopes(hs, e10)], " "))
        @printf("      L2 error at t=T : %s   orders %s\n", join([@sprintf("%.3e", x) for x in eT], " "),
                join([@sprintf("%.2f", x) for x in local_slopes(hs, eT)], " "))
        @printf("      |phase error| at T: %s   orders %s\n", join([@sprintf("%.3e", x) for x in pT], " "),
                join([@sprintf("%.2f", x) for x in local_slopes(hs, pT)], " "))
        @printf("      amplitude rel. error at T: %s | ∫u² drift at T: %s | max mass drift %.1e | H drift at T: %s\n",
                join([@sprintf("%.2e", x) for x in aT], " "), join([@sprintf("%.2e", x) for x in dE], " "),
                maximum(dM), join([@sprintf("%.2e", x) for x in dH], " "))
        for (i, mm) in enumerate(ms)
            push!(srows, Any[c, n, mm, Lp / mm, e10[i], eT[i], pT[i], aT[i], dE[i], dM[i], dH[i]])
        end
    end
    for (n, m, c, T) in checks
        a = res[(n, m, c, 1.0)][1][end]
        b = res[(n, m, c, 0.5)][1][end]
        @printf("  time-step check n=%d m=%d: dt %.2e vs %.2e: L2 error %.6e vs %.6e, phase %.6e vs %.6e, |ΔU| = %.2e\n",
                n, m, a[5], b[5], a[7], b[7], a[8], b[8], l2norm(res[(n, m, c, 1.0)][2] - res[(n, m, c, 0.5)][2], Lp / m))
    end
    write_csv(joinpath(RESULTS, "e6_soliton_summary.csv"),
              ["c", "n", "m", "h", "l2_error_t10", "l2_error_T", "abs_phase_error_T", "amplitude_rel_error_T",
               "l2sq_rel_drift_T", "max_abs_mass_rel_drift", "hamiltonian_rel_drift_T"], srows)
    @printf("  elapsed %.1f s\n", time() - t0)
end

# ======================================================================================================
# Part 2: invariants and time integrators
# ======================================================================================================
if "invariants" in PARTS
    t0 = time()
    Lp = 80.0
    n = 2
    m = 160
    h = Lp / m
    c = 1.0
    x0 = Lp / 2
    T = 40.0
    dt = 0.01
    outevery = 0.5
    schemes = [("conservative_ec", (1, 1 // 2, 0), :ec), ("upwind_ec", (1, 1, 0), :ec), ("upwind_llf", (1, 1, 0), :llf)]
    exact(t) = x -> soliton(x, t; c=c, x0=x0, L=Lp)
    U0 = project(exact(0.0), n, m, h; Q=n + 12)
    ξ, w = gauss_legendre(n + 8)
    Φ, _ = basis_matrices(n, ξ)
    touts = collect(0.0:outevery:T)
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    jobs = [(s..., integ) for s in schemes for integ in ("ETDRK4", "KenCarp4", "Gauss")]
    Threads.@threads for (sname, ds, flux, integ) in jobs
        NL = KdVNonlinear(n, m, h; flux=flux)
        La = airy_operator(n, m, h, ds)
        Dq = dg_derivative(n, m, h, ds[3])
        sols = Matrix{Float64}[]
        tw = @elapsed begin
            if integ == "ETDRK4"
                S = ETDRK4Stepper(NL, bloch_blocks(n, m, h, ds; half=true), dt, U0)
                push!(sols, copy(U0))
                for k in 2:length(touts)
                    for _ in 1:round(Int, outevery / dt)
                        etdrk4_step!(S)
                    end
                    push!(sols, etdrk4_solution(S))
                end
            elseif integ == "KenCarp4"
                sol = solve_kencarp4(U0, La, NL, T, dt; saveat=touts)
                for u in sol.u
                    push!(sols, reshape(copy(u), n + 1, m))
                end
            else
                G = GaussStepper(La, NL, dt, n + 1, m)
                u = vec(copy(U0))
                push!(sols, copy(U0))
                for k in 2:length(touts)
                    for _ in 1:round(Int, outevery / dt)
                        gauss_step!(u, G)
                    end
                    push!(sols, reshape(copy(u), n + 1, m))
                end
            end
        end
        M0, E0, H0 = mass(U0, h), l2norm2(U0, h), hamiltonian(U0, h, Dq, NL)
        rows = Vector{Any}[]
        for (k, t) in enumerate(touts)
            U = sols[k]
            X = soliton_position(U, h, c, mod(x0 + c * t, Lp), Lp, ξ, w, Φ)
            push!(rows, Any[sname, integ, t, (mass(U, h) - M0) / M0, (l2norm2(U, h) - E0) / E0,
                            (hamiltonian(U, h, Dq, NL) - H0) / abs(H0), l2_error(U, h, exact(t)), wrapd(X - x0 - c * t, Lp)])
        end
        lock(lk) do
            res[(sname, integ)] = (rows, tw)
        end
    end
    rows = Vector{Any}[]
    println("E6 invariants: soliton c = 1, n = 2, m = 160 (h = 0.5), dt = 0.01, T = 40; drifts relative to t = 0")
    for (sname, _, _) in schemes, integ in ("ETDRK4", "KenCarp4", "Gauss")
        r, tw = res[(sname, integ)]
        append!(rows, r)
        @printf("  %-16s %-8s: max|mass drift| %.1e | ∫u² drift at T %+.3e (max |.| %.1e) | H drift at T %+.3e | L2 error at T %.3e | phase at T %+.3e | %.1f s\n",
                sname, integ, maximum(abs(x[4]) for x in r), r[end][5], maximum(abs(x[5]) for x in r), r[end][6],
                r[end][7], r[end][8], tw)
    end
    write_csv(joinpath(RESULTS, "e6_invariants.csv"),
              ["scheme", "integrator", "t", "mass_rel_drift", "l2sq_rel_drift", "hamiltonian_rel_drift", "l2_error",
               "phase_error"], rows)
    @printf("  elapsed %.1f s\n", time() - t0)
end

# ======================================================================================================
# Part 3: two-soliton collision
# ======================================================================================================
if "collision" in PARTS
    t0 = time()
    Lp = 110.0
    pars = (k1=2.0, k2=1.0, x1=25.0, x2=45.0)
    exact(t) = x -> two_soliton(x, t; pars...)
    T = 15.0
    outevery = 0.125
    h = 0.25
    m = round(Int, Lp / h)
    ds = (1, 1, 0)
    xst = collect(10.0:0.5:100.0)
    tst = collect(0.0:0.125:T)
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    Threads.@threads for n in (2, 3)
        nsub = round(Int, outevery / (0.25 * h / ((n + 1)^2 * 4.0)))
        dt = outevery / nsub
        NL = KdVNonlinear(n, m, h; flux=:ec)
        Dq = dg_derivative(n, m, h, ds[3])
        U0 = project(exact(0.0), n, m, h; Q=n + 12)
        S = ETDRK4Stepper(NL, bloch_blocks(n, m, h, ds; half=true), dt, U0)
        M0, E0, H0 = mass(U0, h), l2norm2(U0, h), hamiltonian(U0, h, Dq, NL)
        xf = collect(0.0:0.01:Lp-1e-9)
        rows = Vector{Any}[]
        st = Vector{Vector{Float64}}()
        U = U0
        for k in 0:round(Int, T / outevery)
            if k > 0
                for _ in 1:nsub
                    etdrk4_step!(S)
                end
                U = etdrk4_solution(S)
            end
            t = k * outevery
            cn = sort(crests(xf, evaluate(U, h, xf), 0.2); by=p -> -p[2])
            ce = sort(crests(xf, exact(t).(xf), 0.2); by=p -> -p[2])
            two = length(cn) >= 2 && length(ce) >= 2
            push!(rows, Any[n, t, l2_error(U, h, exact(t)), (mass(U, h) - M0) / M0, (l2norm2(U, h) - E0) / E0,
                            (hamiltonian(U, h, Dq, NL) - H0) / abs(H0), length(cn), cn[1][1], ce[1][1], cn[1][2], ce[1][2],
                            two ? cn[2][1] : NaN, two ? ce[2][1] : NaN, two ? cn[2][2] : NaN, two ? ce[2][2] : NaN])
            if any(abs.(t .- tst) .< 1e-9)
                push!(st, evaluate(U, h, xst))
            end
        end
        lock(lk) do
            res[n] = (rows, st, dt)
        end
    end
    rows = vcat(res[2][1], res[3][1])
    write_csv(joinpath(RESULTS, "e6_collision.csv"),
              ["n", "t", "l2_error", "mass_rel_drift", "l2sq_rel_drift", "hamiltonian_rel_drift", "crests_found",
               "x_crest1_num", "x_crest1_exact", "u_crest1_num", "u_crest1_exact", "x_crest2_num", "x_crest2_exact",
               "u_crest2_num", "u_crest2_exact"], rows)
    # wide format: one row per instant and field, the columns are u at x = 10, 10.5, ..., 100
    open(joinpath(RESULTS, "e6_collision_spacetime.csv"), "w") do io
        println(io, join(["field", "t", [@sprintf("x=%.2f", x) for x in xst]...], ","))
        for (it, t) in enumerate(tst)
            println(io, join(["exact", @sprintf("%.4f", t), [@sprintf("%.5e", v) for v in exact(t).(xst)]...], ","))
            println(io, join(["n3", @sprintf("%.4f", t), [@sprintf("%.5e", v) for v in res[3][2][it]]...], ","))
        end
    end
    println("E6 collision: exact two-soliton k = (2, 1), speeds 4 and 1, on [0, 110), h = 0.25, T = 15, LDG (1,1,0) + ec, ETDRK4")
    for n in (2, 3)
        r = res[n][1]
        @printf("  n=%d (dt %.2e): L2 error at t = 5, 10, 15: %.3e %.3e %.3e | max error %.3e | final crests: fast at %.5f (exact %.5f), slow at %.5f (exact %.5f) | ∫u² drift %.2e, H drift %.2e, max mass drift %.1e\n",
                n, res[n][3], r[41][3], r[81][3], r[end][3], maximum(x[3] for x in r), r[end][8], r[end][9], r[end][12],
                r[end][13], r[end][5], r[end][6], maximum(abs(x[4]) for x in r))
    end
    # free-path positions without interaction, to exhibit the phase shifts of the exact solution
    sh1 = 2 / pars.k1 * log((pars.k1 + pars.k2) / (pars.k1 - pars.k2))
    sh2 = 2 / pars.k2 * log((pars.k1 + pars.k2) / (pars.k1 - pars.k2))
    @printf("  exact phase shifts (2/k_i) log((k1+k2)/(k1-k2)): fast +%.5f, slow -%.5f; initial crests at %.5f and %.5f, free paths would end at %.5f and %.5f, the exact solution ends at %.5f and %.5f\n",
            sh1, sh2, pars.x1, pars.x2 + sh2, pars.x1 + 4T, pars.x2 + sh2 + T, pars.x1 + 4T + sh1, pars.x2 + T)
    @printf("  elapsed %.1f s\n", time() - t0)
end

# ======================================================================================================
# Part 4: Zabusky–Kruskal
# ======================================================================================================
if "zk" in PARTS
    t0 = time()
    δ = 0.022
    ε = δ^2
    a = 0.5
    Lp = 2.0
    T = 3.6 / π
    n = 3
    ds = (1, 1, 0)
    nout = 72
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    xst = collect(range(0, Lp; length=257))[1:end-1]
    xf = collect(range(0, Lp; length=8193))[1:end-1]
    Threads.@threads for m in (256, 512)
        h = Lp / m
        nsub = ceil(Int, (T / nout) / (m == 256 ? 2e-4 : 1e-4))
        dt = T / nout / nsub
        NL = KdVNonlinear(n, m, h; a=a, flux=:ec)
        Ls = bloch_blocks(n, m, h, ds; half=true)
        Dq = dg_derivative(n, m, h, ds[3])
        U0 = project(x -> cos(π * x), n, m, h; Q=n + 12)
        S = ETDRK4Stepper(NL, Ls, dt, U0; eps=ε)
        M0, E0, H0 = mass(U0, h), l2norm2(U0, h), hamiltonian(U0, h, Dq, NL; eps=ε)
        rows = Vector{Any}[]
        st = Vector{Vector{Float64}}()
        U = U0
        for k in 0:nout
            if k > 0
                for _ in 1:nsub
                    etdrk4_step!(S)
                end
                U = etdrk4_solution(S)
            end
            t = k * T / nout
            push!(rows, Any[m, t, t * π, mass(U, h) - M0, (l2norm2(U, h) - E0) / E0,
                            (hamiltonian(U, h, Dq, NL; eps=ε) - H0) / abs(H0), maximum(evaluate(U, h, xf))])
            push!(st, evaluate(U, h, xst))
        end
        lock(lk) do
            res[m] = (rows, st, U, dt, evaluate(U, h, xf))
        end
    end
    rows = vcat(res[256][1], res[512][1])
    write_csv(joinpath(RESULTS, "e6_zk.csv"),
              ["m", "t", "t_over_tB", "mass_drift", "l2sq_rel_drift", "hamiltonian_rel_drift", "max_u"], rows)
    # wide format: one row per instant and mesh, the columns are u at 256 equispaced points of [0, 2)
    open(joinpath(RESULTS, "e6_zk_spacetime.csv"), "w") do io
        println(io, join(["m", "t", [@sprintf("x=%.6f", x) for x in xst]...], ","))
        for k in 0:nout, m in (512, 256)
            println(io, join([string(m), @sprintf("%.6e", k * T / nout), [@sprintf("%.5e", v) for v in res[m][2][k+1]]...], ","))
        end
    end
    d = sqrt(sum((res[512][5] .- res[256][5]) .^ 2) / length(xf))
    cr = sort(crests(xf, res[512][5], -Inf); by=p -> -p[2])
    @printf("E6 Zabusky-Kruskal: u_t + uu_x + δ²u_xxx = 0, δ = 0.022, cos(πx) on [0,2), T = 3.6/π, n = 3, LDG (1,1,0) + ec, ETDRK4\n")
    for m in (256, 512)
        r = res[m][1]
        @printf("  m=%d (dt %.2e): max|mass drift| %.1e | ∫u² drift at T %+.3e | H drift at T %+.3e | max u at T %.5f\n",
                m, res[m][4], maximum(abs(x[4]) for x in r), r[end][5], r[end][6], r[end][7])
    end
    @printf("  rms difference m=256 vs m=512 at T on 8192 points: %.3e (max |u| %.3f)\n", d, maximum(abs.(res[512][5])))
    @printf("  crests (all local maxima) of u at T, m = 512: %d; heights: %s; positions: %s\n", length(cr),
            join([@sprintf("%.3f", p[2]) for p in cr], " "), join([@sprintf("%.4f", p[1]) for p in cr], " "))
    cr2 = sort(crests(xf, res[256][5], -Inf); by=p -> -p[2])
    @printf("  same on m = 256: %d crests, max height difference %.2e\n", length(cr2),
            length(cr2) == length(cr) ? maximum(abs(cr[i][2] - cr2[i][2]) for i in eachindex(cr)) : NaN)
    @printf("  elapsed %.1f s\n", time() - t0)
end

# ======================================================================================================
# Part 5: Zabusky–Kruskal to the recurrence time
# ======================================================================================================
if "zkrec" in PARTS
    t0 = time()
    δ = 0.022
    ε = δ^2
    a = 0.5
    Lp = 2.0
    tB = 1 / π
    T = 32 * tB
    n = 3
    ds = (1, 1, 0)
    ndist = 768                       # diagnostics sampled every t_B/24
    nst = 256                         # space–time sampled every t_B/8
    xst = collect(range(0, Lp; length=257))[1:end-1]
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    Threads.@threads for m in (256, 512)
        h = Lp / m
        nsub = ceil(Int, (T / ndist) / (m == 256 ? 2e-4 : 1e-4))
        dt = T / ndist / nsub
        NL = KdVNonlinear(n, m, h; a=a, flux=:ec)
        S = ETDRK4Stepper(NL, bloch_blocks(n, m, h, ds; half=true), dt, project(x -> cos(π * x), n, m, h; Q=n + 12); eps=ε)
        U0 = etdrk4_solution(S)
        N0 = l2norm(U0, h)
        E0 = l2norm2(U0, h)
        dist = Float64[]
        drift = Float64[]
        frac = Float64[]
        tdist = Float64[]
        ξq, wq = gauss_legendre(n + 6)
        Φq, _ = basis_matrices(n, ξq)
        xq = [j * h + h * ξq[q] for q in eachindex(ξq), j in 0:m-1]
        eq = cis.(-π .* xq)
        st = Vector{Vector{Float64}}()
        for k in 0:ndist
            if k > 0
                for _ in 1:nsub
                    etdrk4_step!(S)
                end
            end
            U = etdrk4_solution(S)
            push!(dist, l2norm(U - U0, h) / N0)
            push!(drift, (l2norm2(U, h) - E0) / E0)
            # first Fourier mode û₁ = (1/L)∫ u e^{−iπx} dx; energy share 2L|û₁|²/∫u² (the mean is zero);
            # distance to the best translate of u(0) = cos πx: (‖u‖² + ‖u0‖² − 2L|û₁|)^{1/2}/‖u0‖
            û1 = h * sum(wq .* (Φq * U) .* eq) / Lp
            E = l2norm2(U, h)
            push!(frac, 2 * Lp * abs2(û1) / E)
            push!(tdist, sqrt(max(E + N0^2 - 2 * Lp * abs(û1), 0.0)) / N0)
            k % (ndist ÷ nst) == 0 && push!(st, evaluate(U, h, xst))
        end
        lock(lk) do
            res[m] = (dist, drift, st, dt, frac, tdist)
        end
    end
    tt = collect(0:ndist) .* (T / ndist)
    write_csv(joinpath(RESULTS, "e6_zk_recurrence.csv"),
              ["t", "t_over_tB", "first_mode_energy_share_m256", "first_mode_energy_share_m512",
               "distance_to_best_translate_m256", "distance_to_best_translate_m512", "distance_m256", "distance_m512",
               "l2sq_rel_drift_m256", "l2sq_rel_drift_m512"],
              [Any[tt[i], tt[i] / tB, res[256][5][i], res[512][5][i], res[256][6][i], res[512][6][i], res[256][1][i],
                   res[512][1][i], res[256][2][i], res[512][2][i]] for i in eachindex(tt)])
    # wide format: one row per instant, the columns are u (m = 512) at 256 equispaced points of [0, 2)
    open(joinpath(RESULTS, "e6_zk_recurrence_spacetime.csv"), "w") do io
        println(io, join(["t", "t_over_tB", [@sprintf("x=%.6f", x) for x in xst]...], ","))
        for k in 0:nst
            t = k * T / nst
            println(io, join([@sprintf("%.6e", t), @sprintf("%.6e", t / tB), [@sprintf("%.5e", v) for v in res[512][3][k+1]]...], ","))
        end
    end
    println("E6 Zabusky-Kruskal recurrence up to t = 32 t_B, n = 3, LDG (1,1,0) + ec, ETDRK4")
    for m in (256, 512)
        f = res[m][5]
        dtr = res[m][6]
        sel = findall(x -> x >= 20, tt ./ tB)
        i = sel[argmax(f[sel])]
        j = sel[argmin(dtr[sel])]
        k = sel[argmin(res[m][1][sel])]
        @printf("  m=%d (dt %.2e): first-mode energy share max after 20 t_B %.4f at t = %.3f t_B (minimum before, near 3.6 t_B: %.4f) | distance to the best translate of u(0): min %.4f at %.3f t_B | untranslated distance min %.4f | ∫u² drift at T %+.2e\n",
                m, res[m][4], f[i], tt[i] / tB, f[argmin(abs.(tt ./ tB .- 3.6))], dtr[j], tt[j] / tB, res[m][1][k], res[m][2][end])
    end
    @printf("  elapsed %.1f s\n", time() - t0)
end
