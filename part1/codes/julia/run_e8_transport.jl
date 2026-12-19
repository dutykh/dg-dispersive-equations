# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e8_transport.jl  (experiment E8)
# Transport plus dispersion, u_t + c1 u_x + c3 u_xxx = 0, periodic, LDG with the transport discretised by
# one DG derivative of trace η: u_t = −c1 𝒟_η u − c3 𝒟_α 𝒟_β 𝒟_γ u. The Bloch symbol is
# L(θ) = (c1 h² Ã_η(θ) + c3 P_{αβγ}(θ))/h³, ω = −iλ. Prediction for the physical branch, h → 0 at fixed k:
#   ω_h = c1 k [1 − i C_n c_eff (kh)^{2n+1}] − c3 k³ [1 − i C_n S1 (kh)^{2n+1}] + O((kh)^{2n+2}),
#   C_n = (1/2)(n!/(2n+1)!)², S1 = Σ c_n(δ) over (α, β, γ), c_n(δ) = 1 − 2δ (n even), 1/(1 − 2δ) (n odd),
#   c_eff = 1 − 2η (n even), (1 − 2α − 2γ + 2η)/((1 − 2α)(1 − 2γ)) (n odd).
#  (a) Spectral abscissa sup_θ Im ω_h over all branches, c1 = c3 = 1, n = 1..3, words (1,1,0), (0,1,1),
#      (1,0,1), η ∈ {0, 1/2, 1}, h = 1 .. 1/32, in 256-bit arithmetic: physical and computational branches
#      separately, the observed order in h, the ratio to the predicted maximum over k, the ratio at a fixed
#      k. Output results/e8_spectral.csv.
#  (b) L² norm histories, η = 0, c1 = c3 = 1, Gaussian datum on [0, 40), n = 1 and 2 with h = 1/2, n = 3
#      with h = 1, exact evolution in Bloch space (eigen-decomposition of every block in 128-bit
#      arithmetic): late-time growth rate against the spectral abscissa of the mesh and against the
#      prediction at the least stable mesh mode. Output results/e8_growth.csv.
#  (c) KdV u_t + 6uu_x + u_xxx = 0 on the background u = 1 plus a Gaussian perturbation of width 1/2 and
#      size 1e−10 (linearisation c1 = 6, c3 = 1), n = 1, h = 1/4 on [0, 20), T = 120, traces (1,1,0) and
#      (1,0,1), flux llf and ec, ETDRK4:
#      perturbation norm against the exact linear evolutions with η = 0 and η = 1/2.
#      Output results/e8_kdv_background.csv. Usage: julia -t auto run_e8_transport.jl [a] [b] [c]

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)
const PARTS = isempty(ARGS) ? ["a", "b", "c"] : ARGS

const WORDS = [("110", (1, 1, 0)), ("011", (0, 1, 1)), ("101", (1, 0, 1))]
const ETAS = [0 // 1, 1 // 2, 1 // 1]

cn(n, δ) = iseven(n) ? 1 - 2δ : 1 / (1 - 2δ)
S1(n, w) = sum(cn(n, δ) for δ in w)
ceff(n, w, η) = iseven(n) ? 1 - 2η : (1 - 2w[1] - 2w[3] + 2η) / ((1 - 2w[1]) * (1 - 2w[3]))
pred_im(n, w, η, k, h; c1=1.0, c3=1.0) =
    Cn1(n) * (k * h)^(2n + 1) * (-c1 * k * Float64(ceff(n, w, η)) + c3 * k^3 * Float64(S1(n, w)))

"""
Dimensionless symbol h³ L(θ) = c1 h² Ã_η(θ) + c3 P_{αβγ}(θ) in the precision of θ.
"""
function full_symbol(n, w, η, θ::T, h::T, c1, c3) where {T<:AbstractFloat}
    Minv = Diagonal(T[2l + 1 for l in 0:n])
    return T(c1) * h^2 .* (Minv * bloch_B(n, η, θ)) .+ T(c3) .* symbol(n, w, θ)
end

"""
Im ω of every branch and the index of the physical one at θ (Float64 values of 256-bit computations).
"""
function branches(n, w, η, θ, h; c1=1, c3=1)
    setprecision(BigFloat, 256) do
        θb = BigFloat(θ)
        hb = BigFloat(h)
        Mθ = full_symbol(n, w, η, θb, hb, c1, c3)
        b, μ, _ = physical_branch(Mθ, θb)
        Float64.(-real.(μ) ./ hb^3), b
    end
end

function golden_max(f, a, b; iters=50)
    g = (sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in 1:iters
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
    x = (a + b) / 2
    return x, f(x)
end

# ======================================================================================================
# (a) spectral abscissa against h
# ======================================================================================================
if "a" in PARTS
    t0 = time()
    HS = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
    jobs = [(n, wl, w, η, h) for n in 1:3 for (wl, w) in WORDS for η in ETAS for h in HS]
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    Threads.@threads for (n, wl, w, η, h) in jobs
        kmax = min(π / h, 8.0)
        ks = collect(range(0.01, kmax; length=240))
        phys = Float64[]
        compmax = -Inf
        allmax = -Inf
        θall = 0.0
        for k in ks
            iw, b = branches(n, w, η, k * h, h)
            push!(phys, iw[b])
            comp = [iw[j] for j in eachindex(iw) if j != b]
            compmax = max(compmax, maximum(comp))
            if maximum(iw) > allmax
                allmax = maximum(iw)
                θall = k * h
            end
        end
        for θ in range(π / 200, π; length=200)
            iw, b = branches(n, w, η, θ, h)
            comp = [iw[j] for j in eachindex(iw) if j != b]
            compmax = max(compmax, maximum(comp))
            if maximum(iw) > allmax
                allmax = maximum(iw)
                θall = θ
            end
        end
        i = argmax(phys)
        a = ks[max(i - 1, 1)]
        bb = ks[min(i + 1, length(ks))]
        kbest, pbest = golden_max(k -> (br = branches(n, w, η, k * h, h); br[1][br[2]]), a, bb)
        pbest = max(pbest, phys[i])
        allmax = max(allmax, pbest)
        # predicted maximum over k of the leading-order physical growth rate
        kp = collect(range(0.01, kmax; length=4000))
        pv = [pred_im(n, w, η, k, h) for k in kp]
        ip = argmax(pv)
        kpred, ppred = kp[ip], pv[ip]
        # ratio at a fixed wavenumber: k* of the prediction when unstable, else k = 1
        kfix = ppred > 0 ? kpred : 1.0
        iw, b = branches(n, w, η, kfix * h, h)
        rfix = iw[b] / pred_im(n, w, η, kfix, h)
        lock(lk) do
            res[(n, wl, η, h)] = (allmax, θall, pbest, kbest, compmax, ppred, kpred, kfix, iw[b],
                                 pred_im(n, w, η, kfix, h), rfix)
        end
    end
    rows = Vector{Any}[]
    println("E8 (a): spectral abscissa sup_θ Im ω_h, u_t + u_x + u_xxx = 0, transport trace η, 256-bit eigenvalues")
    for n in 1:3, (wl, w) in WORDS, η in ETAS
        ce = ceff(n, w, η)
        sel = [res[(n, wl, η, h)] for h in HS]
        ph = [r[3] for r in sel]
        orders = [ph[i] > 0 && ph[i+1] > 0 ? log(ph[i] / ph[i+1]) / log(2) : NaN for i in 1:length(HS)-1]
        for (i, h) in enumerate(HS)
            r = sel[i]
            push!(rows, Any[n, wl, η, h, Float64(ce), Float64(S1(n, w)), r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                            r[6] > 0 ? r[3] / r[6] : NaN, r[8], r[9], r[10], r[11], i == 1 ? NaN : orders[i-1]])
        end
        @printf("  n=%d (%s) η=%-4s c_eff=%+.3f: sup Im ω (phys) %s | order %s | /prediction %s | computational max %.2e | ratio at k=%.3f, h=1/32: %.6f\n",
                n, join(collect(wl), ","), string(η), Float64(ce), join([@sprintf("%+.2e", x) for x in ph], " "),
                join([isnan(o) ? "  -  " : @sprintf("%.3f", o) for o in orders], " "),
                join([sel[i][6] > 0 ? @sprintf("%.4f", sel[i][3] / sel[i][6]) : "  -  " for i in eachindex(HS)], " "),
                maximum(r[5] for r in sel), sel[end][8], sel[end][11])
    end
    write_csv(joinpath(RESULTS, "e8_spectral.csv"),
              ["n", "word", "eta", "h", "c_eff", "S1", "sup_im_omega_all_branches", "theta_at_sup_all",
               "sup_im_omega_physical", "k_at_sup_physical", "sup_im_omega_computational", "predicted_sup_physical",
               "k_at_predicted_sup", "ratio_physical_to_prediction", "k_fixed", "im_omega_physical_at_k_fixed",
               "im_omega_predicted_at_k_fixed", "ratio_at_k_fixed", "observed_order_from_previous_h"], rows)
    @printf("  elapsed %.1f s\n", time() - t0)
end

# ======================================================================================================
# (b) norm histories, exact evolution in Bloch space
# ======================================================================================================
"""
Exact L² norm history of exp(−tL)U0 for L = c1𝒟_η + c3𝒟_α𝒟_β𝒟_γ: every Bloch block is diagonalised in
128-bit arithmetic, so the accuracy does not degrade with t‖L‖.
"""
function norm_history(U0, n, m, h, w, η, ts; c1=1, c3=1)
    Û = rfft_cells(U0)
    setprecision(BigFloat, 128) do
        hb = BigFloat(h)
        blocks = Any[]
        for l in 0:m÷2
            θ = 2 * BigFloat(π) * l / m
            Mθ = full_symbol(n, w, η, θ, hb, c1, c3)
            F = eigen(Mθ)
            wt = (l == 0 || (iseven(m) && l == m ÷ 2)) ? 1 : 2
            u0 = Complex{BigFloat}.(Û[:, l+1])
            if opnorm(F.vectors, 1) * opnorm(inv(F.vectors), 1) < BigFloat(10)^20
                push!(blocks, (:eigen, F.values ./ hb^3, F.vectors, F.vectors \ u0, wt))
            else
                push!(blocks, (:taylor, Mθ ./ hb^3, nothing, u0, wt))
            end
        end
        Mw = [1 / BigFloat(2l + 1) for l in 0:n]
        out = Float64[]
        for t in ts
            s = zero(BigFloat)
            for (kind, λ, V, c, wt) in blocks
                v = kind === :eigen ? V * (c .* exp.(-BigFloat(t) .* λ)) : expm_taylor(-BigFloat(t) .* λ) * c
                s += wt * sum(Mw .* abs2.(v))
            end
            push!(out, Float64(sqrt(h / m * s)))
        end
        out
    end
end
rfft_cells(U) = AiryDG.FFTW.rfft(U, 2)

"""
Spectral abscissa of the mesh (max over l and branches of Im ω) and the physical Im ω at the least
stable mesh mode, with its wavenumber.
"""
function mesh_abscissa(n, m, h, w, η; c1=1, c3=1)
    best = -Inf
    bestphys = -Inf
    kbest = NaN
    for l in 1:m÷2
        θ = 2π * l / m
        iw, b = branches(n, w, η, θ, h; c1=c1, c3=c3)
        best = max(best, maximum(iw))
        if iw[b] > bestphys
            bestphys = iw[b]
            kbest = θ / h
        end
    end
    return best, bestphys, kbest
end

if "b" in PARTS
    t0 = time()
    Lp = 40.0
    cases = [(1, 0.5), (2, 0.5), (3, 1.0)]
    rows = Vector{Any}[]
    srows = Vector{Any}[]
    lk = ReentrantLock()
    hist = Dict{Any,Any}()
    jobs = [(n, h, wl, w) for (n, h) in cases for (wl, w) in WORDS]
    Threads.@threads for (n, h, wl, w) in jobs
        m = round(Int, Lp / h)
        sa, sp, kb = mesh_abscissa(n, m, h, w, 0)
        lock(lk) do
            hist[(n, wl, :abscissa)] = (sa, sp, kb)
        end
    end
    for (n, h) in cases
        m = round(Int, Lp / h)
        rates = [hist[(n, wl, :abscissa)][1] for (wl, _) in WORDS]
        rmax = maximum(rates)
        T = rmax > 0 ? 12 / rmax : 2000.0
        ts = collect(range(0, T; length=241))
        U0 = project(x -> exp(-(x - Lp / 2)^2 / 2), n, m, h)
        for (wl, w) in WORDS
            N = norm_history(U0, n, m, h, w, 0, ts)
            r = N ./ N[1]
            i0 = round(Int, 0.7 * length(ts))
            g, _ = linfit(ts[i0:end], log.(r[i0:end]))
            sa, sp, kb = hist[(n, wl, :abscissa)]
            for (i, t) in enumerate(ts)
                push!(rows, Any[n, h, wl, t, r[i]])
            end
            push!(srows, Any[n, h, m, wl, sa, sp, kb, pred_im(n, WORDS[findfirst(x -> x[1] == wl, WORDS)][2], 0, kb, h),
                             g, maximum(r), r[end], T])
        end
    end
    write_csv(joinpath(RESULTS, "e8_growth.csv"), ["n", "h", "word", "t", "l2_rel"], rows)
    write_csv(joinpath(RESULTS, "e8_growth_summary.csv"),
              ["n", "h", "m", "word", "mesh_spectral_abscissa", "least_stable_physical_im_omega", "k_least_stable",
               "predicted_im_omega_at_that_k", "measured_late_growth_rate", "max_l2_rel", "final_l2_rel", "T"], srows)
    println("E8 (b): L² norm histories, η = 0, c1 = c3 = 1, Gaussian datum on [0, 40), exact Bloch evolution")
    for r in srows
        @printf("  n=%d h=%.2f (%s): mesh abscissa %+.4e | least stable physical Im ω %+.4e at k = %.4f (prediction %+.4e) | measured late rate %+.4e | ‖u‖/‖u0‖ max %.3e, at T = %.3e: %.3e\n",
                r[1], r[2], join(collect(r[4]), ","), r[5], r[6], r[7], r[8], r[9], r[10], r[12], r[11])
    end
    @printf("  elapsed %.1f s\n", time() - t0)
end

# ======================================================================================================
# (c) KdV on a constant background
# ======================================================================================================
if "c" in PARTS
    t0 = time()
    Lp = 20.0
    n = 1
    h = 0.25
    m = round(Int, Lp / h)
    ε = 1e-10
    dt = 0.005
    T = 120.0
    outevery = 0.5
    ts = collect(0.0:outevery:T)
    g(x) = exp(-(x - Lp / 2)^2 / (2 * 0.25))
    U0 = project(x -> 1 + ε * g(x), n, m, h)
    V0 = project(g, n, m, h)
    V0[1, :] .-= mass(V0, h) / Lp            # perturbation with its mean removed
    res = Dict{Any,Any}()
    lk = ReentrantLock()
    jobs = [(wl, w, flux) for (wl, w) in WORDS[[1, 3]] for flux in (:llf, :ec)]
    Threads.@threads for (wl, w, flux) in jobs
        NL = KdVNonlinear(n, m, h; a=3.0, flux=flux)
        S = ETDRK4Stepper(NL, bloch_blocks(n, m, h, w; half=true), dt, U0)
        ub = mass(U0, h) / Lp
        pn = Float64[]
        for (k, t) in enumerate(ts)
            if k > 1
                for _ in 1:round(Int, outevery / dt)
                    etdrk4_step!(S)
                end
            end
            U = etdrk4_solution(S)
            Up = copy(U)
            Up[1, :] .-= ub
            push!(pn, l2norm(Up, h))
        end
        lock(lk) do
            res[(wl, flux)] = pn ./ pn[1]
        end
    end
    lin = Dict{Any,Any}()
    abs_ = Dict{Any,Any}()
    for (wl, w) in WORDS[[1, 3]], η in (0 // 1, 1 // 2)
        lin[(wl, η)] = norm_history(V0, n, m, h, w, η, ts; c1=6, c3=1) ./ l2norm(V0, h)
        abs_[(wl, η)] = mesh_abscissa(n, m, h, w, η; c1=6, c3=1)
    end
    rows = Vector{Any}[]
    for (i, t) in enumerate(ts)
        push!(rows, Any[t, res[("110", :llf)][i], res[("110", :ec)][i], res[("101", :llf)][i], res[("101", :ec)][i],
                        lin[("110", 0 // 1)][i], lin[("110", 1 // 2)][i], lin[("101", 0 // 1)][i], lin[("101", 1 // 2)][i]])
    end
    write_csv(joinpath(RESULTS, "e8_kdv_background.csv"),
              ["t", "kdv_110_llf", "kdv_110_ec", "kdv_101_llf", "kdv_101_ec", "linear_110_eta0", "linear_110_eta12",
               "linear_101_eta0", "linear_101_eta12"], rows)
    println("E8 (c): KdV on the background u = 1 (perturbation 1e-10, width 1/2), n = 1, h = 1/4 on [0, 20), ETDRK4 dt = 0.005; perturbation norm relative to t = 0")
    i0 = round(Int, 0.6 * length(ts))
    fit(v) = linfit(ts[i0:end], log.(v[i0:end]))[1]
    for (wl, _) in WORDS[[1, 3]]
        for flux in (:llf, :ec)
            r = res[(wl, flux)]
            @printf("  (%s) %-3s: norm at t = 40, 80, 120: %.4e %.4e %.4e | late growth rate %+.4e\n",
                    join(collect(wl), ","), string(flux), r[81], r[161], r[end], fit(r))
        end
        for η in (0 // 1, 1 // 2)
            r = lin[(wl, η)]
            sa, sp, kb = abs_[(wl, η)]
            @printf("  (%s) linear η=%-4s: norm at t = 40, 80, 120: %.4e %.4e %.4e | late growth rate %+.4e | mesh abscissa %+.4e (least stable physical %+.4e at k = %.3f, prediction %+.4e)\n",
                    join(collect(wl), ","), string(η), r[81], r[161], r[end], fit(r), sa, sp, kb,
                    pred_im(n, WORDS[findfirst(x -> x[1] == wl, WORDS)][2], η, kb, h; c1=6.0, c3=1.0))
        end
    end
    @printf("  elapsed %.1f s\n", time() - t0)
end
