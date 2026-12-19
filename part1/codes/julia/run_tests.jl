# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_tests.jl
# Checks of AiryDG.jl: quadrature and cell matrices; the rank-one structure of B_δ; the global DG
# derivative against its Bloch symbol; the spectrum of the global m-cell operator against the union of
# the Bloch spectra at θ = 2πl/m (Float64, and BigFloat with GenericSchur), written to
# results/spectrum_check.csv; the exact FFT evolution against the dense matrix exponential; the energy
# identity of the scheme; the KdV nonlinear term (energy conservation of the flux
# (u⁻)² + u⁻u⁺ + (u⁺)², mass conservation, Jacobian); the exact Fourier and two-soliton solutions; the
# φ-functions; the orders of ETDRK4 and KenCarp4; the quadratic invariant of Gauss–Legendre.
# Usage: julia -t auto run_tests.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, SparseArrays, Random, Printf

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
mkpath(RESULTS)
BLAS.set_num_threads(1)

passed = Ref(0)
total = Ref(0)
function check(name, ok::Bool, info="")
    total[] += 1
    ok && (passed[] += 1)
    @printf("%-4s %-70s %s\n", ok ? "PASS" : "FAIL", name, info)
    return ok
end

rng = MersenneTwister(20261010)

# ---------------------------------------------------------------------------------------------------
# Quadrature, basis, cell matrices
# ---------------------------------------------------------------------------------------------------
let
    e = 0.0
    for Q in 1:12, k in 0:2Q-1
        ξ, w = gauss_legendre(Q)
        e = max(e, abs(sum(w .* ξ .^ k) - 1 / (k + 1)))
    end
    check("Gauss-Legendre exact to degree 2Q-1 (Q = 1..12)", e < 1e-14, @sprintf("max err %.1e", e))
    ξ, w = gauss_legendre(30, BigFloat)
    eb = maximum(abs(sum(w .* ξ .^ k) - big(1) / (k + 1)) for k in 0:59)
    check("Gauss-Legendre in BigFloat (Q = 30)", eb < big(10.0)^(-60), @sprintf("max err %.1e", Float64(eb)))
end

let
    e = 0.0
    for n in 0:6
        M, D, ρ, ℓ = cell_matrices(n)
        ξ, w = gauss_legendre(n + 2)
        Φ, dΦ = basis_matrices(n, ξ)
        Mq = transpose(Φ) * Diagonal(w) * Φ
        Dq = transpose(Φ) * Diagonal(w) * dΦ
        P1, _ = legendre01(n, 1.0)
        P0, _ = legendre01(n, 0.0)
        e = max(e, maximum(abs.(Mq - Matrix(M))), maximum(abs.(Dq - D)), maximum(abs.(P1 - ρ)),
                maximum(abs.(P0 - ℓ)))
    end
    check("cell matrices M, D, ρ, ℓ against quadrature (n = 0..6)", e < 1e-13, @sprintf("max err %.1e", e))
end

# ---------------------------------------------------------------------------------------------------
# Structure of the Bloch symbol
# ---------------------------------------------------------------------------------------------------
let
    e1 = 0.0
    e2 = 0.0
    e3 = 0.0
    for n in 1:5, trial in 1:20
        δ = 2 * rand(rng) - 0.5
        θ = π * (2 * rand(rng) - 1)
        B = bloch_B(n, δ, θ)
        S = bloch_B(n, 0.5, θ)
        _, _, ρ, ℓ = cell_matrices(n)
        wv = ρ .- cis(-θ) .* ℓ
        e1 = max(e1, maximum(abs.(B - (S + (0.5 - δ) * wv * wv'))))
        e2 = max(e2, maximum(abs.(S + S')))
        e3 = max(e3, maximum(abs.(bloch_B(n, 1 - δ, θ) + B')))
    end
    check("B_δ = S + (1/2 - δ) w wᴴ, w = ρ - e^{-iθ} ℓ", e1 < 1e-13, @sprintf("%.1e", e1))
    check("S = B_{1/2} is skew-Hermitian", e2 < 1e-13, @sprintf("%.1e", e2))
    check("B_{1-δ} = -B_δᴴ", e3 < 1e-13, @sprintf("%.1e", e3))
    # derivative of the symbol
    ed = 0.0
    for n in 1:4, trial in 1:5
        ds = (rand(rng), rand(rng), rand(rng))
        θ = 2 * rand(rng) - 1
        hθ = 1e-6
        fd = (symbol(n, ds, θ + hθ) - symbol(n, ds, θ - hθ)) / (2hθ)
        ed = max(ed, maximum(abs.(fd - dsymbol(n, ds, θ))) / maximum(abs.(fd)))
    end
    check("dP/dθ against central differences", ed < 1e-8, @sprintf("rel %.1e", ed))
end

# ---------------------------------------------------------------------------------------------------
# Global DG derivative against the Bloch symbol; derivative of a smooth function
# ---------------------------------------------------------------------------------------------------
let
    e = 0.0
    for n in 1:4, m in (1, 2, 3, 8), δ in (0, 1, 0.5, 0.3, 1.7)
        h = 0.37
        Dg = dg_derivative(n, m, h, δ)
        for l in 0:m-1
            θ = 2π * l / m
            v = randn(rng, ComplexF64, n + 1)
            U = hcat([cis(θ * j) .* v for j in 0:m-1]...)
            lhs = reshape(Dg * vec(U), n + 1, m)
            Ab = Diagonal(Float64[2k + 1 for k in 0:n]) * bloch_B(n, δ, θ) / h
            rhs = hcat([cis(θ * j) .* (Ab * v) for j in 0:m-1]...)
            e = max(e, maximum(abs.(lhs - rhs)) / ((opnorm(Ab) + 1 / h) * norm(v)))
        end
    end
    check("global 𝒟_δ on Bloch waves equals A_δ(θ_l) (m = 1, 2, 3, 8)", e < 1e-13, @sprintf("rel %.1e", e))

    # exactness on the mean and on a definition check: ∫ 𝒟_δ w dx = 0
    em = 0.0
    for n in 1:4, δ in (0, 0.25, 1)
        m = 7
        h = 0.5
        U = randn(rng, n + 1, m)
        q = reshape(dg_derivative(n, m, h, δ) * vec(U), n + 1, m)
        em = max(em, abs(mass(q, h)))
    end
    check("∫ 𝒟_δ u dx = 0 (telescoping traces)", em < 1e-12, @sprintf("%.1e", em))

    # orders of 𝒟_δ Π f against Π f' for f = exp(sin x)
    rows = String[]
    oks = true
    for n in 1:3, δ in (0, 1, 0.5)
        errs = Float64[]
        hs = Float64[]
        for m in (16, 32, 64, 128)
            h = 2π / m
            U = project(x -> exp(sin(x)), n, m, h)
            dU = reshape(dg_derivative(n, m, h, δ) * vec(U), n + 1, m)
            push!(errs, l2_error(dU, h, x -> cos(x) * exp(sin(x))))
            push!(hs, h)
        end
        sl = local_slopes(hs, errs)
        push!(rows, @sprintf("n=%d δ=%.1f: %s", n, δ, join([@sprintf("%.2f", s) for s in sl], " ")))
        oks &= sl[end] > n - 0.2
    end
    check("𝒟_δ Π f converges to f' at order ⩾ n (orders printed below)", oks)
    foreach(r -> println("      ", r), rows)
end

# ---------------------------------------------------------------------------------------------------
# Global spectrum = union of Bloch spectra
# ---------------------------------------------------------------------------------------------------
cases = [
    ("airy (1,1,0)", (1, 1, 0)),
    ("airy (1,0,1)", (1, 0, 1)),
    ("airy (1/2,1/2,1/2)", (1 // 2, 1 // 2, 1 // 2)),
    ("airy (1,1/2,0)", (1, 1 // 2, 0)),
    ("airy (3/4,3/4,1/4)", (3 // 4, 3 // 4, 1 // 4)),
    ("airy (1,1,1/4)", (1, 1, 1 // 4)),
    ("airy (0,0,0)", (0, 0, 0)),
    ("airy random", (0.31, 0.83, 0.17)),
    ("N=1 δ=0.3", (0.3,)),
    ("N=2 (1,0)", (1, 0)),
    ("N=5 (1,0,1,0,1)", (1, 0, 1, 0, 1)),
    ("N=5 random", (0.9, 0.2, 0.65, 0.05, 0.4)),
]

spec_rows = Vector{Any}[]
spec_lock = ReentrantLock()

function spectrum_case(label, ds, n, m, prec::Symbol)
    T = prec === :big ? BigFloat : Float64
    h = 1
    Lg = Matrix(product_operator(n, m, h, ds; T=T))
    λg = eigvals(Lg)
    Ls = bloch_blocks(n, m, h, ds; T=T)
    λb = vcat([eigvals(Ls[:, :, l]) for l in 1:m]...)
    err, partner = match_spectra(λg, λb)
    ρ = Float64(maximum(abs.(λb)))
    # relative error for nonzero eigenvalues; eigenvalues that vanish exactly (the constant at θ = 0,
    # the stationary modes of central traces) are compared normwise, |Δλ|/ρ
    rel = [Float64(abs(λb[partner[i]])) > 1e-12 * ρ ? err[i] / Float64(abs(λb[partner[i]])) : err[i] / ρ
           for i in eachindex(err)]
    nzero = count(i -> Float64(abs(λb[i])) <= 1e-12 * ρ, eachindex(λb))
    return maximum(err) / ρ, maximum(rel), ρ, nzero
end

let
    jobs = [(c..., n, m, p) for c in cases for n in 1:4 for m in (8, 12, 16) for p in (:f64, :big)]
    sort!(jobs; by=j -> -(j[4] * (j[3] + 1))^3 * (j[5] === :big ? 100 : 1))
    setprecision(BigFloat, 128)
    Threads.@threads for job in jobs
        label, ds, n, m, p = job
        setprecision(BigFloat, 128) do
            a, r, ρ, nz = spectrum_case(label, ds, n, m, p)
            lock(spec_lock) do
                push!(spec_rows, Any[label, join(map(string, ds), " "), n, m, string(p), ρ, nz, a, r])
            end
        end
    end
    sort!(spec_rows; by=r -> (r[1], r[3], r[5], r[4]))
    write_csv(joinpath(RESULTS, "spectrum_check.csv"),
              ["case", "traces", "n", "m", "precision", "spectral_radius_h1", "n_zero_eigenvalues",
               "max_abs_err_over_radius", "max_rel_err"], spec_rows)
    f64 = filter(r -> r[5] == "f64", spec_rows)
    big = filter(r -> r[5] == "big", spec_rows)
    worst64 = maximum(r -> r[9], f64)
    worstbig = maximum(r -> r[9], big)
    nfail64 = count(r -> r[9] >= 1e-10, f64)
    check("global spectrum = ∪ Bloch spectra, BigFloat (128 bits), all cases, m = 8, 12, 16", worstbig < 1e-10,
          @sprintf("worst rel %.1e over %d cases", worstbig, length(big)))
    f64airy = filter(r -> !startswith(r[1], "N="), f64)
    check("global spectrum = ∪ Bloch spectra, Float64, Airy products (N = 3), relative",
          maximum(r -> r[9], f64airy) < 1e-10,
          @sprintf("worst rel %.1e over %d cases", maximum(r -> r[9], f64airy), length(f64airy)))
    check("global spectrum = ∪ Bloch spectra, Float64, all cases, normwise |Δλ|/ρ",
          maximum(r -> r[8], f64) < 1e-13, @sprintf("worst %.1e", maximum(r -> r[8], f64)))
    println(@sprintf("      Float64 relative error above 1e-10 in %d of %d cases, products: %s", nfail64, length(f64),
                     join(unique([split(r[1])[1] for r in filter(r -> r[9] >= 1e-10, f64)]), ", ")))
    println("      (small eigenvalues of high-order products, |λ| ≪ ρ, are ill-conditioned in double precision):")
    for r in filter(r -> r[9] >= 1e-10, f64)
        println(@sprintf("        %-20s n=%d m=%2d rel %.1e (|Δλ|/ρ %.1e)", r[1], r[3], r[4], r[9], r[8]))
    end
end

# ---------------------------------------------------------------------------------------------------
# Exact evolution: FFT over cells and Bloch exponentials against the dense global exponential
# ---------------------------------------------------------------------------------------------------
let
    e = 0.0
    for (n, ds) in ((2, (1, 1, 0)), (3, (1 // 2, 1 // 2, 1 // 2)), (1, (0.7, 0.2, 0.4))), m in (6, 7, 12)
        h = 2π / m
        L = Matrix(airy_operator(n, m, h, ds))
        U0 = randn(rng, n + 1, m)
        Ls = bloch_blocks(n, m, h, ds; half=true)
        for t in (1e-3, 0.05)
            Ue = evolve_exact(U0, Ls, t)
            Ud = reshape(exp(-t * L) * vec(U0), n + 1, m)
            e = max(e, maximum(abs.(Ue - Ud)) / maximum(abs.(Ud)))
        end
    end
    check("exact evolution by FFT and Bloch blocks = dense exp(-tL) (m odd and even)", e < 1e-11,
          @sprintf("rel %.1e", e))
end

# ---------------------------------------------------------------------------------------------------
# Energy identity
# ---------------------------------------------------------------------------------------------------
let
    e = 0.0
    for n in 1:3, trial in 1:200
        α, β, γ = 3 .* rand(rng, 3) .- 1
        m = 5 + trial % 4
        h = 0.3 + rand(rng)
        Dα = dg_derivative(n, m, h, α)
        Dβ = dg_derivative(n, m, h, β)
        Dγ = dg_derivative(n, m, h, γ)
        U = randn(rng, n + 1, m)
        u = vec(U)
        q = Dγ * u
        p = Dβ * q
        Lu = Dα * p
        Mg = h .* repeat(Float64[1 / (2l + 1) for l in 0:n], m)
        lhs = -2 * sum(Mg .* u .* Lu)
        jump(v) = begin
            V = reshape(v, n + 1, m)
            um = vec(sum(V; dims=1))
            up = vec(transpose(Float64[(-1)^l for l in 0:n]) * V)
            [um[j] - up[mod1(j + 1, m)] for j in 1:m]
        end
        ju, jq, jp = jump(u), jump(q), jump(p)
        rhs = (1 - 2β) * sum(jq .^ 2) - 2 * (1 - α - γ) * sum(ju .* jp)
        e = max(e, abs(lhs - rhs) / (abs(lhs) + abs(rhs) + 1e-300))
    end
    check("energy identity: d/dt‖u‖² = (1-2β)Σ[q]² - 2(1-α-γ)Σ[u][p], 600 random cases", e < 1e-10,
          @sprintf("rel %.1e", e))
end

# ---------------------------------------------------------------------------------------------------
# KdV nonlinear term
# ---------------------------------------------------------------------------------------------------
let
    e1 = 0.0
    e2 = 0.0
    e3 = 0.0
    for n in 1:4, flux in (:ec, :llf), trial in 1:10
        m = 9
        h = 0.4
        NL = KdVNonlinear(n, m, h; a=3.0, flux=flux)
        U = randn(rng, n + 1, m)
        dU = zeros(n + 1, m)
        nonlinear!(dU, NL, U)
        scale = l2norm(dU, h) * l2norm(U, h)
        if flux === :ec
            ip = h * sum(dU[l+1, j] * U[l+1, j] / (2l + 1) for l in 0:n, j in 1:m)
            e1 = max(e1, abs(ip) / scale)
        end
        e2 = max(e2, abs(mass(dU, h)) / l2norm(dU, h))
        J = nonlinear_jacobian(NL, U)
        W = randn(rng, n + 1, m)
        ε = 1e-6
        dp = zeros(n + 1, m); dm = zeros(n + 1, m)
        nonlinear!(dp, NL, U + ε * W)
        nonlinear!(dm, NL, U - ε * W)
        fd = vec(dp - dm) / (2ε)
        if flux === :ec
            e3 = max(e3, norm(fd - J * vec(W)) / norm(fd))
        end
    end
    check("EC flux (u⁻)²+u⁻u⁺+(u⁺)²: ⟨N(u), u⟩ = 0", e1 < 1e-13, @sprintf("rel %.1e", e1))
    check("nonlinear term conserves mass (EC and LLF)", e2 < 1e-12, @sprintf("rel %.1e", e2))
    check("Jacobian of the EC nonlinear term against central differences", e3 < 1e-7, @sprintf("rel %.1e", e3))
    # consistency: N(Π u) → −(3u²)_x
    errs = Float64[]
    hs = Float64[]
    for m in (16, 32, 64, 128)
        h = 2π / m
        NL = KdVNonlinear(2, m, h)
        U = project(x -> sin(x), 2, m, h)
        dU = zeros(3, m)
        nonlinear!(dU, NL, U)
        push!(errs, l2_error(dU, h, x -> -6 * sin(x) * cos(x)))
        push!(hs, h)
    end
    sl = local_slopes(hs, errs)
    check("N(Π sin) converges to -(3 sin²)_x (n = 2)", sl[end] > 2.5, "orders " * join([@sprintf("%.2f", s) for s in sl], " "))
end

# ---------------------------------------------------------------------------------------------------
# Exact solutions
# ---------------------------------------------------------------------------------------------------
let
    S = FourierSolution(x -> cos(x) + 0.5 * sin(3x), 2π; NF=64)
    xs = collect(range(0, 2π; length=50))
    t = 0.7
    ue = evaluate_exact(S, xs, t)
    ua = cos.(xs .+ t) .+ 0.5 .* sin.(3 .* xs .+ 27t)
    e = maximum(abs.(ue - ua))
    check("Fourier solution of u_t + u_xxx = 0: cos(x + t) + sin(3x + 27t)/2", e < 1e-13, @sprintf("%.1e", e))

    # two-soliton: residual of u_t + 6uu_x + u_xxx by spectral differentiation and central differences in t
    Lp = 110.0
    NF = 2048
    x = collect((0:NF-1) .* (Lp / NF))
    k = 2π / Lp .* [0:(NF÷2-1); (-NF÷2):-1]
    pars = (k1=2.0, k2=1.0, x1=25.0, x2=45.0)
    t0 = 6.0
    dt = 1e-4
    u(t) = [two_soliton(xi, t; pars...) for xi in x]
    u0 = u(t0)
    ut = (u(t0 + dt) - u(t0 - dt)) / (2dt)
    ûf = AiryDG.FFTW.fft(u0)
    ux = real(AiryDG.FFTW.ifft(im .* k .* ûf))
    uxxx = real(AiryDG.FFTW.ifft((im .* k) .^ 3 .* ûf))
    res = maximum(abs.(ut .+ 6 .* u0 .* ux .+ uxxx)) / maximum(abs.(uxxx))
    check("two-soliton solves KdV (spectral residual at the collision time)", res < 1e-6, @sprintf("rel %.1e", res))
    # one soliton reduces correctly
    e1 = maximum(abs(two_soliton(xi, 0.3; k1=1.0, k2=1e-9, x1=10.0, x2=-1e9) - soliton(xi, 0.3; c=1.0, x0=10.0)) for xi in 0:0.5:40)
    check("two-soliton with a vanishing second wave reduces to (c/2)sech²", e1 < 1e-8, @sprintf("%.1e", e1))
end

# ---------------------------------------------------------------------------------------------------
# φ-functions in Float64 against BigFloat Taylor series
# ---------------------------------------------------------------------------------------------------
let
    n = 3
    m = 32
    h = 0.25
    Ls = bloch_blocks(n, m, h, (1, 1, 0); half=true)
    e = 0.0
    for l in (1, 5, 17), dt in (1e-3, 0.05)
        Z = -dt .* Ls[:, :, l]
        P64 = AiryDG.phi_matrices(Z, 3)
        setprecision(BigFloat, 256) do
            Zb = Complex{BigFloat}.(Z)
            N = n + 1
            W = zeros(Complex{BigFloat}, 4N, 4N)
            W[1:N, 1:N] .= Zb
            for b in 1:3, i in 1:N
                W[(b-1)*N+i, b*N+i] = 1
            end
            X = expm_taylor(W)
            for kk in 0:3
                ref = ComplexF64.(X[1:N, (kk*N+1):((kk+1)*N)])
                e = max(e, maximum(abs.(P64[kk+1] - ref)) / maximum(abs.(ref)))
            end
        end
    end
    check("φ₀..φ₃ of stiff Bloch blocks: Float64 against 256-bit Taylor", e < 1e-11, @sprintf("rel %.1e", e))
end

# ---------------------------------------------------------------------------------------------------
# Time integrators on KdV and on Airy
# ---------------------------------------------------------------------------------------------------
let
    # ETDRK4: temporal order on a KdV soliton, non-stiff (h = 2, dt ρ(L) < 9) and stiff (h = 1/2)
    n = 2
    Lp = 40.0
    ds = (1, 1, 0)
    function etd_orders(m, amp, c, T, dts, dtref)
        h = Lp / m
        NL = KdVNonlinear(n, m, h; flux=:ec)
        Ls = bloch_blocks(n, m, h, ds; half=true)
        U0 = project(x -> amp * soliton(x, 0.0; c=c, x0=20.0, L=Lp), n, m, h)
        run(dt) = (S = ETDRK4Stepper(NL, Ls, dt, U0); for _ in 1:round(Int, T / dt); etdrk4_step!(S); end; etdrk4_solution(S))
        ref = run(dtref)
        errs = [l2norm(run(dt) - ref, h) for dt in dts]
        return errs, local_slopes(dts, errs)
    end
    errs, sl = etd_orders(20, 0.3, 0.25, 1.0, [0.04, 0.02, 0.01, 0.005], 0.01 / 64)
    check("ETDRK4 temporal order, non-stiff regime (h = 2), ≈ 4", 3.7 < sl[end] < 4.3,
          "errors " * join([@sprintf("%.2e", x) for x in errs], " ") * " orders " * join([@sprintf("%.2f", s) for s in sl], " "))
    errs, sl = etd_orders(80, 1.0, 1.0, 2.0, [0.04, 0.02, 0.01, 0.005], 0.04 / 64)
    println("      stiff regime (h = 1/2, dt ρ(L) ≫ 1), Cox-Matthews order reduction: errors ",
            join([@sprintf("%.2e", x) for x in errs], " "), " orders ", join([@sprintf("%.2f", s) for s in sl], " "))
    m = 80
    h = Lp / m
    NL = KdVNonlinear(n, m, h; flux=:ec)
    U0 = project(x -> soliton(x, 0.0; c=1.0, x0=20.0, L=Lp), n, m, h)

    # Gauss–Legendre: quadratic invariant with the conservative scheme (1, 1/2, 0) and the EC flux
    dsc = (1, 1 // 2, 0)
    Lc = airy_operator(n, m, h, dsc)
    GS = GaussStepper(Lc, NL, 0.05, n + 1, m)
    u = vec(copy(U0))
    E0 = l2norm2(U0, h)
    M0 = mass(U0, h)
    for _ in 1:200
        gauss_step!(u, GS)
    end
    U = reshape(u, n + 1, m)
    dE = abs(l2norm2(U, h) - E0) / E0
    dM = abs(mass(U, h) - M0) / abs(M0)
    check("Gauss-Legendre conserves ∫u² with LDG (1,1/2,0) + EC flux (200 steps)", dE < 1e-12,
          @sprintf("rel drift %.1e, mass %.1e, %.1f Newton iterations per step", dE, dM, GS.iters / 200))

    # KenCarp4 on linear Airy (a = 0) against the exact exponential: temporal order
    NL0 = KdVNonlinear(n, m, h; a=0.0)
    La = airy_operator(n, m, h, ds)
    U0s = project(x -> exp(-(x - 20)^2 / 8), n, m, h)
    Lsa = bloch_blocks(n, m, h, ds; half=true)
    Uex = evolve_exact(U0s, Lsa, 1.0)
    ek = Float64[]
    dtk = [0.02, 0.01, 0.005]
    for dt in dtk
        sol = solve_kencarp4(U0s, La, NL0, 1.0, dt; saveat=[1.0])
        push!(ek, l2norm(reshape(sol.u[end], n + 1, m) - Uex, h))
    end
    slk = local_slopes(dtk, ek)
    check("KenCarp4 temporal order on linear LDG Airy (stiff, ≈ 3 to 4)", slk[end] > 2.7,
          "errors " * join([@sprintf("%.2e", x) for x in ek], " ") * " orders " * join([@sprintf("%.2f", s) for s in slk], " "))
    # KenCarp4 on the KdV soliton against an ETDRK4 reference
    Lsk = bloch_blocks(n, m, h, ds; half=true)
    Sref = ETDRK4Stepper(NL, Lsk, 1e-4, U0)
    for _ in 1:10000
        etdrk4_step!(Sref)
    end
    Uref = etdrk4_solution(Sref)
    ekk = Float64[]
    for dt in (0.02, 0.01, 0.005)
        sol = solve_kencarp4(U0, La, NL, 1.0, dt; saveat=[1.0])
        push!(ekk, l2norm(reshape(sol.u[end], n + 1, m) - Uref, h))
    end
    slkk = local_slopes([0.02, 0.01, 0.005], ekk)
    check("KenCarp4 (IMEX, KLU) on the KdV soliton against ETDRK4, order > 2 (stiff order reduction)", slkk[end] > 2.0,
          "errors " * join([@sprintf("%.2e", x) for x in ekk], " ") * " orders " * join([@sprintf("%.2f", s) for s in slkk], " "))

    # Gauss on linear Airy against the exact exponential
    eg = Float64[]
    dtg = [0.02, 0.01, 0.005]
    for dt in dtg
        G = GaussStepper(La, nothing, dt, n + 1, m)
        v = vec(copy(U0s))
        for _ in 1:round(Int, 1 / dt)
            gauss_step!(v, G)
        end
        push!(eg, l2norm(reshape(v, n + 1, m) - Uex, h))
    end
    slg = local_slopes(dtg, eg)
    check("Gauss-Legendre temporal order on linear LDG Airy (≈ 4, stiff order may drop)", slg[end] > 1.9,
          "errors " * join([@sprintf("%.2e", x) for x in eg], " ") * " orders " * join([@sprintf("%.2f", s) for s in slg], " "))
end

# ---------------------------------------------------------------------------------------------------
# Single-block evolution of a Fourier mode against the global m-cell evolution (basis of E1)
# ---------------------------------------------------------------------------------------------------
let
    n = 2
    m = 16
    h = 2π / m
    ds = (1, 1, 0)
    U0 = project(x -> cos(x), n, m, h)
    Ls = bloch_blocks(n, m, h, ds; half=true)
    t = 3.7
    U = evolve_exact(U0, Ls, t)
    ξ, w = gauss_legendre(n + 10)
    Φ, _ = basis_matrices(n, ξ)
    uq = Φ * U
    a = sum(w[q] * uq[q, j+1] * cis(-(j * h + h * ξ[q])) for q in eachindex(ξ), j in 0:m-1) * h / (2π)
    θ = h
    Û0 = bloch_wave_projection(n, θ)
    c = [sum(w[q] * Φ[q, l+1] * cis(θ * ξ[q]) for q in eachindex(ξ)) for l in 0:n]
    ab = 0.5 * dot(c, expm_M(symbol(n, ds, θ) ./ h^3, t) * Û0)
    e = abs(a - ab) / abs(ab)
    check("Fourier amplitude: global m-cell evolution = single Bloch block", e < 1e-12, @sprintf("rel %.1e", e))
end

println()
@printf("%d/%d checks passed\n", passed[], total[])
