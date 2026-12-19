# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# run_e2_wave_packet.jl  (experiment E2)
# Gaussian wave packet u0 = exp(−(x − x0)²/(2σ²)) cos(k0(x − x0)), k0 = 1, σ = 10, on the periodic
# domain [0, 120π), under u_t + u_xxx = 0. LDG traces (1, 1, 0), n = 2 and 3, two meshes: k0h = π/4
# (well resolved, 8 cells per carrier wavelength) and k0h = π (2 cells per wavelength). Exact LDG
# evolution exp(−tL) by FFT over the cells; exact PDE solution by Fourier series. The envelope position
# is the centroid of u² (linear mean in the frame centred on the circular mean of u²). It is compared with
# the line of the exact group velocity −3k0², with the exact energy-weighted speed −3∫u_x²/∫u²
# (= −3(k0² + 1/(2σ²)), the exact centroid speed of the Airy equation), with the line of the discrete
# group velocity dω_h/dk of the physical branch at k0, and with the discrete ray prediction
# X_h(t) = x0 + t Σ_k c_g,h(k) W_k(t)/Σ_k W_k(t), W_k(t) = |û_k|² o_k² exp(−2γ_h(k)t), which accounts for
# the wavenumber-dependent damping γ_h = −Im ω_h (o_k the physical-branch overlap of the projected
# mode). Outputs: results/e2_dispersion.csv (physical branch for n = 1..4, θ up to 2π),
# results/e2_wave_packet.csv (centroid, peak envelope and L² norm in time), results/e2_speeds.csv,
# results/e2_spacetime.csv (envelope |u + iHu| on a coarse space–time grid) and results/e2_snapshots.csv
# (u at t = 0, T/2, T). Usage: julia -t auto run_e2_wave_packet.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf
using .AiryDG: FFTW

const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "results"))
BLAS.set_num_threads(1)

const TRACES = (1, 1, 0)
const k0 = 1.0
const σ = 10.0
const Lp = 120π
const x0 = 0.8 * Lp
const T = 60.0

# ---------------------------------------------------------------------------------------------------
# Physical branch: frequency, group velocity, damping (dimensionless θ = kh)
# ---------------------------------------------------------------------------------------------------
function branch(n, θ)
    P = symbol(n, TRACES, θ)
    b, λ, V = physical_branch(P, θ)
    dμ = (V \ (dsymbol(n, TRACES, θ) * V))[b, b]
    Û = bloch_wave_projection(n, θ)
    ov = abs((V \ Û)[b]) * mnorm_block(V[:, b]) / mnorm_block(Û)
    ω = -im * λ[b]                       # ω_h h³
    cg = real(-im * dμ)                   # Re dω_h/dk · h²
    return real(ω), -imag(ω), cg, ov
end

disp_rows = Vector{Any}[]
for n in 1:4, θ in range(0.01, 2π; length=400)
    ωr, γ, cg, ov = branch(n, θ)
    push!(disp_rows, Any[n, θ, ωr / (-θ^3), γ / θ^3, cg / (-3θ^2), ov])
end
write_csv(joinpath(RESULTS, "e2_dispersion.csv"),
          ["n", "theta", "omega_h_over_omega", "damping_over_k3", "cg_h_over_cg", "physical_overlap"], disp_rows)

# ---------------------------------------------------------------------------------------------------
# Wave-packet runs
# ---------------------------------------------------------------------------------------------------
gauss_per(x) = sum(exp(-(x - x0 + p * Lp)^2 / (2σ^2)) * cos(k0 * (x - x0 + p * Lp)) for p in -1:1)
S = FourierSolution(gauss_per, Lp; NF=8192, tol=1e-18)

# exact energy-weighted speed −3∫u_x²/∫u² and its discrete analogue over the initial spectrum
wk = abs2.(S.c)
vE = sum(-3 .* S.k .^ 2 .* wk) / sum(wk)

const NFINE = 4096
xf = collect((0:NFINE-1) .* (Lp / NFINE))
kf = 2π / Lp .* [0:(NFINE÷2-1); (-NFINE÷2):-1]
function envelope(u::Vector{Float64})
    û = FFTW.fft(u)
    for i in eachindex(û)
        kf[i] > 0 && (û[i] *= 2)
        kf[i] < 0 && (û[i] = 0)
    end
    return abs.(FFTW.ifft(û))
end

κ = 2π / Lp
function linear_centroid(xs, ws, u2)
    Xc = mod(angle(sum(ws .* u2 .* cis.(κ .* xs))) / κ, Lp)
    xr = mod.(xs .- Xc .+ Lp / 2, Lp) .- Lp / 2
    return Xc + sum(ws .* u2 .* xr) / sum(ws .* u2)
end
function centroid_dg(U, h, ξ, w, Φ)
    uq = Φ * U
    m = size(U, 2)
    xs = vec([j * h + h * ξ[q] for q in eachindex(ξ), j in 0:m-1])
    ws = vec([w[q] for q in eachindex(ξ), j in 0:m-1])
    return linear_centroid(xs, ws, vec(uq) .^ 2)
end
centroid_grid(u) = linear_centroid(xf, ones(length(xf)), u .^ 2)

function unwrap!(X)
    for i in 2:length(X)
        while X[i] - X[i-1] > Lp / 2
            X[i] -= Lp
        end
        while X[i] - X[i-1] < -Lp / 2
            X[i] += Lp
        end
    end
    return X
end

ts = collect(0.0:1.0:T)
cases = [(n, θ0, lab) for n in (2, 3) for (θ0, lab) in ((π / 4, "well"), (1.0π, "under"))]
series = Dict{Any,Any}()
fields = Dict{Any,Any}()
speeds = Vector{Any}[]
lk = ReentrantLock()

# exact solution: centroid, peak envelope, L² norm, envelope on the space–time grid
tst = collect(0.0:2.0:T)
xst = collect(0.0:2.0:Lp-1e-9)
Xe = Float64[]
Ae = Float64[]
Ne = Float64[]
for t in ts
    u = evaluate_exact(S, xf, t)
    push!(Xe, centroid_grid(u))
    push!(Ae, maximum(envelope(u)))
    push!(Ne, sqrt(sum(u .^ 2) * Lp / NFINE))
end
unwrap!(Xe)
st_exact = [begin
    u = evaluate_exact(S, xf, t)
    env = envelope(u)
    [env[clamp(round(Int, x / (Lp / NFINE)) + 1, 1, NFINE)] for x in xst]
end for t in tst]
snap_t = [0.0, T / 2, T]
xsn = collect(range(0, Lp; length=1001))[1:end-1]
snap_exact = [evaluate_exact(S, xsn, t) for t in snap_t]

t0 = time()
Threads.@threads for (n, θ0, lab) in cases
    h = θ0 / k0
    m = round(Int, Lp / h)
    @assert abs(m * h - Lp) < 1e-9
    Ls = bloch_blocks(n, m, h, TRACES; half=true)
    U0 = project(gauss_per, n, m, h; Q=n + 12)
    ξ, w = gauss_legendre(n + 8)
    Φ, _ = basis_matrices(n, ξ)
    X = Float64[]
    A = Float64[]
    N = Float64[]
    for t in ts
        U = evolve_exact(U0, Ls, t)
        push!(X, centroid_dg(U, h, ξ, w, Φ))
        push!(A, maximum(envelope(evaluate(U, h, xf))))
        push!(N, l2norm(U, h))
    end
    unwrap!(X)
    st = [begin
        env = envelope(evaluate(evolve_exact(U0, Ls, t), h, xf))
        [env[clamp(round(Int, x / (Lp / NFINE)) + 1, 1, NFINE)] for x in xst]
    end for t in tst]
    sn = [evaluate(evolve_exact(U0, Ls, t), h, xsn) for t in snap_t]
    vfit, _ = linfit(ts, X)
    _, γ0, cgh, ov = branch(n, θ0)
    cgh /= h^2
    # discrete ray prediction over the initial spectrum (physical branch at θ = kh)
    sel = [i for i in eachindex(S.k) if S.k[i] > 0 && wk[i] > 1e-30 * maximum(wk)]
    br = [branch(n, S.k[i] * h) for i in sel]
    cgk = [b[3] / h^2 for b in br]
    γk = [b[2] / h^3 for b in br]
    Wk = [wk[i] for i in sel] .* [b[4]^2 for b in br]
    vEh = sum(Wk .* cgk) / sum(Wk)
    Xp = [x0 + t * sum(Wk .* exp.(-2 .* γk .* t) .* cgk) / sum(Wk .* exp.(-2 .* γk .* t)) for t in ts]
    lock(lk) do
        series[(n, lab)] = (X, A, N, Xp)
        fields[(n, lab)] = (st, sn)
        push!(speeds, Any[n, lab, θ0, m, vfit, cgh, vEh, -3k0^2, vE, γ0 / h^3, ov,
                          maximum(abs.(X .- Xp)), maximum(abs.(X .- (x0 .+ cgh .* ts))),
                          maximum(abs.(X .- (x0 .- 3k0^2 .* ts)))])
    end
end
vfit_exact, _ = linfit(ts, Xe)

rows = Vector{Any}[]
for (i, t) in enumerate(ts)
    r = Any[t, Xe[i], Ae[i], Ne[i]]
    push!(r, x0 + vE * t)
    for (n, θ0, lab) in cases
        X, A, N, Xp = series[(n, lab)]
        append!(r, [X[i], Xp[i], A[i], N[i]])
    end
    push!(rows, r)
end
hdr = ["t", "centroid_exact", "peak_envelope_exact", "l2_exact", "centroid_exact_prediction"]
for (n, θ0, lab) in cases
    append!(hdr, ["centroid_n$(n)_$(lab)", "centroid_ray_prediction_n$(n)_$(lab)", "peak_envelope_n$(n)_$(lab)",
                  "l2_n$(n)_$(lab)"])
end
write_csv(joinpath(RESULTS, "e2_wave_packet.csv"), hdr, rows)

sort!(speeds; by=r -> (r[1], r[3]))
write_csv(joinpath(RESULTS, "e2_speeds.csv"),
          ["n", "resolution", "k0h", "m", "speed_fit_numerical", "cg_h_at_k0", "speed_energy_weighted_h_t0",
           "cg_exact", "speed_energy_weighted_exact", "damping_rate_physical_at_k0", "physical_overlap",
           "max_dev_from_ray_prediction", "max_dev_from_cg_h_line", "max_dev_from_exact_cg_line"],
          speeds)

strows = Vector{Any}[]
for (it, t) in enumerate(tst), (ix, x) in enumerate(xst)
    r = Any[t, x, st_exact[it][ix]]
    for (n, θ0, lab) in cases
        push!(r, fields[(n, lab)][1][it][ix])
    end
    push!(strows, r)
end
fmt6(v) = v isa AbstractFloat ? @sprintf("%.6e", v) : string(v)
open(joinpath(RESULTS, "e2_spacetime.csv"), "w") do io
    println(io, join(["t", "x", "envelope_exact", ["envelope_n$(n)_$(lab)" for (n, _, lab) in cases]...], ","))
    for r in strows
        println(io, join(fmt6.(r), ","))
    end
end
open(joinpath(RESULTS, "e2_snapshots.csv"), "w") do io
    println(io, join(["t", "x", "u_exact", ["u_n$(n)_$(lab)" for (n, _, lab) in cases]...], ","))
    for (it, t) in enumerate(snap_t), (ix, x) in enumerate(xsn)
        r = Any[t, x, snap_exact[it][ix], [fields[(n, lab)][2][it][ix] for (n, _, lab) in cases]...]
        println(io, join(fmt6.(r), ","))
    end
end

@printf("E2: wave packet k0 = %.1f, σ = %.0f, L = 120π, T = %.0f; exact group velocity -3k0² = %.4f, exact centroid speed -3∫u_x²/∫u² = %.5f, fitted exact centroid speed %.5f (max dev of the exact centroid from its line %.1e)\n",
        k0, σ, T, -3k0^2, vE, vfit_exact, maximum(abs.(Xe .- (x0 .+ vE .* ts))))
for r in speeds
    @printf("  n=%d %-5s k0h=%.4f m=%3d: fitted speed %.5f | cg_h(k0) %.5f | ray-averaged at t=0 %.5f | damping at k0 %.2e per unit time | centroid deviation over [0,T] from: discrete ray prediction %.3f, cg_h(k0) line %.3f, exact -3k0² line %.3f | peak envelope at T %.4f (exact %.4f)\n",
            r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[10], r[12], r[13], r[14],
            series[(r[1], r[2])][2][end], Ae[end])
end
@printf("  elapsed %.1f s\n", time() - t0)
