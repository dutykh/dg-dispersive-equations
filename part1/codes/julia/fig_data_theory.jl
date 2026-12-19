# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# fig_data_theory.jl
# Data for the theoretical figures of the article, from the Bloch symbol of AiryDG.jl:
#   (1) results/fig_stability_map.csv: for the Airy LDG scheme with traces (α, β, γ), the largest growth
#       rate max_θ max_j (−Re λ_j)/ρ(L(θ)) on a grid of (α, γ) for several β and degrees n, together with
#       the leading dissipation S1 = Σ c_n(δ) and the product (1 − 2α)(1 − 2β)(1 − 2γ);
#   (2) results/fig_unfolded.csv: the physical mode of (1,1,0), followed by eigenvector overlap with the
#       projected Bloch wave over kh in (0, (n+1)π], relative error of its frequency, n = 1..6;
#   (3) results/fig_calculus.csv: the relative error λ_h/(iθ)^N − 1 of the physical eigenvalue for
#       several words, in BigFloat arithmetic, with the two terms predicted by Theorem A.
# Run: julia --project=@v1.12 -t auto fig_data_theory.jl

include(joinpath(@__DIR__, "AiryDG.jl"))
using .AiryDG
using LinearAlgebra, Printf
using Base.Threads

const RESULTS = joinpath(@__DIR__, "..", "..", "results")

cn(n, δ) = iseven(n) ? 1 - 2δ : 1 / (1 - 2δ)
Cn(n) = big(factorial(big(n)))^2 / big(factorial(big(2n + 1)))^2 / 2

# ---------------------------------------------------------------------------------------------------
# (1) stability maps
# ---------------------------------------------------------------------------------------------------
function growth(n, trip; nθ=181)
    worst = 0.0
    for t in 0:nθ-1
        θ = π * t / (nθ - 1)
        λ = eigvals(AiryDG.symbol(n, trip, θ))
        ρ = maximum(abs, λ)
        g = maximum(-real(x) for x in λ) / max(ρ, 1.0)
        worst = max(worst, g)
    end
    return worst
end

function stability_maps()
    grid = range(0.0, 1.0; length=101)
    rows = Vector{String}()
    for n in (1, 2), β in (0.6, 0.8, 1.0)
        block = Vector{String}(undef, length(grid)^2)
        @threads for idx in 1:length(grid)^2
            i = (idx - 1) ÷ length(grid) + 1
            k = (idx - 1) % length(grid) + 1
            α = grid[i]; γ = grid[k]
            g = growth(n, (α, β, γ))
            S1 = (isodd(n) && (abs(α - 0.5) < 1e-12 || abs(β - 0.5) < 1e-12 || abs(γ - 0.5) < 1e-12)) ? NaN :
                 cn(n, α) + cn(n, β) + cn(n, γ)
            P = (1 - 2α) * (1 - 2β) * (1 - 2γ)
            block[idx] = @sprintf("%d,%.4f,%.4f,%.4f,%.6e,%.6e,%.6e", n, β, α, γ, g, S1, P)
        end
        append!(rows, block)
        @printf("stability map n=%d beta=%.2f done\n", n, β)
    end
    open(joinpath(RESULTS, "fig_stability_map.csv"), "w") do io
        println(io, "n,beta,alpha,gamma,growth,S1,P")
        foreach(r -> println(io, r), rows)
    end
end

# ---------------------------------------------------------------------------------------------------
# (2) unfolded physical mode of (1,1,0)
# ---------------------------------------------------------------------------------------------------
function unfolded()
    open(joinpath(RESULTS, "fig_unfolded.csv"), "w") do io
        println(io, "n,kh,re_rel_err,im_rel_err,overlap")
        for n in 1:6
            for kh in range(0.02, (n + 1) * π; length=1200)
                θ = mod(kh + π, 2π) - π
                P = AiryDG.symbol(n, (1, 1, 0), θ)
                F = eigen(P)
                Û = AiryDG.bloch_wave_projection(n, kh)
                c = F.vectors \ Û
                wts = [abs(c[b]) * AiryDG.mnorm_block(F.vectors[:, b]) for b in 1:n+1]
                b = argmax(wts)
                ω = -im * F.values[b]                     # h = 1
                ωex = -kh^3
                rel = ω / ωex - 1
                ov = wts[b] / AiryDG.mnorm_block(Û)
                @printf(io, "%d,%.6f,%.6e,%.6e,%.6f\n", n, kh, real(rel), imag(rel), ov)
            end
        end
    end
    println("unfolded mode done")
end

# ---------------------------------------------------------------------------------------------------
# (3) the calculus in BigFloat
# ---------------------------------------------------------------------------------------------------
function calculus()
    setprecision(BigFloat, 400)
    words = [("upwind", [0]), ("heat_10", [1, 0]), ("airy_110", [1, 1, 0]),
             ("airy_q", [3 // 4, 1 // 4, 1]), ("five_00011", [0, 0, 0, 1, 1])]
    open(joinpath(RESULTS, "fig_calculus.csv"), "w") do io
        println(io, "n,word,theta,re_err,im_err,re_pred,im_pred")
        for n in (2, 3), (name, w) in words
            N = length(w)
            c = [big(cn(n, big(δ))) for δ in w]
            S1 = sum(c)
            S2 = -N * (n + 1) / big(2n + 3) + sum(c .^ 2) / 2 + sum(c[k] * c[mod1(k - 1, N)] for k in 1:N) / (2 * (2n + 1))
            C = Cn(n)
            for θf in exp10.(range(-2.0, 0.0; length=41))
                θ = big(θf)
                P = AiryDG.symbol(n, [big(δ) for δ in w], θ)
                λ = eigvals(P)
                ex = (im * θ)^N
                λh = λ[argmin([abs(x - ex) for x in λ])]
                ε = λh / ex - 1
                ε1 = -im * C * S1 * θ^(2n + 1)
                ε2 = C * S2 * θ^(2n + 2)
                @printf(io, "%d,%s,%.6e,%.6e,%.6e,%.6e,%.6e\n", n, name, θf, Float64(real(ε)),
                        Float64(imag(ε)), Float64(real(ε2)), Float64(imag(ε1)))
            end
        end
    end
    println("calculus data done")
end

stability_maps()
unfolded()
calculus()
