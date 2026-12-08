# Curvature (sandwich) adjustment of the composite posterior of the dyadic model.

function _likelihood_gradient(metric)
    metric === :affinity && return fnch_logpdf_and_gradient
    metric === :jaccard && return jaccard_logpdf_and_gradient
    throw(ArgumentError("metric must be :affinity or :jaccard, got $(repr(metric))"))
end

# Gradient of the composite log likelihood with respect to (α, β, λ), from the closed-form
# derivative of each pair's log likelihood with respect to its linear predictor.
function _composite_score(X_3D, K, m, N, α, β, λ, lg)
    n_X, S = size(X_3D, 1), length(m)
    s = zeros(1 + n_X + S)
    for j in 1:S-1, i in j+1:S
        (0 < m[i] < N && 0 < m[j] < N) || continue
        η = α + λ[i] + λ[j]
        for p in 1:n_X
            η += β[p] * X_3D[p, i, j]
        end
        g = last(lg(K[i, j], m[i], m[j], N, η))
        s[1] += g
        for p in 1:n_X
            s[1+p] += g * X_3D[p, i, j]
        end
        s[1+n_X+i] += g
        s[1+n_X+j] += g
    end
    return s
end

# Variance of the composite score at θ over sites resampled with replacement.
function _score_variance(rng, X_3D, Y, θ, n_X, lg, B)
    N = size(Y, 1)
    P = Int.(Y .> 0)
    α, β, λ = θ[1], θ[2:1+n_X], θ[2+n_X:end]
    scores = Matrix{Float64}(undef, length(θ), B)
    for b in 1:B
        K, m, _ = cooccurrence_counts(P[rand(rng, 1:N, N), :])
        scores[:, b] = _composite_score(X_3D, K, m, N, α, β, λ, lg)
    end
    return Statistics.cov(scores; dims=2)
end

"""
    sandwich_adjust(chn, X, Y; B=1000, rng=Random.default_rng(), metric=:affinity,
                    alpha_sd=4.0, beta_sd=1.0, lambda_sd=1.0)
    sandwich_adjust(chn, Xs::Vector, Y; kwargs...)

Widen the posterior of a dyadic regression ([`cooccurrence_regression`](@ref)) to account for
the dependence between species pairs.

The likelihood of the dyadic model is a product over pairs, as if each pair's co-occurrence
count were independent. It is not: counts of pairs that share a species are computed from the
same presence vector, and all counts come from the same sites. The posterior is then too
narrow, most of all when the dependence lines up with the explanatory variables. Sites are the
independent units, so the variance of the composite score is estimated by resampling sites:

    J = Var(∇ℓ(θ̄; Y*)),   Y* = B sets of N sites drawn with replacement from the rows of Y

where `ℓ` is the composite log likelihood and `θ̄` the posterior mean of `(α, β, λ)`. With `Σ`
the posterior covariance and `H₀` the prior precision, the draws are moved to
`θ̄ + Ω (θ - θ̄)`, with `Ω` chosen so that their covariance becomes

    Σ (J + H₀) Σ.

This is `Σ` again when the composite likelihood is the true likelihood (then `J` is the Fisher
information and `Σ⁻¹ = J + H₀`), and is otherwise the Bayesian form of the sandwich
(Godambe) covariance of composite likelihood estimators (Ribatet, Cooley & Davison 2012;
Shaby 2014). Means are unchanged.

`chn` must come from the non-hierarchical model fitted to the same `X` (or `Xs`) and `Y`,
without `drop_lambda`, `strata` or `site_weights`. The prior standard deviations and `metric`
must match the fit. The chain needs more draws than parameters (`2 + S` for one explanatory
variable and `S` species). Returns a chain with the same parameters and sampler statistics.
"""
function sandwich_adjust(chn::MCMCChains.Chains, Xs::Vector, Y; B::Integer=1000, rng=Random.default_rng(),
                         metric=:affinity, alpha_sd=4.0, beta_sd=1.0, lambda_sd=1.0)
    lg = _likelihood_gradient(metric)
    S = size(Y, 2)
    n_X = length(Xs)
    X_3D = _stack(Xs, S)
    pnames = [Symbol("α"); [Symbol("β[$p]") for p in 1:n_X]; [Symbol("λ[$i]") for i in 1:S]]
    allnames = names(chn)
    idx = [findfirst(==(n), allnames) for n in pnames]
    any(isnothing, idx) && throw(ArgumentError(
        "chn must hold α, β[1:$n_X] and λ[1:$S]: fit the model to the same X and Y, without drop_lambda"))
    adjusted = deepcopy(chn)
    vals = adjusted.value.data
    D = reduce(vcat, [Float64.(vals[:, idx, c]) for c in axes(vals, 3)])
    n_draws, n_par = size(D)
    n_draws > n_par || throw(ArgumentError("the chain has $n_draws draws; more than $n_par are needed"))
    θ̄ = vec(Statistics.mean(D; dims=1))
    Σ = LinearAlgebra.Symmetric(Statistics.cov(D))
    J = _score_variance(rng, X_3D, Y, θ̄, n_X, lg, B)
    H₀ = LinearAlgebra.Diagonal([1 / alpha_sd^2; fill(1 / beta_sd^2, n_X); fill(1 / lambda_sd^2, S)])
    Σadj = LinearAlgebra.Symmetric(Σ * (J + H₀) * Σ)
    Ω = LinearAlgebra.cholesky(Σadj).L / LinearAlgebra.cholesky(Σ).L
    for c in axes(vals, 3)
        x = Float64.(vals[:, idx, c])
        vals[:, idx, c] .= (x .- θ̄') * transpose(Ω) .+ θ̄'
    end
    return adjusted
end

sandwich_adjust(chn::MCMCChains.Chains, X, Y; kwargs...) = sandwich_adjust(chn, [X], Y; kwargs...)
