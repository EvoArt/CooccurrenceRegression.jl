# Curvature (sandwich) adjustment of the composite posterior of the dyadic model.

function _likelihood_gradient(metric)
    metric === :affinity && return fnch_logpdf_and_gradient
    metric === :jaccard && return jaccard_logpdf_and_gradient
    throw(ArgumentError("metric must be :affinity or :jaccard, got $(repr(metric))"))
end

# A set of pairs sharing an intercept: all species (basic model), one site type (strata) or one
# group (pooled). `cls` is the class of sites the block's counts come from; sites are resampled
# within classes.
struct _Block
    X3::Array{Float64,3}
    cols::Vector{Int}
    cls::Int
    occupied_only::Bool
    αpos::Int
    λpos::Vector{Int}
end

struct _Design
    blocks::Vector{_Block}
    classes::Vector{Vector{Int}}     # site rows of Y in each class
    βpos::Vector{Int}
    names::Vector{Symbol}            # parameter names in θ order
    prior_sd::Vector{Float64}
    focus::Vector{Int}               # positions adjusted: intercepts and β
end

function _design_basic(Xs, Y, alpha_sd, beta_sd, lambda_sd)
    S, n_X = size(Y, 2), length(Xs)
    blk = _Block(_stack(Xs, S), collect(1:S), 1, false, 1, collect(2+n_X:1+n_X+S))
    nm = [Symbol("α"); [Symbol("β[$p]") for p in 1:n_X]; [Symbol("λ[$i]") for i in 1:S]]
    sd = [alpha_sd; fill(beta_sd, n_X); fill(lambda_sd, S)]
    return _Design([blk], [collect(axes(Y, 1))], collect(2:1+n_X), nm, sd, collect(1:1+n_X))
end

function _design_strata(Xs, Y, strata, alpha_sd, beta_sd, lambda_sd)
    S, n_X = size(Y, 2), length(Xs)
    types = unique(sort(strata))
    L = length(types)
    X3 = _stack(Xs, S)
    λpos(l) = [L + n_X + (l - 1) * S + i for i in 1:S]
    blocks = [_Block(X3, collect(1:S), l, false, l, λpos(l)) for l in 1:L]
    classes = [findall(==(s), strata) for s in types]
    nm = [[Symbol("α[$l]") for l in 1:L]; [Symbol("β[$p]") for p in 1:n_X];
          [Symbol("λ[$i, $l]") for l in 1:L for i in 1:S]]
    sd = [fill(alpha_sd, L); fill(beta_sd, n_X); fill(lambda_sd, S * L)]
    return _Design(blocks, classes, collect(L+1:L+n_X), nm, sd, collect(1:L+n_X))
end

function _design_pooled(Xs, Y, g, group_range, alpha_sd, beta_sd, lambda_sd)
    S, n_X = size(Y, 2), length(Xs)
    blocks = _Block[]
    r = 0
    for group in unique(sort(g))
        inds = findall(==(group), g)
        X3 = _stack([X[inds, inds] for X in Xs], length(inds))
        push!(blocks, _Block(X3, inds, 1, group_range, 1, collect(1+n_X+r+1:1+n_X+r+length(inds))))
        r += length(inds)
    end
    nm = [Symbol("α"); [Symbol("β[$p]") for p in 1:n_X]; [Symbol("λ[$i]") for i in 1:S]]
    sd = [alpha_sd; fill(beta_sd, n_X); fill(lambda_sd, S)]
    return _Design(blocks, [collect(axes(Y, 1))], collect(2:1+n_X), nm, sd, collect(1:1+n_X))
end

_nparams(d::_Design) = length(d.names)

# Counts of each block from the site rows `rows[c]` of each class c.
_block_counts(P, b::_Block, rows) = cooccurrence_counts(view(P, rows[b.cls], b.cols); occupied_only=b.occupied_only)

function _eta(b::_Block, θ, βpos, i, j)
    η = θ[b.αpos] + θ[b.λpos[i]] + θ[b.λpos[j]]
    for p in eachindex(βpos)
        η += θ[βpos[p]] * b.X3[p, i, j]
    end
    return η
end

# Gradient of the composite log likelihood at θ.
function _score(d::_Design, P, rows, θ, lg)
    s = zeros(_nparams(d))
    for b in d.blocks
        K, m, N = _block_counts(P, b, rows)
        for j in 1:length(m)-1, i in j+1:length(m)
            (0 < m[i] < N && 0 < m[j] < N) || continue
            g = last(lg(K[i, j], m[i], m[j], N, _eta(b, θ, d.βpos, i, j)))
            s[b.αpos] += g
            s[b.λpos[i]] += g
            s[b.λpos[j]] += g
            for p in eachindex(d.βpos)
                s[d.βpos[p]] += g * b.X3[p, i, j]
            end
        end
    end
    return s
end

# Negative Hessian of the composite log likelihood plus the prior precision, at θ. The second
# derivative of each pair's log likelihood in η does not depend on k (both likelihoods are
# exponential families in η); it is taken by central difference of the closed-form gradient.
# Intercepts and coefficients (positions 1:nF) form a dense border; λ-λ entries are sparse.
function _precision(d::_Design, P, rows, θ, lg; h=1e-4)
    n, nF = _nparams(d), length(d.focus)
    border = zeros(n, nF)
    dg = zeros(n)
    I, J, V = Int[], Int[], Float64[]
    for b in d.blocks
        K, m, N = _block_counts(P, b, rows)
        for j in 1:length(m)-1, i in j+1:length(m)
            (0 < m[i] < N && 0 < m[j] < N) || continue
            η = _eta(b, θ, d.βpos, i, j)
            v = (last(lg(K[i, j], m[i], m[j], N, η - h)) - last(lg(K[i, j], m[i], m[j], N, η + h))) / 2h
            li, lj = b.λpos[i], b.λpos[j]
            dg[li] += v
            dg[lj] += v
            push!(I, li, lj); push!(J, lj, li); push!(V, v, v)
            for (c, dc) in ((b.αpos, 1.0), ((d.βpos[p], b.X3[p, i, j]) for p in eachindex(d.βpos))...)
                border[li, c] += v * dc
                border[lj, c] += v * dc
                border[b.αpos, c] += v * dc
                for p in eachindex(d.βpos)
                    border[d.βpos[p], c] += v * b.X3[p, i, j] * dc
                end
            end
        end
    end
    dg .+= 1 ./ d.prior_sd .^ 2
    for f in 1:nF
        dg[f] = 0.0                                     # diagonal of the border is in `border`
        border[f, f] += 1 / d.prior_sd[f]^2
    end
    λλ = SparseArrays.sparse(I, J, V, n, n) + SparseArrays.spdiagm(0 => dg)
    Bs = SparseArrays.sparse(repeat(1:n, nF), repeat(1:nF, inner=n), vec(border), n, n)
    FF = SparseArrays.sparse(repeat(1:nF, nF), repeat(1:nF, inner=nF), vec(border[1:nF, :]), n, n)
    return λλ + Bs + permutedims(Bs) - FF
end

function _resample(rng, classes)
    return [c[rand(rng, 1:length(c), length(c))] for c in classes]
end

function _adjust(chn::MCMCChains.Chains, d::_Design, Y, B, rng, lg)
    allnames = names(chn)
    lookup(n) = something(findfirst(==(n), allnames), findfirst(==(Symbol(replace(string(n), " " => ""))), allnames), 0)
    idx = lookup.(d.names)
    any(iszero, idx) && throw(ArgumentError(
        "chn lacks $(d.names[findfirst(iszero, idx)]): fit the same model to the same data, and keep λ (adjust before drop_lambda)"))
    adjusted = deepcopy(chn)
    vals = adjusted.value.data
    D = reduce(vcat, [Float64.(vals[:, idx, c]) for c in axes(vals, 3)])
    θ̄ = vec(Statistics.mean(D; dims=1))
    P = Int.(Y .> 0)
    A = _precision(d, P, d.classes, θ̄, lg)
    F = d.focus
    E = zeros(_nparams(d), length(F))
    for (c, f) in enumerate(F)
        E[f, c] = 1.0
    end
    W = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A)) \ E
    u = Matrix{Float64}(undef, length(F), B)
    for b in 1:B
        u[:, b] = transpose(W) * _score(d, P, _resample(rng, d.classes), θ̄, lg)
    end
    Vadj = LinearAlgebra.Symmetric(Statistics.cov(u; dims=2) + transpose(W) * LinearAlgebra.Diagonal(1 ./ d.prior_sd .^ 2) * W)
    # the coefficients together; each intercept on its own, so that a poorly mixed intercept
    # does not leak into the coefficients
    nα = length(F) - length(d.βpos)
    for G in [[[f] for f in 1:nα]; [collect(nα+1:length(F))]]
        isempty(G) && continue
        pos = F[G]
        Σg = LinearAlgebra.Symmetric(Statistics.cov(D[:, pos]; dims=1))
        Ω = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Vadj[G, G])).L / LinearAlgebra.cholesky(Σg).L
        θg = θ̄[pos]
        for c in axes(vals, 3)
            x = Float64.(vals[:, idx[pos], c])
            vals[:, idx[pos], c] .= (x .- θg') * transpose(Ω) .+ θg'
        end
    end
    return adjusted
end

"""
    sandwich_adjust(chn, Xs, Y; strata=nothing, B=1000, rng=Random.default_rng(), metric=:affinity,
                    alpha_sd=4.0, beta_sd=1.0, lambda_sd=1.0)
    sandwich_adjust(chn, Xs, Y, g; group_range=false, kwargs...)

Widen the posterior of the intercepts and coefficients of a dyadic regression
([`cooccurrence_regression`](@ref)) to account for the dependence between species pairs.
`Xs` is one explanatory matrix or a vector of them, as in the fit.

The likelihood of the dyadic model is a product over pairs, as if each pair's co-occurrence
count were independent. It is not: the counts of pairs that share a species come from the same
presence vector, and all counts come from the same sites. The species effects `λ` describe
part of the mean, not this sampling dependence. The posterior is then too narrow, most of all
when the dependence lines up with the explanatory variables. Sites are the independent units,
so the variance of the composite score is estimated by resampling them.

Let `θ̄` be the posterior mean of all parameters, `A` the negative Hessian of the composite log
likelihood at `θ̄` plus the prior precision `H₀`, and `F` the intercepts and coefficients. With
`W = A⁻¹ E_F` (the columns of `A⁻¹` for `F`) and `s*` the composite score at `θ̄` for a set of
sites drawn with replacement from the rows of `Y` (within site types, with `strata`), the
draws of `F` are moved to `θ̄_F + Ω (θ_F - θ̄_F)`, with `Ω` chosen so that their covariance
becomes

    Var(Wᵀ s*) + Wᵀ H₀ W,

estimated from `B` resamples. The coefficients are moved together and each intercept on its
own, so the covariance between intercepts and coefficients is not adjusted. This is the
posterior covariance again when the composite
likelihood is the true likelihood, and otherwise the Bayesian form of the sandwich (Godambe)
covariance of composite likelihood estimators (Ribatet, Cooley & Davison 2012; Shaby 2014).
Means are unchanged. The species effects `λ` are left as they are.

`chn` must come from [`cooccurrence_regression`](@ref) fitted to the same data, with the same
`strata`, `metric` and prior standard deviations, and must still hold `λ` (adjust before
dropping it, or use `sandwich=true` in the fit). The four-argument form is for the pooled
within-group model (`pooled=true`, with the same `g` and `group_range`); the hierarchical
model and the site-weighted likelihood are not supported. Returns a chain with the same
parameters and sampler statistics.
"""
function sandwich_adjust(chn::MCMCChains.Chains, Xs::Vector, Y; strata=nothing, B::Integer=1000, rng=Random.default_rng(),
                         metric=:affinity, alpha_sd=4.0, beta_sd=1.0, lambda_sd=1.0)
    lg = _likelihood_gradient(metric)
    d = strata === nothing ? _design_basic(Xs, Y, alpha_sd, beta_sd, lambda_sd) :
        _design_strata(Xs, Y, strata, alpha_sd, beta_sd, lambda_sd)
    return _adjust(chn, d, Y, B, rng, lg)
end

function sandwich_adjust(chn::MCMCChains.Chains, Xs::Vector, Y, g::AbstractVector; group_range=false, B::Integer=1000,
                         rng=Random.default_rng(), metric=:affinity, alpha_sd=4.0, beta_sd=1.0, lambda_sd=1.0)
    Symbol("βμ[1]") in names(chn) && throw(ArgumentError(
        "sandwich_adjust is not available for the hierarchical model; fit with pooled=true"))
    lg = _likelihood_gradient(metric)
    d = _design_pooled(Xs, Y, g, group_range, alpha_sd, beta_sd, lambda_sd)
    return _adjust(chn, d, Y, B, rng, lg)
end

sandwich_adjust(chn::MCMCChains.Chains, X::AbstractMatrix, Y; kwargs...) = sandwich_adjust(chn, [X], Y; kwargs...)
sandwich_adjust(chn::MCMCChains.Chains, X::AbstractMatrix, Y, g::AbstractVector; kwargs...) =
    sandwich_adjust(chn, [X], Y, g; kwargs...)
