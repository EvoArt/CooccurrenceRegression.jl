# Co-occurrence network: which pairs have an association, with a spike-and-slab prior on
# affinity whose hyperparameters are estimated from all pairs.

# rows of likelihood over `grid`, one per pair, each scaled by the pair's maximum over `grid`;
# `L0[r, a]` is the likelihood at `points[a]` on the same scale
function _likelihood_rows(f, n, grid, points)
    L = Matrix{Float32}(undef, n, length(grid))
    L0 = Matrix{Float64}(undef, n, length(points))
    l = Vector{Float64}(undef, length(grid))
    for r in 1:n
        for (a, x) in enumerate(grid)
            l[a] = f(r, x)
        end
        top = maximum(l)
        L[r, :] .= exp.(l .- top)
        for (a, x) in enumerate(points)
            L0[r, a] = exp(f(r, x) - top)
        end
    end
    return L, L0
end

# informative pairs (i > j, ordered by j then i), their counts, and the log likelihood of
# pair r at α
function _network_pairs(Y)
    K, m, N = cooccurrence_counts(Y)
    S = length(m)
    ij = [(i, j) for j in 1:S-1 for i in j+1:S if 0 < m[i] < N && 0 < m[j] < N]
    k = [K[i, j] for (i, j) in ij]
    return ij, k, (r, α) -> fnch_logpdf(k[r], m[ij[r][1]], m[ij[r][2]], N, α)
end

function _network_pairs(Y, b)
    wp = sort(site_weighted_pairs(Y; b); by = p -> (p.j, p.i))
    return [(p.i, p.j) for p in wp], [p.k for p in wp], (r, α) -> weighted_logpdf(wp[r], α)
end

# weight of grid point x in P(α > c): a point at c counts half
_above(x, c) = x > c ? 1.0 : x == c ? 0.5 : 0.0

_normal_on_grid(grid, μ, σ) = (p =exp.(-0.5 .* ((grid .- μ) ./ σ) .^ 2); p ./ sum(p))

"""
    affinity_network(Y; site_weights=true, threshold=0.95, prior_sd=4.0,
                     mu_grid=-3.0:0.1:3.0, sigma_grid=[0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
                     pi_grid=[0.05:0.05:0.95; 0.96:0.01:0.99; 0.995; 0.999; 1],
                     alpha_grid=range(-15, 15; length=301))

Co-occurrence network of the species in the `N × S` presence/absence matrix `Y` (rows are
sites, columns are species): which pairs are associated, and with what sign.

Deciding each pair on its own posterior finds many associations in large data sets that have
none. Here the pairs share a spike-and-slab prior instead. With probability `π` a pair has no
association beyond a value common to all pairs, and otherwise its affinity is drawn around
that value:

    α[i, j] = μ                  with probability π
    α[i, j] ~ Normal(μ, σ)       with probability 1 - π

Each pair's affinity is integrated out on `alpha_grid`, and `μ`, `σ` and `π` are set at the
maximum of their marginal likelihood over `mu_grid × sigma_grid × pi_grid` (flat priors). An
edge is a pair whose posterior probability of the slab exceeds `threshold`. Its sign is
positive if the posterior probability that `α[i, j] > μ`, given the slab, exceeds 0.5.

With `site_weights=true` (the default) each pair's likelihood is the site-weighted one (see
[`site_weighted_pairs`](@ref)), so that differences in richness between sites do not appear
as associations. Known site effects can be given as a vector `site_weights = b`, one per row
of `Y`; with `site_weights=false` the likelihood is Fisher's noncentral hypergeometric.

Also reported for every pair, for comparison, are the posterior median and the posterior
probability that `α[i, j] > 0` under the prior `Normal(0, prior_sd)` for each pair on its own
(on `alpha_grid`, so to its resolution).

Returns a named tuple with the estimates `μ`, `σ` and `π`, and `pairs`, a named tuple of
vectors with one entry per informative pair, in the order (2, 1), (3, 1), …, (3, 2), …: species
indices `i > j` (columns of `Y`),
co-occurrence count `k`, `p_slab`, `p_above` (`P(α > μ | slab)`), `edge` (`1`, `-1` or `0`),
`median` and `p_positive`. `DataFrame(net.pairs)` gives a table.

To check the result, repeat it on [`swap_null`](@ref) matrices: they should give few or no
edges. A warning is given if an estimate lies on the edge of its grid.
"""
function affinity_network(Y::AbstractMatrix; site_weights=true, threshold::Real=0.95, prior_sd::Real=4.0,
                          mu_grid=-3.0:0.1:3.0, sigma_grid=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
                          pi_grid=[collect(0.05:0.05:0.95); 0.96:0.01:0.99; 0.995; 0.999; 1.0],
                          alpha_grid=range(-15, 15; length=301))
    0 < threshold < 1 || throw(ArgumentError("threshold must be between 0 and 1"))
    prior_sd > 0 || throw(ArgumentError("prior_sd must be positive"))
    all(>(0), sigma_grid) || throw(ArgumentError("sigma_grid must be positive"))
    all(p -> 0 <= p <= 1, pi_grid) || throw(ArgumentError("pi_grid must lie in [0, 1]"))
    grid = collect(Float64, alpha_grid)
    mus = collect(Float64, mu_grid)

    ij, k, f = site_weights === false ? _network_pairs(Y) :
               _network_pairs(Y, site_weights === true ? nothing : site_weights)
    n = length(ij)
    n > 0 || throw(ArgumentError("Y has no informative pairs of species"))
    L, L0 = _likelihood_rows(f, n, grid, mus)

    # marginal log likelihood of (μ, σ, π)
    LM = fill(-Inf, length(mus), length(sigma_grid), length(pi_grid))
    for (a, μ) in enumerate(mus), (b, σ) in enumerate(sigma_grid)
        v0 = view(L0, :, a)
        v1 = Float64.(L * Float32.(_normal_on_grid(grid, μ, σ)))
        for (c, π) in enumerate(pi_grid)
            LM[a, b, c] = sum(log(π * v0[r] + (1 - π) * v1[r]) for r in 1:n)
        end
    end
    best = argmax(LM)
    a, b, c = Tuple(best)
    μ, σ, π = mus[a], sigma_grid[b], pi_grid[c]
    for (name, idx, g) in (("μ", a, mus), ("σ", b, sigma_grid), ("π", c, pi_grid))
        length(g) > 1 && idx in (1, length(g)) && name != "π" &&
            @warn "affinity_network: the estimate of $name ($(g[idx])) is on the edge of its grid; widen the grid"
    end

    slab = _normal_on_grid(grid, μ, σ)
    v0 = L0[:, a]
    v1 = Float64.(L * Float32.(slab))
    va = Float64.(L * Float32.(slab .* _above.(grid, μ)))
    p_slab = @. (1 - π) * v1 / (π * v0 + (1 - π) * v1)
    p_above = va ./ v1
    edge = [p_slab[r] > threshold ? (p_above[r] > 0.5 ? 1 : -1) : 0 for r in 1:n]

    vague = _normal_on_grid(grid, 0.0, prior_sd)
    med = Vector{Float64}(undef, n)
    ppos = Vector{Float64}(undef, n)
    post = similar(grid)
    for r in 1:n
        post .= view(L, r, :) .* vague
        post ./= sum(post)
        med[r] = grid[min(searchsortedfirst(cumsum(post), 0.5), length(grid))]
        ppos[r] = sum(post .* _above.(grid, 0.0))
    end

    pairs = (i = first.(ij), j = last.(ij), k = k, p_slab = p_slab, p_above = p_above, edge = edge,
             median = med, p_positive = ppos)
    return (μ = μ, σ = σ, π = π, pairs = pairs)
end
