# CooccurrenceRegression

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://EvoArt.github.io/CooccurrenceRegression.jl/dev/)
[![Build Status](https://github.com/EvoArt/CooccurrenceRegression.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/EvoArt/CooccurrenceRegression.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/EvoArt/CooccurrenceRegression.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/EvoArt/CooccurrenceRegression.jl)

Bayesian estimation of co-occurrence *affinity*, and regression of affinity on properties of
pairs of species such as trait or phylogenetic distance.

Affinity is the log odds ratio of Fisher's noncentral hypergeometric distribution: a measure of
how much more (or less) often two species are found together than expected from how common
each is ([Mainali et al. 2022](https://doi.org/10.1126/sciadv.abj9204)). This package

- estimates the affinity of pairs of species with a prior, giving finite estimates with
  credible intervals for every pair (`affinity_posterior`, `pairwise_affinity`), alongside the
  maximum likelihood estimate (`affinity_mle`);
- fits regression models in which the co-occurrence counts themselves are the response and
  the explanatory variables are pairwise quantities, with species effects to account for the
  non-independence of pairs that share a species (`cooccurrence_regression`).

The methods are described in [Bayesian estimation of co-occurrence affinity with dyadic regression](https://www.biorxiv.org/content/10.1101/2024.01.16.575941v1).

## Installation

```julia
using Pkg
Pkg.add("CooccurrenceRegression")
```

Julia 1.10 or later.

## Data

All functions take an `N × S` presence/absence matrix `Y` with **sites in rows and species in
columns**. Species found at none or at all of the sites carry no information about
co-occurrence and are ignored.

## Affinity of pairs of species

```julia
using CooccurrenceRegression

Y = rand(Bool, 30, 12)                      # 30 sites, 12 species

K, m, N = cooccurrence_counts(Y)            # co-occurrence counts, prevalences, number of sites

affinity_mle(K[2, 1], m[2], m[1], N)        # maximum likelihood, capped as in Mainali et al.
affinity_map(K[2, 1], m[2], m[1], N)        # maximum a posteriori; always finite
affinity_posterior(K[2, 1], m[2], m[1], N)  # (median, mean, lower, upper, pd)

res = pairwise_affinity(Y)                  # S × S matrices: median, lower, upper, pd
```

`pd` is the probability of direction: the posterior probability that the affinity has the
sign of its median. The posterior of a single affinity is one-dimensional and is integrated
numerically, so these functions are fast and involve no sampling.

## Regression

```julia
trait = randn(12)
X = standardise(trait_distance(trait))      # S × S matrix of pairwise distances

chn = cooccurrence_regression(X, Y)         # one explanatory variable
chn = cooccurrence_regression([X1, X2], Y)  # several
```

The model for species `i` and `j` is

```
k[i, j] ~ FNCH(m[i], m[j], N, α + λ[i] + λ[j] + β[1] * X1[i, j] + β[2] * X2[i, j] + …)
α ~ Normal(0, 4),   β[p] ~ Normal(0, 1),   λ[i] ~ Normal(0, 1)
```

and the prior standard deviations can be changed with the keywords `alpha_sd`, `beta_sd` and
`lambda_sd`. The defaults assume standardised explanatory variables.

Affinity is the default measure. With `metric=:jaccard` the linear predictor is instead the
logit of the Jaccard index, with a binomial likelihood for the co-occurrences among the sites
holding either species; unlike affinity, the Jaccard index depends on how common the species are.

To study relationships within groups (genera, guilds), pass a vector giving the group of
each species. By default each group has its own coefficients, drawn from a common
distribution; `pooled=true` fits a single set of coefficients to the within-group pairs.

```julia
g = rand(["a", "b", "c"], 12)
chn = cooccurrence_regression(X, Y, g)
chn = cooccurrence_regression(X, Y, g; pooled=true)
```

When sites are of several kinds whose differences should not count towards affinity (habitats,
reserves, treatments), give the type of each site with `strata`. Co-occurrences are then counted
within each type; the types share the coefficients and each has its own intercept and species
effects.

```julia
site_type = rand(["intact", "invaded"], 30)
chn = cooccurrence_regression(X, Y; strata=site_type)
```

## Sites that differ in richness

FNCH treats every site as equally available to every species. When sites differ in richness
(habitat quality, area, sampling effort, sequencing depth), every species is more likely to be
found at the richer sites, and most pairs then appear positively associated. With
`site_weights=true` the likelihood weights each site by its effect in a logistic model with
species and site effects, estimated for each pair with that pair left out:

```julia
res = pairwise_affinity(Y; site_weights=true)
chn = cooccurrence_regression(X, Y; site_weights=true)
```

Known site effects can be given instead, `site_weights = b`. To check an analysis, repeat it on
`swap_null(Y)`, a random matrix with the same row and column totals but no associations: it
should find few.

Conditioning on richness removes part of the signal if associations are themselves a cause of
differences in richness, so whether to use site weights is a modelling decision.

## Networks

With many pairs, deciding each pair on its own posterior finds many associations in data that
have none. `affinity_network` gives all pairs a spike-and-slab prior instead: with probability
`π` a pair has no association beyond a common value `μ`, otherwise its affinity is drawn from
`Normal(μ, σ)`, with `μ`, `σ` and `π` estimated from all pairs. An edge is a pair whose
posterior probability of an association exceeds `threshold` (0.95).

```julia
net = affinity_network(Y; site_weights=true)
net.μ, net.σ, net.π
net.pairs.edge                               # 1, -1 or 0 for each pair (net.pairs.i, net.pairs.j)
affinity_network(swap_null(Y)).pairs.edge    # should be (almost) all 0
```

## Sampling

Sampling uses NUTS from [Turing.jl](https://turinglang.org/) (load it with `using Turing` to
use its own functions), and the result is an [`MCMCChains.Chains`](https://turinglang.org/MCMCChains.jl/stable/) object,
so the usual summaries and diagnostics apply:

```julia
describe(chn)
quantile(vec(chn[Symbol("β[1]")]), [0.025, 0.5, 0.975])
```

See the docstring of `cooccurrence_regression` for all options, including the choice of
automatic differentiation backend (`adtype`).

## The likelihood

`fnch_logpdf(k, m_i, m_j, N, α)` is the log probability of `k` co-occurrences under Fisher's
noncentral hypergeometric distribution, written in terms of the log odds ratio `α`. It is
exact for extreme `α`, and its derivative with respect to `α` is available in closed form
(observed minus expected co-occurrences), with rules for ForwardDiff, Mooncake and
ChainRules. `LogOddsFNCH(m_i, m_j, N, α)` wraps it as a `Distributions.jl` distribution for
use in your own Turing models:

```julia
@model function my_model(k, m_i, m_j, N)
    α ~ Normal(0, 4)
    k ~ LogOddsFNCH(m_i, m_j, N, α)
end
```

## R and Python

Thin wrappers with the same functions are in `R/` and `python/`; Julia does the computation.

```r
remotes::install_github("EvoArt/CooccurrenceRegression.jl", subdir = "R")
```

```
pip install "git+https://github.com/EvoArt/CooccurrenceRegression.jl#subdirectory=python"
```

See the README in each folder.

## Examples

The analyses of the paper, with their data, are in `examples/`:

| Script | Data | Shows |
|---|---|---|
| `beetles.jl` (also `beetles.R`, `beetles.py`) | Dung beetles along an altitudinal gradient | Trait distances, an interaction, pairs within guilds (`pooled=true`) |
| `ants_local.jl` | Ants in two reserves, with and without an invader | Site types (`strata`) |
| `ants_global.jl` | The same species in the GABI regions | Several traits at once |
| `ants_phylogeny.jl` | GABI regions and the ant phylogeny | Genus level; within genera, pooled and hierarchical, with a sparse distance matrix |
| `gut_network.jl` | Human gut metagenomes, 1,040 adults | `affinity_network` with site weights; a randomised check |
| `cystic_fibrosis.jl` | Sputum microbiome, 62 patients | A data set too small for a network |
| `atmar_patterson.jl` | 131 published presence/absence matrices | Pairs whose maximum likelihood estimate is infinite |

Run them from the package folder with the examples environment:

```
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=examples examples/beetles.jl
```

## Citation

If you use this package please cite the paper above; see `CITATION.cff`.
