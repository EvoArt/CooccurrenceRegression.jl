# Pairs at the boundary of their range in real data. The Atmar & Patterson (1995) collection
# of presence/absence matrices, restricted as in Ulrich et al. (2023) to the 131 matrices with
# more than 5 species, more than 5 sites and fewer than 500 cells: one row per pair of species
# (matrix, N sites, prevalences m_i and m_j, co-occurrence count k).
#
# The maximum likelihood estimate of affinity is infinite whenever k is at either end of its
# range; the posterior under a Normal(0, 3) prior is finite for every informative pair.
#
#     julia --project=examples examples/atmar_patterson.jl

using CooccurrenceRegression, DelimitedFiles, Statistics

d = readdlm(joinpath(@__DIR__, "data", "atmar_patterson_pairs.csv"), ',', Int; skipstart=1)
N, mi, mj, k = d[:, 3], d[:, 4], d[:, 5], d[:, 6]
lo, hi = max.(0, mi .+ mj .- N), min.(mi, mj)
fixed = lo .== hi                        # a species at every site: k carries no information
upper = (k .== hi) .& .!fixed            # nested: MLE = +∞
lower = (k .== lo) .& .!fixed            # MLE = -∞
n = length(k)
pc(x) = string(count(x), " (", round(100count(x) / count(.!fixed), digits=1), "%)")
println(n, " pairs from ", length(unique(d[:, 1])), " matrices; ", count(fixed), " uninformative")
println("MLE +∞: ", pc(upper), "   MLE -∞: ", pc(lower), "   finite: ", pc(.!(fixed .| upper .| lower)))

ok = findall(.!fixed)
cache = Dict{NTuple{4,Int},Any}()
t = @elapsed post = [get!(() -> affinity_posterior(k[q], mi[q], mj[q], N[q]; prior_sd=3.0), cache, (k[q], mi[q], mj[q], N[q])) for q in ok]
med = [p.median for p in post]
lw = [p.lower for p in post]
println("posterior for ", length(ok), " pairs in ", round(t, digits=1), " s; all finite: ", all(isfinite, med) && all(isfinite, lw))

u = upper[ok]
capped = log.(2 .* N[ok] .^ 2)           # the capped MLE of nested pairs
println("nested pairs: correlation of posterior median with log(2N²) ", round(cor(med[u], capped[u]), digits=2),
        ", with sites the commoner species is absent from ", round(cor(med[u], (N .- max.(mi, mj))[ok][u]), digits=2))
println("nested pairs whose 95% interval excludes 0: ", count(lw[u] .> 0), " of ", count(u))
