# Co-occurrence of bacterial genera in sputum from 62 adults with cystic fibrosis (16S rRNA
# amplicons; one sample per patient). With few samples and many genera, deciding each pair on
# its own posterior finds many associations; the network model finds none it can tell apart
# from a randomised matrix.
#
#     julia --project=examples examples/cystic_fibrosis.jl

using CooccurrenceRegression, DelimitedFiles, Random

d = readdlm(joinpath(@__DIR__, "data", "cystic_fibrosis_genera.csv"), ','; header=true)[1]
Y = map(x -> x === true || x == "true", d[:, 3:end])

res = pairwise_affinity(Y; prior_sd=4.0)
ppos = filter(!isnan, [res.p_positive[i, j] for j in axes(Y, 2) for i in j+1:size(Y, 2)])
println(size(Y, 1), " samples, ", size(Y, 2), " genera, ", length(ppos), " informative pairs")
println("pairs with P(α > 0) above 0.975 or below 0.025: ", count(>(0.975), ppos), " / ", count(<(0.025), ppos))

for (name, Z) in ("data" => Y, "randomised" => swap_null(Y; rng=MersenneTwister(1)))
    net = affinity_network(Z; site_weights=true)
    println(rpad(name, 11), "μ = $(net.μ), σ = $(net.σ), π = $(net.π), edges: ", count(!=(0), net.pairs.edge))
end
