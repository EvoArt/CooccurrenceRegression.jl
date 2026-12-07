# Co-occurrence network of the human gut microbiome in 1,040 healthy adults (LifeLines-DEEP,
# Zhernakova et al. 2016; MetaPhlAn3 species profiles from curatedMetagenomicData, Pasolli
# et al. 2017). The 224 species found in 5–95% of samples; a species is present in a sample if
# its relative abundance is above zero.
#
# Samples differ greatly in richness, so the likelihood is the site-weighted one. A randomised
# matrix with the same prevalences and sample richness shows what the method finds when there
# are no associations. Takes a few minutes and about 1 GB.
#
#     julia --project=examples examples/gut_network.jl

using CooccurrenceRegression, DelimitedFiles, Random

Y, header = readdlm(joinpath(@__DIR__, "data", "gut_lifelines.csv"), ',', Int; header=true)
Y = Y .> 0
species = vec(string.(header))

net = affinity_network(Y; site_weights=true)
p = net.pairs
println("μ = $(net.μ), σ = $(net.σ), π = $(net.π)")
println("edges: ", count(==(1), p.edge), " positive, ", count(==(-1), p.edge), " negative, of ", length(p.edge), " pairs")

# some of the strongest may be one organism under two names: the rarer is (almost) never alone
top = sortperm(p.median .* (p.edge .!= 0); rev=true)[1:10]
println("\nstrongest positive edges (posterior median affinity):")
for r in top
    println("  ", species[p.i[r]], " – ", species[p.j[r]], "  ", p.median[r])
end

null = affinity_network(swap_null(Y; rng=MersenneTwister(1)); site_weights=true)
println("\nrandomised matrix: ", count(!=(0), null.pairs.edge), " edges")
