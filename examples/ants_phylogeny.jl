# Phylogenetic distance and co-occurrence of ants in the GABI regions (Economo et al. 2018):
# among genera, and among species within genera with one coefficient for all genera (pooled)
# or one per genus drawn from a common distribution (hierarchical). Distances are from the
# maximum clade credibility tree, standardised over all pairs of genera or within each genus.
#
# The species-level data are 20 genera of 10 to 60 species, to keep the example small. Within-genus
# distances are given pair by pair and assembled into one sparse matrix, which is how the full
# data set (about 14,000 species) is fitted.
#
#     julia --project=examples examples/ants_phylogeny.jl

using CooccurrenceRegression, DelimitedFiles, Random, SparseArrays
Random.seed!(321)
dir = joinpath(@__DIR__, "data", "ants_phylogeny")
settings = (n_adapts=200, delta=0.85, drop_lambda=true)

# genus level
G, genera = readdlm(joinpath(dir, "ants_genus_presence.csv"), ',', Int; header=true)
D = readdlm(joinpath(dir, "ants_genus_distance.csv"), ',', Float64; header=true)[1]
genus_chn = cooccurrence_regression(standardise(D), G .> 0; settings...)

# species level
Y, species = readdlm(joinpath(dir, "ants_species_presence.csv"), ',', Int; header=true)
species = vec(string.(species))
genus = first.(split.(species, "."))
idx = Dict(s => n for (n, s) in enumerate(species))
p = readdlm(joinpath(dir, "ants_species_distance.csv"), ','; header=true)[1]
i, j = [idx[s] for s in p[:, 1]], [idx[s] for s in p[:, 2]]
raw = sparse([i; j], [j; i], Float64.([p[:, 3]; p[:, 3]]), length(species), length(species))

# standardise within each genus
blocks = map(unique(genus)) do g
    inds = findall(==(g), genus)
    standardise(Matrix(raw[inds, inds]))
end
X = blockdiag(sparse.(blocks)...)              # species are ordered by genus in the file

pooled_chn = cooccurrence_regression(X, Y .> 0, genus; pooled=true, settings...)
hier_chn = cooccurrence_regression(X, Y .> 0, genus; settings...)

println(size(G, 2), " genera at genus level; ", length(unique(genus)), " genera and ", length(species), " species at species level")
for (name, chn) in ("Genus level" => genus_chn, "Species, pooled" => pooled_chn, "Species, hierarchical (βμ is the mean slope)" => hier_chn)
    println("\n", name)
    display(summarystats(chn))
end
