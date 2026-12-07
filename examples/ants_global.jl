# Trait dissimilarity and co-occurrence of ants at the global scale: the species of the Hong
# Kong trait data set (Wong et al. 2021) that are also in the Global Ant Biodiversity
# Informatics regions (Economo et al. 2018), 21 species in 415 regions.
#
# A region counts as a site if at least one of the 21 species occurs there.
#
#     julia --project=examples examples/ants_global.jl

using CooccurrenceRegression, DelimitedFiles, Random
Random.seed!(321)

occ = readdlm(joinpath(@__DIR__, "data", "ants_global.csv"), ',')   # species × regions
taxa = string.(occ[2:end, 1])                                          # "Genus.species"
Y = permutedims(occ[2:end, 2:end] .> 0)
Y = Y[vec(any(Y, dims=2)), :]

traits = readdlm(joinpath(@__DIR__, "data", "ant_trait.csv"), ',')
trait_names = string.(traits[1, 2:end])
key(name, sep) = join(split(name, sep)[1:2], ".")
trait_keys = key.(string.(traits[2:end, 1]), "_")
rows = [findfirst(==(key(t, ".")), trait_keys) for t in taxa]
T = Float64.(traits[2:end, 2:end][rows, :])

Xs = [standardise(trait_distance(T[:, p])) for p in axes(T, 2)]

chn = cooccurrence_regression(Xs, Y; drop_lambda=true)

println(size(Y, 1), " regions, ", size(Y, 2), " species")
println("β is in the order: ", join(trait_names, ", "))
display(chn)
