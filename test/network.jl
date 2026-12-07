# no associations: species and site effects only; with `pairs`, species 2q copies species
# 2q - 1 except at a few sites
function simulate_network(rng, N, S, site_sd; pairs=0, flip=0.1)
    b = site_sd .* randn(rng, N)
    a = -0.5 .+ randn(rng, S)
    Y = [rand(rng) < 1 / (1 + exp(-(a[j] + b[n]))) for n in 1:N, j in 1:S]
    for q in 1:pairs
        Y[:, 2q] .= Y[:, 2q-1] .⊻ (rand(rng, N) .< flip)
    end
    return Y
end

@testset "affinity network" begin
    rng = Random.MersenneTwister(21)

    Y = simulate_network(rng, 300, 14, 0.0; pairs=3)
    net = affinity_network(Y; site_weights=false)
    p = net.pairs
    @test length(p.i) == 14 * 13 ÷ 2
    @test all(p.i .> p.j)
    planted = [(2q, 2q - 1) for q in 1:3]
    for (i, j) in planted
        r = findfirst(t -> (p.i[t], p.j[t]) == (i, j), eachindex(p.i))
        @test p.edge[r] == 1
    end
    @test count(!=(0), p.edge) <= 3 + 2
    @test all(0 .<= p.p_slab .<= 1) && all(0 .<= p.p_above .<= 1)

    # the vague-prior summaries are the posterior of each pair, to the grid's resolution
    K, m, N = cooccurrence_counts(Y)
    for t in (1, 20, 50)
        post = affinity_posterior(K[p.i[t], p.j[t]], m[p.i[t]], m[p.j[t]], N; prior_sd=4.0)
        @test p.median[t] ≈ post.median atol = 0.11
        @test p.p_positive[t] ≈ post.p_positive atol = 0.02
    end

    # richness differences between sites: site weights remove the spurious edges
    Y = simulate_network(rng, 300, 14, 1.5)
    @test count(!=(0), affinity_network(Y; site_weights=true).pairs.edge) <= 2
    @test count(!=(0), affinity_network(swap_null(Y; rng)).pairs.edge) <= 2

    @test_throws ArgumentError affinity_network(Y; threshold=1.0)
    @test_throws ArgumentError affinity_network(falses(10, 4); site_weights=false)
end
