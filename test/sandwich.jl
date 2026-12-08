@testset "sandwich adjustment" begin
    CR = CooccurrenceRegression
    rng = Random.MersenneTwister(11)
    S, N, n_X = 8, 40, 2
    Y = rand(rng, N, S) .< 0.4
    Y[:, 8] .= false                                  # a species with no informative pairs
    X = standardise(trait_distance(randn(rng, S)))
    X2 = standardise(trait_distance(randn(rng, S)))
    Xs = [X, X2]
    strata = repeat(["a", "b"], N ÷ 2)
    g = repeat([1, 2], inner=S ÷ 2)
    P = Int.(Y)
    sds = (4.0, 1.0, 1.0)

    # composite log likelihood of each design, θ in the design's order
    X3 = CR._stack(Xs, S)
    function ll_basic(θ, lik)
        K, m, n = cooccurrence_counts(Y)
        CR.sub_regression(X3, K, S, n, m, n_X, θ[2:3], θ[4:end], θ[1], lik)
    end
    function ll_strata(θ, lik)
        sum(1:2) do l
            K, m, n = cooccurrence_counts(Y[strata .== ["a", "b"][l], :])
            CR.sub_regression(X3, K, S, n, m, n_X, θ[3:4], θ[4+(l-1)*S+1:4+l*S], θ[l], lik)
        end
    end
    function ll_pooled(θ, lik)
        sum(1:2) do q
            inds = findall(==(q), g)
            K, m, n = cooccurrence_counts(Y[:, inds]; occupied_only=true)
            CR.sub_regression(CR._stack([Z[inds, inds] for Z in Xs], length(inds)), K, length(inds), n, m, n_X,
                              θ[2:3], θ[3 .+ inds], θ[1], lik)
        end
    end
    designs = [(CR._design_basic(Xs, Y, sds...), ll_basic),
               (CR._design_strata(Xs, Y, strata, sds...), ll_strata),
               (CR._design_pooled(Xs, Y, g, true, sds...), ll_pooled)]
    for (metric, lik) in ((:affinity, fnch_logpdf), (:jaccard, jaccard_logpdf)), (d, ll) in designs
        lg = CR._likelihood_gradient(metric)
        θ = randn(rng, CR._nparams(d)) ./ 2
        s = CR._score(d, P, d.classes, θ, lg)
        @test s ≈ ForwardDiff.gradient(t -> ll(t, lik), θ) rtol = 1e-8
        # precision: minus the derivative of the score, plus the prior precision
        h = 1e-5
        Hfd = reduce(hcat, [(CR._score(d, P, d.classes, θ .- h .* (1:length(θ) .== c), lg) .-
                             CR._score(d, P, d.classes, θ .+ h .* (1:length(θ) .== c), lg)) ./ 2h for c in eachindex(θ)])
        A = Matrix(CR._precision(d, P, d.classes, θ, lg))
        @test A ≈ Hfd + Diagonal(1 ./ d.prior_sd .^ 2) rtol = 1e-4 atol = 1e-6
        @test A ≈ A'
    end

    # the adjusted coefficients have the target covariance; means and λ are unchanged
    chn = cooccurrence_regression(Xs, Y, 300; n_adapts=100)
    adj = sandwich_adjust(chn, Xs, Y; B=200, rng=Random.Xoshiro(1))
    @test names(adj) == names(chn)
    @test adj[:lp] == chn[:lp]
    λn = [Symbol("λ[$i]") for i in 1:S]
    @test Array(adj[λn]) == Array(chn[λn])
    pn = [Symbol("α"), Symbol("β[1]"), Symbol("β[2]")]
    @test vec(mean(Array(adj[pn]); dims=1)) ≈ vec(mean(Array(chn[pn]); dims=1))
    d = CR._design_basic(Xs, Y, sds...)
    θ̄ = vec(mean(Array(chn[d.names]); dims=1))
    W = Matrix(CR._precision(d, P, d.classes, θ̄, fnch_logpdf_and_gradient)) \ Matrix(1.0I, CR._nparams(d), 3)
    r = Random.Xoshiro(1)
    u = reduce(hcat, [W' * CR._score(d, P, CR._resample(r, d.classes), θ̄, fnch_logpdf_and_gradient) for _ in 1:200])
    V = cov(u; dims=2) + W' * Diagonal(1 ./ d.prior_sd .^ 2) * W
    @test cov(Array(adj[pn[2:3]])) ≈ V[2:3, 2:3] rtol = 1e-6
    @test var(vec(adj[:α])) ≈ V[1, 1] rtol = 1e-6

    # through the keyword, for each supported model
    c = cooccurrence_regression(X, Y, 100; sandwich=true, sandwich_B=50, drop_lambda=true)
    @test sort(string.(names(c, :parameters))) == ["α", "β[1]"]
    c = cooccurrence_regression(X, Y, 100; strata, sandwich=true, sandwich_B=50)
    @test all(isfinite, c[Symbol("β[1]")])
    c = cooccurrence_regression(X, Y, g, 100; pooled=true, group_range=true, sandwich=true, sandwich_B=50)
    @test all(isfinite, c[Symbol("β[1]")])
    @test_throws ArgumentError cooccurrence_regression(X, Y, g, 10; sandwich=true)
    @test_throws ArgumentError cooccurrence_regression(X, Y, 10; sandwich=true, site_weights=true)
    @test_throws ArgumentError sandwich_adjust(CR._drop_lambda(chn), Xs, Y)
    hier = cooccurrence_regression(X, Y, g, 50)
    @test_throws ArgumentError sandwich_adjust(hier, X, Y, g)
end
