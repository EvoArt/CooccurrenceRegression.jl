@testset "sandwich adjustment" begin
    rng = Random.MersenneTwister(11)
    S, N = 8, 40
    Y = rand(rng, N, S) .< 0.4
    Y[:, 8] .= false                                  # a species with no informative pairs
    X = standardise(trait_distance(randn(rng, S)))
    X2 = standardise(trait_distance(randn(rng, S)))
    X_3D = CooccurrenceRegression._stack([X, X2], S)
    K, m, n = cooccurrence_counts(Y)

    # closed-form composite score matches automatic differentiation of the composite likelihood
    for (metric, lik) in ((:affinity, fnch_logpdf), (:jaccard, jaccard_logpdf))
        lg = CooccurrenceRegression._likelihood_gradient(metric)
        θ = randn(rng, 3 + S) ./ 2
        f(θ) = CooccurrenceRegression.sub_regression(X_3D, K, S, n, m, 2, θ[2:3], θ[4:end], θ[1], lik)
        @test CooccurrenceRegression._composite_score(X_3D, K, m, n, θ[1], θ[2:3], θ[4:end], lg) ≈
              ForwardDiff.gradient(f, θ) rtol = 1e-8
    end

    chn = cooccurrence_regression([X, X2], Y, 300; n_adapts=100)
    adj = sandwich_adjust(chn, [X, X2], Y; B=200, rng=Random.Xoshiro(1))
    @test names(adj) == names(chn)
    @test size(adj) == size(chn)
    @test adj[:lp] == chn[:lp]
    pn = [Symbol("α"); Symbol("β[1]"); Symbol("β[2]"); [Symbol("λ[$i]") for i in 1:S]]
    D0 = Array(chn[pn])
    D1 = Array(adj[pn])
    @test vec(mean(D1; dims=1)) ≈ vec(mean(D0; dims=1))
    # the adjusted covariance is Σ (J + H₀) Σ, with J from the same resamples
    Σ = cov(D0)
    J = CooccurrenceRegression._score_variance(Random.Xoshiro(1), X_3D, Y, vec(mean(D0; dims=1)), 2,
                                               fnch_logpdf_and_gradient, 200)
    H₀ = Diagonal([1 / 16; 1.0; 1.0; ones(S)])
    @test cov(D1) ≈ Σ * (J + H₀) * Σ rtol = 1e-6
    # species 8 has no data: its score is zero and its spread stays near the prior
    @test all(iszero, J[end, :])

    # through the keyword
    c = cooccurrence_regression(X, Y, 100; sandwich=true, sandwich_B=100, drop_lambda=true)
    @test sort(string.(names(c, :parameters))) == ["α", "β[1]"]
    @test_throws ArgumentError cooccurrence_regression(X, Y, 10; sandwich=true, strata=repeat([1, 2], N ÷ 2))
    @test_throws ArgumentError sandwich_adjust(CooccurrenceRegression._drop_lambda(chn), [X, X2], Y)
    @test_throws ArgumentError sandwich_adjust(chn[1:5, :, :], [X, X2], Y)
end
