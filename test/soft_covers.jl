# Soft covers other than PowerMean: AbsLog, and the AbsLinear multistart and its
# start provenance.

# Reuse the committed 5×5 matrix libraries when already loaded.
if !isdefined(@__MODULE__, :symmetric_matrices)
    include("testmatrices.jl")
end

@testset "soft_symcover" begin
    # At the minimum, gradients should be near zero
    for A in ([2.0 1.0; 1.0 3.0], [4.0 2.0 1.0; 2.0 3.0 2.0; 1.0 2.0 5.0])
        # At the minimum, ∑_j (log a[k] + log a[j] - log|A[k,j]|) ≈ 0 for each k
        a, _ = soft_symcover(AbsLog{2}(), A)
        for k in axes(A, 1)
            residual = sum(abs(A[k,j]) != 0 ? log(a[k]) + log(a[j]) - log(abs(A[k,j])) : 0.0
                           for j in axes(A, 2))
            @test abs(residual) < 1e-10
        end
        # AbsLinear{2}: at the minimum, ∑_j (1 - r_{kj}) r_{kj} ≈ 0 for each k
        a, _ = soft_symcover(AbsLinear{2}(), A)
        for k in axes(A, 1)
            residual = sum((rj = abs(A[k,j])/(a[k]*a[j]); (1 - rj) * rj) for j in axes(A, 2))
            @test abs(residual) < 1e-10
        end
    end

    # Non-square rejected (default dispatch and all ρ)
    @test_throws "requires a square matrix" soft_symcover([1.0 2.0; 3.0 4.0; 5.0 6.0])
    for ρ in SOFT_PENALTIES
        @test_throws "requires a square matrix" soft_symcover(ρ, [1.0 2.0; 3.0 4.0; 5.0 6.0])
    end

    # The `AbsLog{2}` soft covers accept only the linear-solver keywords.
    @test_throws MethodError soft_symcover(AbsLog{2}(), [2.0 1.0; 1.0 2.0]; maxouter=3)
    @test_throws MethodError soft_cover(AbsLog{2}(), [2.0 1.0; 1.0 3.0]; linsolv=:dense)

    # Rank-1 is exact: A = [4 2; 2 1] = [2;1]*[2 1], so exact cover has all ratios = 1
    A = [4.0 2.0; 2.0 1.0]
    for ρ in SOFT_PENALTIES
        a, _ = soft_symcover(ρ, A)
        @test cover_objective(ρ, a, A) ≈ 0.0 atol=1e-8
    end

    # Diagonal-scaling covariance: soft_symcover(ρ, ·) co-varies with a diagonal rescaling of A.
    A = [2.0 1.0; 1.0 3.0]
    d = [2.0, 0.5]
    for ρ in SOFT_PENALTIES
        @test covaries(a -> first(soft_symcover(ρ, a)), A, d; rtol=1e-5)
    end

    # Lower objective than naive uniform scaling perturbations
    A = [4.0 2.0 1.0; 2.0 3.0 2.0; 1.0 2.0 5.0]
    for ρ in SOFT_PENALTIES
        a, _ = soft_symcover(ρ, A)
        E = cover_objective(ρ, a, A)
        for scale in [0.5, 0.9, 1.1, 2.0]
            @test E <= cover_objective(ρ, scale .* a, A) + 1e-8
        end
    end

    # `AbsLinear` remains continuous as an entry vanishes.
    γ = 0.5
    A_zero  = [γ 1.0; 1.0 0.0]
    A_small = [γ 1.0; 1.0 1e-10]
    for ρ in (AbsLinear{1}(), AbsLinear{2}())
        a_zero, _  = soft_symcover(ρ, A_zero)
        a_small, _ = soft_symcover(ρ, A_small)
        @test a_small ≈ a_zero atol=1e-5
    end

    # The leave-one-out basin selection is covariant away from its documented tie.
    for ρ in (AbsLinear{1}(), AbsLinear{2}())
        for (B, d) in ((A_small, [50.0, 0.02]),
                       ([3.0 7.6e-10; 7.6e-10 80.0], [35.0, 3400.0]))
            a0, _ = soft_symcover(ρ, B)
            as, _ = soft_symcover(ρ, B .* d .* d')
            @test as .* as' ≈ (d .* d') .* (a0 .* a0') rtol=1e-6
        end
    end

    # Default dispatch uses PowerMean{2}
    A = [2.0 1.0; 1.0 3.0]
    @test first(soft_symcover(A)) == first(soft_symcover(PowerMean{2}(), A))
end

@testset "soft_cover" begin
    softlin2(A; kwargs...) = soft_cover(AbsLinear{2}(), A; kwargs...)

    # Closed-form uniform-basin critical point for `Aε = [1 ε; ε 1]`.
    for ε in (0.5, 0.1, 1e-3)
        Aε = [1.0 ε; ε 1.0]
        target = (1 + ε^2) / (1 + ε)
        a, b = softlin2(Aε; starts=1)
        @test all(≈(target; atol=1e-8), a * b')
        # Multistart cannot be worse than the included single start.
        am, bm = softlin2(Aε)
        @test cover_objective(AbsLinear{2}(), am, bm, Aε) <=
              cover_objective(AbsLinear{2}(), a, b, Aε) + 1e-12
    end

    # Default dispatch uses PowerMean{2}
    A = [1.0 2.0 3.0; 6.0 5.0 4.0]
    @test scales(soft_cover(A)) == scales(soft_cover(PowerMean{2}(), A))

    # The returned objective never exceeds that of the geometric-mean start.
    for A in ([1.0 2.0 3.0; 6.0 5.0 4.0],
              [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0])
        a0, b0 = cover(A; maxiter=0)
        Einit = cover_objective(AbsLinear{2}(), a0, b0, A)
        a, b = softlin2(A)
        @test cover_objective(AbsLinear{2}(), a, b, A) <= Einit + 1e-12
    end

    # Scale-covariance of the product: independent row/column rescalings D_r*A*D_c leave
    # the product a*b' scaled by D_r * D_c.
    A = [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0]
    dr = [3.0, 0.5, 2.0, 0.25]
    dc = [4.0, 0.1, 1.5]
    @test covaries(softlin2, A, dr, dc; rtol=1e-8)
    @test covaries_objective(AbsLinear{2}(), softlin2, A, dr, dc; rtol=1e-12)

    # Zeros: an entirely-zero row/column gets scale 0; scattered zeros are handled.
    Az = [0.0 0.0 0.0; 1.0 2.0 3.0; 4.0 0.0 5.0]
    az, bz = softlin2(Az)
    @test az[1] == 0
    @test all(isfinite, az) && all(isfinite, bz)
    @test isfinite(cover_objective(AbsLinear{2}(), az, bz, Az))

    @testset "AbsLinear{1}" begin
        # A rank-1 matrix A = a*b' is exactly coverable, so the L1 objective is 0.
        A1 = [2.0, 0.5, 3.0] * [1.0, 4.0, 0.25, 2.0]'
        a, b = soft_cover(AbsLinear{1}(), A1)
        @test cover_objective(AbsLinear{1}(), a, b, A1) ≈ 0 atol=1e-6
        @test a isa Vector{Float64} && b isa Vector{Float64}

        # Determinism (the default rng is evaluated fresh per call).
        @test soft_cover(AbsLinear{1}(), A1)[1:2] == soft_cover(AbsLinear{1}(), A1)[1:2]

        # The returned objective never exceeds that of the geometric-mean start.
        for M in ([1.0 2.0 3.0; 6.0 5.0 4.0],
                  [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0])
            a0, b0 = cover(M; maxiter=0)
            Einit = cover_objective(AbsLinear{1}(), a0, b0, M)
            ar, br = soft_cover(AbsLinear{1}(), M; rng=StableRNG(0))
            @test cover_objective(AbsLinear{1}(), ar, br, M) <= Einit + 1e-8
        end

        # Scale-covariance of the product under independent row/column rescalings.
        Ac1 = [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0]
        dr = [3.0, 0.5, 2.0, 0.25]; dc = [4.0, 0.1, 1.5]
        @test covaries(A -> soft_cover(AbsLinear{1}(), A; rng=StableRNG(7)), Ac1, dr, dc; rtol=1e-8)

        # Zeros: an entirely-zero row gets scale 0; results stay finite.
        Az1 = [0.0 0.0 0.0; 1.0 2.0 3.0; 4.0 0.0 5.0]
        az, bz = soft_cover(AbsLinear{1}(), Az1)
        @test az[1] == 0
        @test all(isfinite, az) && all(isfinite, bz)
        @test isfinite(cover_objective(AbsLinear{1}(), az, bz, Az1))
    end
end

@testset "soft_cover AbsLog{1}" begin
    # The global minimum: no worse than the AbsLog{2} minimizer, nor than any
    # perturbation of the result.
    rng = StableRNG(5)
    for M in ([1.0 2.0 3.0; 6.0 5.0 4.0],
              [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0],
              [1.0 2.0 0.0 4.0; 0.0 5.0 6.0 1.0; 3.0 0.0 2.0 8.0])
        a0, b0 = soft_cover(AbsLog{2}(), M)
        a, b = soft_cover(AbsLog{1}(), M)
        E = cover_objective(AbsLog{1}(), a, b, M)
        @test E <= cover_objective(AbsLog{1}(), a0, b0, M) + 1e-12
        for _ in 1:20
            ap = a .* exp.(0.1 .* randn(rng, length(a)))
            bp = b .* exp.(0.1 .* randn(rng, length(b)))
            @test E <= cover_objective(AbsLog{1}(), ap, bp, M) + 1e-8
        end
        @test isbalanced(a, b, M)
        @test a isa Vector{Float64} && b isa Vector{Float64}
    end
    S = [4.0 1.0 0.0 2.0; 1.0 9.0 3.0 0.0; 0.0 3.0 1.0 5.0; 2.0 0.0 5.0 16.0]
    a, _ = soft_symcover(AbsLog{1}(), S)
    E = cover_objective(AbsLog{1}(), a, S)
    @test E <= cover_objective(AbsLog{1}(), first(soft_symcover(AbsLog{2}(), S)), S) + 1e-12
    for _ in 1:20
        @test E <= cover_objective(AbsLog{1}(), a .* exp.(0.1 .* randn(rng, 4)), S) + 1e-8
    end

    # The L1 minimizer of a path is a whole face; the AbsLog{2} tie-break picks one
    # point, and bipartite support is balanced like the other soft covers.
    @test first(soft_symcover(AbsLog{1}(), [0 4.0; 4.0 0])) ≈ [2.0, 2.0]

    # A rank-1 matrix is exactly coverable, so the L1 objective reaches 0 to within
    # the LP solver's feasibility tolerance.
    A1 = [2.0, 0.5, 3.0] * [1.0, 4.0, 0.25, 2.0]'
    a, b = soft_cover(AbsLog{1}(), A1)
    @test cover_objective(AbsLog{1}(), a, b, A1) ≈ 0 atol=1e-6

    # Deterministic, and scale-covariant in the product under row/column rescaling.
    @test soft_cover(AbsLog{1}(), A1)[1:2] == soft_cover(AbsLog{1}(), A1)[1:2]
    Ac = [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0]
    dr = [3.0, 0.5, 2.0, 0.25]; dc = [4.0, 0.1, 1.5]
    @test covaries(A -> soft_cover(AbsLog{1}(), A), Ac, dr, dc; rtol=1e-8)

    # An entirely-zero row keeps scale 0 and the rest stays finite.
    Az = [0.0 0.0 0.0; 1.0 2.0 3.0; 4.0 0.0 5.0]
    az, bz = soft_cover(AbsLog{1}(), Az)
    @test az[1] == 0
    @test all(isfinite, az) && all(isfinite, bz)

    # Free row and column factors need not match the symmetric solution.
    S = [4.0 1.0 2.0; 1.0 9.0 3.0; 2.0 3.0 16.0]
    S1 = (v = [2.0, 0.5, 3.0]; v * v')
    a, b = soft_cover(AbsLog{1}(), S1)
    s1, _ = soft_symcover(AbsLog{1}(), S1)
    @test a .* b' ≈ s1 .* s1' rtol=1e-8

    # The refiners do not depend on the start.
    a0, b0 = initialize_cover(Ac; strategy=:geomean, feasible=:none)
    ar, br = soft_cover!(AbsLog{1}(), 3 .* a0, b0, Ac)
    ae, be = soft_cover(AbsLog{1}(), Ac)
    @test ar .* br' ≈ ae .* be' rtol=1e-8
    s0 = initialize_symcover(S; strategy=:diagonal, feasible=:none)
    @test first(soft_symcover!(AbsLog{1}(), 2 .* s0, S)) ≈ first(soft_symcover(AbsLog{1}(), S)) rtol=1e-8
end

@testset "AbsLinear soft-cover multistart" begin
    A = [1.0 2.0 3.0; 6.0 5.0 4.0]
    As = [4.0 2.0 1.0; 2.0 3.0 2.0; 1.0 2.0 5.0]
    sc(A; kwargs...) = soft_cover(AbsLinear{2}(), A; kwargs...)
    ssc(A; kwargs...) = first(soft_symcover(AbsLinear{2}(), A; kwargs...))

    # A caller-supplied `rng` is threaded through: identical RNG state ⇒ identical result.
    @test sc(A; rng=StableRNG(7))[1:2] == sc(A; rng=StableRNG(7))[1:2]
    @test ssc(As; rng=StableRNG(7)) == ssc(As; rng=StableRNG(7))

    # `starts` and `σ` are accepted; `starts=1` is a plain single start.
    @test sc(A; starts=1, σ=1.5) isa Tuple
    @test ssc(As; starts=1, σ=1.5) isa Vector

    # `sigma` is an ASCII alias for `σ`; passing both is fine when they agree and an
    # error when they don't.
    @test sc(A; starts=1, sigma=1.5)[1:2] == sc(A; starts=1, σ=1.5)[1:2]
    @test ssc(As; starts=1, sigma=1.5) == ssc(As; starts=1, σ=1.5)
    @test sc(A; starts=1, σ=1.5, sigma=1.5)[1:2] == sc(A; starts=1, σ=1.5)[1:2]
    @test_throws "specify only one" sc(A; σ=1.5, sigma=2.0)
    @test_throws "specify only one" ssc(As; σ=1.5, sigma=2.0)

    # Best-of-eight cannot exceed the included single-start objective.
    for (_, M) in general_matrices[1:10:end]
        Mf = float.(M)
        a1, b1 = sc(Mf; starts=1)
        a8, b8 = sc(Mf; starts=8)
        @test cover_objective(AbsLinear{2}(), a8, b8, Mf) <=
              cover_objective(AbsLinear{2}(), a1, b1, Mf) + 1e-12
    end
    for (_, M) in symmetric_matrices
        Mf = float.(M)
        a1 = ssc(Mf; starts=1)
        a8 = ssc(Mf; starts=8)
        @test cover_objective(AbsLinear{2}(), a8, Mf) <=
              cover_objective(AbsLinear{2}(), a1, Mf) + 1e-12
    end

    # Scale-covariance of the returned product: every start co-varies with a rescaling
    # of A and the objective is scale-invariant, so the selected product co-varies too.
    Ac = [2.0 1.0 0.5; 0.1 4.0 3.0; 1.0 2.0 0.2; 5.0 0.3 1.0]
    dr = [3.0, 0.5, 2.0, 0.25]; dc = [4.0, 0.1, 1.5]
    @test covaries(sc, Ac, dr, dc; rtol=1e-7)
    d = [2.0, 0.5, 3.0]
    @test covaries(ssc, As, d; rtol=1e-7)

    # Objectives match across rescaled frames to roundoff.
    @test covaries_objective(AbsLinear{2}(), sc, Ac, dr, dc; rtol=1e-12)
    @test covaries_objective(AbsLinear{2}(), ssc, As, d; rtol=1e-12)

    # Stable RNGs make the fixed-corpus multistart comparison reproducible.
    rng = StableRNG(2024)
    imp_sym = 0; imp_gen = 0
    for k in 1:40
        S = exp.(5 .* randn(rng, 6, 6)); S = (S + S') / 2
        e1 = cover_objective(AbsLinear{2}(), ssc(S; starts=1, rng=StableRNG(k)), S)
        e8 = cover_objective(AbsLinear{2}(), ssc(S; starts=8, rng=StableRNG(k)), S)
        e8 < e1 - 1e-9 && (imp_sym += 1)
        G = exp.(5 .* randn(rng, 5, 7))
        g1a, g1b = sc(G; starts=1, rng=StableRNG(k)); g8a, g8b = sc(G; starts=8, rng=StableRNG(k))
        cover_objective(AbsLinear{2}(), g8a, g8b, G) <
            cover_objective(AbsLinear{2}(), g1a, g1b, G) - 1e-9 && (imp_gen += 1)
    end
    # Require improvement on a substantial fraction of the corpus.
    @test imp_sym >= 18
    @test imp_gen >= 19
end

@testset "feasible start and provenance" begin
    # The multistart statistics expose candidate labels and objectives.
    function provenance(A; rng=StableRNG(0))
        a, stats = soft_symcover(AbsLinear{2}(), A; rng)
        return a, stats.labels[stats.selected], stats.labels, stats.objectives
    end

    # The feasible start reaches the better basin for this matrix with zeros.
    Afe = Float64[0 11 18 0 12; 11 0 1 0 20; 18 1 0 3 18; 0 0 3 18 0; 12 20 18 0 17]
    a, winner, labels, objs = provenance(Afe)
    @test winner === :feasible
    # The winning basin is separated beyond descent tolerance.
    fi = findfirst(==(:feasible), labels)
    @test objs[fi] <= minimum(objs) * (1 + 1e-6)
    other_basin = minimum(o for o in objs if o > objs[fi] * (1 + 1e-6))
    @test objs[fi] < other_basin * (1 - 1e-3)

    # Selecting the `feasible` start preserves scale-covariance of the returned cover.
    d = [1.5, 0.3, 4.0, 0.7, 2.2]
    a_scaled, _ = soft_symcover(AbsLinear{2}(), Afe .* d .* d'; rng=StableRNG(0))
    @test a_scaled * a_scaled' ≈ (d .* d') .* (a * a') rtol=1e-7

    # Gate off: a fully dense matrix (no zeros) never offers the `feasible` start.
    _, _, dense_labels, _ = provenance(Float64[4 1 2; 1 5 3; 2 3 6])
    @test :feasible ∉ dense_labels

    # The asymmetric multistart exposes provenance the same way (no `feasible` start there).
    Ag = [1.0 2.0 3.0; 6.0 5.0 4.0]
    _, _, astats = soft_cover(AbsLinear{2}(), Ag; rng=StableRNG(0))
    @test astats.labels == [:boost, :hardcover, :rand1, :rand2]
    @test astats.selected == MatrixCovers._multistart_select(astats.objectives)
    @test :feasible ∉ astats.labels
end

@testset "multistart skips failed random starts" begin
    # Two deterministic starts, then two random ones; `refine!` fails on the labeled start.
    ESS = MatrixCovers.ExternalSolverStats
    builder(A, starts, σ, rng) = ([:s1, :s2, :rand1, :rand2], [[1.0], [2.0], [3.0], [0.5]], 2)
    objective(x, A) = x[1]
    function refine!(x, A, bad)
        x[1] == bad && throw(MatrixCovers.SolverFailure("refinement failed"))
        return ESS(:Ipopt, [:LOCALLY_SOLVED], [x[1]], [1], [0.0])
    end
    run(bad) = MatrixCovers._multistart_run(MatrixCovers.ExternalSolverStats, builder,
                                            (x, A) -> refine!(x, A, bad), objective,
                                            ones(1, 1), 4, 2.0, nothing)
    # A failed random start is excluded from the selection, even when its start is best.
    x, stats = @inferred run(0.5)
    @test x == [1.0]
    @test stats isa MatrixCovers.MultistartStats{ESS,Float64}
    @test stats.labels == [:s1, :s2, :rand1]
    @test stats.objectives == [1.0, 2.0, 3.0]
    @test [only(s.objective) for s in stats.stats] == [1.0, 2.0, 3.0]
    @test stats.selected == 1
    @test stats.failed == [:rand2]
    @test MatrixCovers.converged(stats)
    # Without failures, `failed` is empty.
    _, stats = run(NaN)
    @test stats.selected == 4 && isempty(stats.failed)
    # A failed deterministic start throws.
    @test_throws "refinement failed" run(2.0)
    # Errors other than `SolverFailure` propagate from random starts too.
    @test_throws DomainError MatrixCovers._multistart_run(ESS, builder,
        (x, A) -> x[1] == 0.5 ? throw(DomainError(x)) : refine!(x, A, NaN), objective,
        ones(1, 1), 4, 2.0, nothing)
end

@testset "converged cover covariance" begin
    rng = StableRNG(1)
    B = exp.(2 .* randn(rng, 40, 40)) .* randn(rng, 40, 40)
    dr = exp.(randn(rng, 40)); dc = exp.(randn(rng, 40))
    sc(A) = soft_cover(AbsLinear{2}(), A)

    @test covaries_objective(AbsLinear{2}(), sc, B, dr, dc; rtol=1e-12)
    @test covaries(sc, B, dr, dc; rtol=1e-8)

    # For symmetric `abs.(A)`, `(a, b)` and `(b, a)` have the same objective, and here
    # the best minimizer is not symmetric. The rescaled problem may select the other
    # member of the pair, so only the objective is covariant.
    A = (B + B') / 2
    @test covaries_objective(AbsLinear{2}(), sc, A, dr, dc; rtol=1e-12)
    a, b = sc(A)
    @test cover_objective(AbsLinear{2}(), a, b, A) <
          cover_objective(AbsLinear{2}(), first(soft_symcover(AbsLinear{2}(), A)), A) * (1 - 1e-6)
end

@testset "soft AbsLog{2} is the exact unconstrained minimum" begin
    # Direct log-space least squares supplies the oracle; compare gauge-invariant
    # objectives because `M` may be singular.
    function exact_sym(A)
        n = size(A, 1)
        S = [(i, j) for i in 1:n, j in 1:n if !iszero(A[i, j])]
        M = zeros(length(S), n)
        z = zeros(length(S))
        for (k, (i, j)) in enumerate(S)
            M[k, i] += 1
            M[k, j] += 1
            z[k] = log(abs(A[i, j]))
        end
        return exp.(pinv(M) * z)
    end
    function exact_asym(A)
        m, n = size(A)
        S = [(i, j) for i in 1:m, j in 1:n if !iszero(A[i, j])]
        M = zeros(length(S), m + n)
        z = zeros(length(S))
        for (k, (i, j)) in enumerate(S)
            M[k, i] = 1
            M[k, m+j] = 1
            z[k] = log(abs(A[i, j]))
        end
        x = pinv(M) * z
        return exp.(x[1:m]), exp.(x[m+1:end])
    end

    # A zero entry is what separates the exact minimum from the geometric mean; a
    # fully supported `A` cannot tell them apart.
    sym_zeros = [4.0 1.0 0.0 2.0; 1.0 9.0 3.0 0.0; 0.0 3.0 1.0 5.0; 2.0 0.0 5.0 16.0]
    asym_zeros = [1.0 2.0 0.0 4.0; 0.0 5.0 6.0 1.0; 3.0 0.0 2.0 8.0]
    rng = StableRNG(11)
    sym_dense = (M = rand(rng, 5, 5); (M + M') ./ 2)
    asym_dense = rand(rng, 4, 6)

    for A in (sym_zeros, sym_dense, float.(last(symmetric_matrices[1])))
        a, _ = soft_symcover(AbsLog{2}(), A)
        @test cover_objective(AbsLog{2}(), a, A) ≈ cover_objective(AbsLog{2}(), exact_sym(A), A) rtol=1e-8
        # Stationarity of the convex objective: ∂/∂α_k ∑ (α_i + α_j − log|A_ij|)² = 0.
        α = log.(a)
        g = [sum(2 * (α[i] + α[j] - log(abs(A[i, j]))) * ((i == k) + (j == k))
                 for i in axes(A, 1), j in axes(A, 2) if !iszero(A[i, j])) for k in axes(A, 1)]
        @test maximum(abs, g) < 1e-8 * max(1, maximum(abs, α))
    end
    for A in (asym_zeros, asym_dense, float.(last(general_matrices[1])))
        a, b = soft_cover(AbsLog{2}(), A)
        ae, be = exact_asym(A)
        @test cover_objective(AbsLog{2}(), a, b, A) ≈ cover_objective(AbsLog{2}(), ae, be, A) rtol=1e-8
        @test isbalanced(a, b, A)
    end

    # Sparse support distinguishes the exact minimum from the geometric mean.
    @test cover_objective(AbsLog{2}(), initialize_symcover(sym_dense; strategy=:diagonal, feasible=:none), sym_dense) ≈
          cover_objective(AbsLog{2}(), first(soft_symcover(AbsLog{2}(), sym_dense)), sym_dense) rtol=1e-8
    @test cover_objective(AbsLog{2}(), initialize_symcover(sym_zeros; strategy=:diagonal, feasible=:none), sym_zeros) >
          cover_objective(AbsLog{2}(), first(soft_symcover(AbsLog{2}(), sym_zeros)), sym_zeros) * (1 + 1e-6)

    # Convex with one minimizer, so a refiner cannot be steered by its start.
    for strategy in (:diagonal, :leaveout, :diagfeasible, :hardcover)
        a0 = initialize_symcover(sym_zeros; strategy, feasible=:none)
        @test first(soft_symcover!(AbsLog{2}(), a0, sym_zeros)) ≈ first(soft_symcover(AbsLog{2}(), sym_zeros))
    end
    a0, b0 = initialize_cover(asym_zeros; strategy=:geomean, feasible=:none)
    ar, br = soft_cover!(AbsLog{2}(), a0, b0, asym_zeros)
    @test (ar, br) == scales(soft_cover(AbsLog{2}(), asym_zeros))

    # A bipartite support graph makes the signless Laplacian singular; the balanced
    # representative is the one reported.
    @test first(soft_symcover(AbsLog{2}(), [0 1; 1 0])) ≈ [1.0, 1.0]

    # Complete bipartite support makes the system singular: the dense normal matrix
    # has a null vector, and the start of the `:lsqr` path is already the minimizer.
    # Every solver reports the balanced representative, the one `soft_cover` gives
    # for the off-diagonal block, and the rescaled matrix is covariant.
    rng = StableRNG(41)
    for T in (Float64, BigFloat), k in 2:6
        M = exp.(3 .* T.(randn(rng, k, k + 1)))
        B = [zeros(T, k, k) M; M' zeros(T, k + 1, k + 1)]
        ad = first(soft_symcover(AbsLog{2}(), B; linsolve=:dense))
        @test ad ≈ vcat(scales(soft_cover(AbsLog{2}(), M))...) rtol=1e-10
        for kwargs in ((;), (; fillbudget=0))    # both preconditioners
            @test first(soft_symcover(AbsLog{2}(), B; linsolve=:lsqr, kwargs...)) ≈ ad rtol=1e-10
        end
        @test first(soft_symcover(AbsLog{2}(), sparse(B))) ≈ ad rtol=1e-10
        d = exp.(2 .* T.(randn(rng, 2k + 1)))
        BD = d .* B .* d'
        for linsolve in (:dense, :lsqr)
            a = first(soft_symcover(AbsLog{2}(), B; linsolve))
            aD = first(soft_symcover(AbsLog{2}(), BD; linsolve))
            @test BD ./ (aD * aD') ≈ B ./ (a * a') rtol=1e-10
        end
    end

    # The `:lsqr` and dense paths solve the same problem.
    @test first(soft_symcover(AbsLog{2}(), sym_zeros; linsolve=:lsqr)) ≈
          first(soft_symcover(AbsLog{2}(), sym_zeros; linsolve=:dense)) rtol=1e-6

    # The soft cover is the hard worker's cold solve, so it reaches the Woodbury path
    # too: one sparse Cholesky in place of the dense factorization, same answer.
    rng = StableRNG(77)
    X = exp.(randn(rng, 40, 40))
    Adense = (X .+ X') ./ 2
    @test first(soft_symcover(AbsLog{2}(), Adense; linsolve=:woodbury)) ≈
          first(soft_symcover(AbsLog{2}(), Adense; linsolve=:dense)) rtol=1e-8
    @test MatrixCovers._soft_symcover_abslog2(Adense)[2].linsolve === :woodbury
    Y = exp.(randn(rng, 40, 30))
    aw, bw = soft_cover(AbsLog{2}(), Y; linsolve=:woodbury)
    ad, bd = soft_cover(AbsLog{2}(), Y; linsolve=:dense)
    @test aw .* bw' ≈ ad .* bd' rtol=1e-8
    @test MatrixCovers._soft_cover_abslog2(Y)[3].linsolve === :woodbury
end

@testset "sparse soft AbsLog{2} defaults to matrix-free LSQR" begin
    rng = StableRNG(19)
    S0 = sprand(rng, 60, 60, 0.1)
    Ssp = S0 + S0' + I     # supported diagonal keeps every component non-bipartite
    a, _ = soft_symcover(AbsLog{2}(), Ssp)
    @test a isa Vector{Float64}
    @test a == first(soft_symcover(AbsLog{2}(), Ssp; linsolve=:lsqr))
    @test a ≈ first(soft_symcover(AbsLog{2}(), Matrix(Ssp); linsolve=:dense)) rtol=1e-6
    U = Symmetric(sparse(triu(Ssp)))
    @test first(soft_symcover(AbsLog{2}(), U)) == first(soft_symcover(AbsLog{2}(), U; linsolve=:lsqr))
    # Asymmetric form; the cover products are gauge-free.
    G = sprand(rng, 50, 40, 0.12)
    ga, gb = soft_cover(AbsLog{2}(), G)
    @test (ga, gb) == scales(soft_cover(AbsLog{2}(), G; linsolve=:lsqr))
    gad, gbd = soft_cover(AbsLog{2}(), Matrix(G); linsolve=:dense)
    @test ga .* gb' ≈ gad .* gbd' rtol=1e-6
    a0 = copy(a)
    @test first(soft_symcover!(AbsLog{2}(), a0, Ssp)) == a
end

@testset "iterative soft AbsLog{2} is covariant to roundoff" begin
    # `fillbudget=0` selects the forest preconditioner, under which LSQR stops at
    # its tolerance after many iterations. Starting it from a covariant point makes
    # the iterates, and so the iteration count and result, covariant.
    rng = StableRNG(1)
    n = 100
    T = spdiagm(0 => exp.(4 .* randn(rng, n)), 1 => exp.(4 .* randn(rng, n - 1)),
                2 => exp.(4 .* randn(rng, n - 2)))
    S = T + T' - spdiagm(0 => diag(T))
    d = 2.0 .^ rand(rng, -30:30, n)
    a, stats = soft_symcover(AbsLog{2}(), S; fillbudget=0)
    aD, statsD = soft_symcover(AbsLog{2}(), d .* S .* d'; fillbudget=0)
    @test stats.precond === :forest
    @test stats.lsqriters > 2
    @test statsD.lsqriters == stats.lsqriters
    @test aD ≈ d .* a rtol=1e-12
end

@testset "iterative soft asymmetric AbsLog{2} is covariant to roundoff" begin
    # As above. From a zero start, rescaling changes the result of this problem
    # by about 1e-10.
    rng = StableRNG(1)
    m, n = 90, 100
    A = sprand(rng, m, n, 0.1, (r, k) -> exp.(4 .* randn(r, k))) +
        sparse(1:m, 1:m, exp.(4 .* randn(rng, m)), m, n)
    dr = 2.0 .^ rand(rng, -30:30, m)
    dc = 2.0 .^ rand(rng, -30:30, n)
    a, b, stats = soft_cover(AbsLog{2}(), A; fillbudget=0)
    aD, bD, statsD = soft_cover(AbsLog{2}(), dr .* A .* dc'; fillbudget=0)
    @test stats.precond === :forest
    @test stats.lsqriters > 2
    @test statsD.lsqriters == stats.lsqriters
    is, js, _ = findnz(A)
    @test maximum(abs, log.((aD[is] .* bD[js]) ./ (dr[is] .* a[is] .* b[js] .* dc[js]))) < 2e-11
end

@testset "soft_symcover!/soft_cover! refiners" begin
    Asym = [4.0 1.0 0.5; 1.0 3.0 1.0; 0.5 1.0 2.5]
    Agen = [1.0 2.0 0.5; 0.25 3.0 1.0]

    @testset "refining the multistart's own start reproduces it: $ρ" for ρ in SOFT_PENALTIES
        a = initialize_symcover(Asym; strategy=:diagonal, feasible=:none)
        soft_symcover!(ρ, a, Asym)
        @test cover_objective(ρ, a, Asym) ≈ cover_objective(ρ, first(soft_symcover(ρ, Asym)), Asym) rtol=1e-6
    end

    @testset "no-ρ form defaults to PowerMean{2}" begin
        a1, a2 = initialize_symcover(Asym; strategy=:diagonal, feasible=:none), initialize_symcover(Asym; strategy=:diagonal, feasible=:none)
        @test first(soft_symcover!(a1, Asym)) == first(soft_symcover!(PowerMean{2}(), a2, Asym))
        b1, c1 = initialize_cover(Agen; strategy=:geomean, feasible=:none)
        b2, c2 = initialize_cover(Agen; strategy=:geomean, feasible=:none)
        @test scales(soft_cover!(b1, c1, Agen)) == scales(soft_cover!(PowerMean{2}(), b2, c2, Agen))
    end

    # Convex refiners ignore the basin; nonconvex refiners do not.
    @testset "start-dependence" begin
        Abasins = [0.021778451276962405 1.5690256886348526
                   1.5690256886348526  0.20473123461805692]
        starts() = (initialize_symcover(Abasins; strategy=:diagonal, feasible=:none), ones(2))
        o(ρ, a) = cover_objective(ρ, a, Abasins)

        s1, s2 = starts()
        @test o(AbsLog{2}(), first(soft_symcover!(AbsLog{2}(), s1, Abasins))) ≈
              o(AbsLog{2}(), first(soft_symcover!(AbsLog{2}(), s2, Abasins)))

        s1, s2 = starts()
        @test !isapprox(o(AbsLinear{2}(), first(soft_symcover!(AbsLinear{2}(), s1, Abasins))),
                        o(AbsLinear{2}(), first(soft_symcover!(AbsLinear{2}(), s2, Abasins))); rtol=1e-6)
    end

    # Unlike symcover_min!, a soft refiner imposes no coverage constraint on its start.
    @testset "start need not cover A: $ρ" for ρ in SOFT_PENALTIES
        a = fill(0.01, 3)
        @test !iscover(a, Asym)
        @test first(soft_symcover!(ρ, a, Asym)) === a
        b, c = fill(0.01, 2), fill(0.01, 3)
        @test !iscover(b, c, Agen)
        @test soft_cover!(ρ, b, c, Agen)[1:2] === (b, c)
    end

    @testset "invalid starts throw, naming the function called" begin
        @test_throws "soft_symcover! requires a start with finite positive scale" soft_symcover!([1.0, -1.0, 1.0], Asym)
        @test_throws "soft_symcover! requires a start with finite positive scale" soft_symcover!([1.0, 0.0, 1.0], Asym)
        @test_throws "soft_symcover! requires a start with finite positive scale" soft_symcover!([1.0, Inf, 1.0], Asym)
        @test_throws "soft_symcover! requires a square matrix" soft_symcover!([1.0, 1.0], Agen)
        @test_throws DimensionMismatch soft_symcover!([1.0, 1.0], Asym)
        @test_throws "soft_cover! requires a start with finite positive scale" soft_cover!([1.0, -1.0], fill(1.0, 3), Agen)
        @test_throws "soft_cover! requires a start with finite positive scale" soft_cover!(fill(1.0, 2), [1.0, -1.0, 1.0], Agen)
        @test_throws DimensionMismatch soft_cover!(fill(1.0, 3), fill(1.0, 3), Agen)
    end

    # Scales on unsupported rows are inert and come back zero, matching every other
    # cover in the package.
    @testset "unsupported rows are zeroed: $ρ" for ρ in SOFT_PENALTIES
        Az = [1.0 0.0 2.0; 0.0 0.0 0.0; 2.0 0.0 3.0]
        a = initialize_symcover(Az; strategy=:diagonal, feasible=:none)
        @test first(soft_symcover!(ρ, a, Az))[2] == 0
    end

    @testset "asymmetric refiners pin the balance convention: $ρ" for ρ in SOFT_PENALTIES
        a, b = initialize_cover(Agen; strategy=:geomean, feasible=:none)
        a .*= 7           # move the gauge; the objective cannot see it
        b ./= 7
        soft_cover!(ρ, a, b, Agen)
        @test isbalanced(a, b, Agen)
    end

    @testset "offset axes propagate: $ρ" for ρ in SOFT_PENALTIES
        Ao = OffsetArray(Asym, -1:1, -1:1)
        ao = initialize_symcover(Ao; strategy=:diagonal, feasible=:none)
        soft_symcover!(ρ, ao, Ao)
        @test axes(ao, 1) == axes(Ao, 1)
        aref = initialize_symcover(Asym; strategy=:diagonal, feasible=:none)
        soft_symcover!(ρ, aref, Asym)
        @test collect(ao) ≈ aref rtol=1e-6
    end
end

# Matrix readable only through support hooks; `getindex` throws.
struct HookOnlyMatrix{T} <: AbstractMatrix{T}
    entries::Vector{Tuple{Int,Int,T}}   # `i <= j` only; the transpose is implied
    n::Int
end
Base.size(M::HookOnlyMatrix) = (M.n, M.n)
Base.getindex(::HookOnlyMatrix, ::Int, ::Int) =
    error("HookOnlyMatrix must be read through foreach_support")
function MatrixCovers.foreach_support_sym(f, M::HookOnlyMatrix)
    for (i, j, v) in M.entries
        iszero(v) || f(i, j, abs(v))
    end
    return nothing
end
function MatrixCovers.foreach_support(f, M::HookOnlyMatrix)
    for (i, j, v) in M.entries
        iszero(v) && continue
        f(i, j, abs(v))
        i == j || f(j, i, abs(v))
    end
    return nothing
end
# One stored orientation makes magnitude symmetry structural.
MatrixCovers.require_abs_symmetric(::HookOnlyMatrix, fname) = nothing

# Exercise support-only traversal through public initialization paths.
@testset "the cover entry points read through the support hook" begin
    entries = [(1, 1, 2.0), (1, 3, 1.5), (2, 2, 3.0), (2, 4, 0.5), (3, 4, 4.0), (4, 4, 1.0)]
    M = HookOnlyMatrix(entries, 4)
    dense = zeros(4, 4)
    for (i, j, v) in entries
        dense[i, j] = dense[j, i] = v
    end

    # `:diagfeasible` runs `init_feasible_diag!` and `boost_feasible_seq!`;
    # `:leaveout` runs `_leaveout_logmean_init!`.
    for strategy in (:diagonal, :hardcover, :leaveout, :diagfeasible)
        for feasible in (:none, :boost, :inflate)
            @test initialize_symcover(M; strategy, feasible) ≈
                  initialize_symcover(dense; strategy, feasible) rtol=1e-10
        end
    end

    @test first(soft_symcover(PowerMean{2}(), M)) ≈ first(soft_symcover(PowerMean{2}(), dense)) rtol=1e-12
    for ρ in (AbsLinear{1}(), AbsLinear{2}(), AbsLog{1}(), AbsLog{2}())
        @test symcover(ρ, M) ≈ symcover(ρ, dense) rtol=1e-10
        @test first(soft_symcover(ρ, M)) ≈ first(soft_symcover(ρ, dense)) rtol=1e-6
        @test iscover(symcover(ρ, M), dense; rtol=8eps())
        @test cover_objective(ρ, symcover(ρ, M), M) ≈
              cover_objective(ρ, symcover(ρ, dense), dense) rtol=1e-10
    end

    for ρ in (AbsLinear{1}(), AbsLinear{2}(), AbsLog{1}(), AbsLog{2}())
        ah, bh = cover(ρ, M)
        ad, bd = cover(ρ, dense)
        @test ah ≈ ad rtol=1e-10
        @test bh ≈ bd rtol=1e-10
        @test iscover(ah, bh, dense; rtol=8eps())
    end
end
