# The *_min family: native AbsLog{2} minimal-cover solvers and their edge cases.

# Reuse the committed 5×5 matrix libraries when already loaded.
if !isdefined(@__MODULE__, :symmetric_matrices)
    include("testmatrices.jl")
end

@testset "symcover_min native AbsLog{2}" begin
    # Non-square rejected.
    @test_throws "symcover_min requires a square matrix" symcover_min(AbsLog{2}(), [1.0 2.0; 3.0 4.0; 5.0 6.0])

    # Match HiGHS across the symmetric corpus.
    for (_, A) in symmetric_matrices
        Af = Float64.(A)
        a, _ = symcover_min(AbsLog{2}(), Af)
        aj = MatrixCovers.symcover_min_jump(AbsLog{2}(), Af)
        @test iscover(a, Af; atol=1e-8)
        oj = cover_objective(AbsLog{2}(), aj, Af)
        o  = cover_objective(AbsLog{2}(), a, Af)
        @test o <= oj * (1 + 1e-6) + 1e-10
    end

    # Scale-covariance: for a positive diagonal D, the optimal cover of D*A*D
    # is D times the optimal cover of A (up to the a·aᵀ gauge), so the product
    # a[i]*a[j] covaries as d[i]*d[j].
    rng = StableRNG(1234)
    for (_, A) in symmetric_matrices[1:30]
        Af = Float64.(A); n = size(Af, 1)
        d = exp.(2 .* randn(rng, n))
        @test covaries(A -> first(symcover_min(AbsLog{2}(), A)), Af, d; rtol=1e-6)
    end

    # Edge cases.
    @test first(symcover_min(AbsLog{2}(), reshape([4.0], 1, 1))) ≈ [2.0]           # n = 1
    # [0 1; 1 0]: a₁a₂ = 1 is the (gauge-invariant) optimum, objective 0.
    a, _ = symcover_min(AbsLog{2}(), [0.0 1.0; 1.0 0.0])
    @test a[1] * a[2] ≈ 1.0
    @test cover_objective(AbsLog{2}(), a, [0.0 1.0; 1.0 0.0]) < 1e-12
    # Scattered zeros with an exact rank-1 cover.
    A = [0 0 1; 0 0 2; 1 2 1]
    a, _ = symcover_min(AbsLog{2}(), A)
    @test a ≈ [1, 2, 1]
    @test abs(cover_objective(AbsLog{2}(), a, A)) < 1e-8
    # θ and maxouter keywords are accepted.
    @test first(symcover_min(AbsLog{2}(), [2.0 1.0; 1.0 3.0]; θ=1e3, maxouter=16)) isa Vector
end

@testset "symcover_min active-set finish on dense supports" begin
    # Three multiplier updates leave the KKT residual near 0.2, so the result
    # rests on the active-set finish. The symmetric minimizer is also the
    # minimizer of the asymmetric problem on the same matrix, which the
    # asymmetric active-set finish solves exactly. (A multiplier iteration that
    # converges on its own pins the products only to about `sqrt(eps)`.)
    rng = StableRNG(3)
    L = randn(rng, 200, 200)
    A = exp.((L .+ L') ./ 2)
    ga, gb, gs = MatrixCovers._cover_min_abslog2(A; maxouter=3)
    @test gs.polish.certified
    oref = cover_objective(AbsLog{2}(), ga, gb, A)
    for linsolve in (:woodbury, :dense, :lsqr)
        a, s = MatrixCovers._symcover_min_abslog2(A; linsolve, maxouter=3)
        @test s.linsolve === linsolve
        @test s.kkt[end] > 0.1
        @test s.converged && s.polish.certified
        @test iscover(a, A)
        @test a .* a' ≈ ga .* gb' rtol=1e-12
        @test cover_objective(AbsLog{2}(), a, A) ≈ oref rtol=1e-12
    end

    # Covariance of the finished solve under diagonal rescaling.
    cfn = M -> MatrixCovers._symcover_min_abslog2(M; maxouter=3)[1]
    d = exp.(randn(rng, 200))
    @test covaries(cfn, A, d; rtol=1e-6)
    @test covaries_objective(AbsLog{2}(), cfn, A, d; rtol=1e-10)

    # Offset axes carry through the finish.
    Ao = OffsetArray(A, -5, -5)
    ao, _ = symcover_min(AbsLog{2}(), Ao; maxouter=3)
    @test axes(ao, 1) == axes(Ao, 1)
    @test collect(ao) ≈ first(symcover_min(AbsLog{2}(), A; maxouter=3)) rtol=1e-12

    # Without the finish, the stalled iteration warns; an uncertified finish
    # says so. Any residual above the tolerance warns.
    @test_logs (:warn, r"Increase `maxouter` or `θ`") MatrixCovers._symcover_min_abslog2(A; maxouter=3, polish=false)
    stats = (; converged=false, kkt=[1e-12], tol=1e-13, nouter=32, polished=false, polish=(; certified=false, nsteps=0))
    @test_logs (:warn, r"Increase `maxouter` or `θ`") MatrixCovers._warn_unconverged(:symcover_min, stats, 32)
    stats = merge(stats, (; polished=true, polish=(; certified=false, nsteps=5)))
    @test_logs (:warn, r"active-set finish .* did not certify") MatrixCovers._warn_unconverged(:symcover_min, stats, 32)
    # A certified finish reports a KKT check that meets its tolerances, and the
    # accessors describe it.
    _, s = @test_logs symcover_min(AbsLog{2}(), A; maxouter=3)
    @test s isa MatrixCovers.AugmentedLagrangianStats{Float64}
    @test MatrixCovers.converged(s) && s.polish.certified
    @test MatrixCovers.residual(s) == s.polish.primal <= MatrixCovers.tolerance(s) == s.polish.ptol
    @test s.polish.dual <= s.polish.dtol
    @test MatrixCovers.iterations(s) == s.nouter <= 3
    # A looser tolerance ends the multiplier iteration sooner, without the finish.
    _, s = symcover_min(AbsLog{2}(), A; tol=1e-4)
    @test MatrixCovers.converged(s) && s.polish === nothing
    @test MatrixCovers.tolerance(s) == 1e-4 && MatrixCovers.residual(s) == last(s.kkt) <= 1e-4
    @test_throws "tol must be finite and nonnegative" symcover_min(AbsLog{2}(), A; tol=-1.0)
    # With no outer iteration nothing is checked, so the result is not
    # reported as converged, and there is no warning.
    _, s0 = @test_logs symcover_min(AbsLog{2}(), A; maxouter=0)
    @test !MatrixCovers.converged(s0) && MatrixCovers.iterations(s0) == 0
    @test isnan(MatrixCovers.residual(s0)) && s0.polish === nothing
    # The soft cover has no stopping criterion, so the accessors do not apply.
    _, sl = @test_logs soft_symcover(AbsLog{2}(), A)
    @test sl isa MatrixCovers.LeastSquaresStats
    @test_throws MethodError MatrixCovers.converged(sl)
    @test_throws MethodError MatrixCovers.residual(sl)
end

@testset "cover_min native AbsLog{2}" begin
    # Match HiGHS on a deterministic sample of the general corpus.
    idx_sub = Set(round.(Int, range(1, length(general_matrices), length=500)))
    for (k, (_, A)) in enumerate(general_matrices)
        Af = Float64.(A)
        a, b = cover_min(AbsLog{2}(), Af)
        @test iscover(a, b, Af; atol=1e-7)
        if k in idx_sub
            aj, bj = MatrixCovers.cover_min_jump(AbsLog{2}(), Af)
            oj = cover_objective(AbsLog{2}(), aj, bj, Af)
            o  = cover_objective(AbsLog{2}(), a, b, Af)
            @test o <= oj * (1 + 1e-6) + 1e-10
            # The balance convention is shared, so a, b agree entrywise with JuMP.
            @test a ≈ aj rtol=1e-5
            @test b ≈ bj rtol=1e-5
        end
    end

    # Scale-covariance under independent row/column scalings: covering D_r*A*D_c
    # scales the product a[i]*b[j] by d_r[i]*d_c[j].
    rng = StableRNG(1234)
    for (_, A) in general_matrices[1:30]
        Af = Float64.(A); m, n = size(Af)
        dr = exp.(2 .* randn(rng, m)); dc = exp.(2 .* randn(rng, n))
        @test covaries(A -> scales(cover_min(AbsLog{2}(), A)), Af, dr, dc; rtol=1e-6)
    end

    # Non-square matrices, both orientations (transpose swaps the roles of a, b).
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    a, b = cover_min(AbsLog{2}(), A)
    @test iscover(a, b, A; atol=1e-8)
    aT, bT = cover_min(AbsLog{2}(), permutedims(A))
    @test aT ≈ b rtol=1e-6
    @test bT ≈ a rtol=1e-6

    # Edge cases.
    a, b = cover_min(AbsLog{2}(), reshape([4.0], 1, 1))   # 1×1
    @test a[1] * b[1] ≈ 4.0
    # [0 1; 1 0]: bipartite support (singular signless Laplacian), covered by
    # the gauge term v0*v0ᵀ; a₁b₂ = a₂b₁ = 1 is optimal, objective 0.
    a, b = cover_min(AbsLog{2}(), [0.0 1.0; 1.0 0.0])
    @test a[1] * b[2] ≈ 1.0
    @test a[2] * b[1] ≈ 1.0
    @test cover_objective(AbsLog{2}(), a, b, [0.0 1.0; 1.0 0.0]) < 1e-12
    # A matrix with a zero column, exact objective known from the AbsLog{2} optimum.
    A = [0 0 0 1; 1 1 0 2; 1 0 2 1]
    a, b = cover_min(AbsLog{2}(), A)
    @test iscover(a, b, A; atol=1e-8)
    @test cover_objective(AbsLog{2}(), a, b, A) ≈ 2 * log(sqrt(2))^2
    # θ and maxouter keywords are accepted.
    @test scales(cover_min(AbsLog{2}(), [1.0 2.0; 3.0 4.0]; θ=1e3, maxouter=16)) isa Tuple
end

@testset "MMC native AbsLog{2} matrix-free LSQR path" begin
    # Invalid solver selection is rejected.
    @test_throws "linsolve must be :auto, :dense, :lsqr, or :woodbury" symcover_min(AbsLog{2}(), [2.0 1.0; 1.0 3.0]; linsolve=:qr)
    @test_throws "linsolve must be :auto, :dense, :lsqr, or :woodbury" cover_min(AbsLog{2}(), [2.0 1.0; 1.0 3.0]; linsolve=:qr)

    # The matrix-free LSQR path reproduces the dense path and the HiGHS reference
    # across the committed symmetric library, and returns a feasible cover.
    for (_, A) in symmetric_matrices
        Af = Float64.(A)
        a, _ = symcover_min(AbsLog{2}(), Af; linsolve=:lsqr)
        aj = MatrixCovers.symcover_min_jump(AbsLog{2}(), Af)
        @test iscover(a, Af; atol=1e-8)
        @test cover_objective(AbsLog{2}(), a, Af) <=
              cover_objective(AbsLog{2}(), aj, Af) * (1 + 1e-6) + 1e-10
    end

    # Asymmetric LSQR path: feasible and matching HiGHS on a deterministic
    # stride subsample of the committed general library.
    for (_, A) in general_matrices[firstindex(general_matrices):43:lastindex(general_matrices)]
        Af = Float64.(A)
        a, b = cover_min(AbsLog{2}(), Af; linsolve=:lsqr)
        @test iscover(a, b, Af; atol=1e-7)
        aj, bj = MatrixCovers.cover_min_jump(AbsLog{2}(), Af)
        @test cover_objective(AbsLog{2}(), a, b, Af) <=
              cover_objective(AbsLog{2}(), aj, bj, Af) * (1 + 1e-6) + 1e-10
    end

    # Gauge/edge cases the dense path handles via a ridge or v0*v0ᵀ must also work
    # matrix-free: bipartite support, a scalar, and a zero row/column.
    a, _ = symcover_min(AbsLog{2}(), [0.0 1.0; 1.0 0.0]; linsolve=:lsqr)
    @test a[1] * a[2] ≈ 1.0
    @test first(symcover_min(AbsLog{2}(), reshape([4.0], 1, 1); linsolve=:lsqr)) ≈ [2.0]
    Az = [1.0 0.0 2.0; 0.0 0.0 0.0; 2.0 0.0 3.0]
    a, _ = symcover_min(AbsLog{2}(), Az; linsolve=:lsqr)
    @test a[2] == 0.0
    @test iscover(a, Az; atol=1e-8)
    a, b = cover_min(AbsLog{2}(), [0.0 1.0; 1.0 0.0]; linsolve=:lsqr)
    @test a[1] * b[2] ≈ 1.0
    @test a[2] * b[1] ≈ 1.0
end

# Dense and Woodbury solve the same regularized equations. Factor comparisons use
# `sqrt(eps)` because the objective is more tightly determined than the factors.
@testset "MMC native AbsLog{2} Woodbury path" begin
    rng = StableRNG(9)
    lognormal(m, n) = exp.(randn(rng, m, n))
    symlognormal(n) = (X = lognormal(n, n); (X .+ X') ./ 2)

    @testset "symmetric, n = $n" for n in (6, 30, 120)
        A = symlognormal(n)
        # One zero per row satisfies both Woodbury sparsity guards.
        Z = symlognormal(n)
        for k in 1:(n ÷ 2)
            Z[2k-1, 2k] = 0.0
            Z[2k, 2k-1] = 0.0
        end
        variants = ["all nonzero" => A,
                    "zero diagonal" => A - Diagonal(A),
                    "paired zeros" => Z]
        # Diagonal and off-diagonal zeros give two per row.
        n ÷ 4 >= 2 && push!(variants, "zero diagonal and paired zeros" => Z - Diagonal(Z))
        for (name, M) in variants
            @testset "$name" begin
                ad, sd = MatrixCovers._symcover_min_abslog2(M; linsolve=:dense)
                aw, sw = MatrixCovers._symcover_min_abslog2(M; linsolve=:woodbury)
                aa, sa = MatrixCovers._symcover_min_abslog2(M)
                @test sd.linsolve === :dense
                @test sw.linsolve === :woodbury
                @test sa.linsolve === :woodbury
                @test aw ≈ ad rtol=1e-7
                @test aa == aw
                @test iscover(aw, M; atol=1e-8)
                # Adaptive θ keeps the default run in the CG regime.
                @test sw.cgiters > 0
                @test sd.cgiters == 0
                @test sd.cholsolves == 0
            end
        end
        # A large penalty weight pushes the condition estimate past the CG
        # threshold, reaching the factorized Woodbury solve.
        ac, sc = MatrixCovers._symcover_min_abslog2(A; linsolve=:woodbury, θ=1e7, maxouter=2)
        @test sc.cholsolves > 0
        @test iscover(ac, A; atol=1e-8)
    end

    @testset "asymmetric, ($m, $n)" for (m, n) in ((8, 6), (30, 22), (120, 90))
        A = lognormal(m, n)
        # The gauge direction (e; −e) leaves every product a[i]*b[j] fixed, so only the
        # products are required to agree between the two solves.
        k = min(m, n) ÷ 4   # the largest zero band the guard admits
        for (name, M) in ("all nonzero" => A, "one zero band" => (B = copy(A); B[1:k, 1] .= 0.0; B))
            @testset "$name" begin
                ad, bd, sd = MatrixCovers._cover_min_abslog2(M; linsolve=:dense)
                aw, bw, sw = MatrixCovers._cover_min_abslog2(M; linsolve=:woodbury)
                _, _, sa = MatrixCovers._cover_min_abslog2(M)
                @test sd.linsolve === :dense
                @test sw.linsolve === :woodbury
                @test sa.linsolve === :woodbury
                @test aw .* bw' ≈ ad .* bd' rtol=1e-7
                @test iscover(aw, bw, M; atol=1e-7)
                @test sw.cgiters > 0
                @test sd.cgiters == 0
                @test sd.cholsolves == 0
            end
        end
        _, _, sc = MatrixCovers._cover_min_abslog2(A; linsolve=:woodbury, θ=1e7, maxouter=2)
        @test sc.cholsolves > 0
    end

    # Only abs.(A) is read, so a complex Hermitian takes the same path and lands on
    # the same cover as its magnitude matrix.
    n = 8
    M = randn(rng, ComplexF64, n, n)
    H = Hermitian(M + M')
    aw, sw = MatrixCovers._symcover_min_abslog2(H; linsolve=:woodbury)
    @test sw.linsolve === :woodbury
    @test aw ≈ MatrixCovers._symcover_min_abslog2(abs.(Matrix(H)); linsolve=:dense)[1] rtol=1e-7

    # Offset axes and views index the support through `axes(A)`, not `1:n`, on this
    # path as on the others.
    A = symlognormal(12)
    aref, _ = symcover_min(AbsLog{2}(), A; linsolve=:woodbury)
    Ao = OffsetArray(A, -3, -3)
    ao, _ = symcover_min(AbsLog{2}(), Ao; linsolve=:woodbury)
    @test axes(ao, 1) == axes(Ao, 1)
    @test collect(ao) ≈ aref rtol=1e-10
    Av = view(symlognormal(16), 3:14, 3:14)
    @test first(symcover_min(AbsLog{2}(), Matrix(Av); linsolve=:woodbury)) ≈
          first(symcover_min(AbsLog{2}(), Av; linsolve=:woodbury)) rtol=1e-10
    Ag = lognormal(14, 10)
    Agv = view(Ag, 2:13, 2:9)
    av, bv = cover_min(AbsLog{2}(), Agv; linsolve=:woodbury)
    am, bm = cover_min(AbsLog{2}(), Matrix(Agv); linsolve=:woodbury)
    @test axes(av, 1) == axes(Agv, 1)
    @test axes(bv, 1) == axes(Agv, 2)
    @test av .* bv' ≈ am .* bm' rtol=1e-10
    Ago = OffsetArray(Ag, -2, 4)
    ago, bgo = cover_min(AbsLog{2}(), Ago; linsolve=:woodbury)
    agm, bgm = cover_min(AbsLog{2}(), Ag; linsolve=:woodbury)
    @test axes(ago, 1) == axes(Ago, 1)
    @test axes(bgo, 1) == axes(Ago, 2)
    @test collect(ago) .* collect(bgo)' ≈ agm .* bgm' rtol=1e-10

    # A single pass at θ = 1e2 stays inside the conjugate-gradient regime
    # throughout, so the factorization is never reached.
    A1 = symlognormal(24)
    c1, s1 = MatrixCovers._symcover_min_abslog2(A1; θ=1e2, maxouter=1, linsolve=:woodbury)
    @test s1.cgiters > 0
    @test s1.cholsolves == 0
    @test c1 ≈ MatrixCovers._symcover_min_abslog2(A1; θ=1e2, maxouter=1, linsolve=:dense)[1] rtol=1e-8
    G1 = lognormal(24, 18)
    p1, q1, t1 = MatrixCovers._cover_min_abslog2(G1; θ=1e2, maxouter=1, linsolve=:woodbury)
    pd1, qd1, _ = MatrixCovers._cover_min_abslog2(G1; θ=1e2, maxouter=1, linsolve=:dense)
    @test t1.cgiters > 0
    @test t1.cholsolves == 0
    @test p1 .* q1' ≈ pd1 .* qd1' rtol=1e-8

    # No row may carry more than a quarter zeros — that is what keeps `C` positive
    # definite — and the arithmetic must be Float64.
    holey = symlognormal(12)
    holey[1, 1:5] .= 0.0
    holey[1:5, 1] .= 0.0
    @test_throws "at most n ÷ 4 = 3 zeros; got 5" symcover_min(AbsLog{2}(), holey; linsolve=:woodbury)
    @test MatrixCovers._symcover_min_abslog2(holey)[2].linsolve === :dense
    gholey = lognormal(12, 12)
    gholey[1, 1:5] .= 0.0
    @test_throws "at most min(m, n) ÷ 4 = 3 zeros; got 5" cover_min(AbsLog{2}(), gholey; linsolve=:woodbury)
    @test MatrixCovers._cover_min_abslog2(gholey)[3].linsolve === :dense

    # A support thin enough per row can still carry a quadratic number of zeros, which
    # would make the "sparse" correction dense work; the total budget rejects it.
    wide = symlognormal(40)
    for i in 1:40, j in 1:40
        (i != j && (i + j) % 4 == 0) && (wide[i, j] = 0.0)
    end
    @test maximum(count(iszero, wide; dims=2)) <= 40 ÷ 4
    @test count(iszero, wide) > 4 * 40
    @test_throws "at most 4n = 160 zeros in total" symcover_min(AbsLog{2}(), wide; linsolve=:woodbury)
    @test MatrixCovers._symcover_min_abslog2(wide)[2].linsolve === :dense
    gwide = lognormal(40, 40)
    for i in 1:40, j in 1:40
        (i + j) % 4 == 0 && (gwide[i, j] = 0.0)
    end
    @test_throws "at most 4·max(m, n) = 160 zeros in total" cover_min(AbsLog{2}(), gwide; linsolve=:woodbury)
    @test MatrixCovers._cover_min_abslog2(gwide)[3].linsolve === :dense

    # A working type narrower than Float64 is promoted, so it reaches the Woodbury
    # path; a wider one keeps its precision and is refused by the CHOLMOD-backed solve.
    A32 = Float32.(symlognormal(8))
    a32, s32 = MatrixCovers._symcover_min_abslog2(A32)
    @test s32.linsolve === :woodbury && eltype(a32) === Float32
    @test first(symcover_min(AbsLog{2}(), A32; linsolve=:woodbury)) ≈ first(symcover_min(AbsLog{2}(), A32; linsolve=:dense)) rtol=1e-6
    Abig = BigFloat.(symlognormal(8))
    @test_throws "requires Float64 arithmetic" symcover_min(AbsLog{2}(), Abig; linsolve=:woodbury)
    @test MatrixCovers._symcover_min_abslog2(Abig)[2].linsolve === :dense
    G32 = Float32.(lognormal(8, 6))
    @test MatrixCovers._cover_min_abslog2(G32)[3].linsolve === :woodbury
    Gbig = BigFloat.(lognormal(8, 6))
    @test_throws "requires Float64 arithmetic" cover_min(AbsLog{2}(), Gbig; linsolve=:woodbury)
    @test MatrixCovers._cover_min_abslog2(Gbig)[3].linsolve === :dense
end

@testset "MMC :auto measures the stored support" begin
    T3 = SymTridiagonal(fill(4.0, 30), fill(1.0, 29))
    aT, sT = MatrixCovers._symcover_min_abslog2(T3)
    @test sT.linsolve === :lsqr
    @test aT ≈ MatrixCovers._symcover_min_abslog2(Matrix(T3); linsolve=:dense)[1] rtol=1e-6
    @test iscover(aT, T3; rtol=1e-8)

    # Wrapped sparse support selects LSQR.
    rng = StableRNG(3)
    S0 = sprand(rng, 40, 40, 0.05)
    Sw = Symmetric(S0 + S0' + I)
    aw, bw, stw = MatrixCovers._cover_min_abslog2(Sw)
    @test stw.linsolve === :lsqr
    @test iscover(aw, bw, Sw; rtol=1e-8)

    X8 = exp.(randn(rng, 8, 8))
    @test MatrixCovers._symcover_min_abslog2((X8 .+ X8') ./ 2)[2].linsolve === :woodbury

    # The threshold includes equality.
    D4 = Matrix(Diagonal([4.0, 9.0, 1.0, 16.0]))
    @test MatrixCovers._symcover_min_abslog2(D4)[2].linsolve === :lsqr
    D4[1, 2] = D4[2, 1] = 1.0
    @test MatrixCovers._symcover_min_abslog2(D4)[2].linsolve === :dense
end

# Exact inner solves stop an outer pass when the active set is unchanged; LSQR
# uses the decrease test.
@testset "MMC exact paths stop on a sign-stable Newton step" begin
    rng = StableRNG(31)
    A = (X = exp.(randn(rng, 60, 60)); (X .+ X') ./ 2)
    ad, sd = MatrixCovers._symcover_min_abslog2(A; linsolve=:dense)
    aw, sw = MatrixCovers._symcover_min_abslog2(A; linsolve=:woodbury)
    al, sl = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)
    @test ad ≈ al rtol=1e-6
    @test aw ≈ al rtol=1e-6
    # The dense and Woodbury trajectories agree to roundoff, which adaptive
    # escalation can turn into slightly different outer-iteration counts. The
    # same roundoff varies the count by a few solves across machines, so the
    # absolute bounds below carry a margin over observed counts.
    @test abs(sd.nsolves - sw.nsolves) <= 10
    @test sd.nsolves <= 40
    # Once the active set settles, each outer pass of an exact path ends on its
    # first, sign-stable Newton step.
    @test count(==(:stable), sd.exits) >= max(1, sd.nouter ÷ 2)

    G = exp.(randn(rng, 60, 45))
    gd, hd, td = MatrixCovers._cover_min_abslog2(G; linsolve=:dense)
    gw, hw, tw = MatrixCovers._cover_min_abslog2(G; linsolve=:woodbury)
    gl, hl, tl = MatrixCovers._cover_min_abslog2(G; linsolve=:lsqr)
    @test gd .* hd' ≈ gl .* hl' rtol=1e-6
    @test gw .* hw' ≈ gl .* hl' rtol=1e-6
    @test abs(td.nsolves - tw.nsolves) <= 10
    @test td.nsolves <= 48
    @test count(==(:stable), td.exits) >= max(1, td.nouter ÷ 2)
end

# The LSQR preconditioner runs in two regimes: a Cholesky factor of the weighted
# normal matrix while the fill budget allows it, and a spanning forest of the
# active couplings beyond it. Both must reach the same cover.
@testset "MMC :lsqr preconditioner regimes" begin
    rng = StableRNG(23)
    n = 200
    Ssp = sprandn(rng, n, n, 8 / (2n))
    Ssp = Ssp + Ssp'
    A = SparseMatrixCSC(size(Ssp)..., Ssp.colptr, Ssp.rowval, exp.(Ssp.nzval))
    Gsp = sprandn(rng, n, n, 8 / n)
    G = SparseMatrixCSC(size(Gsp)..., Gsp.colptr, Gsp.rowval, exp.(Gsp.nzval))

    af, sf = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)
    ad, sd = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr, fillbudget=0)
    @test sf.precond === :factor
    @test sd.precond === :forest
    # Both regimes (re)factorize their preconditioner at least once; only the
    # full factor has predicted fill, and the forest regime still analyzes the
    # full pattern for the budget check.
    @test sf.nrefactor >= 1 && sd.nrefactor >= 1
    @test sf.fill_entries > 0
    @test sf.factor_flops > 0
    @test sd.factor_flops > 0
    @test sf.nforest == 0 && sd.nforest >= 1
    @test af ≈ ad rtol=1e-6
    @test iscover(af, af, A) && iscover(ad, ad, A)
    @test cover_objective(AbsLog{2}(), af, af, A) ≈ cover_objective(AbsLog{2}(), ad, ad, A) rtol=1e-8
    # The full factor is the one that converges in a few iterations per solve.
    @test sf.lsqriters < sd.lsqriters

    gf, hf, tf = MatrixCovers._cover_min_abslog2(G; linsolve=:lsqr)
    gd, hd, td = MatrixCovers._cover_min_abslog2(G; linsolve=:lsqr, fillbudget=0)
    @test (tf.precond, td.precond) === (:factor, :forest)
    @test gf .* hf' ≈ gd .* hd' rtol=1e-6
    @test iscover(gf, hf, G) && iscover(gd, hd, G)
    @test cover_objective(AbsLog{2}(), gf, hf, G) ≈ cover_objective(AbsLog{2}(), gd, hd, G) rtol=1e-8

    # The budget is a keyword of the public solvers, the dense path never
    # preconditions, and an element type CHOLMOD does not factor uses the
    # forest throughout.
    @test first(symcover_min(AbsLog{2}(), A; linsolve=:lsqr, fillbudget=0)) ≈ ad rtol=1e-6
    @test MatrixCovers._symcover_min_abslog2(A; linsolve=:dense)[2].precond === :none
    Abig = BigFloat.([4.0 1.0 0.5; 1.0 3.0 1.0; 0.5 1.0 2.5])
    sbig = MatrixCovers._symcover_min_abslog2(Abig; linsolve=:lsqr)[2]
    @test sbig.precond === :forest && sbig.fill_entries == 0
end

"""
    lognormal_sparse_sym(rng, n, σ; p=5/n)

Symmetric `n×n` `SparseMatrixCSC` with lognormal entry magnitudes (log-standard-deviation
`σ`). The strict-lower-triangle pattern is drawn with density `p`, giving ~5 stored
off-diagonal entries per row after symmetrization; the diagonal is filled separately and is
always nonzero. Built from a lower-triangular factor `L` as `L + L' + D`, so the off-diagonal
magnitudes are exactly abs-symmetric as required by `symcover`/`symcover_min`.
"""
function lognormal_sparse_sym(rng, n, σ; p=5/n)
    L = tril(sprand(rng, n, n, p), -1)
    nz = nonzeros(L)
    for k in eachindex(nz)
        nz[k] = exp(σ * randn(rng))
    end
    D = spdiagm(0 => exp.(σ .* randn(rng, n)))
    return L + L' + D
end

# Symmetric `n×n` `SparseMatrixCSC` banded to half-bandwidth `hw`, with lognormal
# entry magnitudes and an always-nonzero diagonal.
function banded_sparse_sym(rng, n, hw, σ)
    I = Int[]; J = Int[]; V = Float64[]
    for j in 1:n, i in max(1, j - hw):j-1
        push!(I, i); push!(J, j); push!(V, exp(σ * randn(rng)))
    end
    L = sparse(I, J, V, n, n)
    D = spdiagm(0 => exp.(σ .* randn(rng, n)))
    return L + L' + D
end

# The rule that chooses the full-factor preconditioner weighs predicted
# refactorization cost, not just storage: a banded matrix has cheap fill-in and
# stays on the factor path even at large `n`, while a matrix with the same
# density but random sparsity fills in enough to cost more to refactorize than
# the forest preconditioner it falls back to.
@testset "MMC :lsqr preconditioner cost rule" begin
    rngb = StableRNG(31)
    Aband = banded_sparse_sym(rngb, 2000, 3, 1.0)
    _, sband = MatrixCovers._symcover_min_abslog2(Aband; linsolve=:lsqr)
    @test sband.precond === :factor

    rngr = StableRNG(37)
    Arand = lognormal_sparse_sym(rngr, 4000, 1.0; p=6/4000)
    ad, sd = MatrixCovers._symcover_min_abslog2(Arand; linsolve=:lsqr)
    @test sd.precond === :forest
    af, sf = MatrixCovers._symcover_min_abslog2(Arand; linsolve=:lsqr, flopbudget=Inf)
    @test sf.precond === :factor
    @test ad ≈ af rtol=1e-6
    @test cover_objective(AbsLog{2}(), ad, ad, Arand) ≈
          cover_objective(AbsLog{2}(), af, af, Arand) rtol=1e-6

    # The in-solver ratio of predicted flops to stored support entries matches
    # `factor_flops / nnz(A)` of the input for a symmetric matrix with both
    # triangles stored: a flop budget just above that ratio selects the factor
    # path, and just below it selects the forest path.
    ratio = sf.factor_flops / nnz(Arand)
    @test MatrixCovers._symcover_min_abslog2(Arand; linsolve=:lsqr, flopbudget=1.01 * ratio)[2].precond === :factor
    @test MatrixCovers._symcover_min_abslog2(Arand; linsolve=:lsqr, flopbudget=0.99 * ratio)[2].precond === :forest

    @test MatrixCovers._symcover_min_abslog2(Arand; linsolve=:lsqr, flopbudget=0)[2].precond === :forest
end

# Random sparse supports have expensive full factors. The forest
# preconditioner (a spanning forest of the couplings among violated entries,
# every entry on the diagonal) must reach the same cover as the full factor.
@testset "MMC :lsqr forest preconditioner" begin
    rng = MersenneTwister(5)
    n = 400
    S = sprand(rng, n, n, 5 / n) + sparse(randperm(rng, n), 1:n, ones(n), n, n)
    G = SparseMatrixCSC(size(S)..., S.colptr, S.rowval, exp.(randn(rng, nnz(S))))
    Gi, Gj, _ = findnz(G)
    # Over budget for the full factor, within budget for the forest factors,
    # whose predicted flops are close to one per stored entry.
    fb = 50.0
    for kw in ((;), (; transversal=true, fname=:cover_transversal))
        gf, hf, tf = MatrixCovers._cover_min_abslog2(G; flopbudget=Inf, kw...)
        gs, hs, ts = MatrixCovers._cover_min_abslog2(G; flopbudget=fb, kw...)
        @test tf.precond === :factor
        @test ts.precond === :forest
        @test ts.nforest > 0
        @test ts.nforest <= ts.nsolves
        @test ts.nrefactor >= 1
        @test gs[Gi] .* hs[Gj] ≈ gf[Gi] .* hf[Gj] rtol=1e-8
        @test iscover(gs, hs, G)
        @test cover_objective(AbsLog{2}(), gs, hs, G) ≈ cover_objective(AbsLog{2}(), gf, hf, G) rtol=1e-10
        cfn = M -> MatrixCovers._cover_min_abslog2(M; flopbudget=fb, kw...)[1:2]
        dr, dc = exp.(randn(rng, n)), exp.(randn(rng, n))
        @test covaries(cfn, G, dr, dc; rtol=1e-6)
        @test covaries_objective(AbsLog{2}(), cfn, G, dr, dc; rtol=1e-10)
    end

    A = lognormal_sparse_sym(rng, n, 1.0)
    Ai, Aj, _ = findnz(A)
    af, sf = MatrixCovers._symcover_min_abslog2(A; flopbudget=Inf)
    as, ss = MatrixCovers._symcover_min_abslog2(A; flopbudget=fb)
    @test sf.precond === :factor
    @test ss.precond === :forest
    @test ss.nforest > 0
    @test ss.nforest <= ss.nsolves
    @test as[Ai] .* as[Aj] ≈ af[Ai] .* af[Aj] rtol=1e-10
    @test iscover(as, as, A)
    @test cover_objective(AbsLog{2}(), as, as, A) ≈ cover_objective(AbsLog{2}(), af, af, A) rtol=1e-12
    cfn = M -> MatrixCovers._symcover_min_abslog2(M; flopbudget=fb)[1]
    d = exp.(randn(rng, n))
    @test covaries(cfn, A, d; rtol=1e-6)
    @test covaries_objective(AbsLog{2}(), cfn, A, d; rtol=1e-10)

    # Three multiplier updates leave the KKT residual far above its tolerance,
    # so the result rests on the active-set finish on the bipartite double
    # cover. With either preconditioner it certifies the minimizer, which is also
    # the minimizer of the asymmetric problem. (Whether the full multiplier
    # iteration converges on its own here depends on rounding, so the test
    # does not rely on it. When the asymmetric solve does stop at the multiplier
    # iteration's KKT tolerance, its scaled entries are within about 1e-10 of the
    # certified minimizer rather than at roundoff.)
    an, sn = @test_logs (:warn, r"Increase `maxouter` or `θ`") MatrixCovers._symcover_min_abslog2(A; flopbudget=Inf, maxouter=3,
                                                                                                    polish=false)
    @test !sn.converged
    ga, gb, gs = MatrixCovers._cover_min_abslog2(A; flopbudget=Inf)
    @test gs.converged
    for budget in (Inf, fb)
        ap, sp = MatrixCovers._symcover_min_abslog2(A; flopbudget=budget, maxouter=3)
        @test sp.converged && sp.polish.certified
        @test cover_objective(AbsLog{2}(), ap, ap, A) <= cover_objective(AbsLog{2}(), an, an, A)
        @test ap[Ai] .* ap[Aj] ≈ ga[Ai] .* gb[Aj] rtol=1e-9
        @test cover_objective(AbsLog{2}(), ap, ap, A) ≈ cover_objective(AbsLog{2}(), ga, gb, A) rtol=1e-12
    end
    @test af[Ai] .* af[Aj] ≈ ga[Ai] .* gb[Aj] rtol=1e-9

    # The forest factor needs no budget: any budget below the full factor's
    # gives the forest regime for every solve, and the cover is unchanged.
    gf, hf, _ = MatrixCovers._cover_min_abslog2(G; flopbudget=Inf)
    for budget in (1.0, 0)
        gm, hm, tm = MatrixCovers._cover_min_abslog2(G; flopbudget=budget)
        @test tm.precond === :forest
        @test 0 < tm.nforest <= tm.nsolves
        @test gm[Gi] .* hm[Gj] ≈ gf[Gi] .* hf[Gj] rtol=1e-8
    end
end

# LSQR continuation starts from the heuristic cover.
@testset "MMC :lsqr continuation starts from the heuristic cover" begin
    rng = StableRNG(17)
    A = (X = exp.(randn(rng, 50, 50)); (X .+ X') ./ 2)
    al, sl = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)
    ah, sh = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr, start=symcover(A))
    @test al == ah
    @test (sl.nsolves, sl.lsqriters) == (sh.nsolves, sh.lsqriters)
    ad, _ = MatrixCovers._symcover_min_abslog2(A; linsolve=:dense)
    @test ad ≈ al rtol=1e-6

    G = exp.(randn(rng, 40, 30))
    gl, hl, tl = MatrixCovers._cover_min_abslog2(G; linsolve=:lsqr)
    g0, h0 = cover(G)
    gh, hh, th = MatrixCovers._cover_min_abslog2(G; linsolve=:lsqr, start=(g0, h0))
    @test gl == gh
    @test hl == hh
    @test (tl.nsolves, tl.lsqriters) == (th.nsolves, th.lsqriters)

    # With no outer passes the unweighted fit is the answer, not a start.
    @test first(soft_symcover(AbsLog{2}(), A; linsolve=:lsqr)) != symcover(A)
end

# Bound iterations for Cholesky-preconditioned `Float64` LSQR.
@testset "MMC :lsqr iteration count is bounded across the continuation" begin
    rng = StableRNG(5)
    A = (X = exp.(randn(rng, 120, 120)); (X .+ X') ./ 2)
    ad, _ = MatrixCovers._symcover_min_abslog2(A; linsolve=:dense)
    al, sl = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)
    @test al ≈ ad rtol=1e-6
    # Bound the preconditioned iteration count with margin.
    @test sl.lsqriters <= 12 * sl.nsolves

    G = exp.(randn(rng, 120, 90))
    gd, hd, _ = MatrixCovers._cover_min_abslog2(G; linsolve=:dense)
    gl, hl, tl = MatrixCovers._cover_min_abslog2(G; linsolve=:lsqr)
    @test gl .* hl' ≈ gd .* hd' rtol=1e-6
    # Apply the same iteration bound to asymmetric problems.
    @test tl.lsqriters <= 12 * tl.nsolves

    # The ridge handles bipartite support.
    rngb = StableRNG(11)
    Tsp = sparse(Matrix(SymTridiagonal(exp.(randn(rngb, 40)), exp.(randn(rngb, 39)))))
    at, st = MatrixCovers._symcover_min_abslog2(Tsp; linsolve=:lsqr)
    atd, _ = MatrixCovers._symcover_min_abslog2(Matrix(Tsp); linsolve=:dense)
    @test at ≈ atd rtol=1e-6
    @test iscover(at, at, Tsp)
    @test st.lsqriters <= 12 * st.nsolves

    # A working type CHOLMOD cannot factor keeps the plain matrix-free iteration.
    A32 = Float32.([4.0 1.0 0.5; 1.0 3.0 1.0; 0.5 1.0 2.5])
    a32, _ = symcover_min(AbsLog{2}(), A32; linsolve=:lsqr)
    @test a32 isa Vector{Float32}
    @test a32 ≈ first(symcover_min(AbsLog{2}(), A32; linsolve=:dense)) rtol=1e-5
    @test iscover(a32, A32; rtol=1e-5)
end

@testset "MMC disconnected-support gauge" begin
    # Dense and LSQR must handle independent gauges on disconnected support.
    singletons(vals) = Matrix(sparse(1:length(vals), 1:length(vals), float.(vals)))  # k singleton components
    block2(k) = cat(([2.0+i i; i 3.0+i] for i in 1:k)...; dims = (1, 2))              # k dense 2×2 components
    for M in (singletons([4.0, 9.0, 1.0]), singletons(1.0:6.0), block2(3), block2(6))
        ad, bd = cover_min(AbsLog{2}(), M; linsolve = :dense)   # one gauge term per component
        al, bl = cover_min(AbsLog{2}(), M; linsolve = :lsqr)
        @test iscover(ad, bd, M; atol=1e-8)
        @test iscover(al, bl, M; atol=1e-8)
        @test cover_objective(AbsLog{2}(), ad, bd, M) ≈
              cover_objective(AbsLog{2}(), al, bl, M) rtol = 1e-6 atol = 1e-8
    end
    # Diagonal input has one support component per entry.
    D = Diagonal([4.0, 9.0, 1.0])
    a, b = cover_min(AbsLog{2}(), D)
    @test cover_objective(AbsLog{2}(), a, b, Matrix(D)) ≈ 0.0 atol = 1e-10
end

@testset "MMC null components of the support" begin
    nullc = MatrixCovers._null_components
    # Path 1–2–3 is bipartite, triangle 4–5–6 is an odd cycle, unknown 7 has no entry.
    edges = [(1, 2), (2, 3), (4, 5), (5, 6), (4, 6)]
    s, groups = nullc(edges, 1.0, 7)
    @test sort.(groups) == [[1, 2, 3]]
    @test s[1:3] == [1, -1, 1]
    # A diagonal entry leaves no null vector.
    @test isempty(last(nullc([(1, 2), (2, 2)], 1.0, 2)))
    # Difference residuals `x[p] - x[q]` are constant on every component.
    s, groups = nullc(edges, -1.0, 7)
    @test sort(sort.(groups)) == [[1, 2, 3], [4, 5, 6]]
    @test all(s[p] == s[first(g)] for g in groups for p in g)

    # Two bipartite components of a symmetric matrix: every solver reports the
    # factors of each block alone.
    bip(M) = [zeros(size(M, 1), size(M, 1)) M; M' zeros(size(M, 2), size(M, 2))]
    M1 = [1.0 4.0 2.0; 3.0 1.0 5.0]
    M2 = [2.0 7.0; 1.0 3.0]
    A = cat(bip(M1), bip(M2); dims=(1, 2))
    for linsolve in (:dense, :lsqr)
        ref = vcat(first(soft_symcover(AbsLog{2}(), bip(M1); linsolve)),
                   first(soft_symcover(AbsLog{2}(), bip(M2); linsolve)))
        @test first(soft_symcover(AbsLog{2}(), A; linsolve)) ≈ ref rtol=1e-10
        @test first(soft_symcover(AbsLog{2}(), A; linsolve)) ≈ first(soft_symcover(AbsLog{2}(), A; linsolve=:dense)) rtol=1e-10
        ref = vcat(first(symcover_min(AbsLog{2}(), bip(M1); linsolve)),
                   first(symcover_min(AbsLog{2}(), bip(M2); linsolve)))
        a = first(symcover_min(AbsLog{2}(), A; linsolve))
        @test a ≈ ref rtol=1e-6
        @test iscover(a, A)
    end
end

@testset "MMC block-diagonal assembly consistency" begin
    # The balance convention is imposed per connected component, so the (a, b) split
    # is a function of the support and the products alone: covering a block-diagonal
    # matrix must reproduce the factors of covering each block separately.
    rng = StableRNG(23)
    for _ in 1:5
        mB, nB = rand(rng, 2:5), rand(rng, 2:5)
        mC, nC = rand(rng, 2:5), rand(rng, 2:5)
        B = rand(rng, mB, nB) .+ 0.1
        C = rand(rng, mC, nC) .+ 0.1
        A = [B zeros(mB, nC); zeros(mC, nB) C]
        aA, bA = cover_min(AbsLog{2}(), A)
        aB, bB = cover_min(AbsLog{2}(), B)
        aC, bC = cover_min(AbsLog{2}(), C)
        @test aA ≈ vcat(aB, aC) rtol=1e-5
        @test bA ≈ vcat(bB, bC) rtol=1e-5
        @test isbalanced(aA, bA, A)
    end
end

@testset "symcover_min(AbsLog{2}) on complex Hermitian/Symmetric input" begin
    # The cover problem only depends on abs.(A), so a complex Hermitian (real
    # diagonal, conjugate-symmetric off-diagonals) or complex Symmetric matrix
    # must give the same result as symcover_min on the real magnitude matrix.
    rng = StableRNG(42)
    n = 6
    M = randn(rng, ComplexF64, n, n)
    Href, _ = symcover_min(AbsLog{2}(), abs.(Matrix(Hermitian(M + M'))))

    Hdense = Hermitian(M + M')
    @test first(symcover_min(AbsLog{2}(), Hdense)) ≈ Href rtol = 1e-10

    Msp = sprandn(rng, ComplexF64, n, n, 0.5)
    Hsp = Hermitian(sparse(Msp + Msp'))
    @test first(symcover_min(AbsLog{2}(), Hsp)) ≈ first(symcover_min(AbsLog{2}(), abs.(Matrix(Hsp)))) rtol = 1e-7

    # Symmetric{<:Complex} carries no conjugate-symmetry guarantee, but the cover
    # problem still only depends on abs.(A), so the same identity holds.
    Ssp = Symmetric(sparse(Msp + transpose(Msp)))
    @test first(symcover_min(AbsLog{2}(), Ssp)) ≈ first(symcover_min(AbsLog{2}(), abs.(Matrix(Ssp)))) rtol = 1e-7

    # Real input is unaffected by deriving T from real(eltype(A)).
    Ar = [4.0 1.0; 1.0 4.0]
    @test first(symcover_min(AbsLog{2}(), Ar)) ≈ [2.0, 2.0]
end

@testset "soft_cover native AbsLog{2}" begin
    # On dense support, the geometric mean equals the minimum up to roundoff.
    A = [1.0 2.0 3.0; 6.0 5.0 4.0]
    a, b = soft_cover(AbsLog{2}(), A)
    a_ref, b_ref = similar(a), similar(b)
    MatrixCovers.unconstrained_min!(AbsLog{2}(), a_ref, b_ref, A)
    @test a ≈ a_ref && b ≈ b_ref

    # It's the unconstrained minimum: any perturbation can only raise the objective.
    obj0 = cover_objective(AbsLog{2}(), a, b, A)
    rng = StableRNG(42)
    for _ in 1:20
        ap = a .* exp.(0.1 .* randn(rng, length(a)))
        bp = b .* exp.(0.1 .* randn(rng, length(b)))
        @test cover_objective(AbsLog{2}(), ap, bp, A) >= obj0 - 1e-10
    end

    # Non-1-based axes propagate from A, not from 1:n.
    Ao = OffsetArray(A, 10, 20)
    ao, bo = soft_cover(AbsLog{2}(), Ao)
    @test axes(ao, 1) == axes(Ao, 1)
    @test axes(bo, 1) == axes(Ao, 2)
    @test collect(ao) == a && collect(bo) == b
end

@testset "no-ρ convenience methods for the *_min family" begin
    # symcover_min(A) and cover_min(A) default to AbsLog{2}, matching
    # symcover(A)/cover(A). Solved natively, so no extension is needed.
    A = [4.0 2.0 1.0; 2.0 3.0 2.0; 1.0 2.0 5.0]
    @test first(symcover_min(A)) == first(symcover_min(AbsLog{2}(), A))
    Aasym = [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test scales(cover_min(Aasym)) == scales(cover_min(AbsLog{2}(), Aasym))
end

@testset "symcover_min!/cover_min! native AbsLog{2}" begin
    A = [4.0 1.0 0.0; 1.0 9.0 2.0; 0.0 2.0 16.0]
    Aasym = [4.0 1.0 0.0; 1.0 9.0 2.0]

    # AbsLog{2} has a unique minimizer, so refining any valid start reproduces the
    # cold solve exactly, and the no-ρ form selects the same penalty.
    a = initialize_symcover(A)
    @test first(symcover_min!(AbsLog{2}(), copy(a), A)) ≈ first(symcover_min(AbsLog{2}(), A))
    @test first(symcover_min!(copy(a), A)) == first(symcover_min!(AbsLog{2}(), copy(a), A))
    ab, bb = initialize_cover(Aasym)
    ra, rb = cover_min!(AbsLog{2}(), copy(ab), copy(bb), Aasym)
    ca, cb = cover_min(AbsLog{2}(), Aasym)
    @test ra ≈ ca && rb ≈ cb
    @test scales(cover_min!(copy(ab), copy(bb), Aasym)) == (ra, rb)

    # The refiners write through the buffers they are handed.
    a = initialize_symcover(A)
    @test first(symcover_min!(AbsLog{2}(), a, A)) === a
    @test iscover(a, A; atol=1e-9)

    # The heuristics land on the coverage boundary only to within the roundoff of
    # their log-domain updates, so their output must be accepted as a start.
    @test first(symcover_min!(AbsLog{2}(), symcover(A), A)) ≈ first(symcover_min(AbsLog{2}(), A))
    @test scales(cover_min!(AbsLog{2}(), cover(Aasym)..., Aasym))[1] ≈ ca

    # Every start is read only up to the gauge a -> c*a, b -> b/c, which leaves
    # every product a[i]*b[j] fixed.
    ga, gb = cover_min!(AbsLog{2}(), 8 .* ab, bb ./ 8, Aasym)
    @test ga ≈ ra && gb ≈ rb

    # Scales on rows carrying no support are inert: ignored on input, zero on output.
    Anosupp = [4.0 1.0 0.0; 1.0 9.0 0.0; 0.0 0.0 0.0]
    a = initialize_symcover(Anosupp)
    a[3] = 7.0
    @test first(symcover_min!(AbsLog{2}(), a, Anosupp))[3] == 0.0

    # A start must cover A, and be positive wherever A carries support.
    @test_throws "requires a start that covers `A`" symcover_min!(AbsLog{2}(), fill(0.1, 3), A)
    @test_throws "requires a start that covers `A`" symcover_min!(AbsLog{2}(), symcover(A) .* (1 - 1e-8), A)
    @test_throws "finite positive scale on every supported row" symcover_min!(AbsLog{2}(), [100.0, 0.0, 100.0], A)
    @test_throws "requires a start that covers `A`" cover_min!(AbsLog{2}(), fill(0.1, 2), fill(0.1, 3), Aasym)
    @test_throws "finite positive scale on every supported column" cover_min!(AbsLog{2}(), fill(100.0, 2), [100.0, 0.0, 100.0], Aasym)
    @test_throws DimensionMismatch symcover_min!(AbsLog{2}(), zeros(2), A)
    @test_throws DimensionMismatch cover_min!(AbsLog{2}(), zeros(2), zeros(2), Aasym)

    # Offset axes propagate through the start and the result.
    Ao = OffsetArray(A, -1, -1)
    ao = initialize_symcover(Ao)
    @test first(symcover_min!(AbsLog{2}(), ao, Ao)) === ao
    @test axes(ao, 1) == axes(Ao, 1)
    @test collect(ao) ≈ first(symcover_min(AbsLog{2}(), A))
end

@testset "quality vs optimal (testmatrices)" begin
    sym_ratios = Float64[]
    for (_, A) in symmetric_matrices
        Af = Float64.(A)
        # Initialization should give a valid cover
        a0 = symcover(AbsLog{2}(), Af; maxiter=0)
        @test iscover(a0, Af; atol=1e-12)
        a0 = symcover(AbsLog{2}(), Af / 100; maxiter=0)
        @test iscover(a0, Af / 100; atol=1e-12)
        # Covers are nearly quadratically optimal
        qopt  = cover_objective(AbsLog{2}(), first(symcover_min(AbsLog{2}(), Af)), Af)
        qfast = cover_objective(AbsLog{2}(), symcover(AbsLog{2}(), Af; maxiter=10), Af)
        iszero(qopt) || push!(sym_ratios, qfast / qopt)
    end
    @test median(sym_ratios) < 1.02

    gen_ratios = Float64[]
    for (_, A) in general_matrices
        Af = Float64.(A)
        a0, b0 = cover(AbsLog{2}(), Af; maxiter=0)
        @test iscover(a0, b0, Af; atol=1e-12)
        a0, b0 = cover(AbsLog{2}(), Af / 100; maxiter=0)
        @test iscover(a0, b0, Af / 100; atol=1e-12)
        qopt  = cover_objective(AbsLog{2}(), scales(cover_min(AbsLog{2}(), Af))..., Af)
        qfast = cover_objective(AbsLog{2}(), cover(AbsLog{2}(), Af; maxiter=10)..., Af)
        iszero(qopt) || push!(gen_ratios, qfast / qopt)
    end
    @test median(gen_ratios) < 1.02
end

# LSQR allocation should scale with support rather than matrix area.
@testset ":lsqr allocates in proportion to the support" begin
    function lsqr_alloc(n)
        rng = StableRNG(4)
        B = sprandn(rng, n, n, 3.5 / n)
        A = Symmetric(B + transpose(B))
        MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)   # compile before measuring
        return @allocated MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)
    end
    small, large = lsqr_alloc(200), lsqr_alloc(800)
    # Allow iteration growth and the superlinear fill of the refactorized
    # sparse preconditioner while rejecting an added dense workspace.
    @test large < 16 * small
end

@testset "MMC outer iteration reports its progress" begin
    rng = StableRNG(17)
    A = (X = exp.(randn(rng, 40, 40)); (X .+ X') ./ 2)
    _, s = MatrixCovers._symcover_min_abslog2(A)
    @test s.nouter == length(s.exits) == length(s.drops) == length(s.kkt) == length(s.θs)
    @test s.nouter <= 32
    @test all(in((:stable, :decrease, :linesearch, :maxiter)), s.exits)
    # With room to converge, no outer pass runs out of Newton steps.
    @test all(!=(:maxiter), s.exits)
    # θ starts at the default, escalates monotonically, and respects the cap.
    @test s.θs[1] == 1e2
    @test issorted(s.θs)
    @test s.θs[end] <= 1e8
    @test s.kkt[end] < 1e-8

    G = exp.(randn(rng, 40, 30))
    _, _, t = MatrixCovers._cover_min_abslog2(G)
    @test all(!=(:maxiter), t.exits)
    @test t.kkt[end] < 1e-8

    # The LSQR path caps escalation where its accuracy floor makes larger
    # weights useless.
    _, sl = MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr)
    @test sl.θs[end] <= 1e6
    @test sl.kkt[end] < 1e-8

    # Stopping far short of convergence without the active-set finish emits a warning.
    @test_logs (:warn, r"may not minimize the objective") match_mode=:any begin
        MatrixCovers._symcover_min_abslog2(A; maxouter=1, maxiter=1, polish=false)
    end

    # The initial θ must define a penalty.
    @test_throws "θ must exceed 1" MatrixCovers._symcover_min_abslog2(A; θ=1.0)

    # Keywords outside the documented set throw, including those of the internal
    # workers, and before the start is modified.
    @test_throws MethodError symcover_min(A; maxiters=3)
    @test_throws MethodError cover_min(A; polish=false)
    a0 = 2 .* symcover(A)
    a1 = copy(a0)
    @test_throws MethodError symcover_min!(a0, A; start=a0)
    @test a0 == a1
end

@testset "MMC drains multipliers of entries with small slack" begin
    # The (1,2) block is nearly rank one, H₁₁H₂₂/H₁₂² ≈ 1 + 6.4e-4, so entry
    # (1,2) has slack 3.2e-4 at the minimizer. Its multiplier drains by only
    # `2(θ-1)z` per update, holding the KKT residual near 1.6e-4 meanwhile.
    H = [8.567765848595938e18   1.678712474552239e20   1.2739305494462144e11  4.834432693545447e10
         1.678712474552239e20   3.2912739530914445e21  2.446339938313649e12   9.791207851386554e11
         1.2739305494462144e11  2.446339938313649e12   2.8559219495320074e18  1.7997017727682363e18
         4.834432693545447e10   9.791207851386554e11   1.7997017727682363e18  1.5610962633900933e18]
    obj(h, M) = sum(abs2, log.(h .* h' ./ M))
    d = 1 ./ sqrt.(diag(H))
    for M in (H, d .* H .* d'), linsolve in (:woodbury, :dense, :lsqr)
        h, s = @test_nowarn MatrixCovers._symcover_min_abslog2(M; linsolve)
        @test s.converged
        @test obj(h, M) ≈ 2537.034821 rtol=1e-9
        # Both diagonal constraints of the block are active; (1,2) is not.
        @test h[1]^2 ≈ M[1, 1] rtol=1e-10
        @test h[2]^2 ≈ M[2, 2] rtol=1e-10
        @test log(h[1] * h[2] / M[1, 2]) ≈ log(M[1, 1] * M[2, 2] / M[1, 2]^2) / 2 rtol=1e-6
    end

    # The penalty cap grows with precision, so a wider type converges to its
    # own tolerance instead of stopping at the `Float64` cap. The `:lsqr` path
    # needs a penalty above that cap to drain the (1,2) multiplier; the exact
    # dense solve drains it at a lower penalty.
    for linsolve in (:dense, :lsqr)
        h, s = @test_nowarn MatrixCovers._symcover_min_abslog2(Double64.(H); linsolve)
        @test eltype(h) === Double64
        @test s.converged
        @test s.kkt[end] <= 1000 * eps(Double64)
        linsolve === :lsqr && @test s.θs[end] > 1e8
        @test h[1]^2 ≈ H[1, 1] rtol=1e-25
        @test h[2]^2 ≈ H[2, 2] rtol=1e-25
    end
end

@testset "MMC :lsqr drains slack multipliers at the penalty cap" begin
    # Draining these multipliers needs a penalty above the `:lsqr` cap of 1e6.
    # With the penalty held at the cap they are zeroed directly; left to drain by
    # `2(θ-1)z` per update they hold the KKT residual at 6.2e-8.
    # Without the active-set finish (`polish=false`), slack multipliers are zeroed.
    # Whether the residual then reaches the tolerance depends on rounding (with the
    # forest preconditioner it can stall just above it); the solve warns exactly
    # when it does not. The default solve's finish certifies the result.
    A = banded_sparse_sym(StableRNG(1), 10_000, 3, 1.0)
    for fillbudget in (MatrixCovers.LSQR_FILL_BUDGET, 0)
        (a, s), logs = capture_logs() do
            MatrixCovers._symcover_min_abslog2(A; linsolve=:lsqr, fillbudget, polish=false)
        end
        @test isempty(logs) == s.converged
        @test all(l -> l.level == Base.CoreLogging.Warn && occursin("try a larger `θ`", l.message), logs)
        @test s.precond === (fillbudget == 0 ? :forest : :factor)
        @test s.nzeroed > 0
        @test maximum(s.θs) == 1e6
        @test s.kkt[end] < 1e-9
        _, sp = @test_logs symcover_min(AbsLog{2}(), A; fillbudget)
        @test MatrixCovers.converged(sp)
        @test cover_objective(AbsLog{2}(), a, A) ≈ 163679.149704 rtol=1e-9
        @test iscover(a, A)
    end

    # Dense supports: only positive multipliers on entries with slack are zeroed.
    # `-Inf` marks entries outside the support.
    C = [0.0 1.0 -Inf; 1.0 0.5 2.0; -Inf 2.0 0.0]
    x = [1.0, 0.25, 1.0]   # slack: (1,1) 2, (1,2) 0.25, (2,2) 0, (2,3) -0.75, (3,3) 2
    # The symmetric layout uses the upper triangle and leaves the rest alone.
    λ = [1.0 2.0 0.0; 9.0 3.0 4.0; 9.0 9.0 0.0]
    @test MatrixCovers._zero_slack_multipliers!(λ, x, 1e-8, MatrixCovers.Grid(C), true) == 2
    @test λ == [0.0 0.0 0.0; 9.0 3.0 4.0; 9.0 9.0 0.0]
    λ = [1.0 2.0 0.0; 2.0 3.0 4.0; 0.0 4.0 0.0]
    @test MatrixCovers._zero_slack_multipliers!(λ, [x; x], 1e-8, MatrixCovers.Grid(C), false) == 3
    @test λ == [0.0 0.0 0.0; 0.0 3.0 4.0; 0.0 4.0 0.0]
    # Slack at or below the threshold keeps its multiplier.
    λ = [1.0 2.0 0.0; 2.0 3.0 4.0; 0.0 4.0 0.0]
    @test MatrixCovers._zero_slack_multipliers!(λ, x, 2.0, MatrixCovers.Grid(C), true) == 0

    # A problem whose multipliers drain below the cap zeroes none.
    H = [4.0 1.0; 1.0 9.0]
    _, sh = MatrixCovers._symcover_min_abslog2(H; linsolve=:lsqr)
    @test sh.nzeroed == 0
end

@testset "MMC asymmetric solves stop at a stall when the polish follows" begin
    # On this matrix the multiplier iteration stalls at the penalty cap with
    # positive multipliers on slack entries. With `zeroslack` it zeroes them and
    # continues; by default the asymmetric worker stops there and leaves the
    # finish to the active-set method, reaching the same cover in fewer solves.
    A = exp.(randn(StableRNG(4), 600, 600))
    a0, b0, s0 = MatrixCovers._cover_min_abslog2(A; zeroslack=true)
    @test s0.nzeroed > 0
    @test s0.converged
    a1, b1, s1 = MatrixCovers._cover_min_abslog2(A)
    @test s1.nzeroed == 0
    @test s1.converged
    @test s1.nsolves < s0.nsolves
    # The objective is flat at the minimizer, so the products agree only to
    # about the square root of the objective tolerance.
    @test cover_objective(AbsLog{2}(), a1, b1, A) ≈ cover_objective(AbsLog{2}(), a0, b0, A) rtol=1e-10
    @test a1 .* b1' ≈ a0 .* b0' rtol=1e-7
    @test iscover(a1, b1, A)
    # Without the polish the iteration keeps zeroing. Whether it then reaches the
    # tolerance depends on rounding; it warns exactly when it does not.
    (_, _, s2), logs = capture_logs() do
        MatrixCovers._cover_min_abslog2(A; polish=false)
    end
    @test s2.nzeroed > 0
    @test isempty(logs) == s2.converged
    @test all(l -> l.level == Base.CoreLogging.Warn && occursin("try a larger `θ`", l.message), logs)
end

@testset "MMC multiplier update is exact on an analytic problem" begin
    # A = [1 e; e 1]: the (1,2) constraint is active with multiplier λ* = 2, and
    # the violation contracts by exactly 2/(θ+1) per multiplier update.
    A2 = [1.0 exp(1.0); exp(1.0) 1.0]
    a2, s2 = MatrixCovers._symcover_min_abslog2(A2; linsolve=:dense, θ=1e2)
    @test s2.converged
    @test a2[1] * a2[2] ≈ exp(1.0)
    v = s2.kkt
    @test all(k -> isapprox(v[k+1] / v[k], 2 / 101; rtol=1e-3), 1:3)
    # Contraction beats the tenfold target, so θ never escalates.
    @test all(==(1e2), s2.θs)
end

@testset "covariance under power-of-two rescaling" begin
    # Power-of-two `d` makes the rescaled matrix exact, but the covers are
    # covariant only to round-off (`symcover`) or solver accuracy (`*_min`).
    A2 = [-0.56 -1.1; -1.1 19.66]
    A3 = [0.5 1.3 -1.68; 1.3 8.68 -2.85; -1.68 -2.85 7.78]
    for (A, d) in ((A2, [8.0, 1.0]), (A2, [2.0, 1.0]), (A3, [8.0, 1.0, 1.0]), (A3, [2.0, 1.0, 1.0]))
        Ã = A ./ (d * d')
        @test Ã .* (d * d') == A
        @test symcover(Ã) .* d ≈ symcover(A) rtol=1e-12
        @test first(symcover_min(Ã)) .* d ≈ first(symcover_min(A)) rtol=1e-6
    end
    for seed in 1:3
        rng = StableRNG(seed)
        n = 30
        B = randn(rng, n, n)
        A = B + B' + 3I
        d = 2.0 .^ round.(Int, 4 * log2(10) .* randn(rng, n))
        e = 2.0 .^ round.(Int, 4 * log2(10) .* randn(rng, n))
        Ã = A ./ (d * d')
        @test symcover(Ã) .* d ≈ symcover(A) rtol=1e-12
        @test first(symcover_min(Ã)) .* d ≈ first(symcover_min(A)) rtol=1e-6
        a, b = cover_min(A)
        ã, b̃ = scales(cover_min(A ./ (d * e')))
        @test (ã * b̃') .* (d * e') ≈ a * b' rtol=1e-6
    end
end

@testset "factors that vary geometrically along a band" begin
    toep(n, sub, dia, sup) = spdiagm(-1 => fill(sub, n - 1), 0 => fill(dia, n), 1 => fill(sup, n - 1))
    # Interior row factors decay by sqrt(sub/sup) per row.
    A = toep(200, 1.0, 7.0, 2.0)
    a, b = cover_min(A)
    @test iscover(a, b, A)
    @test all(i -> isapprox(a[i+1] / a[i], sqrt(1 / 2); rtol=1e-6), 50:150)
    @test maximum(abs, diff(log.(scales(cover_min(toep(200, 1.0, 7.0, 1.0)))[1]))) < 1e-6

    # Here the factors span about 690 decades, beyond Float64's range.
    B = toep(70, 1.0, 1.0, 1e20)
    msg = "not representable in Float64"
    @test_throws "cover_min: the scale factors computed for `A` are $msg" cover_min(B)
    @test_throws "cover_min: the scale factors computed for `A` are $msg" cover_min(B; linsolve=:dense)
    @test_throws "cover: the scale factors computed for `A` are $msg" cover(B)
    @test_throws "cover: the scale factors computed for `A` are $msg" cover(Matrix(B))
    @test_throws "soft_cover: the scale factors computed for `A` are $msg" soft_cover(B)
    @test_throws "soft_cover: the scale factors computed for `A` are $msg" soft_cover(AbsLog{2}(), B)
    @test_throws "initialize_cover: the scale factors computed for `A` are $msg" initialize_cover(B; strategy=:unconstrained)
    # The geometric-mean start does not propagate scales along the band.
    @test iscover(cover(B; start=:geomean)..., B)
    # BigFloat's exponent range holds the minimal cover.
    Bbig = big.(B)
    a, b = cover_min(Bbig)
    @test iscover(a, b, Bbig)
    @test log10(maximum(a) / minimum(a)) > 616

    @test_throws "cover requires finite entries, got abs(A[1, 1]) = Inf" cover(sparse([Inf 1; 1 1]))
    @test_throws "cover requires finite entries, got abs(A[1, 1]) = NaN" cover([NaN 1; 1 1])
end

@testset "MMC transversal-tight difference grid" begin
    MC = MatrixCovers
    rng = StableRNG(3)
    # The `:woodbury` path solves the difference grid; `:dense` the edge list.
    A = exp.(randn(rng, 12, 12))
    A[2, 5] = A[7, 1] = A[9, 9] = 0
    a1, b1, s1 = MC._cover_min_abslog2(A; transversal=true, linsolve=:woodbury)
    a2, b2, s2 = MC._cover_min_abslog2(A; transversal=true, linsolve=:dense)
    @test s1.linsolve === :woodbury && s2.linsolve === :dense
    @test a1 .* b1' ≈ a2 .* b2' rtol=1e-8
    @test iscover(a1, b1, A) && iscover(a2, b2, A)

    # Kernels agree with those of the equivalent edge list.
    m, n, N = 7, 5, 9
    C = randn(rng, m, n)
    C[1, 2] = C[4, 4] = C[6, 1] = -Inf
    # Unknown 3 is both a row and a column unknown; the entry pairing it with
    # itself lies outside the support.
    rowidx = [1, 2, 3, 4, 5, 1, 2]
    colidx = [6, 7, 8, 9, 3]
    C[3, 5] = -Inf
    grid = MC.DiffGrid{Float64}(C, rowidx, colidx)
    pos = [(i, j) for j in 1:n for i in 1:m if isfinite(C[i, j])]
    elist = MC.EdgeList{Float64}([(rowidx[i], colidx[j]) for (i, j) in pos],
                                 [C[i, j] for (i, j) in pos], -1.0)
    x = randn(rng, N)
    λg = zeros(m, n)
    for (i, j) in pos
        λg[i, j] = rand(rng) < 0.5 ? 0.0 : rand(rng)
    end
    λe = [λg[i, j] for (i, j) in pos]
    θ = 10.0
    sscale, bscale = inv(2θ), inv(2(θ - 1))
    @test MC._fal(x, θ, λg, sscale, bscale, grid, false) ≈ MC._fal(x, θ, λe, sscale, bscale, elist, false)
    patg = falses(m, n)
    pate = falses(length(pos))
    fg = zeros(N)
    fe = zeros(N)
    MC._assemble_difference!(fg, patg, x, θ, λg, bscale, true, grid)
    MC._assemble_difference!(fe, pate, x, θ, λe, bscale, true, elist)
    @test fg ≈ fe
    @test [patg[i, j] for (i, j) in pos] == pate && count(patg) == count(pate)
    @test MC._violated_pairs!(Tuple{Int,Int}[], patg, grid) == MC._violated_pairs!(Tuple{Int,Int}[], pate, elist)
    patg = Matrix(patg)
    vg, okg = MC._falpat(x, θ, λg, sscale, bscale, patg, grid, false)
    ve, oke = MC._falpat(x, θ, λe, sscale, bscale, pate, elist, false)
    @test vg ≈ ve && okg && oke
    patg[1, 1] = !patg[1, 1]
    pate[1] = !pate[1]
    @test !MC._falpat(x, θ, λg, sscale, bscale, patg, grid, false)[2]
    @test !MC._falpat(x, θ, λe, sscale, bscale, pate, elist, false)[2]
    @test MC._update_multipliers!(λg, x, θ, 1e-3, grid, false) == MC._update_multipliers!(λe, x, θ, 1e-3, elist, false)
    @test [λg[i, j] for (i, j) in pos] == λe
    @test all(iszero, λg[.!isfinite.(C)])
    @test MC._zero_slack_multipliers!(λg, x, 1e-3, grid, false) == MC._zero_slack_multipliers!(λe, x, 1e-3, elist, false)
    @test [λg[i, j] for (i, j) in pos] == λe
    @test MC._mark_supported!(falses(N), grid) == MC._mark_supported!(falses(N), elist)
    @test_throws "a difference grid has no symmetric layout" MC._fal(x, θ, λg, sscale, bscale, grid, true)
    @test_throws "a uniform shift cannot restore feasibility" MC._boost_shift(x, grid, false)
end
