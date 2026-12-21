using MatrixCovers: ActiveSetStats, AugmentedLagrangianStats, BalancedCoverStats, ExternalSolverStats,
                    LeastSquaresStats, MultistartStats, PowerMeanStats

@testset "stats display" begin
    plain(x; kw...) = sprint((io, x) -> show(IOContext(io, kw...), MIME"text/plain"(), x), x)
    oneline(x) = sprint(show, x)
    isoneline(x) = !occursin('\n', oneline(x))

    # Every solver family, on a matrix whose solves converge.
    A = [4.0 1 0 2; 1 3 1 0; 0 1 5 1; 2 0 1 2]
    for st in (last(soft_cover(A)), last(soft_symcover(A + A')), last(cover_min(A)),
               last(cover_transversal(PowerMean{2}(), A)), last(soft_cover(AbsLog{2}(), A)))
        str = plain(st)
        @test startswith(str, string(nameof(typeof(st))))
        @test isoneline(st)
        if !(st isa LeastSquaresStats)
            @test occursin(": converged", str)
            @test startswith(oneline(st), string(nameof(typeof(st)), "(converged, "))
        end
    end

    pm = PowerMeanStats{Float64}(true, 1e-12, 3.3e-16, 8.5e-14, 10, true, 6, 1, 16, 6, :dense)
    @test plain(pm) == """
        PowerMeanStats{Float64}: converged
          imbalance   3.3e-16 (tol 1.0e-12)
          iterations  10 power-mean updates, 6 Newton steps
          polish      1 pass, largest shift 8.5e-14
          linsolve    :dense, 6 factorizations, 16 passes over the support"""
    @test oneline(pm) == "PowerMeanStats(converged, imbalance 3.3e-16, tol 1.0e-12, 16 iterations)"
    pm0 = PowerMeanStats{Float32}(false, 1f-5, 2f-3, 0, 50, false, 0, 0, 0, 0, :none)
    @test plain(pm0) == """
        PowerMeanStats{Float32}: not converged
          imbalance   0.002 (tol 1.0e-5)
          iterations  50 power-mean updates, 0 Newton steps
          polish      did not run"""

    al(; converged=true, kkt=[0.1, 1e-6, 1e-14], polish=nothing) =
        AugmentedLagrangianStats{Float64}(converged, 1e-13, length(kkt), kkt, fill(100.0, length(kkt)),
                                          fill(:decrease, length(kkt)), zeros(length(kkt)), polish,
                                          :lsqr, 9, 40, fill(4, 9), 0, 0, :forest, 2, 7, 0, 0.0, 0)
    @test plain(al()) == """
        AugmentedLagrangianStats{Float64}: converged
          KKT residual  1.0e-14 (tol 1.0e-13)
          updates       3 multiplier updates: KKT from 0.1, penalty weight 100.0 → 100.0
          inner exits   3 :decrease
          linsolve      :lsqr, 9 solves, 40 LSQR iterations; preconditioner :forest, 2 factorizations"""
    cert = ActiveSetStats{Float64}(true, 5, 2e-14, 3e-12, 0.0, 1e-10)
    st = al(; kkt=[0.1, 1e-9], polish=cert)
    @test occursin(": converged (certified by the active-set finish)\n", plain(st))
    @test occursin("\n  active set    certified after 5 steps; primal 2.0e-14 (tol 3.0e-12), dual 0.0 (tol 1.0e-10)\n",
                   plain(st))
    @test oneline(st) == "AugmentedLagrangianStats(converged, residual 2.0e-14, tol 3.0e-12, 2 iterations)"
    st = al(; converged=false, polish=ActiveSetStats{Float64}(false, 7, NaN, 3e-12, NaN, 1e-10))
    @test occursin(": not converged (active-set finish not certified)\n", plain(st))
    @test occursin("\n  active set    not certified after 7 steps\n", plain(st))
    @test occursin("\n  updates   0 multiplier updates (tol 1.0e-13)\n", plain(al(; converged=false, kkt=Float64[])))
    @test plain(cert) == """
        ActiveSetStats{Float64}: certified after 5 steps
          primal  2.0e-14 (tol 3.0e-12)
          dual    0.0 (tol 1.0e-10)"""
    @test oneline(cert) == "ActiveSetStats(certified after 5 steps; primal 2.0e-14 (tol 3.0e-12), dual 0.0 (tol 1.0e-10))"

    bal(; converged=true, stalled=false, step=1.5e-8, linsolve=:cholesky) =
        BalancedCoverStats{Float64}(converged, stalled, 1e-9, 7.6e-16, step, 36, 36, 16, 1, 6, true, 1,
                                    linsolve)
    @test plain(bal()) == """
        BalancedCoverStats{Float64}: converged
          gradnorm    7.6e-16 (tol 1.0e-9)
          iterations  36 Newton steps, last step 1.5e-8
          active set  16 activations, 1 release, 6 active at the solution
          blocks      1 fully indecomposable block, max-balanced
          linsolve    :cholesky, 36 factorizations"""
    st = bal(; converged=false, stalled=true, step=NaN, linsolve=:none)
    @test startswith(plain(st), "BalancedCoverStats{Float64}: stalled (not converged)\n")
    @test occursin("\n  iterations  36 Newton steps\n", plain(st))
    @test !occursin("linsolve", plain(st))
    @test startswith(oneline(st), "BalancedCoverStats(stalled, ")
    @test startswith(plain(bal(; converged=false)), "BalancedCoverStats{Float64}: not converged (reached maxiter)\n")

    ls = LeastSquaresStats(:lsqr, 16, 0, 0, :factor, 100, 1e3)
    @test plain(ls) == """
        LeastSquaresStats: one linear least-squares solve
          linsolve  :lsqr, 16 LSQR iterations; preconditioner :factor"""
    @test oneline(ls) == "LeastSquaresStats(:lsqr, 16 LSQR iterations; preconditioner :factor)"

    ext = ExternalSolverStats(:HiGHS, [:OPTIMAL, :OPTIMAL], [55.51784, 267.32414], [133, 0], [0.003, 0.0015])
    @test plain(ext) == """
        ExternalSolverStats: HiGHS, 2 stages, all solved
          stage  status   objective  iterations  time (s)
              1  OPTIMAL    55.5178         133     0.003
              2  OPTIMAL    267.324           0    0.0015"""
    @test oneline(ext) == "ExternalSolverStats(HiGHS: OPTIMAL, OPTIMAL; 0.0045 s)"
    ext0 = ExternalSolverStats(:HiGHS, Symbol[], Float64[], Int[], Float64[])
    @test plain(ext0) == "ExternalSolverStats: HiGHS, 0 stages"
    @test oneline(ext0) == "ExternalSolverStats(HiGHS, 0 stages)"

    ipopt = ExternalSolverStats(:Ipopt, [:LOCALLY_SOLVED], [1.0], [12], [0.01])
    ms = MultistartStats{ExternalSolverStats,Float64}([:diagonal, :rand1], [ipopt, ipopt], [352.42739, 352.5],
                                                      2, [:rand2])
    @test plain(ms) == """
        MultistartStats: 2 refined starts, selected :rand1; 1 failed: :rand2
            :diagonal  352.427  ExternalSolverStats(Ipopt: LOCALLY_SOLVED; 0.01 s)
          * :rand1       352.5  ExternalSolverStats(Ipopt: LOCALLY_SOLVED; 0.01 s)"""
    @test oneline(ms) == "MultistartStats(selected :rand1 of 2 starts; ExternalSolverStats(Ipopt: LOCALLY_SOLVED; 0.01 s))"
    # With `:limit`, a long list shows the first starts and the selected one.
    n = 30
    ms = MultistartStats{PowerMeanStats{Float64},Float64}(Symbol.(:rand, 1:n), fill(pm, n), collect(1.0:n), 20,
                                                          Symbol[])
    @test count(==('\n'), plain(ms)) == n
    str = plain(ms; limit=true)
    lines = split(str, '\n')
    @test length(lines) == 1 + 10 + 3
    @test lines[12] == "    ⋮" && lines[end] == "    ⋮ (10 more)"
    @test startswith(lines[13], "  * :rand20  ")
end
