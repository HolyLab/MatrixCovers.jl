using MatrixCovers
using MatrixCovers: foreach_support, foreach_support_sym, unconstrained_min!, tighten_cover!
using MatrixCovers: ncomponents, support_components
using JuMP, HiGHS, Ipopt   # triggers MatrixCoversJuMPExt and MatrixCoversIpoptExt extensions
using SparseArrays
using Unitful       # triggers MatrixCoversUnitfulExt extension
using LinearAlgebra
using OffsetArrays
using StaticArrays: SMatrix, MVector
using DoubleFloats: Double64
using Statistics: median
using Random: MersenneTwister, randperm
using StableRNGs: StableRNG
using Aqua
using ExplicitImports
using Test

include("helpers.jl")               # isbalanced, covaries, PENALTIES

@testset "MatrixCovers.jl" begin

    include("penalties.jl")         # cover_objective
    include("support.jl")           # foreach_support(_sym) traversal
    include("iscover.jl")           # the cover predicate
    include("heuristic_covers.jl")  # symcover/cover and their internals
    include("pow2_covers.jl")       # symcover_exponents and pow2=true: power-of-two factors
    include("gram_covers.jl")       # gramcover/gramcover!: symmetric covers of A'*W*A
    include("soft_covers.jl")       # soft_symcover/soft_cover for AbsLog and AbsLinear
    include("powermean.jl")         # the PowerMean soft covers (the soft default)
    include("noise_cover.jl")       # noise_cover: scalings from variance estimates
    include("initializers.jl")      # initialize_symcover/initialize_cover strategies
    include("sparse_cholesky.jl")   # the CHOLMOD driver and the multi-array eachindex helper
    include("tree_cholesky.jl")     # the fill-free forest factorization behind the LSQR preconditioner
    include("minimal_covers.jl")    # the *_min family (native solvers)
    include("transversal.jl")       # cover_transversal and the maximum-product transversal
    include("balanced.jl")          # cover_transversal with a PowerMean penalty and a target
    include("maxbalance.jl")        # cover_transversal(PowerMean; maxbalance=true): max-balanced blocks
    include("active_set.jl")        # exact solution of stalled AbsLog{2} minimal covers
    include("storage_types.jl")     # sparse/structured/wrapped storage vs dense reference
    include("element_types.jl")     # Float32/BigFloat: eltype-scaled internal tolerances
    include("extensions.jl")        # JuMP/HiGHS and Ipopt solvers, missing-extension hints
    include("unitful.jl")           # dimensional covers via the Unitful extension
    include("invariants.jl")        # shared conventions checked across every notion
    include("stats_display.jl")     # show methods of the solver statistics

    Aqua.test_all(MatrixCovers)

    @testset "ExplicitImports" begin
        # Public-name checks require Julia 1.11. Extensions may use package internals.
        internals = (:_cover_min_abslog2, :_symcover_min_abslog2,
                     :_prepare_cover_start!, :_prepare_symcover_start!,
                     :_prepare_soft_cover_start!, :_prepare_soft_symcover_start!,
                     :foreach_support, :foreach_support_sym,
                     :cover_min_jump, :symcover_min_jump, :cover_transversal_jump, :check_solved,
                     :require_abs_symmetric,
                     :_edge_list, :_sym_edge_list, :_degrees, :_support_components,
                     :_balance_cover!, :inflate_feasible!,
                     :_balance_bipartite_sym!, :_sym_support,
                     :_max_product_transversal, :_row_support)
        # External non-public names with no usable public equivalent.
        foreign = (:FreeUnits, :Unit, :Units, :Optimizer, :Experimental, :register_error_hint,
                   :RefValue, :getcolptr, :LibSuiteSparse, :TRUE,
                   :SuiteSparse_config_malloc_func_set, :SuiteSparse_config_calloc_func_set,
                   :SuiteSparse_config_realloc_func_set, :SuiteSparse_config_free_func_set)
        test_explicit_imports(
            MatrixCovers;
            all_explicit_imports_are_public = VERSION >= v"1.11" ?
                (; ignore = (internals..., foreign...)) : false,
            all_qualified_accesses_are_public = VERSION >= v"1.11" ?
                (; ignore = (internals..., foreign...)) : false,
        )
    end

    # Aqua checks the package alone; the extensions need their own sweep.
    @testset "method ambiguities" begin
        @test isempty(detect_ambiguities(MatrixCovers; recursive=true))
        for extname in (:MatrixCoversJuMPExt, :MatrixCoversIpoptExt, :MatrixCoversUnitfulExt)
            ext = Base.get_extension(MatrixCovers, extname)
            @test ext !== nothing
            @test isempty(detect_ambiguities(MatrixCovers, ext; recursive=true))
        end
    end

end
