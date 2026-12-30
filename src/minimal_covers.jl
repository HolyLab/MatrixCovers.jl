# Objective-minimal hard covers. `AbsLog{2}` is native; extensions provide the
# other penalties.

# ============================================================
# Solver defaults
# ============================================================

# Augmented-Lagrangian defaults. The KKT tolerance is in units of `eps` of the
# working type.
const AL_PENALTY = 1e2
const AL_MAXOUTER = 32
const AL_MAXITER = 40
const AL_TOL_EPS = 1000

# Default storage limit, in bytes, for the LSQR Cholesky preconditioner.
# Tripping this switches to spanning-forest preconditioning, which has no fill
# but needs more iterations for convergence.
const LSQR_FILL_BUDGET = 1 << 30

# Largest predicted numeric-factorization flop count per stored entry of the
# support for which the LSQR Cholesky preconditioner is used. Above it,
# repeated refactorization of the preconditioner costs more than the extra
# LSQR iterations of spanning-forest preconditioning.
const LSQR_FLOP_BUDGET = 8.0e3

# The keywords of the native `AbsLog{2}` solvers, with their defaults: those that
# choose the linear solver, which the soft covers accept, and the full set of the
# minimal covers and `cover_transversal`. Public methods pass user keywords
# through these functions, so that any other keyword throws a `MethodError`; the
# workers `_symcover_min_abslog2` and `_cover_min_abslog2` apply `_auglag_options`
# again to fill in the defaults for internal callers. `tol = nothing` selects the
# tolerance `AL_TOL_EPS * eps` of the working type.
_auglag_linsolve_options(; linsolve::Symbol=:auto, fillbudget::Real=LSQR_FILL_BUDGET,
                         flopbudget::Real=LSQR_FLOP_BUDGET) = (; linsolve, fillbudget, flopbudget)
_auglag_options(; θ::Real=AL_PENALTY, maxouter::Int=AL_MAXOUTER, maxiter::Int=AL_MAXITER,
                tol::Union{Real,Nothing}=nothing, kwargs...) =
    (; θ, maxouter, maxiter, tol, _auglag_linsolve_options(; kwargs...)...)

# ============================================================
# Public interface
# ============================================================

"""
    a, stats = symcover_min(ρ, A; kwargs...)
    a, stats = symcover_min(A; kwargs...)

Return the symmetric hard cover of `A` that minimizes the penalty `ρ`: the
vector `a` minimizing `∑ ρ(log(a[i]*a[j]) - log|A[i,j]|)` over the nonzero
entries of `A`, subject to `a[i]*a[j] >= |A[i,j]|`. The default penalty is
`AbsLog{2}()`, which gives the ℓ₂-minimal cover.

Supported ρ values:
- `AbsLog{2}()`: native.
- `AbsLog{1}()`: requires JuMP and HiGHS.
- `AbsLinear{1}()` and `AbsLinear{2}()`: require JuMP and Ipopt and return the
  best local minimum found from `strategies`, a collection of
  [`initialize_symcover`](@ref) strategy names (default
  `(:hardcover, :diagonal, :leaveout)`; a strategy that cannot build a start is
  skipped).

The `AbsLog` objectives are convex in the logarithms of the scales, so their
local minima are global. When the `AbsLog{1}` minimum is not unique, the method
returns the minimizer with the smallest `AbsLog{2}` objective.

`stats` is an [`AbstractCoverStats`](@ref MatrixCovers.AbstractCoverStats);
[`MatrixCovers.converged(stats)`](@ref MatrixCovers.converged) reports whether
`a` meets the solver's stopping criterion. The native solver warns when it does
not, and returns a cover of `A` that may not minimize the objective. JuMP-backed
solves throw a [`SolverFailure`](@ref MatrixCovers.SolverFailure) instead.

# Extended help

The native solver accepts `θ` (initial augmented-Lagrangian penalty, default
`$(AL_PENALTY)`), `maxouter` (multiplier updates, default `$(AL_MAXOUTER)`; `0` returns the
unconstrained fit, shifted to cover `A`, with `converged(stats) == false` and no
warning), `maxiter` (Newton steps per update), `tol` (the tolerance
on the KKT residual, default `$(AL_TOL_EPS)*eps` of the working type), `fillbudget` and
`flopbudget` (see below), and `linsolve`:

- `:dense` factorizes dense normal equations at O(n³) per Newton step.
- `:woodbury` handles nearly dense `Float64` support as a sparse correction. It
  requires at most `n ÷ 4` missing entries per row and `4n` in total.
- `:lsqr` is matrix-free with O(nnz) work per iteration and is the sparse-matrix
  default.
- `:auto` chooses `:woodbury` when supported, `:lsqr` when the stored support
  fills at most a quarter of the grid, and `:dense` otherwise.

The solver increases `θ` when the KKT residual contracts slowly, and when a
positive multiplier remains on an entry with slack.

The budgets choose the preconditioner of `:lsqr`. For `Float64`, it is a sparse
Cholesky factorization when the factor's predicted storage is at most
`fillbudget` bytes (default `$(LSQR_FILL_BUDGET)`) and its predicted flop count is at most
`flopbudget` (default `$(LSQR_FLOP_BUDGET)`) times the number of stored entries in the support
of `A`, counting each symmetric off-diagonal pair twice, as `nnz` does for a
fully stored matrix. Otherwise, and for every other element type, it is a
factorization of a maximum-weight spanning forest of the couplings among
entries whose constraints are active, together with the diagonal contributions
of all entries; this factorization has no fill and needs no budget.
`fillbudget=Inf` and `flopbudget=Inf` together always select the Cholesky
preconditioner; `fillbudget=0` or `flopbudget=0` always select the
spanning-forest one. The same budgets apply to the active-set method that
finishes an unconverged solve (see [`cover_min`](@ref)): graph-Laplacian
systems whose sparse Cholesky factor would exceed them are solved by conjugate
gradients instead.

If the solver warns that the result may not minimize the objective, follow the
advice in the warning: increase `maxouter` when the update limit was reached,
and `θ` when the residual stopped contracting before the limit. A caller who
accepts a larger residual can pass a larger `tol`, or compare
[`MatrixCovers.residual(stats)`](@ref MatrixCovers.residual) with its own
threshold.

When `converged(stats)` is `true`, the result typically matches the exact minimizer to a
relative accuracy of about `1e-8`, and occasionally only `1e-7`: the stopping
test measures feasibility and complementary slackness but not stationarity.
Scale covariance holds to the same accuracy. For a diagonal rescaling
`A ./ (d * d')`, the result approximates `symcover_min(A) ./ d` but does not
equal it bitwise, even when every `d[i]` is a power of two.

The native solver computes in `Float64` for narrower input types, then converts
the result to the required element type.

See also: [`cover_min`](@ref), [`symcover`](@ref), [`symcover_min!`](@ref).
"""
function symcover_min end
symcover_min(A::AbstractMatrix; kwargs...) = symcover_min(AbsLog{2}(), A; kwargs...)

"""
    a, b, stats = cover_min(ρ, A; kwargs...)
    a, b, stats = cover_min(A; kwargs...)

Return the asymmetric hard cover of `A` that minimizes the penalty `ρ`:
vectors `a`, `b` minimizing `∑ ρ(log(a[i]*b[j]) - log|A[i,j]|)` over the
nonzero entries of `A`, subject to `a[i]*b[j] >= |A[i,j]|`. The default penalty
is `AbsLog{2}()`, which gives the ℓ₂-minimal cover.

The objective and the constraints depend only on the products `a[i]*b[j]`,
which do not change when `a` is multiplied by `λ` and `b` divided by `λ` on one
connected component of the support of `A`. The returned factors are fixed by
the balance convention `∑ n_i log a[i] = ∑ m_j log b[j]` within each
component, where `n_i` and `m_j` are the nonzero counts of row `i` and
column `j`.

The factors of a nonsymmetric band matrix can vary geometrically along the
band. For the tridiagonal Toeplitz matrix with subdiagonal `s` and
superdiagonal `u`, the `AbsLog{2}` minimizer has `a[i+1]/a[i] ≈ sqrt(s/u)`, so
for `n = 1000` and `s/u = 1/2` the entries of `a` span about 150 decades. The
products `a[i]*b[j]` are unaffected, but quantities that combine factors from
distant rows or columns, such as `norm(a)`, inherit the spread.
[`cover`](@ref) and [`soft_cover`](@ref) behave the same way. Factors outside
the floating-point range throw an error; converting `A` to `BigFloat` extends
the range.

Supported ρ values, `stats`, and the failure behavior are as for
[`symcover_min`](@ref):
- `AbsLog{2}()`: native.
- `AbsLog{1}()`: requires JuMP and HiGHS.
- `AbsLinear{1}()` and `AbsLinear{2}()`: require JuMP and Ipopt and return the
  best local minimum found from `strategies`, a collection of
  [`initialize_cover`](@ref) strategy names (default `(:hardcover, :unconstrained)`).

The `AbsLog` objectives are convex in the logarithms of the scales, so their
local minima are global. When the `AbsLog{1}` minimum is not unique, the method
returns the minimizer with the smallest `AbsLog{2}` objective.

# Extended help

The native solver accepts the same `θ`, `maxouter`, `maxiter`, `tol`,
`fillbudget`, `flopbudget`, and `linsolve` keywords as [`symcover_min`](@ref). For
`:woodbury`, an `m × n` matrix may omit at most
`min(m,n) ÷ 4` entries per row or column and `4 * max(m,n)` entries in total.
`:dense` costs O((m+n)³) per Newton step; sparse matrices default to `:lsqr`.
The accuracy and scale covariance of the result are as described for
[`symcover_min`](@ref). For `A ./ (d * e')`, the products `a[i]*b[j]`
approximate those of `cover_min(A)` divided by `d[i]*e[j]`.

When the multiplier iteration stops before its KKT residual reaches the
tolerance, an active-set method (the dual method of Goldfarb and Idnani)
continues from its result. The entries that are tight at the solution form a
graph. Each step minimizes the objective with the entries of a spanning forest
of this graph held tight, which requires solving a sparse graph-Laplacian
system with one unknown per tree. The method ends when the KKT conditions hold
to rounding error, which makes the result the exact minimizer; `stats.polish`
records the outcome. If the method fails, the solver returns the multiplier
iterate and warns.

See also: [`symcover_min`](@ref), [`cover`](@ref), [`cover_min!`](@ref).
"""
function cover_min end
cover_min(A::AbstractMatrix; kwargs...) = cover_min(AbsLog{2}(), A; kwargs...)

"""
    a, stats = symcover_min!(ρ, a, A; kwargs...)
    a, stats = symcover_min!(a, A; kwargs...)

Refine the symmetric hard cover `a` in place. The no-ρ form uses `AbsLog{2}()`;
supported penalties, keywords, `stats`, and failure behavior match
[`symcover_min`](@ref).

`a` must cover `A` and be positive on supported rows. Unsupported scales are
ignored on input and set to zero. Use [`initialize_symcover`](@ref) or
[`symcover`](@ref) to construct a start.

The `AbsLog` result is independent of the start. For `AbsLog{1}`, ties are broken
by the `AbsLog{2}` objective. Local minima under `AbsLinear` can depend on the
start.

See also: [`initialize_symcover`](@ref), [`symcover_min`](@ref), [`cover_min!`](@ref).
"""
function symcover_min! end
symcover_min!(a::AbstractVector, A::AbstractMatrix; kwargs...) =
    symcover_min!(AbsLog{2}(), a, A; kwargs...)

"""
    a, b, stats = cover_min!(ρ, a, b, A; kwargs...)
    a, b, stats = cover_min!(a, b, A; kwargs...)

Refine the asymmetric hard cover `(a, b)` in place. The start must cover `A` and
be positive on supported rows and columns; unsupported scales are zeroed. The
no-ρ form uses `AbsLog{2}()`; supported penalties, keywords, `stats`, and
failure behavior match [`cover_min`](@ref).

Equivalent starts `(λ*a, b/λ)` give the same balanced result.

See also: [`initialize_cover`](@ref), [`cover_min`](@ref), [`symcover_min!`](@ref).
"""
function cover_min! end
cover_min!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix; kwargs...) =
    cover_min!(AbsLog{2}(), a, b, A; kwargs...)

# Symmetric `AbsLog{2}` hard cover using a one-sided quadratic penalty on
# `z_ij = α_i + α_j - log|A_ij|`:
#
#   f_θ(α) = ∑_{ij ∈ support} w(z_ij) z_ij²,   w = 1 for z ≥ 0, θ for z < 0.
#
# Each `θ` stage freezes the weights, solves the normal equations, and uses a
# backtracking line search. A final uniform shift restores feasibility.
# The solver keywords of the `AbsLog{2}` methods pass through to
# `_auglag_options`, which holds their defaults.
function symcover_min(::AbsLog{2}, A::AbstractMatrix; kwargs...)
    a, nt = _symcover_min_abslog2(A; _auglag_options(; kwargs...)...)
    return a, AugmentedLagrangianStats(A, nt)
end

# Asymmetric counterpart on stacked log scales `(α; β)`. The solve pins the
# global gauge; `_cover_min_abslog2` regularizes and balances the remaining
# component gauges.
function cover_min(::AbsLog{2}, A::AbstractMatrix; kwargs...)
    a, b, nt = _cover_min_abslog2(A; _auglag_options(; kwargs...)...)
    return a, b, AugmentedLagrangianStats(A, nt)
end

# The convex objective has the same result from every valid start.
function symcover_min!(::AbsLog{2}, a::AbstractVector, A::AbstractMatrix; kwargs...)
    opts = _auglag_options(; kwargs...)
    _prepare_symcover_start!(a, A)
    anew, nt = _symcover_min_abslog2(A; start=a, opts...)
    a .= anew
    return a, AugmentedLagrangianStats(A, nt)
end

function cover_min!(::AbsLog{2}, a::AbstractVector, b::AbstractVector, A::AbstractMatrix; kwargs...)
    opts = _auglag_options(; kwargs...)
    _prepare_cover_start!(a, b, A)
    anew, bnew, nt = _cover_min_abslog2(A; start=(a, b), opts...)
    a .= anew
    b .= bnew
    return a, b, AugmentedLagrangianStats(A, nt)
end

# Multistart drivers for the `AbsLinear` kernels in MatrixCoversIpoptExt.
function symcover_min(ρ::AbsLinear, A::AbstractMatrix; strategies=SYMCOVER_MIN_STRATEGIES)
    ax = axes(A, 1)
    axes(A, 2) == ax || throw(ArgumentError("symcover_min requires a square matrix"))
    isempty(strategies) &&
        throw(ArgumentError("symcover_min: `strategies` must name at least one starting cover"))
    T = float(real(eltype(A)))
    a0 = similar(Array{T}, ax)
    starts = [similar(a0) for _ in strategies]
    # Skip strategies that cannot produce a start for `A`.
    built = [_initialize_symcover!(a, A, strategy, :inflate) for (a, strategy) in zip(starts, strategies)]
    any(built) ||
        throw(ArgumentError("symcover_min: no strategy in $(string(strategies)) yields a starting cover of `A`"))
    labels = Symbol[strategy for (strategy, ok) in zip(strategies, built) if ok]
    covers = starts[built]
    stats = [last(symcover_min!(ρ, a, A))::ExternalSolverStats for a in covers]
    objs = [cover_objective(ρ, a, A) for a in covers]
    k = _multistart_select(objs)
    return covers[k], MultistartStats{ExternalSolverStats,eltype(objs)}(labels, stats, objs, k, Symbol[])
end

function cover_min(ρ::AbsLinear, A::AbstractMatrix; strategies=COVER_MIN_STRATEGIES)
    isempty(strategies) &&
        throw(ArgumentError("cover_min: `strategies` must name at least one starting cover"))
    labels = Symbol[strategy for strategy in strategies]
    covers = [initialize_cover(A; strategy) for strategy in strategies]
    stats = [last(cover_min!(ρ, a, b, A))::ExternalSolverStats for (a, b) in covers]
    objs = [cover_objective(ρ, a, b, A) for (a, b) in covers]
    k = _multistart_select(objs)
    a, b = covers[k]
    return a, b, MultistartStats{ExternalSolverStats,eltype(objs)}(labels, stats, objs, k, Symbol[])
end

# ============================================================
# Internal helpers
# ============================================================

# Roundoff allowance when validating log-domain heuristic starts.
const START_FEASIBILITY_ULPS = 64

_start_slack(lv::T, li::T, lj::T) where {T} =
    START_FEASIBILITY_ULPS * eps(T) * max(oneunit(T), abs(lv), abs(li), abs(lj))

# Validate and normalize a symmetric hard-cover start.
function _prepare_symcover_start!(a::AbstractVector, A::AbstractMatrix, fname=:symcover_min!)
    ax = axes(A, 1)
    axes(A, 2) == ax || throw(ArgumentError("$fname requires a square matrix"))
    require_abs_symmetric(A, fname)
    eachindex(a) == ax || throw(DimensionMismatch("indices of `a` must match the indexing of `A`, got eachindex(a)=$(string(eachindex(a))), axes(A, 1)=$(string(ax))"))
    T = float(eltype(a))
    supp = fill!(similar(a, Bool), false)
    foreach_support_sym(A) do i, j, v
        supp[i] = true
        supp[j] = true
    end
    for i in ax
        supp[i] || (a[i] = zero(eltype(a)))
    end
    foreach_support_sym(A) do i, j, v
        (isfinite(a[i]) && a[i] > zero(a[i])) ||
            throw(ArgumentError("symcover_min! requires a start with finite positive scale on every supported row, got a[$(string(i))] = $(string(a[i]))"))
        (isfinite(a[j]) && a[j] > zero(a[j])) ||
            throw(ArgumentError("symcover_min! requires a start with finite positive scale on every supported row, got a[$(string(j))] = $(string(a[j]))"))
        lv, li, lj = log(T(v)), log(T(a[i])), log(T(a[j]))
        lv - li - lj <= _start_slack(lv, li, lj) ||
            throw(ArgumentError("symcover_min! requires a start that covers `A`, but a[$(string(i))]*a[$(string(j))] = $(string(a[i] * a[j])) < $(string(v)) = abs(A[$(string(i)),$(string(j))]); see initialize_symcover"))
    end
    return inflate_feasible!(a, A)
end

# Validate, normalize, and balance an asymmetric hard-cover start.
function _prepare_cover_start!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix)
    axes(A, 1) == eachindex(a) || throw(DimensionMismatch("indices of `a` must match row-indexing of `A`, got eachindex(a)=$(string(eachindex(a))), axes(A, 1)=$(string(axes(A, 1)))"))
    axes(A, 2) == eachindex(b) || throw(DimensionMismatch("indices of `b` must match column-indexing of `A`, got eachindex(b)=$(string(eachindex(b))), axes(A, 2)=$(string(axes(A, 2)))"))
    T = float(promote_type(eltype(a), eltype(b)))
    suppa = fill!(similar(a, Bool), false)
    suppb = fill!(similar(b, Bool), false)
    foreach_support(A) do i, j, v
        suppa[i] = true
        suppb[j] = true
    end
    for i in eachindex(a)
        suppa[i] || (a[i] = zero(eltype(a)))
    end
    for j in eachindex(b)
        suppb[j] || (b[j] = zero(eltype(b)))
    end
    foreach_support(A) do i, j, v
        (isfinite(a[i]) && a[i] > zero(a[i])) ||
            throw(ArgumentError("cover_min! requires a start with finite positive scale on every supported row, got a[$(string(i))] = $(string(a[i]))"))
        (isfinite(b[j]) && b[j] > zero(b[j])) ||
            throw(ArgumentError("cover_min! requires a start with finite positive scale on every supported column, got b[$(string(j))] = $(string(b[j]))"))
        lv, li, lj = log(T(v)), log(T(a[i])), log(T(b[j]))
        lv - li - lj <= _start_slack(lv, li, lj) ||
            throw(ArgumentError("cover_min! requires a start that covers `A`, but a[$(string(i))]*b[$(string(j))] = $(string(a[i] * b[j])) < $(string(v)) = abs(A[$(string(i)),$(string(j))]); see initialize_cover"))
    end
    _balance_cover!(a, b, A)
    return inflate_feasible!(a, b, A)
end


# Inner solves for `AbsLog{2}` Newton steps:
#
# - `:dense` factorizes the normal equations.
# - `:woodbury` represents them as sparse `C + U*U'`, using conjugate gradients
#   while the condition estimate is small and sparse Cholesky otherwise. For
#   the transversal-tight difference system the gauge term cancels the dense
#   part, so the normal matrix itself is sparse (`_difference_solve!`). It is
#   restricted to nearly dense `Float64` problems.
# - `:lsqr` applies the weighted residual operator `M` matrix-free, with sparse
#   Cholesky right-preconditioning for `Float64`.
#   It is not interchangeable with CG on the normal equations: LSQR's accuracy
#   tracks the condition number of `M` (≈ √θ), CG's that of `MᵀM` (≈ θ), and at
#   θ = 1e8 the latter exhausts double precision.
# - `:auto` selects `:woodbury` when supported, `:lsqr` when the stored support
#   fills at most `AUTO_LSQR_MAX_DENSITY` of the grid, and `:dense` otherwise.

# Maximum support density for the `:auto` LSQR path. At higher densities the
# exact dense solve has lower overhead and can stop on a sign-stable step.
const AUTO_LSQR_MAX_DENSITY = 1 // 4

# Condition estimate above which Woodbury uses sparse Cholesky instead of CG.
const WOODBURY_CG_KAPPA = 1000

# Solve `(C + U*U')x = f` from the factorization `F` of `C` using the
# Woodbury identity. `rhs` and `sol` hold the combined `[f U]` solve.
function _woodbury_solve!(x, F::SparseCholesky, U, f, rhs, sol)
    k = size(U, 2)
    copyto!(view(rhs, :, 1), f)
    copyto!(view(rhs, :, 2:k+1), U)
    solve!(sol, F, CHOLMOD_A, rhs)
    y = view(sol, :, 1)
    Y = view(sol, :, 2:k+1)
    K = U' * Y
    for i in axes(K, 1)
        K[i, i] += oneunit(eltype(K))
    end
    g = K \ (U' * y)
    copyto!(x, y)
    return mul!(x, Y, g, -1, 1)
end

# Jacobi-preconditioned CG for `B*x = f`. Convergence is confirmed with a fresh
# residual; failure lets the caller fall back to factorization.
function _pcg!(Bmul!, x, dg, f, r, z, d, Ad, maxiter::Int, tol)
    iters = 0
    Bmul!(r, x)
    @. r = f - r
    nrm = norm(r)
    fresh = true          # `r` holds `f − B x`, not the recurrence's estimate of it
    @. z = r / dg
    copyto!(d, z)
    rz = dot(r, z)
    while iters < maxiter
        if nrm <= tol
            fresh && return iters, true
            iters += 1
            Bmul!(Ad, x)
            @. r = f - Ad
            nrm = norm(r)
            fresh = true
            @. z = r / dg
            copyto!(d, z)
            rz = dot(r, z)
            continue
        end
        iters += 1
        Bmul!(Ad, d)
        dAd = dot(d, Ad)
        dAd > 0 || break
        a = rz / dAd
        @. x += a * d
        @. r -= a * Ad
        fresh = false
        nrm = norm(r)
        @. z = r / dg
        rznew = dot(r, z)
        @. d = z + (rznew / rz) * d
        rz = rznew
    end
    return iters, fresh && nrm <= tol
end

# Full-accuracy stopping tolerance of `_lsqr`.
_lsqr_atol(::Type{T}) where {T} = 5000 * eps(T)

# Matrix-free LSQR for `min norm(M*x-b)`, warm-started from `x0`. The stopping
# test uses the normal-equations residual estimated from the bidiagonalization.
# `M` must have norm at least about one, as the test of `x0` assumes. Returns
# `(x, iters)`.
function _lsqr(Amul!, Atmul!, b::AbstractVector{T}, x0::AbstractVector{T};
               atol=_lsqr_atol(T), maxiter::Int=2 * (length(b) + length(x0)) + 100) where {T}
    x = copy(x0)
    u = similar(b)
    Amul!(u, x)
    @. u = b - u
    β = norm(u)
    β > 0 && (u ./= β)
    v = similar(x0)
    Atmul!(v, u)
    α = norm(v)
    α > 0 && (v ./= α)
    w = copy(v)
    tmpm = similar(u)
    tmpn = similar(v)
    ϕbar = β
    rdiagbar = α
    anorm2 = α^2          # Frobenius norm² of the lower bidiagonal ≈ ‖M‖²
    # `α` is the normal-equations residual of `x0` relative to `norm(M*x0-b)`. At
    # the roundoff level `v` is noise, and where `M` is singular (bipartite support)
    # it can lie near the null space, along which the first step is unbounded. All
    # callers have `norm(M) ≳ 1`: every column of the weighted residual operator has
    # norm at least one, and each preconditioner matches the diagonal of its normal
    # matrix up to the ridge.
    (iszero(β) || α <= _lsqr_atol(T)) && return x, 0   # x0 already optimal
    iters = 0
    for k in 1:maxiter
        iters = k
        # Golub-Kahan bidiagonalization step.
        Amul!(tmpm, v)
        @. u = tmpm - α * u
        β = norm(u)
        β > 0 && (u ./= β)
        Atmul!(tmpn, u)
        @. v = tmpn - β * v
        α = norm(v)
        α > 0 && (v ./= α)
        anorm2 += β^2 + α^2
        # Orthogonal transformation applied to the bidiagonal system.
        rdiag = hypot(rdiagbar, β)
        iszero(rdiag) && break
        c = rdiagbar / rdiag
        s = β / rdiag
        θ = s * α
        rdiagbar = -c * α
        ϕ = c * ϕbar
        ϕbar = s * ϕbar
        @. x += (ϕ / rdiag) * w
        @. w = v - (θ / rdiag) * w
        # Stop when the normal-equations residual is negligible relative to ‖M‖‖r‖,
        # or when the least-squares residual itself has vanished (consistent system).
        arnorm = ϕbar * α * abs(c)
        rnorm = abs(ϕbar)
        (arnorm <= atol * sqrt(anorm2) * rnorm || iszero(rnorm) || iszero(β)) && break
    end
    return x, iters
end

# Support layouts for residuals `x[p] + x[q] - log|A[i,j]|`. Symmetric
# off-diagonal entries are stored once with multiplicity two.

# One element per support entry for LSQR and dense solves. The residual of
# entry `e = (p, q)` is `x[p] + qsign*x[q] - cvals[e]`; `qsign = -1` gives
# differences, for which a uniform shift of `x` changes no residual.
struct EdgeList{T}
    edges::Vector{Tuple{Int,Int}}   # support entries as pairs of unknowns
    cvals::Vector{T}                # log|A_ij| per stored entry
    qsign::T                        # `1` or `-1`
end
EdgeList{T}(edges, cvals) where {T} = EdgeList{T}(edges, cvals, oneunit(T))

# Dense grid for Woodbury sweeps; `-Inf` marks entries outside the support.
struct Grid{T}
    C::Matrix{T}
end

# Dense grid of difference constraints `x[rowidx[i]] - x[colidx[j]] >= C[i, j]`;
# `-Inf` marks entries outside the support.
struct DiffGrid{T}
    C::Matrix{T}
    rowidx::Vector{Int}   # unknown of each row
    colidx::Vector{Int}   # unknown of each column
    function DiffGrid{T}(C, rowidx, colidx) where {T}
        size(C) == (length(rowidx), length(colidx)) ||
            throw(DimensionMismatch("C has size $(size(C)) but rowidx and colidx have lengths $(length(rowidx)) and $(length(colidx))"))
        return new{T}(C, rowidx, colidx)
    end
end

# Linear system over stacked log scales.
struct SupportSystem{T,S}
    N::Int
    supp::S                         # support layout: `EdgeList`, `Grid`, or `DiffGrid`
    symmetric::Bool                 # an off-diagonal entry stands for both orientations
    hassupp::BitVector              # unknowns carrying at least one support entry
    dfull::Vector{T}                # complete-support diagonal (`:woodbury` only)
    zedges::Vector{Tuple{Int,Int}}  # zero set, as pairs of unknowns (`:woodbury` only)
    U::Matrix{T}                    # low-rank block of `B + v0·v0ᵀ = C + U·Uᵀ` (Woodbury grid only)
    v0::Vector{T}                   # gauge row `v0ᵀx = 0` appended by LSQR (dense solves use `_null_components`)
    function SupportSystem{T,S}(N, supp, symmetric, hassupp, dfull, zedges, U, v0) where {T,S}
        return new{T,S}(N, supp, symmetric, hassupp, dfull, zedges, U, v0)
    end
end
SupportSystem{T}(N, supp::S, args...) where {T,S} = SupportSystem{T,S}(N, supp, args...)

# Support sweeps, specialized by layout.
#
# Per-entry augmented-Lagrangian term with multiplier λ ≥ 0 and penalty weight θ:
#
#     ℓ(z) = z²               for z ≥ b,
#     ℓ(z) = θ(z − s)² + s·b  for z < b,
#
# where `s = λ/(2θ)` and `b = λ/(2(θ-1))`. The omitted constant is independent
# of `z`. Precomputed scales keep the branch test identical across sweeps.

# Objective `f(x) = Σ_e mult_e·ℓ_e(z_e)`.
function _fal(x, θ, λ, sscale, bscale, supp::EdgeList{T}, symmetric::Bool) where {T}
    edges, cvals, qs = supp.edges, supp.cvals, supp.qsign
    θT = T(θ)
    v = zero(T)
    for (e, (p, q)) in enumerate(edges)
        z = x[p] + qs * x[q] - cvals[e]
        l = λ[e]
        viol = z < l * bscale
        s = ifelse(viol, l * sscale, zero(T))
        w = ifelse(viol, θT, oneunit(T))
        v += ((symmetric && p != q) ? 2 : 1) * (w * (z - s)^2 + s * (l * bscale))
    end
    return v
end

function _fal(x, θ, λ, sscale, bscale, supp::Grid{T}, symmetric::Bool) where {T}
    C = supp.C
    m, n = size(C)
    θT = T(θ)
    v = zero(T)
    if symmetric
        for j in 1:n
            xj = x[j]
            cj = view(C, 1:j-1, j)
            lj = view(λ, 1:j-1, j)
            xi = view(x, 1:j-1)
            vj = zero(T)
            @simd for i in _eachindex(cj, xi, lj)
                c = cj[i]
                z = xi[i] + xj - c
                l = lj[i]
                viol = z < l * bscale
                s = ifelse(viol, l * sscale, zero(T))
                w = ifelse(viol, θT, oneunit(T))
                vj += ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
            end
            c = C[j, j]
            z = 2xj - c
            l = λ[j, j]
            viol = z < l * bscale
            s = ifelse(viol, l * sscale, zero(T))
            w = ifelse(viol, θT, oneunit(T))
            v += 2vj + ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
        end
    else
        xr = view(x, 1:m)
        for j in 1:n
            xj = x[m+j]
            cj = view(C, :, j)
            lj = view(λ, :, j)
            vj = zero(T)
            @simd for i in _eachindex(cj, xr, lj)
                c = cj[i]
                z = xr[i] + xj - c
                l = lj[i]
                viol = z < l * bscale
                s = ifelse(viol, l * sscale, zero(T))
                w = ifelse(viol, θT, oneunit(T))
                vj += ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
            end
            v += vj
        end
    end
    return v
end

# Compute the objective and the active set in one sweep.
function _falpat(x, θ, λ, sscale, bscale, pat, supp::EdgeList{T}, symmetric::Bool) where {T}
    edges, cvals, qs = supp.edges, supp.cvals, supp.qsign
    θT = T(θ)
    v = zero(T)
    same = true
    for (e, (p, q)) in enumerate(edges)
        z = x[p] + qs * x[q] - cvals[e]
        l = λ[e]
        viol = z < l * bscale
        s = ifelse(viol, l * sscale, zero(T))
        w = ifelse(viol, θT, oneunit(T))
        v += ((symmetric && p != q) ? 2 : 1) * (w * (z - s)^2 + s * (l * bscale))
        same &= viol == pat[e]
    end
    return v, same
end

function _falpat(x, θ, λ, sscale, bscale, pat, supp::Grid{T}, symmetric::Bool) where {T}
    C = supp.C
    m, n = size(C)
    θT = T(θ)
    v = zero(T)
    ndiff = 0
    if symmetric
        for j in 1:n
            xj = x[j]
            cj = view(C, 1:j-1, j)
            pj = view(pat, 1:j-1, j)
            lj = view(λ, 1:j-1, j)
            xi = view(x, 1:j-1)
            vj = zero(T)
            # Keep the Boolean pattern out of the vectorized floating-point loop.
            @simd for i in _eachindex(cj, xi, lj)
                c = cj[i]
                z = xi[i] + xj - c
                l = lj[i]
                viol = z < l * bscale
                s = ifelse(viol, l * sscale, zero(T))
                w = ifelse(viol, θT, oneunit(T))
                vj += ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
            end
            # Stop comparing after the first pattern change.
            if ndiff == 0
                dj = 0
                @simd for i in _eachindex(cj, pj, xi, lj)
                    c = cj[i]
                    dj += ifelse((isfinite(c) & (xi[i] + xj - c < lj[i] * bscale)) == pj[i], 0, 1)
                end
                ndiff += dj
            end
            c = C[j, j]
            fin = isfinite(c)
            z = 2xj - c
            l = λ[j, j]
            viol = z < l * bscale
            s = ifelse(viol, l * sscale, zero(T))
            w = ifelse(viol, θT, oneunit(T))
            v += 2vj + ifelse(fin, w * (z - s)^2 + s * (l * bscale), zero(T))
            ndiff += ifelse((fin & viol) == pat[j, j], 0, 1)
        end
    else
        xr = view(x, 1:m)
        for j in 1:n
            xj = x[m+j]
            cj = view(C, :, j)
            pj = view(pat, :, j)
            lj = view(λ, :, j)
            vj = zero(T)
            @simd for i in _eachindex(cj, xr, lj)
                c = cj[i]
                z = xr[i] + xj - c
                l = lj[i]
                viol = z < l * bscale
                s = ifelse(viol, l * sscale, zero(T))
                w = ifelse(viol, θT, oneunit(T))
                vj += ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
            end
            if ndiff == 0
                dj = 0
                @simd for i in _eachindex(cj, pj, xr, lj)
                    c = cj[i]
                    dj += ifelse((isfinite(c) & (xr[i] + xj - c < lj[i] * bscale)) == pj[i], 0, 1)
                end
                ndiff += dj
            end
            v += vj
        end
    end
    return v, ndiff == 0
end

# Multiplier storage matching the violation-pattern layout.
_multiplier_storage(::Type{T}, supp::EdgeList) where {T} = zeros(T, length(supp.edges))
_multiplier_storage(::Type{T}, supp::Grid) where {T} = zeros(T, size(supp.C))

# Update multipliers and return `(v, θdrain)`, where `v = max(-z, min(z, λ))`
# over the support. An update lowers the multiplier of an entry with slack
# `z > 0` by `2(θ-1)z`, so `θdrain = max(1 + λ/(2z))` over entries with
# `z > zmin` is the penalty at which one update zeroes every such multiplier.
function _update_multipliers!(λ, x, θ, zmin, supp::EdgeList{T}, symmetric::Bool) where {T}
    edges, cvals, qs = supp.edges, supp.cvals, supp.qsign
    dλ = 2 * (T(θ) - oneunit(T))
    v = zero(T)
    θdrain = oneunit(T)
    for (e, (p, q)) in enumerate(edges)
        z = x[p] + qs * x[q] - cvals[e]
        l = max(zero(T), λ[e] - dλ * z)
        λ[e] = l
        v = max(v, -z, min(z, l))
        θdrain = max(θdrain, _drain_penalty(z, l, zmin))
    end
    return v, θdrain
end

_drain_penalty(z::T, l::T, zmin::T) where {T} = ifelse(z > zmin, oneunit(T) + l / (2z), oneunit(T))

# Zero the multiplier of every entry with slack `z > zmin` and return how many
# were positive. Complementary slackness requires these multipliers to vanish.
function _zero_slack_multipliers!(λ, x, zmin, supp::EdgeList{T}, symmetric::Bool) where {T}
    edges, cvals, qs = supp.edges, supp.cvals, supp.qsign
    nzeroed = 0
    for (e, (p, q)) in enumerate(edges)
        if x[p] + qs * x[q] - cvals[e] > zmin && λ[e] > 0
            λ[e] = zero(T)
            nzeroed += 1
        end
    end
    return nzeroed
end

function _zero_slack_multipliers!(λ, x, zmin, supp::Grid{T}, symmetric::Bool) where {T}
    C = supp.C
    m, n = size(C)
    nzeroed = 0
    for j in 1:n
        xj = symmetric ? x[j] : x[m+j]
        # The symmetric layout stores the upper triangle.
        for i in 1:(symmetric ? j : m)
            # Entries outside the support keep a zero multiplier.
            if x[i] + xj - C[i, j] > zmin && λ[i, j] > 0
                λ[i, j] = zero(T)
                nzeroed += 1
            end
        end
    end
    return nzeroed
end

function _update_multipliers!(λ, x, θ, zmin, supp::Grid{T}, symmetric::Bool) where {T}
    C = supp.C
    m, n = size(C)
    dλ = 2 * (T(θ) - oneunit(T))
    v = zero(T)
    θdrain = oneunit(T)
    if symmetric
        for j in 1:n
            xj = x[j]
            cj = view(C, 1:j-1, j)
            lj = view(λ, 1:j-1, j)
            xi = view(x, 1:j-1)
            vj = typemin(T)
            kj = oneunit(T)
            @simd for i in _eachindex(cj, xi, lj)
                c = cj[i]
                fin = isfinite(c)
                z = xi[i] + xj - c
                l = ifelse(fin, max(zero(T), lj[i] - dλ * z), zero(T))
                lj[i] = l
                vj = max(vj, ifelse(fin, max(-z, min(z, l)), typemin(T)))
                kj = max(kj, _drain_penalty(z, l, zmin))
            end
            c = C[j, j]
            fin = isfinite(c)
            z = 2xj - c
            l = ifelse(fin, max(zero(T), λ[j, j] - dλ * z), zero(T))
            λ[j, j] = l
            v = max(v, vj, ifelse(fin, max(-z, min(z, l)), typemin(T)), zero(T))
            θdrain = max(θdrain, kj, _drain_penalty(z, l, zmin))
        end
    else
        xr = view(x, 1:m)
        for j in 1:n
            xj = x[m+j]
            cj = view(C, :, j)
            lj = view(λ, :, j)
            vj = typemin(T)
            kj = oneunit(T)
            @simd for i in _eachindex(cj, xr, lj)
                c = cj[i]
                fin = isfinite(c)
                z = xr[i] + xj - c
                l = ifelse(fin, max(zero(T), lj[i] - dλ * z), zero(T))
                lj[i] = l
                vj = max(vj, ifelse(fin, max(-z, min(z, l)), typemin(T)))
                kj = max(kj, _drain_penalty(z, l, zmin))
            end
            v = max(v, vj, zero(T))
            θdrain = max(θdrain, kj)
        end
    end
    return v, θdrain
end

# Violated-set storage. `Matrix{Bool}` permits vectorized column views.
_violation_pattern(supp::EdgeList) = falses(length(supp.edges))
_violation_pattern(supp::Grid) = fill(false, size(supp.C))

# Smallest uniform log-scale shift that restores feasibility.
function _boost_shift(x, supp::EdgeList{T}, symmetric::Bool) where {T}
    edges, cvals = supp.edges, supp.cvals
    supp.qsign > 0 || throw(ArgumentError("a uniform shift cannot restore feasibility of difference residuals"))
    γ = zero(T)
    for (e, (p, q)) in enumerate(edges)
        γ = max(γ, (cvals[e] - x[p] - x[q]) / 2)
    end
    return γ
end

function _boost_shift(x, supp::Grid{T}, symmetric::Bool) where {T}
    C = supp.C
    m, n = size(C)
    γ = zero(T)
    if symmetric
        for j in 1:n
            xj = x[j]
            cj = view(C, 1:j-1, j)
            xi = view(x, 1:j-1)
            gj = zero(T)
            @simd for i in eachindex(cj, xi)
                gj = max(gj, (cj[i] - xi[i] - xj) / 2)
            end
            γ = max(γ, gj, (C[j, j] - 2xj) / 2)
        end
    else
        xr = view(x, 1:m)
        for j in 1:n
            xj = x[m+j]
            cj = view(C, :, j)
            gj = zero(T)
            @simd for i in eachindex(cj, xr)
                gj = max(gj, (cj[i] - xr[i] - xj) / 2)
            end
            γ = max(γ, gj)
        end
    end
    return γ
end

# Difference-grid sweeps. Entry `(i, j)` has residual
# `z = x[rowidx[i]] - x[colidx[j]] - C[i, j]`; the row unknowns are gathered
# once per sweep so that each column is a contiguous vectorized loop.
_check_asymmetric(symmetric::Bool) =
    symmetric && throw(ArgumentError("a difference grid has no symmetric layout"))

function _fal(x, θ, λ, sscale, bscale, supp::DiffGrid{T}, symmetric::Bool) where {T}
    _check_asymmetric(symmetric)
    C = supp.C
    θT = T(θ)
    xr = x[supp.rowidx]
    v = zero(T)
    for j in axes(C, 2)
        xj = x[supp.colidx[j]]
        cj = view(C, :, j)
        lj = view(λ, :, j)
        vj = zero(T)
        @simd for i in _eachindex(cj, xr, lj)
            c = cj[i]
            z = xr[i] - xj - c
            l = lj[i]
            viol = z < l * bscale
            s = ifelse(viol, l * sscale, zero(T))
            w = ifelse(viol, θT, oneunit(T))
            vj += ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
        end
        v += vj
    end
    return v
end

function _falpat(x, θ, λ, sscale, bscale, pat, supp::DiffGrid{T}, symmetric::Bool) where {T}
    _check_asymmetric(symmetric)
    C = supp.C
    θT = T(θ)
    xr = x[supp.rowidx]
    v = zero(T)
    ndiff = 0
    for j in axes(C, 2)
        xj = x[supp.colidx[j]]
        cj = view(C, :, j)
        pj = view(pat, :, j)
        lj = view(λ, :, j)
        vj = zero(T)
        # Keep the Boolean pattern out of the vectorized floating-point loop.
        @simd for i in _eachindex(cj, xr, lj)
            c = cj[i]
            z = xr[i] - xj - c
            l = lj[i]
            viol = z < l * bscale
            s = ifelse(viol, l * sscale, zero(T))
            w = ifelse(viol, θT, oneunit(T))
            vj += ifelse(isfinite(c), w * (z - s)^2 + s * (l * bscale), zero(T))
        end
        # Stop comparing after the first pattern change.
        if ndiff == 0
            dj = 0
            @simd for i in _eachindex(cj, pj, xr, lj)
                c = cj[i]
                dj += ifelse((isfinite(c) & (xr[i] - xj - c < lj[i] * bscale)) == pj[i], 0, 1)
            end
            ndiff += dj
        end
        v += vj
    end
    return v, ndiff == 0
end

_multiplier_storage(::Type{T}, supp::DiffGrid) where {T} = zeros(T, size(supp.C))

function _update_multipliers!(λ, x, θ, zmin, supp::DiffGrid{T}, symmetric::Bool) where {T}
    _check_asymmetric(symmetric)
    C = supp.C
    dλ = 2 * (T(θ) - oneunit(T))
    xr = x[supp.rowidx]
    v = zero(T)
    θdrain = oneunit(T)
    for j in axes(C, 2)
        xj = x[supp.colidx[j]]
        cj = view(C, :, j)
        lj = view(λ, :, j)
        vj = typemin(T)
        kj = oneunit(T)
        @simd for i in _eachindex(cj, xr, lj)
            c = cj[i]
            fin = isfinite(c)
            z = xr[i] - xj - c
            l = ifelse(fin, max(zero(T), lj[i] - dλ * z), zero(T))
            lj[i] = l
            vj = max(vj, ifelse(fin, max(-z, min(z, l)), typemin(T)))
            kj = max(kj, _drain_penalty(z, l, zmin))
        end
        v = max(v, vj, zero(T))
        θdrain = max(θdrain, kj)
    end
    return v, θdrain
end

function _zero_slack_multipliers!(λ, x, zmin, supp::DiffGrid{T}, symmetric::Bool) where {T}
    _check_asymmetric(symmetric)
    C = supp.C
    xr = x[supp.rowidx]
    nzeroed = 0
    for j in axes(C, 2)
        xj = x[supp.colidx[j]]
        for i in axes(C, 1)
            # Entries outside the support keep a zero multiplier.
            if xr[i] - xj - C[i, j] > zmin && λ[i, j] > 0
                λ[i, j] = zero(T)
                nzeroed += 1
            end
        end
    end
    return nzeroed
end

_violation_pattern(supp::DiffGrid) = fill(false, size(supp.C))

_boost_shift(x, supp::DiffGrid, symmetric::Bool) =
    throw(ArgumentError("a uniform shift cannot restore feasibility of difference residuals"))

# Accumulate into `f` the right-hand side of the normal equations of an edge
# list or difference grid, and record its active set in `vpat`. Active entries
# have weight `θl` and fit toward `c + λ/(2θl)`, adding `λ/2` to the weighted
# target; `weighted=false` denotes the unweighted solve, with no active entries.
function _assemble_difference!(f, vpat, x, θl::T, λ, bscalel::T, weighted::Bool, supp::EdgeList{T}) where {T}
    edges, cvals, qs = supp.edges, supp.cvals, supp.qsign
    for (e, (p, q)) in enumerate(edges)
        c = cvals[e]
        l = λ[e]
        viol = weighted && (x[p] + qs * x[q] - c) < l * bscalel
        vpat[e] = viol
        w = viol ? θl : oneunit(T)
        t = viol ? w * c + l / 2 : w * c
        f[p] += t
        q == p || (f[q] += qs * t)
    end
    return f
end

function _assemble_difference!(f, vpat, x, θl::T, λ, bscalel::T, weighted::Bool, supp::DiffGrid{T}) where {T}
    C = supp.C
    rowidx, colidx = supp.rowidx, supp.colidx
    xr = x[rowidx]
    fr = zeros(T, length(rowidx))   # row contributions, scattered into `f` at the end
    for j in axes(C, 2)
        xj = x[colidx[j]]
        cj = view(C, :, j)
        lj = view(λ, :, j)
        pj = view(vpat, :, j)
        tj = zero(T)
        @simd for i in _eachindex(cj, xr, lj, pj, fr)
            c = cj[i]
            fin = isfinite(c)
            l = lj[i]
            viol = weighted & fin & (xr[i] - xj - c < l * bscalel)
            pj[i] = viol
            t = ifelse(fin, ifelse(viol, θl * c + l / 2, c), zero(T))
            fr[i] += t
            tj += t
        end
        f[colidx[j]] -= tj
    end
    for i in eachindex(rowidx, fr)
        f[rowidx[i]] += fr[i]
    end
    return f
end

# List the active entries of `vpat` as pairs of unknowns.
function _violated_pairs!(vpairs::Vector{Tuple{Int,Int}}, vpat, supp::EdgeList)
    empty!(vpairs)
    for (e, pq) in enumerate(supp.edges)
        vpat[e] && push!(vpairs, pq)
    end
    return vpairs
end

function _violated_pairs!(vpairs::Vector{Tuple{Int,Int}}, vpat, supp::DiffGrid)
    empty!(vpairs)
    C = supp.C
    for j in axes(C, 2)
        q = supp.colidx[j]
        for i in axes(C, 1)
            vpat[i, j] && push!(vpairs, (supp.rowidx[i], q))
        end
    end
    return vpairs
end

# Mark the unknowns that carry at least one support entry.
function _mark_supported!(hasedge, supp::EdgeList)
    for (p, q) in supp.edges
        hasedge[p] = hasedge[q] = true
    end
    return hasedge
end

function _mark_supported!(hasedge, supp::DiffGrid)
    C = supp.C
    for j in axes(C, 2), i in axes(C, 1)
        isfinite(C[i, j]) || continue
        hasedge[supp.rowidx[i]] = hasedge[supp.colidx[j]] = true
    end
    return hasedge
end

# Assemble the Woodbury right-hand side, active set, degrees, and diagonal.
# `θ === nothing` denotes the unweighted solve. Off-support entries of `C` are
# `-Inf`, so products with them go through `ifelse(isfinite(c), ...)`: `0 * -Inf`
# is NaN.
# Active entries have weight `θ` and target `c + λ/(2θ)`, adding `λ/2` to the
# right-hand side wherever `w*c` lands.
# `vrow` stores active off-diagonal rows in compressed-column order; `vcnt`
# stores their column counts. `dg` and `degV` carry diagonal entries.
function _assemble_woodbury!(f, dg, degV, vrow, vcnt, vpat, x, θ, λ, bscale,
                             supp::Grid{T}, symmetric::Bool, dθ) where {T}
    C = supp.C
    m, n = size(C)
    weighted = θ !== nothing
    θT = weighted ? T(θ) : oneunit(T)
    half = oneunit(T) / 2
    if symmetric
        for j in 1:n
            xj = x[j]
            cj = view(C, 1:j-1, j)
            lj = view(λ, 1:j-1, j)
            xi = view(x, 1:j-1)
            fi = view(f, 1:j-1)
            vj = view(vpat, 1:j-1, j)
            fq = zero(T)
            @simd for i in _eachindex(cj, xi, fi, vj, lj)
                c = cj[i]
                fin = isfinite(c)
                viol = weighted & fin & (xi[i] + xj - c < lj[i] * bscale)
                w = ifelse(viol, θT, oneunit(T))
                wc = ifelse(fin, w * c + ifelse(viol, half * lj[i], zero(T)), zero(T))
                fi[i] += wc
                fq += wc
                vj[i] = viol
            end
            c = C[j, j]
            fin = isfinite(c)
            viol = weighted & fin & (2xj - c < λ[j, j] * bscale)
            w = ifelse(viol, θT, oneunit(T))
            f[j] += fq + ifelse(fin, w * c + ifelse(viol, half * λ[j, j], zero(T)), zero(T))
            vpat[j, j] = viol
            nv = 0
            for i in eachindex(vj)
                vj[i] || continue
                push!(vrow, i)
                nv += 1
                degV[i] += 1
                degV[j] += 1
                dg[i] += dθ
                dg[j] += dθ
            end
            vcnt[j] = nv
            # A symmetric diagonal entry sits at both ends of its own residual, so it
            # lands on `dg[j]` twice while counting once in `degV`.
            if vpat[j, j]
                degV[j] += 1
                dg[j] += 2dθ
            end
        end
    else
        xr = view(x, 1:m)
        fr = view(f, 1:m)
        for j in 1:n
            q = m + j
            xj = x[q]
            cj = view(C, :, j)
            lj = view(λ, :, j)
            vj = view(vpat, :, j)
            fq = zero(T)
            @simd for i in _eachindex(cj, xr, fr, vj, lj)
                c = cj[i]
                fin = isfinite(c)
                viol = weighted & fin & (xr[i] + xj - c < lj[i] * bscale)
                w = ifelse(viol, θT, oneunit(T))
                wc = ifelse(fin, w * c + ifelse(viol, half * lj[i], zero(T)), zero(T))
                fr[i] += wc
                fq += wc
                vj[i] = viol
            end
            f[q] += fq
            nv = 0
            for i in eachindex(vj)
                vj[i] || continue
                push!(vrow, i)
                nv += 1
                degV[i] += 1
                degV[q] += 1
                dg[i] += dθ
                dg[q] += dθ
            end
            vcnt[q] = nv
        end
    end
    return f
end

# Assemble the upper triangle of the sparse Woodbury correction in CSC order,
# reusing its storage across solves.
function _assemble_C!(colptr::Vector{Int}, rowval::Vector{Int}, nzval::Vector{T},
                      zptr, zrow, vptr, vrow, dg, dθ, N::Int) where {T}
    colptr[1] = 1
    for q in 1:N
        colptr[q+1] = colptr[q] + (zptr[q+1] - zptr[q]) + (vptr[q+1] - vptr[q]) + 1
    end
    nnz = colptr[N+1] - 1
    length(rowval) == nnz || resize!(rowval, nnz)
    length(nzval) == nnz || resize!(nzval, nnz)
    for q in 1:N
        s = colptr[q]
        zs, ze = zptr[q], zptr[q+1] - 1
        vs, ve = vptr[q], vptr[q+1] - 1
        while zs <= ze && vs <= ve
            if zrow[zs] < vrow[vs]
                rowval[s] = zrow[zs]; nzval[s] = -oneunit(T); zs += 1
            else
                rowval[s] = vrow[vs]; nzval[s] = dθ; vs += 1
            end
            s += 1
        end
        while zs <= ze
            rowval[s] = zrow[zs]; nzval[s] = -oneunit(T); zs += 1; s += 1
        end
        while vs <= ve
            rowval[s] = vrow[vs]; nzval[s] = dθ; vs += 1; s += 1
        end
        # `dg` carries the same diagonal plus the identity the ridge loop added.
        rowval[s] = q
        nzval[s] = dg[q] - oneunit(T)
    end
    return SparseMatrixCSC(N, N, colptr, rowval, nzval)
end

# `y = Symmetric(Cu) * x` for an upper-triangular compressed-column `Cu`.
function _symmul!(y::AbstractVector{T}, Cu::SparseMatrixCSC{T}, x::AbstractVector{T}) where {T}
    fill!(y, zero(T))
    rv = rowvals(Cu)
    nz = nonzeros(Cu)
    for q in axes(Cu, 2)
        xq = x[q]
        s = zero(T)
        for k in nzrange(Cu, q)
            p = rv[k]
            v = nz[k]
            if p == q
                s += v * xq
            else
                y[p] += v * xq
                s += v * x[p]
            end
        end
        # Later columns add the remaining terms to `y[q]`.
        y[q] += s
    end
    return y
end

# At the penalty cap the multiplier iteration contracts at a fixed rate. When
# the active-set finish follows, two consecutive updates that contract the KKT
# residual by less than this factor end the iteration.
const AL_CAP_CONTRACTION = 3

# Warn when the returned scales may not minimize the objective. With
# `maxouter = 0` there is no iteration and no warning.
function _warn_unconverged(fname::Symbol, stats, maxouter::Int)
    (stats.converged || maxouter == 0) && return nothing
    v = isempty(stats.kkt) ? oftype(stats.tol, NaN) : stats.kkt[end]
    uncertified = stats.polished && !stats.polish.certified
    advice = uncertified ?
             "The active-set finish that follows the multiplier iteration did not certify a minimizer, so the result is the multiplier iterate." :
             stats.nouter < maxouter ? "The residual stopped contracting before the update limit, so a larger `maxouter` will not help; try a larger `θ`." :
                                       "Increase `maxouter` or `θ`."
    @warn "$fname: the multiplier iteration ended after $(stats.nouter) of maxouter=$maxouter updates with KKT residual $v (tolerance $(stats.tol)); the result covers `A` but may not minimize the objective. $advice"
    return nothing
end

# Position of `S[i,j]` in `nonzeros(S)`; the entry must be stored.
function _nzindex(S::SparseMatrixCSC, i::Int, j::Int)
    r = nzrange(S, j)
    rv = rowvals(S)
    k = searchsortedfirst(view(rv, r), i)
    k <= length(r) && rv[r[k]] == i ||
        throw(ArgumentError("the preconditioner pattern is missing entry ($i, $j)"))
    return r[k]
end

# Unweighted normal-matrix pattern for the LSQR preconditioner. The ridge makes
# bipartite support components positive definite. `N == 0` disables it.
# Several entries may join the same pair of unknowns; their contributions are
# summed into one stored value.
function _precond_pattern(::Type{T}, supp::EdgeList, v0, N::Int, mult) where {T}
    N == 0 && return spzeros(T, 0, 0)
    Mv = zeros(T, N)
    ne = length(supp.edges)
    I = sizehint!(Int[], 2 * ne + N)
    J = sizehint!(Int[], 2 * ne + N)
    V = sizehint!(T[], 2 * ne + N)
    for (p, q) in supp.edges
        if p == q
            Mv[p] += 4 * oneunit(T)
        else
            w = mult(p, q) * oneunit(T)
            Mv[p] += w
            Mv[q] += w
            push!(I, p, q); push!(J, q, p); push!(V, supp.qsign * w, supp.qsign * w)
        end
    end
    dmax = zero(T)
    for p in 1:N
        Mv[p] += v0[p]^2
        dmax = max(dmax, Mv[p])
    end
    ridge = _precond_ridge(dmax)
    for p in 1:N
        push!(I, p); push!(J, p); push!(V, Mv[p] + ridge)
    end
    # `sparse` sums duplicates and keeps any that cancel as stored zeros, so the
    # pattern holds every pair of unknowns that some entry joins.
    return sparse(I, J, V, N, N)
end

_precond_pattern(::Type{T}, ::Union{Grid,DiffGrid}, v0, N::Int, mult) where {T} = spzeros(T, 0, 0)

# Null space of the residual operator `x -> x[p] + qsign*x[q]` over the support
# `edges` of `N` unknowns. A connected component contributes one null vector, with
# entries `s[q] = -qsign*s[p]` along every edge, when those signs agree around every
# cycle: for `qsign = 1`, when the component is bipartite with no diagonal entry;
# for `qsign = -1`, always. Returns `(s, groups)`, where each element of `groups`
# lists the unknowns of one such component and `s` holds their entries (±1).
function _null_components(edges::AbstractVector{Tuple{Int,Int}}, qsign, N::Int)
    deg = zeros(Int, N)
    for (p, q) in edges
        deg[p] += 1
        p == q || (deg[q] += 1)
    end
    ptr = Vector{Int}(undef, N + 1)
    ptr[1] = 1
    for p in 1:N
        ptr[p+1] = ptr[p] + deg[p]
    end
    adj = Vector{Int}(undef, ptr[N+1] - 1)
    next = ptr[1:N]
    for (p, q) in edges
        adj[next[p]] = q
        next[p] += 1
        if p != q
            adj[next[q]] = p
            next[q] += 1
        end
    end
    flip = qsign > 0
    s = zeros(Int8, N)
    groups = Vector{Int}[]
    members = Int[]
    stack = Int[]
    for r in 1:N
        (s[r] != 0 || deg[r] == 0) && continue
        empty!(members)
        s[r] = 1
        push!(stack, r)
        consistent = true
        while !isempty(stack)
            p = pop!(stack)
            push!(members, p)
            sq = flip ? -s[p] : s[p]
            for k in ptr[p]:ptr[p+1]-1
                q = adj[k]
                if s[q] == 0
                    s[q] = sq
                    push!(stack, q)
                elseif s[q] != sq
                    consistent = false   # an odd cycle or, for `qsign = 1`, a diagonal entry
                end
            end
        end
        consistent && push!(groups, copy(members))
    end
    return s, groups
end

# Apply the balance convention of the asymmetric covers to each connected component
# of the symmetric support that is bipartite with no diagonal entry: shift `α` by
# `+c` on one side and `-c` on the other, which leaves every product on the support
# unchanged, so that `∑ nza[p]*α[p]` is equal on the two sides. `nza[p]` counts the
# support entries of row `p`. Only an edge list can hold such a component: a
# Woodbury grid allows at most `n ÷ 4` zeros per row, and a bipartite component
# leaves at least `n ÷ 2` zeros in one of its rows.
function _balance_null_components!(α::AbstractVector{T}, supp::EdgeList, nza::AbstractVector{<:Integer}) where {T}
    Base.require_one_based_indexing(α, nza)
    s, groups = _null_components(supp.edges, supp.qsign, length(α))
    for g in groups
        num = zero(T)
        den = 0
        for p in g
            num -= s[p] * nza[p] * α[p]
            den += nza[p]
        end
        c = num / den
        for p in g
            α[p] += s[p] * c
        end
    end
    return α
end

# Scale-relative ridge for a positive-definite preconditioner.
_precond_ridge(dmax::T) where {T} = (dmax > 0 ? dmax : oneunit(T)) * sqrt(eps(T))

# The Newton steps of the multiplier iteration need only inexact solves while
# the active pattern is still changing. A stage starts LSQR at tolerance
# `LSQR_FORCING` times the KKT residual of the previous update, capped at
# `LSQR_ATOL_MAX` and floored at the full-accuracy tolerance `_lsqr_atol`. Once
# a full step leaves the pattern unchanged, the only remaining error is the
# solve's, so the stage finishes at full accuracy; a fixed inexact tolerance
# would instead dither at its noise floor. A stage is accepted as the solution
# only if its last solve ran at full accuracy.
const LSQR_ATOL_MAX = 1e-6
const LSQR_FORCING = 1e-3

# Return the symbolic factorization of `M`, its predicted number of values,
# and its predicted numeric-factorization flop count.
function _precond_analysis(M::SparseMatrixCSC{Float64,Int})
    F = analyze!(SparseCholesky(), M)
    return F, factor_entries(F), factor_flops(F)
end

# Solve the regularized normal equations `B*x = f` of a difference system
# (residuals `x[p] - x[q] - c`) with gauge `v0 = sqrt(2)*s`, where `s`
# holds the number of rows each unknown stands for and `dfull = 2*sum(s)*s`.
# The gauge term cancels the dense part of the complete-support normal matrix,
# leaving
#
#     B = Diagonal(dfull) - L_Z + dθ*L_V + ridge*I,
#
# with `L_Z` the Laplacian of the missing pairs `zedges`, `L_V` that of the
# violated entries `vpairs` (pairs of unknowns), and `czero = dfull - diag(L_Z)`. Uses Jacobi-
# preconditioned CG from `x` while the Gershgorin condition estimate is small and
# sparse Cholesky otherwise. Returns `(sol, cgiters, factored)`.
function _difference_solve!(sol, x, f, czero, dfull, zedges, vpairs, dθ, dmin,
                            dg, degV, r, z, d, Ad, F::SparseCholesky)
    T = eltype(sol)
    N = length(sol)
    fill!(degV, 0)
    for (p, q) in vpairs
        degV[p] += 1
        degV[q] += 1
    end
    dmax = zero(T)
    maxdegV = 0
    for p in _eachindex(dg, czero, degV)
        dg[p] = czero[p] + dθ * degV[p]
        dmax = max(dmax, dg[p])
        maxdegV = max(maxdegV, degV[p])
    end
    # Match the ridge used by the dense path.
    ridge = (dmax > 0 ? dmax : oneunit(T)) * eps(T)
    dg .+= ridge
    it = 0
    κest = oneunit(T) + dθ * 2 * maxdegV / dmin
    if κest <= WOODBURY_CG_KAPPA
        copyto!(sol, x)
        Bmul! = function (y, xx)
            @. y = (dfull + ridge) * xx
            for (p, q) in zedges
                δ = xx[p] - xx[q]
                y[p] -= δ
                y[q] += δ
            end
            for (p, q) in vpairs
                δ = dθ * (xx[p] - xx[q])
                y[p] += δ
                y[q] -= δ
            end
            return y
        end
        it, ok = _pcg!(Bmul!, sol, dg, f, r, z, d, Ad,
                       50 + 20 * ceil(Int, sqrt(κest)), 100 * eps(T) * norm(f))
        ok && return copy(sol), it, false
    end
    # Upper triangle; `sparse` sums duplicate pairs.
    nent = N + length(zedges) + length(vpairs)
    I = Vector{Int}(undef, nent)
    J = Vector{Int}(undef, nent)
    V = Vector{Float64}(undef, nent)
    for p in 1:N
        I[p] = J[p] = p
        V[p] = dg[p]
    end
    k = N
    for (p, q) in zedges
        k += 1
        I[k], J[k] = minmax(p, q)
        V[k] = 1
    end
    for (p, q) in vpairs
        k += 1
        I[k], J[k] = minmax(p, q)
        V[k] = -dθ
    end
    B = sparse(I, J, V, N, N)
    analyze!(F, B)
    factorize!(F, B)
    out = zeros(Float64, N)
    solve!(out, F, CHOLMOD_A, Vector{Float64}(f))
    # Both branches return a `Vector{T}`; CHOLMOD solves in `Float64`.
    return convert(Vector{T}, out), it, true
end

# Storage for the dense normal-equation factorization of the `:dense` path.
_dense_factor_type(::Type{Float64}) = LinearAlgebra.BunchKaufman{Float64,Matrix{Float64},Vector{Int}}
_dense_factor_type(::Type{T}) where {T} = LinearAlgebra.LU{T,Matrix{T},Vector{Int}}

# `AbsLog{2}` augmented-Lagrangian iteration. `boost=true` applies a final
# feasibility shift; the support layout selects the inner solver. Returns the
# log scales and a statistics tuple: the final multipliers (`multipliers`, laid
# out by `_multiplier_storage`), inner solve and iteration counts, the
# LSQR iterations of each solve (`lsqrtrace`), the per-update exits, drops, KKT
# residuals (`kkt`) and penalty weights (`θs`), the convergence flag
# (`kkt[end] <= tol`; always `false` for `maxouter = 0`) with its tolerance,
# the `linsolve` and `precond` choices, the full Cholesky preconditioner's
# predicted entry count `fill_entries` and flop count `factor_flops` (`0` and
# `0.0` without a factor), the number of numeric factorizations `nrefactor`
# (full or forest), the number of LSQR solves preconditioned by the forest
# factor (`nforest`), and the number `nzeroed` of positive multipliers zeroed
# directly on entries with slack while the penalty sat at its cap. `precond` is
# `:factor` (full factor), `:forest`, or `:none`. `polished` is `false`, and
# `polish` is a placeholder of the type that the minimal-cover workers write
# when their active-set finish runs, so that the tuple has one concrete type
# whether or not it does. The traces are vectors for the same reason.
# With `zeroslack=false` the iteration stops at a stall at the penalty cap
# instead of zeroing such multipliers, for callers that finish the solve by the
# active-set method of `_polish_cover` or `_polish_symcover`.
# With `x0 === nothing` the iteration starts from the unweighted least-squares
# fit, whose iterative solvers start from `xfit` (zero when `nothing`). A
# scale-covariant `xfit` keeps a fit that ends at its tolerance covariant.
function _abslog2_auglag(sys::SupportSystem{T}, x0;
                               θ::Real, maxouter::Int, maxiter::Int, linsolve::Symbol, boost::Bool,
                               fillbudget::Real, flopbudget::Real, zeroslack::Bool,
                               tol::Union{Real,Nothing}, xfit=nothing) where {T}
    θ > 1 || throw(ArgumentError("θ must exceed 1; got $θ"))
    tol === nothing || (isfinite(tol) && tol >= 0) ||
        throw(ArgumentError("tol must be finite and nonnegative; got $tol"))
    maxouter >= 0 || throw(ArgumentError("maxouter must be nonnegative; got $maxouter"))
    N = sys.N
    supp = sys.supp
    v0 = sys.v0
    U = sys.U
    use_woodbury = supp isa Grid
    # A difference system whose normal matrix is sparse once the gauge term is
    # chosen to cancel its dense part (see `_difference_solve!`).
    use_cg_diff = (supp isa EdgeList && linsolve === :woodbury) || supp isa DiffGrid
    supp isa EdgeList && use_cg_diff && supp.qsign != -oneunit(T) &&
        throw(ArgumentError("linsolve=:woodbury on an edge list requires a difference system"))
    supp isa DiffGrid && linsolve !== :woodbury &&
        throw(ArgumentError("a difference grid requires linsolve=:woodbury; got :$linsolve"))
    use_cg = use_woodbury || use_cg_diff
    ne = supp isa EdgeList ? length(supp.edges) : 0
    use_lsqr = linsolve === :lsqr
    use_precond = use_lsqr
    # Null vectors of the dense normal matrix, one per group of unknowns.
    nullsign, nullgroups = supp isa EdgeList && !use_lsqr && !use_cg_diff ?
                           _null_components(supp.edges, supp.qsign, N) : (Int8[], Vector{Int}[])
    # The full-factor preconditioner is a CHOLMOD factorization, so other
    # element types use the forest preconditioner throughout.
    use_cholmod = T === Float64
    # Residual multiplicity of each stored entry.
    symmetric = sys.symmetric
    mult = (p, q) -> (symmetric && p != q) ? 2 : 1
    # Multiplier estimates for the support constraints.
    λ = _multiplier_storage(T, supp)
    # Base diagonal of `C`, corrected for the zero set.
    czero = copy(sys.dfull)
    for (p, q) in sys.zedges
        czero[p] -= oneunit(T)
        czero[q] -= oneunit(T)
    end
    # Each Newton step solves `min norm(sqrt(W)*(R*x-c))`. Dense and Woodbury
    # paths solve regularized normal equations; LSQR applies `sqrt(W)*R`
    # matrix-free with a gauge row.
    f = zeros(T, N)
    ws = zeros(T, ne)       # √weight per stored entry, frozen during one solve
    cv = zeros(T, ne + 1)   # √weight · log|A_ij|, with a trailing 0 gauge target
    # Violated entries under the current frozen weights.
    vpat = _violation_pattern(supp)
    # The dense and factor-preconditioned solves (full or forest factor)
    # refactor only when the weights change, and the weights depend only on
    # (θ, active set): cache that key.
    prevθ = Ref(zero(T))
    prevpat = _violation_pattern(supp)
    Bfact = Ref{Union{Nothing,_dense_factor_type(T)}}(nothing)
    vrow = Int[]                             # violated rows, grouped by column (Woodbury path only)
    vcnt = zeros(Int, use_woodbury ? N : 0)  # violated off-diagonal entries per column
    vptr = zeros(Int, use_woodbury ? N + 1 : 0)
    degV = zeros(Int, use_cg ? N : 0)  # violated entries per unknown
    dg = zeros(T, use_cg ? N : 0)      # diagonal of `B`, for the ridge and the CG preconditioner
    # Zero set grouped by column, excluding the diagonal, which `dg` carries.
    zptr = zeros(Int, use_woodbury ? N + 1 : 0)
    zrow = Int[]
    if use_woodbury
        for (p, q) in sys.zedges
            p == q || (zptr[q+1] += 1)
        end
        zptr[1] = 1
        cumsum!(zptr, zptr)
        resize!(zrow, zptr[end] - 1)
        zcursor = zptr[1:end-1]
        # `sys.zedges` ordering keeps each compressed column sorted.
        for (p, q) in sys.zedges
            p == q && continue
            zrow[zcursor[q]] = p
            zcursor[q] += 1
        end
    end
    # Storage for the sparse correction, reused across solves.
    Ccolptr = zeros(Int, use_woodbury ? N + 1 : 0)
    Crowval = Int[]
    Cnzval = T[]
    px = zeros(T, use_precond ? N : 0)   # scale vector recovered from the LSQR variable
    pxv = zeros(T, use_precond ? N : 0)  # `(L'P) \ y`, the unscaled LSQR variable
    pg = zeros(T, use_precond ? N : 0)   # `Rᵀ√W y` before the preconditioner is applied
    mdiag = zeros(T, use_precond ? N : 0)   # weighted degrees, the preconditioner's diagonal
    # The normal-matrix pattern is constant, so one symbolic analysis serves all
    # stages. Use its diagonal if the predicted Cholesky factor exceeds the fill
    # or flop budget.
    Msp = _precond_pattern(T, supp, v0, use_precond ? N : 0, mult)
    MF, fill_entries, flops = use_precond && use_cholmod ? _precond_analysis(Msp) : (nothing, 0, 0.0)
    # Number of stored entries of the user's support, counted as `nnz` counts
    # the input matrix: a symmetric off-diagonal entry is stored in both
    # triangles and so counts twice, and every other stored entry counts once.
    nstored = 0
    if use_precond
        for (p, q) in supp.edges
            nstored += mult(p, q)
        end
    end
    flopcap = flopbudget * nstored   # largest affordable predicted flop count
    use_factor = use_precond && use_cholmod && sizeof(T) * fill_entries <= fillbudget &&
                 (flopbudget == Inf || flops <= flopcap)
    # Positions of the entries each factored solve overwrites: the diagonal, and
    # both copies of each off-diagonal support entry.
    dpos = use_factor ? [_nzindex(Msp, p, p) for p in 1:N] : Int[]
    epos = zeros(Int, use_factor ? 2 * ne : 0)
    if use_factor
        for (e, (p, q)) in enumerate(supp.edges)
            p == q && continue
            epos[2 * e - 1] = _nzindex(Msp, p, q)
            epos[2 * e] = _nzindex(Msp, q, p)
        end
    end
    # Forest preconditioner, used when the full factor is over budget or the
    # element type is not CHOLMOD's: a maximum-weight spanning forest of the
    # couplings among violated entries, every entry's contribution to the
    # diagonal, the diagonal of `v0 v0ᵀ`, and a ridge. The couplings among
    # violated entries form a forest up to a few edges in practice, so little is
    # lost, and the factorization has no fill, no symbolic analysis, and no
    # budget. It is rebuilt for each new `(θ, vpat)`.
    HF = Ref{Union{Nothing,TreeCholesky{T}}}(nothing)
    hI = Int[]
    hJ = Int[]
    hV = T[]
    hW = T[]
    rhs = zeros(T, use_woodbury ? N : 0, size(U, 2) + 1)
    wsol = similar(rhs)
    WF = use_woodbury ? SparseCholesky() : nothing
    dmin = use_cg ? minimum(sys.dfull) : oneunit(T)
    cgx = zeros(T, use_cg ? N : 0)
    cgr = zeros(T, use_cg ? N : 0)
    cgz = zeros(T, use_cg ? N : 0)
    cgd = zeros(T, use_cg ? N : 0)
    cgAd = zeros(T, use_cg ? N : 0)
    vpairs = Tuple{Int,Int}[]   # violated entries as pairs of unknowns (difference path only)
    DF = use_cg_diff ? SparseCholesky() : nothing
    nsolves = Ref(0)
    nlsqr = Ref(0)
    # LSQR tolerance: full accuracy for the unweighted start, then per stage.
    lsqratol = Ref(_lsqr_atol(T))
    lsqrtrace = Int[]   # LSQR iterations of each solve
    ncg = Ref(0)
    nchol = Ref(0)
    nrefactor = Ref(0)
    nforest = Ref(0)
    solve_weighted = function (x, θ)
        nsolves[] += 1
        if supp isa Grid
            # `B + v0*v0' = C + U*U'`, with `C` corrected for zero and
            # violated entries.
            dθ = θ === nothing ? zero(T) : T(θ) - oneunit(T)
            bscalel = dθ > 0 ? inv(2 * dθ) : zero(T)
            fill!(f, zero(T))
            copyto!(dg, czero)
            fill!(degV, 0)
            empty!(vrow)
            _assemble_woodbury!(f, dg, degV, vrow, vcnt, vpat, x, θ, λ, bscalel, supp, symmetric, dθ)
            vptr[1] = 1
            for q in 1:N
                vptr[q+1] = vptr[q] + vcnt[q]
            end
            # Match the ridge used by the dense path.
            dmax = zero(T)
            maxdegV = 0
            for p in 1:N
                dmax = max(dmax, dg[p] + oneunit(T))
                maxdegV = max(maxdegV, degV[p])
            end
            ridge = (dmax > 0 ? dmax : oneunit(T)) * eps(T)
            for p in 1:N
                dg[p] += oneunit(T) + ridge
            end
            C = _assemble_C!(Ccolptr, Crowval, Cnzval, zptr, zrow, vptr, vrow, dg, dθ, N)
            # Use CG while the Gershgorin condition estimate remains small.
            κest = oneunit(T) + dθ * 2 * maxdegV / dmin
            if κest <= WOODBURY_CG_KAPPA
                copyto!(cgx, x)
                Bmul! = function (yy, xx)
                    _symmul!(yy, C, xx)
                    # Indicator columns make the low-rank term a block sum.
                    for k in axes(U, 2)
                        s = zero(T)
                        for p in 1:N
                            u = U[p, k]
                            iszero(u) || (s += u * xx[p])
                        end
                        for p in 1:N
                            u = U[p, k]
                            iszero(u) || (yy[p] += u * s)
                        end
                    end
                    return yy
                end
                it, ok = _pcg!(Bmul!, cgx, dg, f, cgr, cgz, cgd, cgAd,
                               50 + 20 * ceil(Int, sqrt(κest)), 100 * eps(T) * norm(f))
                ncg[] += it
                ok && return copy(cgx)
            end
            nchol[] += 1
            analyze!(WF, C)
            factorize!(WF, C)
            return _woodbury_solve!(zeros(T, N), WF, U, f, rhs, wsol)
        end
        if use_cg_diff
            fill!(f, zero(T))
            weighted = θ !== nothing
            θl = weighted ? T(θ) : oneunit(T)
            bscalel = weighted ? inv(2 * (θl - oneunit(T))) : zero(T)
            _assemble_difference!(f, vpat, x, θl, λ, bscalel, weighted, supp)
            _violated_pairs!(vpairs, vpat, supp)
            dθ = weighted ? θl - oneunit(T) : zero(T)
            sol, it, chol = _difference_solve!(cgx, x, f, czero, sys.dfull, sys.zedges, vpairs,
                                               dθ, dmin, dg, degV, cgr, cgz, cgd, cgAd, DF)
            ncg[] += it
            nchol[] += chol
            return sol
        end
        # The closures below capture `edges`; a captured variable assigned in
        # more than one branch would be boxed and lose its type.
        edges = supp.edges
        cvals = supp.cvals
        qs = supp.qsign
        if use_lsqr
            weighted = θ !== nothing
            θl = weighted ? T(θ) : oneunit(T)
            sscalel = weighted ? inv(2 * θl) : zero(T)
            bscalel = weighted ? inv(2 * (θl - oneunit(T))) : zero(T)
            for (e, (p, q)) in enumerate(edges)
                c = cvals[e]
                l = λ[e]
                viol = weighted && (x[p] + qs * x[q] - c) < l * bscalel
                vpat[e] = viol
                sw = sqrt(mult(p, q) * (viol ? θl : oneunit(T)))
                ws[e] = sw
                # Active entries fit toward the shifted target `c + λ/(2θ)`.
                cv[e] = sw * (viol ? c + l * sscalel : c)
            end
            g = ne + 1   # index of the appended gauge row
            if use_factor
                if prevθ[] != θl || vpat != prevpat
                    # Refill the preconditioner with the weights this solve
                    # freezes and refactor it in place: the pattern, and so the
                    # symbolic analysis, is the same on every solve. Weighted
                    # degrees `mdiag` are the diagonal of `RᵀWR`.
                    fill!(mdiag, zero(T))
                    nzv = nonzeros(Msp)
                    fill!(nzv, zero(T))
                    for (e, (p, q)) in enumerate(edges)
                        w = ws[e]^2
                        if p == q
                            mdiag[p] += 4 * w
                        else
                            mdiag[p] += w
                            mdiag[q] += w
                            nzv[epos[2 * e - 1]] += qs * w
                            nzv[epos[2 * e]] += qs * w
                        end
                    end
                    dmax = zero(T)
                    for p in 1:N
                        mdiag[p] += v0[p]^2
                        dmax = max(dmax, mdiag[p])
                    end
                    ridge = _precond_ridge(dmax)
                    for p in 1:N
                        nzv[dpos[p]] = mdiag[p] + ridge
                    end
                    factorize!(MF, Msp)
                    nrefactor[] += 1
                    prevθ[] = θl
                    copyto!(prevpat, vpat)
                end
                # `K = P'L` is the preconditioner; LSQR iterates on `y = K' x`.
                Pmul! = function (y, yv)
                    solve_up!(pxv, MF, yv)
                    for (e, (p, q)) in enumerate(edges)
                        y[e] = ws[e] * (pxv[p] + qs * pxv[q])
                    end
                    y[g] = dot(v0, pxv)
                    return y
                end
                Ptmul! = function (z, y)
                    fill!(pg, zero(T))
                    for (e, (p, q)) in enumerate(edges)
                        t = ws[e] * y[e]
                        pg[p] += t
                        pg[q] += qs * t
                    end
                    @. pg += v0 * y[g]
                    solve_ptl!(z, MF, pg)
                    return z
                end
                mul!(px, Msp, x)
                solve_ptl!(px, MF, px)
                soly, it = _lsqr(Pmul!, Ptmul!, cv, px; atol=lsqratol[])
                nlsqr[] += it
                push!(lsqrtrace, it)
                return solve_up!(soly, MF, soly)
            elseif use_precond
                if prevθ[] != θl || vpat != prevpat
                    # Forest matrix: a maximum-weight spanning forest of the
                    # violated couplings of `RᵀWR`, the diagonal of all of
                    # `RᵀWR` and of `v0 v0ᵀ`, and a ridge. The diagonal
                    # dominates the kept couplings, so the pivots stay positive.
                    empty!(hI); empty!(hJ); empty!(hV); empty!(hW)
                    fill!(mdiag, zero(T))
                    for (e, (p, q)) in enumerate(edges)
                        w = ws[e]^2
                        if p == q
                            mdiag[p] += 4 * w
                        else
                            mdiag[p] += w
                            mdiag[q] += w
                            if vpat[e]
                                push!(hI, p); push!(hJ, q); push!(hV, qs * w); push!(hW, w)
                            end
                        end
                    end
                    dmax = zero(T)
                    for p in 1:N
                        mdiag[p] += v0[p]^2
                        dmax = max(dmax, mdiag[p])
                    end
                    ridge = _precond_ridge(dmax)
                    keep = max_weight_forest(N, hI, hJ, hW)
                    HF[] = tree_cholesky(N, hI[keep], hJ[keep], hV[keep], mdiag .+ ridge)
                    nrefactor[] += 1
                    prevθ[] = θl
                    copyto!(prevpat, vpat)
                end
                nforest[] += 1
                HFc = HF[]::TreeCholesky{T}
                # `K = L` from the forest factor, as `K = P'L` in the full-factor branch.
                Fmul! = function (y, yv)
                    solve_up!(pxv, HFc, yv)
                    for (e, (p, q)) in enumerate(edges)
                        y[e] = ws[e] * (pxv[p] + qs * pxv[q])
                    end
                    y[g] = dot(v0, pxv)
                    return y
                end
                Ftmul! = function (z, y)
                    fill!(pg, zero(T))
                    for (e, (p, q)) in enumerate(edges)
                        t = ws[e] * y[e]
                        pg[p] += t
                        pg[q] += qs * t
                    end
                    @. pg += v0 * y[g]
                    solve_ptl!(z, HFc, pg)
                    return z
                end
                lt_mul!(px, HFc, x)
                soly, it = _lsqr(Fmul!, Ftmul!, cv, px; atol=lsqratol[])
                nlsqr[] += it
                push!(lsqrtrace, it)
                return solve_up!(soly, HFc, soly)
            end
            Amul! = function (y, xx)
                for (e, (p, q)) in enumerate(edges)
                    y[e] = ws[e] * (xx[p] + qs * xx[q])
                end
                y[g] = dot(v0, xx)
                return y
            end
            Atmul! = function (z, y)
                fill!(z, zero(T))
                for (e, (p, q)) in enumerate(edges)
                    t = ws[e] * y[e]
                    z[p] += t
                    z[q] += qs * t
                end
                @. z += v0 * y[g]
                return z
            end
            sol, it = _lsqr(Amul!, Atmul!, cv, x; atol=lsqratol[])
            nlsqr[] += it
            push!(lsqrtrace, it)
            return sol
        else
            fill!(f, zero(T))
            weighted = θ !== nothing
            θl = weighted ? T(θ) : oneunit(T)
            bscalel = weighted ? inv(2 * (θl - oneunit(T))) : zero(T)
            _assemble_difference!(f, vpat, x, θl, λ, bscalel, weighted, supp)
            if Bfact[] === nothing || prevθ[] != θl || vpat != prevpat
                # Adding `s*sᵀ` for each null vector `s` makes `B` nonsingular,
                # and since `f ⊥ s` the solution satisfies `sᵀx = 0`.
                B = zeros(T, N, N)
                for g in nullgroups, q in g, p in g
                    B[p, q] += nullsign[p] * nullsign[q]
                end
                for (e, (p, q)) in enumerate(edges)
                    w = vpat[e] ? θl : oneunit(T)
                    B[p, p] += w
                    B[p, q] += qs * w
                    if q != p
                        B[q, q] += w
                        B[q, p] += qs * w
                    end
                end
                # Support-free variables receive an identity row.
                for p in 1:N
                    sys.hassupp[p] || (B[p, p] = oneunit(T))
                end
                # Narrower types promote to Float64 before reaching this path,
                # so anything else is wider than LAPACK handles.
                Bfact[] = T === Float64 ? bunchkaufman!(Symmetric(B)) : lu!(B)
                prevθ[] = θl
                copyto!(prevpat, vpat)
            end
            return (Bfact[] \ f)::Vector{T}
        end
    end
    x = x0 === nothing ? solve_weighted(xfit === nothing ? zeros(T, N) : xfit, nothing) : x0
    # Absolute thresholds preserve covariance under rescaling because the
    # residuals are logarithmic.
    vtol = tol === nothing ? AL_TOL_EPS * eps(T) : T(tol)
    # Precision bounds the usable penalty: the cap is `1e6` (LSQR) or `1e8`
    # (exact solves) in `Float64` and grows as `1/sqrt(eps(T))`.
    θcap = T(use_lsqr ? 1e6 : 1e8) * sqrt(T(eps(Float64)) / eps(T))
    # Slack below the inner solver's resolution is indistinguishable from an
    # active entry.
    zdrain = sqrt(eps(T))
    θcur = T(θ)
    exits = Symbol[]
    drops = T[]
    viols = T[]
    θtrace = T[]
    converged = false
    vprev = T(Inf)
    nstall = 0
    vbest = T(Inf)   # residual that the next tenfold contraction is measured from
    nzeroing = 0     # direct zeroings of slack multipliers since `vbest` was set
    nzeroed = 0
    nslow = 0        # consecutive slow updates at the penalty cap
    inexact() = use_lsqr && lsqratol[] > _lsqr_atol(T)
    for _ in 1:maxouter
        lsqratol[] = clamp(T(LSQR_FORCING) * vprev, _lsqr_atol(T), T(LSQR_ATOL_MAX))
        sscale = inv(2 * θcur)
        bscale = inv(2 * (θcur - oneunit(T)))
        fcur = _fal(x, θcur, λ, sscale, bscale, supp, symmetric)
        exit = :maxiter
        drop = zero(T)
        for _ in 1:maxiter
            xnew = solve_weighted(x, θcur)
            t = one(T)
            xt = xnew
            fnew, stable = _falpat(xt, θcur, λ, sscale, bscale, vpat, supp, symmetric)
            while fnew > fcur && t > 500_000 * eps(T)
                t /= 2
                xt = x .+ t .* (xnew .- x)
                fnew = _fal(xt, θcur, λ, sscale, bscale, supp, symmetric)
                stable = false
            end
            # No step above the floor decreases the objective: keep `x`.
            if fnew > fcur
                drop = zero(T)
                exit = :linesearch
                break
            end
            x = xt
            drop = (fcur - fnew) / max(fcur, one(T))
            # For exact inner solves, an unchanged active set ends the descent.
            # LSQR solves instead repeat until the objective stops decreasing,
            # which refines the solution of the piece that holds.
            if !use_lsqr && stable
                exit = :stable
                break
            end
            if fcur - fnew <= 5000 * eps(T) * max(fcur, one(T))
                exit = :decrease
                break
            end
            fcur = fnew
            stable && (lsqratol[] = _lsqr_atol(T))
        end
        push!(exits, exit)
        push!(drops, drop)
        push!(θtrace, θcur)
        v, θdrain = _update_multipliers!(λ, x, θcur, zdrain, supp, symmetric)
        push!(viols, v)
        # Only a stage minimized at full accuracy can be the solution: the KKT
        # residual measures constraint violation, not how well the stage
        # objective was minimized. An inexact stage that meets the test is
        # followed by a stage at the floor tolerance, which `v <= vtol` selects.
        if v <= vtol && !inexact()
            converged = true
            break
        end
        # At the penalty cap the contraction rate is fixed, so when the
        # active-set finish follows, two consecutive slow updates end the
        # iteration: the finish resolves the remaining constraints in fewer
        # solves than further updates would. A stage that ran out of inner
        # iterations is skipped: its update does not reflect the contraction
        # of a minimized stage.
        if !zeroslack && θcur >= θcap && exit != :maxiter
            nslow = v * AL_CAP_CONTRACTION > vprev ? nslow + 1 : 0
            nslow >= 2 && break
        end
        θnext = v > vprev / 10 ? 10 * θcur : θcur
        if 10 * v <= vbest
            vbest = v
            nzeroing = 0
        end
        if 10 * v > 9 * vprev
            if θdrain > θcur && θcur < θcap
                # A positive multiplier on an entry with slack holds the
                # residual fixed until it reaches zero: finish it in one update.
                θnext = max(θnext, θdrain)
                nstall = 0
            elseif zeroslack && θdrain > θcur && nzeroing < 3
                # At the cap the penalty cannot finish the drain, so zero those
                # multipliers directly. A zeroed multiplier can regrow; three
                # zeroings without a tenfold contraction end the attempt. A
                # caller that finishes the solve by the active-set method skips
                # this and stops at the stall instead.
                nzeroed += _zero_slack_multipliers!(λ, x, zdrain, supp, symmetric)
                nzeroing += 1
                nstall = 0
            else
                # Stop after three passes at the inner solver's accuracy floor.
                nstall += 1
                nstall >= 3 && break
            end
        else
            nstall = 0
        end
        θcur = min(θnext, θcap)
        vprev = v
    end
    # Hard covers receive a final uniform feasibility shift.
    if boost
        γ = _boost_shift(x, supp, symmetric)
        for p in 1:N
            x[p] += γ
        end
    end
    return x, (; multipliers=λ, nsolves=nsolves[], lsqriters=nlsqr[], lsqrtrace, cgiters=ncg[],
               cholsolves=nchol[], nouter=length(exits), exits,
               drops, kkt=viols, θs=θtrace,
               converged, tol=vtol, polished=false,
               polish=(; certified=false, nsteps=0, primal=T(NaN), ptol=T(NaN), dual=T(NaN), dtol=T(NaN)),
               linsolve=(use_lsqr ? :lsqr : use_cg ? :woodbury : :dense),
               precond=(!use_precond ? :none : use_factor ? :factor : :forest),
               nrefactor=nrefactor[], nforest=nforest[], fill_entries, factor_flops=flops, nzeroed)
end

# Worker for `symcover_min(::AbsLog{2})`, returning `(a, stats)`. A supplied
# `start` replaces the cold initial solve. Narrow types compute in `Float64`.
# With `polish`, the active-set solver of `_polish_symcover` finishes a
# multiplier iteration that stops before converging, and the iteration then
# stops at its first stall at the penalty cap rather than zeroing slack
# multipliers (`zeroslack`, which defaults to `!polish`). When the finish runs,
# `stats.polished` is `true` and `stats.polish` holds `certified`, the step
# count `nsteps`, and the KKT check of
# `_polish_difference_qp` (`primal`, `ptol`, `dual`, `dtol`), and
# `stats.converged == stats.polish.certified`. A certified finish replaces the
# multiplier iterate, so `stats.kkt` then describes the iterate, not the result.
function _symcover_min_abslog2(A::AbstractMatrix; start=nothing, boost::Bool=true, polish::Bool=true,
                               zeroslack::Bool=!polish, fname=:symcover_min, kwargs...)
    (; θ, maxouter, maxiter, linsolve, fillbudget, flopbudget, tol) = _auglag_options(; kwargs...)
    linsolve in (:auto, :dense, :lsqr, :woodbury) ||
        throw(ArgumentError("linsolve must be :auto, :dense, :lsqr, or :woodbury; got :$linsolve"))
    # Shared symmetry check for native symmetric minimal covers.
    require_abs_symmetric(A, fname)
    ax = axes(A, 1)
    axes(A, 2) == ax || throw(ArgumentError("symcover_min requires a square matrix"))
    # The problem depends only on `abs.(A)`, so the working type is real.
    T = float(real(eltype(A)))
    # Solver tolerances require at least Float64 resolution.
    if eps(T) > eps(Float64)
        a64, stats = _symcover_min_abslog2(convert(AbstractMatrix{promote_type(eltype(A), Float64)}, A);
                                           θ, maxouter, maxiter, linsolve, start, boost, fillbudget, flopbudget,
                                           polish, zeroslack, tol, fname)
        # Narrowing rounds to nearest and so can round a product below its entry.
        a = T.(a64)
        boost && _certify_cover!(a, A, fname)
        return a, stats
    end
    n = length(ax)
    use_lsqr = linsolve === :lsqr
    # One counting traversal decides the solver; the layout it needs is built after.
    o = first(ax) - 1
    nza = zeros(Int, n)    # support entries per row, counted in both orientations
    foreach_support_sym(A) do i, j, v
        nza[i-o] += 1
        i == j || (nza[j-o] += 1)
    end
    hassupp = falses(n)
    nsupp = 0              # support entries of `A`, counted in both orientations
    maxzero = 0            # largest number of zeros in any row of `A`
    for ip in 1:n
        hassupp[ip] = nza[ip] > 0
        nsupp += nza[ip]
        maxzero = max(maxzero, n - nza[ip])
    end
    # `n*I - L_Z` is positive definite only while no row carries more than
    # `n ÷ 4` zeros; the total budget bounds cost.
    nzero = n * n - nsupp
    zbudget = 4 * n
    use_woodbury = false
    if !use_lsqr && linsolve !== :dense
        ok = T === Float64 && maxzero <= n ÷ 4 && nzero <= zbudget
        if linsolve === :woodbury && !ok
            T === Float64 ||
                throw(ArgumentError("linsolve=:woodbury requires Float64 arithmetic, but `A` works in $T; use :dense or :lsqr"))
            maxzero <= n ÷ 4 ||
                throw(ArgumentError("linsolve=:woodbury requires every row of `A` to have at most n ÷ 4 = $(n ÷ 4) zeros; got $maxzero"))
            throw(ArgumentError("linsolve=:woodbury requires `A` to have at most 4n = $zbudget zeros in total; got $nzero"))
        end
        use_woodbury = ok
    end
    if linsolve === :auto && !use_woodbury && nsupp <= AUTO_LSQR_MAX_DENSITY * (n * n)
        use_lsqr = true
        linsolve = :lsqr
    end
    # Start the LSQR iteration from the heuristic cover. `maxouter == 0` returns
    # the unweighted fit instead.
    if start === nothing && use_lsqr && maxouter > 0
        start = symcover(A)
    end
    # Woodbury uses a grid; dense and LSQR use an edge list.
    supp = if use_woodbury
        C = fill(T(-Inf), n, n)
        foreach_support_sym(A) do i, j, v
            C[i-o, j-o] = log(T(v))
        end
        Grid{T}(C)
    else
        G = _sym_support(A, T)
        edges = Tuple{Int,Int}[]
        cvals = T[]
        for (ip, i) in enumerate(ax)
            for s in _slots(G, i)
                jp = G.idx[s] - first(ax) + 1
                if jp >= ip
                    push!(edges, (ip, jp))
                    push!(cvals, log(G.val[s]))
                end
            end
        end
        EdgeList{T}(edges, cvals)
    end
    # Zero set defining the off-diagonal pattern of sparse `C`, grouped by row.
    zedges = Tuple{Int,Int}[]
    if use_woodbury
        Cgrid = supp.C
        for ip in 1:n
            for jp in ip:n
                isfinite(Cgrid[ip, jp]) || push!(zedges, (ip, jp))
            end
        end
    end
    # The ridge handles singular symmetric support graphs.
    sys = SupportSystem{T}(n, supp, true, hassupp,
                           use_woodbury ? fill(T(n), n) : T[], zedges,
                           ones(T, use_woodbury ? n : 0, use_woodbury ? 1 : 0),
                           zeros(T, n))
    x0 = start === nothing ? nothing :
         T[hassupp[ip] ? log(T(start[i])) : zero(T) for (ip, i) in enumerate(ax)]
    # Without a start the iteration begins at the unweighted fit. Its iterative
    # solvers stop at a tolerance, so start them from the covariant start of
    # `symcover`.
    xfit = nothing
    if x0 === nothing && (use_lsqr || use_woodbury)
        xfit = zeros(T, n)
        _sym_unconstrained_log!(xfit, f -> foreach_support_sym((i, j, v) -> f(i - o, j - o, log(T(v))), A))
    end
    α, stats = _abslog2_auglag(sys, x0; θ, maxouter, maxiter, linsolve, boost, fillbudget, flopbudget, zeroslack,
                               tol, xfit)
    if polish && !stats.converged && maxouter > 0
        α, certified, nsteps, kkt = _polish_symcover(α, supp; multipliers=stats.multipliers,
                                                     budgets=(; fillbudget, flopbudget))
        stats = merge(stats, (; converged=certified, polished=true,
                              polish=(; certified, nsteps, primal=T(kkt.primal), ptol=T(kkt.ptol),
                                      dual=T(kkt.dual), dtol=T(kkt.dtol))))
    end
    _warn_unconverged(fname, stats, maxouter)
    supp isa EdgeList && _balance_null_components!(α, supp, nza)
    _check_representable(α, ip -> hassupp[ip], nothing, nothing, T, fname; gauge=false)
    # Dense scale vector matching cover/symcover; `similar(A, …)` is a SparseVector for sparse A.
    a = similar(Array{T}, ax)
    for (ip, i) in enumerate(ax)
        a[i] = hassupp[ip] ? exp(α[ip]) : zero(T)
    end
    boost && _certify_cover!(a, A, fname)
    return a, stats
end

# Worker for `cover_min(::AbsLog{2})` and `cover_transversal`, returning
# `(a, b, stats)`. With `transversal=true`, the cover is tight on a
# maximum-product transversal, which eliminates the column scales, and the
# transversal's duals are the start; a vector `transversal` names the column
# matched to each row position instead, which must also be a maximum-product
# transversal. With `polish`, the active-set solver of `_polish_cover` finishes
# a multiplier iteration that stops before converging, and the iteration then
# stops at its first stall at the penalty cap rather than zeroing slack
# multipliers (`zeroslack`, which defaults to `!polish`). `stats` is as for
# `_symcover_min_abslog2`.
function _cover_min_abslog2(A::AbstractMatrix; start=nothing, boost::Bool=true,
                            transversal::Union{Nothing,Bool,AbstractVector{<:Integer}}=nothing,
                            polish::Bool=true, zeroslack::Bool=!polish, fname::Symbol=:cover_min,
                            kwargs...)
    (; θ, maxouter, maxiter, linsolve, fillbudget, flopbudget, tol) = _auglag_options(; kwargs...)
    tt = transversal !== nothing && transversal !== false
    if tt
        linsolve in (:auto, :dense, :lsqr, :woodbury) ||
            throw(ArgumentError("$fname: linsolve must be :auto, :dense, :lsqr, or :woodbury; got :$linsolve"))
        start === nothing || throw(ArgumentError("$fname does not accept a start"))
    else
        linsolve in (:auto, :dense, :lsqr, :woodbury) ||
            throw(ArgumentError("linsolve must be :auto, :dense, :lsqr, or :woodbury; got :$linsolve"))
    end
    axr = axes(A, 1)
    axc = axes(A, 2)
    # The problem depends only on `abs.(A)`, so the working type is real.
    T = float(real(eltype(A)))
    # Solver tolerances require at least Float64 resolution.
    if eps(T) > eps(Float64)
        a64, b64, stats = _cover_min_abslog2(convert(AbstractMatrix{promote_type(eltype(A), Float64)}, A);
                                             θ, maxouter, maxiter, linsolve, start, boost, fillbudget, flopbudget,
                                             transversal, polish, zeroslack, tol, fname)
        # Narrowing rounds to nearest and so can round a product below its entry.
        a, b = T.(a64), T.(b64)
        boost && _certify_cover!(a, b, A, fname)
        return a, b, stats
    end
    m = length(axr)
    n = length(axc)
    N = m + n
    use_lsqr = linsolve === :lsqr
    # Stack row positions before column positions; scatter results back to `A`'s axes.
    or = first(axr) - 1
    oc = first(axc) - 1
    nzrow = zeros(Int, m)   # support entries per row, for the balance convention
    nzcol = zeros(Int, n)   # ditto per column
    foreach_support(A) do i, j, v
        nzrow[i-or] += 1
        nzcol[j-oc] += 1
    end
    ne = sum(nzrow)
    hasrow = nzrow .> 0
    hascol = nzcol .> 0
    # `min(m,n)*I - L_Z` is positive definite only while no row or column
    # carries more than `min(m,n) ÷ 4` zeros; the total budget bounds cost.
    maxzero = 0
    for ip in 1:m
        maxzero = max(maxzero, n - nzrow[ip])
    end
    for jp in 1:n
        maxzero = max(maxzero, m - nzcol[jp])
    end
    zbound = min(m, n) ÷ 4
    # Enforce both per-axis and total zero-count limits.
    nzero = m * n - ne
    zbudget = 4 * max(m, n)
    use_woodbury = false
    if !use_lsqr && linsolve !== :dense
        ok = T === Float64 && maxzero <= zbound && nzero <= zbudget
        if linsolve === :woodbury && !ok
            T === Float64 ||
                throw(ArgumentError("linsolve=:woodbury requires Float64 arithmetic, but `A` works in $T; use :dense or :lsqr"))
            maxzero <= zbound ||
                throw(ArgumentError("linsolve=:woodbury requires every row and column of `A` to have at most min(m, n) ÷ 4 = $zbound zeros; got $maxzero"))
            throw(ArgumentError("linsolve=:woodbury requires `A` to have at most 4·max(m, n) = $zbudget zeros in total; got $nzero"))
        end
        use_woodbury = ok
    end
    if linsolve === :auto && !use_woodbury && ne <= AUTO_LSQR_MAX_DENSITY * (m * n)
        use_lsqr = true
        linsolve = :lsqr
    end
    # The transversal-tight system takes the same guards for its sparse
    # difference solve; other problems use a Woodbury grid.
    use_woodbury && (linsolve = :woodbury)
    use_grid = use_woodbury && !tt
    # Start the LSQR iteration from the heuristic cover.
    if start === nothing && use_lsqr && maxouter > 0 && !tt
        start = _cover!(similar(Array{T}, axr), similar(Array{T}, axc), A; start=:unconstrained, fname=:cover_min)
    end
    x0 = nothing
    # Woodbury uses a grid and the transversal-tight Woodbury solve a difference
    # grid; dense, LSQR, and other transversal-tight solves use an edge list.
    supp = if use_grid
        C = fill(T(-Inf), m, n)
        foreach_support(A) do i, j, v
            C[i-or, j-oc] = log(T(v))
        end
        Grid{T}(C)
    else
        G = _row_support(A, T)
        if tt
            ts = _transversal_system(G, axc, T, fname, transversal)
            (; σ, τ, ctrans, dsupp, comp, offs, nc) = ts
            x0 = ts.y0
            if use_woodbury
                # Entry `(i, j)` constrains components `comp[i]` and `comp[τ[j]]`.
                Cd = fill(T(-Inf), m, n)
                ke = 0   # index into `dsupp.edges`, which follows the same traversal
                for (ip, i) in enumerate(axr)
                    for s in _slots(G, i)
                        jp = G.idx[s] - first(axc) + 1
                        jp == σ[ip] && continue
                        ke += 1
                        comp[ip] == comp[τ[jp]] && continue
                        Cd[ip, jp] = dsupp.cvals[ke] - offs[ip] + offs[τ[jp]]
                    end
                end
                DiffGrid{T}(Cd, comp, comp[τ])
            else
                _contract_system(dsupp, comp, offs)
            end
        else
            edges = Tuple{Int,Int}[]
            cvals = T[]
            for (ip, i) in enumerate(axr)
                for s in _slots(G, i)
                    push!(edges, (ip, m + G.idx[s] - first(axc) + 1))
                    push!(cvals, log(G.val[s]))
                end
            end
            EdgeList{T}(edges, cvals)
        end
    end
    # Zero set defining the off-diagonal pattern of sparse `C`.
    zedges = Tuple{Int,Int}[]
    dfull = zeros(T, use_grid ? N : 0)
    Umat = zeros(T, use_grid ? N : 0, use_grid ? 2 : 0)
    if use_grid
        for ip in 1:m
            dfull[ip] = T(n)
            Umat[ip, 1] = oneunit(T)
        end
        for jp in 1:n
            dfull[m+jp] = T(m)
            Umat[m+jp, 2] = oneunit(T)
        end
        Cgrid = supp.C
        for ip in 1:m
            for jp in 1:n
                isfinite(Cgrid[ip, jp]) || push!(zedges, (ip, m + jp))
            end
        end
    end
    # Pin the global row/column gauge on supported variables.
    v0 = zeros(T, N)
    for ip in 1:m
        hasrow[ip] && (v0[ip] = one(T))
    end
    for jp in 1:n
        hascol[jp] && (v0[m+jp] = -one(T))
    end
    sys = if tt
        # Unknowns are the component scales; a component is isolated when no
        # entry joins it to another.
        hasedge = _mark_supported!(falses(nc), supp)
        if use_woodbury
            # Rows per component, and the missing pairs: one per structurally
            # zero `(i, j)` off the transversal joining two components.
            csize = zeros(T, nc)
            for p in 1:m
                csize[comp[p]] += oneunit(T)
            end
            stored = falses(n)
            for (ip, i) in enumerate(axr)
                fill!(stored, false)
                for sl in _slots(G, i)
                    stored[G.idx[sl] - first(axc) + 1] = true
                end
                for jp in 1:n
                    (stored[jp] || jp == σ[ip]) && continue
                    comp[ip] == comp[τ[jp]] && continue
                    push!(zedges, (comp[ip], comp[τ[jp]]))
                end
            end
            SupportSystem{T}(nc, supp, false, hasedge, (2 * T(m)) .* csize, zedges,
                             zeros(T, 0, 0), sqrt(T(2)) .* csize)
        else
            SupportSystem{T}(nc, supp, false, hasedge, T[], zedges, Umat, T.(hasedge))
        end
    else
        SupportSystem{T}(N, supp, false, vcat(hasrow, hascol), dfull, zedges, Umat, v0)
    end
    x0 = if start === nothing
        x0
    else
        sa, sb = start
        s0 = zeros(T, N)
        for (ip, i) in enumerate(axr)
            hasrow[ip] && (s0[ip] = log(T(sa[i])))
        end
        for (jp, j) in enumerate(axc)
            hascol[jp] && (s0[m+jp] = log(T(sb[j])))
        end
        s0
    end
    # Without a start the iteration begins at the unweighted fit. Its iterative
    # solvers stop at a tolerance, so start them from the covariant start of
    # `cover`, shifted along the gauge `v0` (which leaves every residual of the
    # support unchanged) to satisfy the gauge condition `v0ᵀx = 0` exactly.
    xfit = nothing
    if x0 === nothing && (use_lsqr || use_grid)
        α, β, _, _ = _covariant_start_log(flat_support(A, T), axr, axc, T)
        xfit = vcat(α, β)
        nv = dot(v0, v0)
        iszero(nv) || (xfit .-= (dot(v0, xfit) / nv) .* v0)
    end
    x, stats = _abslog2_auglag(sys, x0; θ, maxouter, maxiter, linsolve,
                               boost=boost && !tt, fillbudget, flopbudget, zeroslack, tol, xfit)
    if polish && !stats.converged && maxouter > 0
        x, certified, nsteps, kkt = _polish_cover(x, supp, m; multipliers=stats.multipliers,
                                                  budgets=(; fillbudget, flopbudget))
        stats = merge(stats, (; converged=certified, polished=true,
                              polish=(; certified, nsteps, primal=T(kkt.primal), ptol=T(kkt.ptol),
                                      dual=T(kkt.dual), dtol=T(kkt.dtol))))
    end
    _warn_unconverged(fname, stats, maxouter)
    if tt
        x = _transversal_scales(x[comp] .+ offs, dsupp, σ, ctrans, boost)
    end
    a, b = _finish_cover(A, x, nzrow, nzcol, T, fname, boost)
    return a, b, stats
end

# Cover factors of `A` from the stacked log scales `x = (α; β)` (row positions,
# then column positions), with the balance convention applied independently to
# each support component, and, with `boost`, certified to cover `A`. `nzrow`
# and `nzcol` count the support entries of each row and column position.
function _finish_cover(A::AbstractMatrix, x::Vector{T}, nzrow::Vector{Int}, nzcol::Vector{Int},
                       ::Type{T}, fname::Symbol, boost::Bool) where {T}
    axr, axc = axes(A, 1), axes(A, 2)
    m, n = length(axr), length(axc)
    hasrow = nzrow .> 0
    hascol = nzcol .> 0
    # Apply the balance convention independently to each support component.
    rowcomp, colcomp, ncomp, _, _ = _support_components(A)
    Lα = zeros(T, ncomp)
    Lβ = zeros(T, ncomp)
    nec = zeros(Int, ncomp)
    for ip in 1:m
        c = rowcomp[ip]
        c == 0 && continue
        Lα[c] += nzrow[ip] * x[ip]
        nec[c] += nzrow[ip]
    end
    for jp in 1:n
        c = colcomp[jp]
        c == 0 && continue
        Lβ[c] += nzcol[jp] * x[m+jp]
    end
    s = Lβ
    for c in 1:ncomp
        s[c] = (Lβ[c] - Lα[c]) / (2 * nec[c])
    end
    lα = [hasrow[ip] ? x[ip] + s[rowcomp[ip]] : zero(T) for ip in 1:m]
    lβ = [hascol[jp] ? x[m+jp] - s[colcomp[jp]] : zero(T) for jp in 1:n]
    _check_representable(lα, ip -> hasrow[ip], lβ, jp -> hascol[jp], T,
                         boost ? fname : :soft_cover; gauge=false)
    # Dense scale vectors matching cover/symcover; `similar(A, …)` is a SparseVector for sparse A.
    a = similar(Array{T}, axr)
    b = similar(Array{T}, axc)
    for (ip, i) in enumerate(axr)
        a[i] = hasrow[ip] ? exp(lα[ip]) : zero(T)
    end
    for (jp, j) in enumerate(axc)
        b[j] = hascol[jp] ? exp(lβ[jp]) : zero(T)
    end
    boost && _certify_cover!(a, b, A, fname)
    return a, b
end

# Stacked log scales `(α; β)` from the row scales `α` of the difference system
# in `supp`, with `β[σ[i]] = ctrans[σ[i]] - α[i]`. With `boost`, a uniform shift
# of all scales restores coverage of entries the solver left slightly violated.
function _transversal_scales(α::Vector{T}, supp::EdgeList{T}, σ, ctrans, boost::Bool) where {T}
    m = length(α)
    x = [α; zeros(T, m)]
    for ip in 1:m
        x[m+σ[ip]] = ctrans[σ[ip]] - α[ip]
    end
    if boost
        γ = zero(T)
        for (e, (p, q)) in enumerate(supp.edges)
            γ = max(γ, (supp.cvals[e] - α[p] + α[q]) / 2)
        end
        x .+= γ
    end
    return x
end

# Validate a caller-chosen transversal `σ` (columns by row position) against the
# support in `G` and the maximum log product `logπ`.
function _check_transversal(σ::AbstractVector{<:Integer}, G::GroupedSupport, axc, logπ, fname)
    n = length(G.ax)
    length(σ) == n && sort(σ) == 1:n ||
        throw(ArgumentError("$fname: the transversal must be a permutation of 1:$n"))
    l = zero(logπ)
    for (ip, i) in enumerate(G.ax)
        found = false
        for s in _slots(G, i)
            if G.idx[s] - first(axc) + 1 == σ[ip]
                l += log(G.val[s])
                found = true
                break
            end
        end
        found || throw(ArgumentError("$fname: the transversal includes a zero entry in row position $ip"))
    end
    abs(l - logπ) <= 1000 * eps(typeof(logπ)) * max(oneunit(logπ), abs(logπ), n) ||
        throw(ArgumentError("$fname: the transversal has log product $l, but the maximum is $logπ"))
    return Vector{Int}(σ)
end

# Soft `AbsLog{2}` covers are the unweighted initial solve with no feasibility
# shift. Convexity makes the constrained iteration and multistart unnecessary.
# They accept only the keywords of `_auglag_linsolve_options`.
_soft_symcover_abslog2(A::AbstractMatrix; kwargs...) =
    _symcover_min_abslog2(A; maxouter=0, boost=false, fname=:soft_symcover, _auglag_linsolve_options(; kwargs...)...)
_soft_cover_abslog2(A::AbstractMatrix; kwargs...) =
    _cover_min_abslog2(A; maxouter=0, boost=false, _auglag_linsolve_options(; kwargs...)...)

# JuMP reference used to test the native symmetric solver.
function symcover_min_jump end

# JuMP reference used to test the native asymmetric solver.
function cover_min_jump end

# JuMP references used to test `cover_transversal`, with HiGHS for `AbsLog{2}` and
# Ipopt for `PowerMean`; each also returns `log P*`.
function cover_transversal_jump end

"""
    SolverFailure(msg)

Thrown by the `AbsLog{1}` and `AbsLinear` forms of [`symcover_min`](@ref),
[`cover_min`](@ref), [`soft_symcover`](@ref), [`soft_cover`](@ref), and their
mutating forms when the external solver (HiGHS or Ipopt) stops without reaching
a usable local minimum: it reports a status other than solved, or it returns
scales that diverge on a plateau of the objective. A different start may
succeed. The `AbsLinear` multistarts of `soft_cover` and `soft_symcover` leave
out perturbed starts that throw this and record them in
[`MultistartStats`](@ref MatrixCovers.MultistartStats).

[`noise_cover`](@ref) throws this when the zero pattern of its variance
estimates admits no scaling to the required row and column sums.

The native solvers do not otherwise throw this: one that stops before meeting
its stopping criterion warns and returns a result whose statistics report
`converged(stats) == false`.
"""
struct SolverFailure <: Exception
    msg::String
end
Base.showerror(io::IO, e::SolverFailure) = print(io, "SolverFailure: ", e.msg)

# Reject all non-solved statuses, including `ALMOST_*`. Taking the status keeps
# this helper independent of JuMP.
function check_solved(status, solver, fname)
    Symbol(status) in SOLVED_STATUSES ||
        throw(SolverFailure("$fname: $solver terminated with status $status"))
    return nothing
end
