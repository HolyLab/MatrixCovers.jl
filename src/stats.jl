# Statistics returned as the last output of the optimizing cover solvers.

"""
    AbstractCoverStats

Supertype of the statistics that the optimizing cover solvers return as their
last output, e.g. `a, stats = symcover_min(A)` or `a, b, stats = cover_min(A)`.
Each solver family has its own subtype, documented with its fields.

A subtype implements those of [`converged`](@ref MatrixCovers.converged),
[`iterations`](@ref MatrixCovers.iterations),
[`residual`](@ref MatrixCovers.residual), and
[`tolerance`](@ref MatrixCovers.tolerance) that apply to its solver. A solver
without a stopping criterion implements none of them, so calling one throws a
`MethodError`.
"""
abstract type AbstractCoverStats end

"""
    converged(stats::AbstractCoverStats) -> Bool

Report whether the returned cover meets the solver's stopping criterion.
"""
function converged end

"""
    iterations(stats::AbstractCoverStats) -> Int

Return the number of iterations of the solver's main loop; each stats type
states which loop that is.
"""
function iterations end

"""
    residual(stats::AbstractCoverStats)

Return the residual of the returned cover that the stopping criterion compares
with [`tolerance(stats)`](@ref MatrixCovers.tolerance).
"""
function residual end

"""
    tolerance(stats::AbstractCoverStats)

Return the tolerance that [`residual(stats)`](@ref MatrixCovers.residual) is
compared with.
"""
function tolerance end

"""
    ActiveSetStats{T}

Result of the active-set method that finishes an `AbsLog{2}` minimal-cover
solve whose multiplier iteration stopped before converging.

# Fields

- `certified::Bool`: the KKT conditions hold to the tolerances below, so the
  result is the minimizer to rounding error. When `false`, the solver returns
  the multiplier iterate instead.
- `nsteps::Int`: active-set steps, each a graph-Laplacian solve.
- `primal::T`, `ptol::T`: the largest constraint violation of the result, in
  the log domain, and its tolerance.
- `dual::T`, `dtol::T`: the magnitude of the most negative multiplier of an
  active constraint, and its tolerance.

`primal` and `dual` are `NaN` when `certified` is `false`.
"""
struct ActiveSetStats{T}
    certified::Bool
    nsteps::Int
    primal::T
    ptol::T
    dual::T
    dtol::T
end

"""
    AugmentedLagrangianStats{T} <: AbstractCoverStats

Statistics of the native `AbsLog{2}` minimal-cover solver, returned by
[`symcover_min`](@ref), [`cover_min`](@ref), [`cover_transversal`](@ref), and
their mutating forms.

The multiplier iteration stops when its KKT residual reaches `tol`. If it stops
earlier, the active-set method described by `polish` finishes the solve. The
accessors describe the returned cover: `converged` is `true` when either stage
met its criterion, and `residual` and `tolerance` are those of the stage that
produced the result (`polish.primal` and `polish.ptol` after a certified finish,
otherwise `last(kkt)` and `tol`). `iterations` counts multiplier updates.

# Fields

- `converged::Bool`, `tol::T`: as above.
- `nouter::Int`: multiplier updates.
- `kkt::Vector{T}`, `θs::Vector{T}`, `exits::Vector{Symbol}`, `drops::Vector{T}`:
  per update, the KKT residual after the update, the penalty weight, how the
  inner minimization ended, and its last relative decrease of the objective.
- `polish::Union{Nothing,ActiveSetStats{T}}`: the active-set finish, or
  `nothing` if it did not run.
- `linsolve::Symbol`: the inner solver (`:dense`, `:woodbury`, or `:lsqr`).
- The remaining fields count the inner linear-algebra work and describe the
  preconditioner; their names and meanings may change between releases:
  `nsolves`, `lsqriters`, `lsqrtrace`, `cgiters`, `cholsolves`, `precond`,
  `nrefactor`, `nforest`, `fill_entries`, `factor_flops`, `nzeroed`.
"""
struct AugmentedLagrangianStats{T} <: AbstractCoverStats
    converged::Bool
    tol::T
    nouter::Int
    kkt::Vector{T}
    θs::Vector{T}
    exits::Vector{Symbol}
    drops::Vector{T}
    polish::Union{Nothing,ActiveSetStats{T}}
    linsolve::Symbol
    nsolves::Int
    lsqriters::Int
    lsqrtrace::Vector{Int}
    cgiters::Int
    cholsolves::Int
    precond::Symbol
    nrefactor::Int
    nforest::Int
    fill_entries::Int
    factor_flops::Float64
    nzeroed::Int
end

function _certified(s::AugmentedLagrangianStats)
    p = s.polish
    return p !== nothing && p.certified
end

converged(s::AugmentedLagrangianStats) = s.converged
iterations(s::AugmentedLagrangianStats) = s.nouter
residual(s::AugmentedLagrangianStats{T}) where {T} =
    _certified(s) ? s.polish.primal : isempty(s.kkt) ? T(NaN) : last(s.kkt)
tolerance(s::AugmentedLagrangianStats) = _certified(s) ? s.polish.ptol : s.tol

"""
    LeastSquaresStats <: AbstractCoverStats

Statistics of the soft `AbsLog{2}` covers ([`soft_symcover`](@ref) and
[`soft_cover`](@ref) with `AbsLog{2}()`), which are computed by one linear
least-squares solve. There is no stopping criterion, so none of the accessors
of [`AbstractCoverStats`](@ref MatrixCovers.AbstractCoverStats) apply.

# Fields

- `linsolve::Symbol`: the solver (`:dense`, `:woodbury`, or `:lsqr`).
- The remaining fields count the linear-algebra work and describe the
  preconditioner, as for
  [`AugmentedLagrangianStats`](@ref MatrixCovers.AugmentedLagrangianStats); their
  names and meanings may change between releases: `lsqriters`, `cgiters`,
  `cholsolves`, `precond`, `fill_entries`, `factor_flops`.
"""
struct LeastSquaresStats <: AbstractCoverStats
    linsolve::Symbol
    lsqriters::Int
    cgiters::Int
    cholsolves::Int
    precond::Symbol
    fill_entries::Int
    factor_flops::Float64
end

# Conversions from the statistics tuple of `_abslog2_auglag`, as amended by the
# minimal-cover workers. The workers compute in at least `Float64`.
_auglag_stats_type(A::AbstractMatrix) = promote_type(float(real(eltype(A))), Float64)

AugmentedLagrangianStats(A::AbstractMatrix, nt::NamedTuple) =
    AugmentedLagrangianStats{_auglag_stats_type(A)}(nt)

function AugmentedLagrangianStats{T}(nt::NamedTuple) where {T}
    p = nt.polish
    polish = !nt.polished ? nothing :
             ActiveSetStats{T}(p.certified, p.nsteps, p.primal, p.ptol, p.dual, p.dtol)
    return AugmentedLagrangianStats{T}(nt.converged, nt.tol, nt.nouter, collect(T, nt.kkt),
                                       collect(T, nt.θs), collect(Symbol, nt.exits),
                                       collect(T, nt.drops), polish, nt.linsolve, nt.nsolves,
                                       nt.lsqriters, collect(Int, nt.lsqrtrace), nt.cgiters,
                                       nt.cholsolves, nt.precond, nt.nrefactor, nt.nforest,
                                       nt.fill_entries, nt.factor_flops, nt.nzeroed)
end

LeastSquaresStats(nt::NamedTuple) =
    LeastSquaresStats(nt.linsolve, nt.lsqriters, nt.cgiters, nt.cholsolves, nt.precond,
                      nt.fill_entries, nt.factor_flops)

"""
    PowerMeanStats{T} <: AbstractCoverStats

Statistics of the `PowerMean` soft covers ([`soft_symcover`](@ref),
[`soft_cover`](@ref), and their mutating forms with a `PowerMean` penalty or no
penalty) and of [`noise_cover`](@ref).

The imbalance of a nonzero row (or column) is `|mean(r^p) - 1|`, the mean taken
over the ratios `r` of its nonzero entries; for `noise_cover`, `p = 1` and the
mean is taken over every entry of the nonzero rows and columns. The solve stops when the largest
imbalance is at most `tol`. Power-mean updates run first; when they are slow,
Newton steps finish the solve. `converged`, `residual`, and `tolerance` return
the fields of the same names (`residual` returns `imbalance`); `iterations`
returns `nsweeps + nnewton`.

Balancing rows and columns alone poorly determines the products of entries with
small `r^p`. After the Newton steps converge, the solver polishes the cover: it
balances every cluster of rows and columns joined to the rest of the support
only by such entries, by exact shifts of the cluster's log scales over a
hierarchy of weak joins, until the largest shift is below a small multiple of
`tol/p` or `maxpolish` passes have run. The Newton test is then checked again. With
`shrink > 0`, `noise_cover` joins every row to every column and skips the
polish. `shift` is
the largest cluster shift of the last polish pass: when it is well above that
threshold, the log products `log(a[i]*b[j])` across the weakest joins are
determined only to about that accuracy.

# Fields

- `converged::Bool`: `imbalance <= tol`.
- `tol::T`: the stopping tolerance.
- `imbalance::T`: the largest imbalance of the returned cover.
- `shift::T`: the largest cluster shift, in log scale, of the last polish pass;
  zero when the polish did not run.
- `nsweeps::Int`: power-mean updates. For the asymmetric solver each counts an
  update of all rows and then all columns (a sweep); for the symmetric solver,
  one simultaneous update of all scales.
- `newton::Bool`: whether Newton steps ran.
- `nnewton::Int`: Newton steps.
- The remaining fields count the work of the Newton steps and the polish; their
  names and meanings may change between releases: `npolish` (polish passes,
  each over every level of a cluster hierarchy), `npasses` (passes over the
  support by the Newton steps and the polish, the polish's sweeps counted by
  the entries they touch), `nfactor` (factorizations), and `linsolve` (the
  solver for the Newton equations: `:dense`, `:cholesky`, or `:cg`, and `:none`
  when Newton did not run).
"""
struct PowerMeanStats{T} <: AbstractCoverStats
    converged::Bool
    tol::T
    imbalance::T
    shift::T
    nsweeps::Int
    newton::Bool
    nnewton::Int
    npolish::Int
    npasses::Int
    nfactor::Int
    linsolve::Symbol
end

converged(s::PowerMeanStats) = s.converged
iterations(s::PowerMeanStats) = s.nsweeps + s.nnewton
residual(s::PowerMeanStats) = s.imbalance
tolerance(s::PowerMeanStats) = s.tol

# Conversion from the statistics tuple of `_powermean_solve!` and
# `_powermean_symsolve!`; `T` is their working type.
PowerMeanStats{T}(nt::NamedTuple) where {T} =
    PowerMeanStats{T}(nt.converged, nt.tol, nt.imbalance, nt.shift, nt.nsweeps, nt.newton, nt.nnewton,
                      nt.npolish, nt.npasses, nt.nfactor, nt.linsolve)

"""
    BalancedCoverStats{T} <: AbstractCoverStats

Statistics of the transversal-tight covers with a `PowerMean` penalty and a
target ratio ([`cover_transversal(::PowerMean, A)`](@ref cover_transversal) and
its mutating form).

The solver is an active-set Newton method on groups of rows joined by entries
at zero slack. The *relative reduced gradient* of a group is the derivative of
the objective with respect to its common log scale, divided by the sum of the
magnitudes of the terms of that derivative; `gradnorm` is its largest value
over the groups. The groups are stationary when `gradnorm <= tol`, and the solve
converges at a stationary point where every group's multiplier test succeeds.
It stops unconverged (`stalled`) when roundoff keeps the Newton step from
reducing the objective first: the step changes no log slack `-log(r)` by more
than `tol`, or the directional derivative of the objective along it is
nonnegative but within the roundoff of the groups' derivatives.
`converged`, `residual`, and `tolerance` return `converged`, `gradnorm`, and
`tol`; `iterations` returns `nnewton`.

# Fields

- `converged::Bool`: `gradnorm <= tol` and every multiplier test succeeds.
- `stalled::Bool`: roundoff kept the Newton steps from reducing the objective
  (and so `converged` is `false`); otherwise an unconverged solve reached
  `maxiter`.
- `tol::T`, `gradnorm::T`: as above.
- `step::T`: the largest change of a log slack in the last Newton step (`NaN`
  if none was computed).
- `nnewton::Int`: Newton steps.
- `nactivations::Int`: entries that reached zero slack and joined the active
  set.
- `nreleases::Int`: multiplier tests that released active entries.
- `nactive::Int`: entries at zero slack at the solution, not counting those
  that lie on some maximum-product transversal.
- `maxbalanced::Bool`: the scales within each fully indecomposable block are
  max-balanced (`maxbalance=true`); the Newton steps, active-set changes, and
  `nactive` then concern only the entries joining different blocks.
- `nblocks::Int`: the fully indecomposable blocks of `A` (the diagonal blocks of
  its finest block-triangular form).
- The remaining fields describe the linear algebra; their names and meanings
  may change between releases: `nfactor` (factorizations) and `linsolve` (the
  solver of the last Newton system: `:dense`, `:cholesky`, `:cg`, or `:none`
  when no system was solved).
"""
struct BalancedCoverStats{T} <: AbstractCoverStats
    converged::Bool
    stalled::Bool
    tol::T
    gradnorm::T
    step::T
    nnewton::Int
    nfactor::Int
    nactivations::Int
    nreleases::Int
    nactive::Int
    maxbalanced::Bool
    nblocks::Int
    linsolve::Symbol
end

converged(s::BalancedCoverStats) = s.converged
iterations(s::BalancedCoverStats) = s.nnewton
residual(s::BalancedCoverStats) = s.gradnorm
tolerance(s::BalancedCoverStats) = s.tol

# Conversion from the statistics tuple of `_balanced_newton!`.
BalancedCoverStats{T}(nt::NamedTuple) where {T} =
    BalancedCoverStats{T}(nt.converged, nt.stalled, nt.tol, nt.gradnorm, nt.step, nt.nnewton, nt.nfactor,
                          nt.nactivations, nt.nreleases, nt.nactive, nt.maxbalanced, nt.nblocks, nt.linsolve)

"""
    ExternalSolverStats <: AbstractCoverStats

Statistics of the covers computed by an external optimizer through JuMP: HiGHS
for `AbsLog{1}` ([`symcover_min`](@ref), [`cover_min`](@ref),
[`soft_symcover`](@ref), [`soft_cover`](@ref), and their mutating forms), and
Ipopt for one local refinement under `AbsLinear` ([`symcover_min!`](@ref),
[`cover_min!`](@ref), [`soft_symcover!`](@ref), and [`soft_cover!`](@ref)).

A solve may consist of several stages, each an optimization of one model. Ipopt
runs one. HiGHS runs two unless `A` has no nonzero entries: a linear program
for the `AbsLog{1}` objective, then a quadratic program that selects the point
of least `AbsLog{2}` objective among its minimizers. The fields hold one entry
per stage, in order.

A stage that does not end with a solved status throws a
[`SolverFailure`](@ref), so every status recorded here is a solved one and
`converged` returns `true`. The accessors `iterations`, `residual`, and
`tolerance` are not implemented.

# Fields

- `solver::Symbol`: `:HiGHS` or `:Ipopt`.
- `status::Vector{Symbol}`: the termination status of each stage, as the name of
  the `MathOptInterface.TerminationStatusCode` (`:OPTIMAL` or `:LOCALLY_SOLVED`).
- `objective::Vector{Float64}`: the optimal value of each stage's model. The
  models work in log scales and may include slack variables or constant terms,
  so this need not equal [`cover_objective`](@ref) of the returned cover.
- `niters::Vector{Int}`: the iterations of each stage as the solver reports them
  through MathOptInterface: for HiGHS, its simplex and interior-point iterations
  (its quadratic-program iterations are not reported, so the second stage
  counts 0); for Ipopt, its interior-point iterations.
- `solvetime::Vector{Float64}`: the solver's run time of each stage, in seconds.

`niters` and `solvetime` may change meaning between releases.
"""
struct ExternalSolverStats <: AbstractCoverStats
    solver::Symbol
    status::Vector{Symbol}
    objective::Vector{Float64}
    niters::Vector{Int}
    solvetime::Vector{Float64}
end

# Termination statuses accepted as solved, by name, so that the core package
# does not depend on MathOptInterface.
const SOLVED_STATUSES = (:OPTIMAL, :LOCALLY_SOLVED)

converged(s::ExternalSolverStats) = all(in(SOLVED_STATUSES), s.status)

"""
    MultistartStats{S,T} <: AbstractCoverStats

Statistics of a cover selected from several local refinements: the `AbsLinear`
forms of [`symcover_min`](@ref) and [`cover_min`](@ref), which refine one start
per entry of `strategies`, and of [`soft_symcover`](@ref) and
[`soft_cover`](@ref), which refine deterministic and random starts. The cover
with the least objective is returned.

A failed refinement of a random start (one that throws
[`SolverFailure`](@ref)) is left out of the selection and recorded in `failed`;
any other failure throws. The accessors [`converged`](@ref MatrixCovers.converged),
[`iterations`](@ref MatrixCovers.iterations),
[`residual`](@ref MatrixCovers.residual), and
[`tolerance`](@ref MatrixCovers.tolerance) return those of the selected start,
`stats[selected]`, where implemented for `S`.

# Fields

- `labels::Vector{Symbol}`: the starts whose refinement succeeded, in the order
  they ran: the strategy names, or for the soft covers names such as `:diagonal`
  and `:rand1`.
- `stats::Vector{S}`: the statistics of each of these refinements.
- `objectives::Vector{T}`: the [`cover_objective`](@ref) of each refined cover.
- `selected::Int`: the index (into the vectors above) of the returned cover.
- `failed::Vector{Symbol}`: the labels of the random starts whose refinement
  failed.
"""
struct MultistartStats{S<:AbstractCoverStats,T} <: AbstractCoverStats
    labels::Vector{Symbol}
    stats::Vector{S}
    objectives::Vector{T}
    selected::Int
    failed::Vector{Symbol}

    function MultistartStats{S,T}(labels, stats, objectives, selected, failed) where {S,T}
        length(labels) == length(stats) == length(objectives) ||
            throw(DimensionMismatch("labels, stats, and objectives must have equal lengths; got $(length(labels)), $(length(stats)), and $(length(objectives))"))
        selected in eachindex(labels) ||
            throw(ArgumentError("selected=$selected is not an index of the $(length(labels)) refined starts"))
        return new{S,T}(labels, stats, objectives, selected, failed)
    end
end

_selected(s::MultistartStats) = s.stats[s.selected]
converged(s::MultistartStats) = converged(_selected(s))
iterations(s::MultistartStats) = iterations(_selected(s))
residual(s::MultistartStats) = residual(_selected(s))
tolerance(s::MultistartStats) = tolerance(_selected(s))

# Display. The two-argument `show` prints one line, for use inside containers
# and interpolation; the `text/plain` form prints the outcome, the residual and
# tolerance, the documented counts, and a short summary of the linear algebra.

# Values are shown to a few significant digits; display needs no more than Float64.
_g(x, digits=3) = round(Float64(x); sigdigits=digits)

_plural(n, word, plural=word * "s") = string(n, " ", n == 1 ? word : plural)

_vs_tol(r, t) = string(_g(r), " (tol ", _g(t), ")")

# `name{T}` for the stats types parametrized by their working type.
_typelabel(s) = string(nameof(typeof(s)))
_typelabel(s::Union{ActiveSetStats{T},AugmentedLagrangianStats{T},PowerMeanStats{T},
                    BalancedCoverStats{T}}) where {T} = string(nameof(typeof(s)), "{", T, "}")

function _show_fields(io::IO, header::AbstractString, fields)
    print(io, header)
    w = maximum(f -> textwidth(first(f)), fields; init=0)
    for (label, value) in fields
        print(io, "\n  ", rpad(label, w), "  ", value)
    end
    return nothing
end

function _show_oneline(io::IO, s::AbstractCoverStats, status, rlabel)
    print(io, nameof(typeof(s)), "(", status, ", ", rlabel, " ", _g(residual(s)), ", tol ",
          _g(tolerance(s)), ", ", _plural(iterations(s), "iteration"), ")")
    return nothing
end

# "5 :stable, 4 :decrease", in order of first appearance.
_counts(syms) = join((string(count(==(k), syms), " ", repr(k)) for k in unique(syms)), ", ")

function _linalg_summary(s::Union{AugmentedLagrangianStats,LeastSquaresStats})
    parts = [repr(s.linsolve)]
    s isa AugmentedLagrangianStats && push!(parts, _plural(s.nsolves, "solve"))
    s.lsqriters > 0 && push!(parts, string(s.lsqriters, " LSQR iterations"))
    s.cgiters > 0 && push!(parts, string(s.cgiters, " CG iterations"))
    str = join(parts, ", ")
    if s.precond !== :none
        str *= string("; preconditioner ", repr(s.precond))
        if s isa AugmentedLagrangianStats && s.nrefactor > 0
            str *= string(", ", _plural(s.nrefactor, "factorization"))
        end
    end
    return str
end

## ActiveSetStats

function _activeset_summary(p::ActiveSetStats)
    str = string(p.certified ? "certified" : "not certified", " after ", _plural(p.nsteps, "step"))
    p.certified || return str
    return string(str, "; primal ", _vs_tol(p.primal, p.ptol), ", dual ", _vs_tol(p.dual, p.dtol))
end

Base.show(io::IO, p::ActiveSetStats) = print(io, "ActiveSetStats(", _activeset_summary(p), ")")

function Base.show(io::IO, ::MIME"text/plain", p::ActiveSetStats)
    header = string(_typelabel(p), ": ", p.certified ? "certified" : "not certified", " after ",
                    _plural(p.nsteps, "step"))
    fields = p.certified ? ["primal" => _vs_tol(p.primal, p.ptol), "dual" => _vs_tol(p.dual, p.dtol)] :
             Pair{String,String}[]
    return _show_fields(io, header, fields)
end

## AugmentedLagrangianStats

function _status(s::AugmentedLagrangianStats)
    s.polish === nothing && return s.converged ? "converged" : "not converged"
    return s.converged ? "converged (certified by the active-set finish)" :
           "not converged (active-set finish not certified)"
end

Base.show(io::IO, s::AugmentedLagrangianStats) =
    _show_oneline(io, s, s.converged ? "converged" : "not converged", "residual")

function Base.show(io::IO, ::MIME"text/plain", s::AugmentedLagrangianStats)
    fields = Pair{String,String}[]
    if isempty(s.kkt)
        push!(fields, "updates" => "0 multiplier updates (tol $(_g(s.tol)))")
    else
        push!(fields, "KKT residual" => _vs_tol(last(s.kkt), s.tol))
        push!(fields, "updates" => string(_plural(s.nouter, "multiplier update"), ": KKT from ",
                                          _g(first(s.kkt)), ", penalty weight ", _g(first(s.θs)),
                                          " → ", _g(last(s.θs))))
        push!(fields, "inner exits" => _counts(s.exits))
    end
    s.polish === nothing || push!(fields, "active set" => _activeset_summary(s.polish))
    push!(fields, "linsolve" => _linalg_summary(s))
    return _show_fields(io, string(_typelabel(s), ": ", _status(s)), fields)
end

## LeastSquaresStats

Base.show(io::IO, s::LeastSquaresStats) = print(io, "LeastSquaresStats(", _linalg_summary(s), ")")

Base.show(io::IO, ::MIME"text/plain", s::LeastSquaresStats) =
    _show_fields(io, "LeastSquaresStats: one linear least-squares solve",
                 ["linsolve" => _linalg_summary(s)])

## PowerMeanStats

Base.show(io::IO, s::PowerMeanStats) =
    _show_oneline(io, s, s.converged ? "converged" : "not converged", "imbalance")

function Base.show(io::IO, ::MIME"text/plain", s::PowerMeanStats)
    fields = ["imbalance" => _vs_tol(s.imbalance, s.tol),
              "iterations" => string(_plural(s.nsweeps, "power-mean update"), ", ",
                                     _plural(s.nnewton, "Newton step"))]
    push!(fields, "polish" => (s.npolish == 0 ? "did not run" :
                               string(_plural(s.npolish, "pass", "passes"), ", largest shift ",
                                      _g(s.shift))))
    if s.linsolve !== :none
        push!(fields, "linsolve" => string(repr(s.linsolve), ", ",
                                           _plural(s.nfactor, "factorization"), ", ",
                                           _plural(s.npasses, "pass", "passes"),
                                           " over the support"))
    end
    return _show_fields(io, string(_typelabel(s), ": ", s.converged ? "converged" : "not converged"),
                        fields)
end

## BalancedCoverStats

_status(s::BalancedCoverStats) = s.converged ? "converged" : s.stalled ? "stalled" : "not converged"

Base.show(io::IO, s::BalancedCoverStats) = _show_oneline(io, s, _status(s), "gradnorm")

function Base.show(io::IO, ::MIME"text/plain", s::BalancedCoverStats)
    status = s.converged ? "converged" :
             s.stalled ? "stalled (not converged)" : "not converged (reached maxiter)"
    newton = _plural(s.nnewton, "Newton step")
    isnan(s.step) || (newton *= string(", last step ", _g(s.step)))
    blocks = _plural(s.nblocks, "fully indecomposable block")
    s.maxbalanced && (blocks *= ", max-balanced")
    fields = ["gradnorm" => _vs_tol(s.gradnorm, s.tol),
              "iterations" => newton,
              "active set" => string(_plural(s.nactivations, "activation"), ", ",
                                     _plural(s.nreleases, "release"), ", ", s.nactive,
                                     " active at the solution"),
              "blocks" => blocks]
    s.linsolve === :none ||
        push!(fields, "linsolve" => string(repr(s.linsolve), ", ", _plural(s.nfactor, "factorization")))
    return _show_fields(io, string(_typelabel(s), ": ", status), fields)
end

## ExternalSolverStats

function Base.show(io::IO, s::ExternalSolverStats)
    isempty(s.status) && return print(io, "ExternalSolverStats(", s.solver, ", 0 stages)")
    print(io, "ExternalSolverStats(", s.solver, ": ", join(s.status, ", "))
    isempty(s.solvetime) || print(io, "; ", _g(sum(s.solvetime)), " s")
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::ExternalSolverStats)
    n = length(s.status)
    print(io, "ExternalSolverStats: ", s.solver, ", ", _plural(n, "stage"),
          n == 0 ? "" : converged(s) ? ", all solved" : ", not all solved")
    n == 0 && return nothing
    cols = [["stage"; string.(1:n)],
            ["status"; string.(s.status)],
            ["objective"; string.(_g.(s.objective, 6))],
            ["iterations"; string.(s.niters)],
            ["time (s)"; string.(_g.(s.solvetime))]]
    widths = [maximum(textwidth, c) for c in cols]
    for row in 1:(n + 1)
        # The status column is left-aligned, the numeric columns right-aligned.
        print(io, "\n  ", lpad(cols[1][row], widths[1]), "  ", rpad(cols[2][row], widths[2]))
        for (c, w) in zip(cols[3:end], widths[3:end])
            print(io, "  ", lpad(c[row], w))
        end
    end
    return nothing
end

## MultistartStats

function Base.show(io::IO, s::MultistartStats)
    print(io, "MultistartStats(selected ", repr(s.labels[s.selected]), " of ",
          _plural(length(s.labels), "start"), "; ")
    show(io, _selected(s))
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::MultistartStats)
    n = length(s.labels)
    print(io, "MultistartStats: ", _plural(n, "refined start"), ", selected ",
          repr(s.labels[s.selected]))
    isempty(s.failed) || print(io, "; ", length(s.failed), " failed: ", join(repr.(s.failed), ", "))
    # With `:limit`, show the first starts and the selected one.
    nshow = 10
    rows = get(io, :limit, false)::Bool && n > nshow + 1 ?
           sort!(unique!([1:nshow; s.selected])) : collect(1:n)
    labels = [repr(s.labels[i]) for i in rows]
    objs = [string(_g(s.objectives[i], 6)) for i in rows]
    wl, wo = maximum(textwidth, labels), maximum(textwidth, objs)
    prev = 0
    for (k, i) in pairs(rows)
        i > prev + 1 && print(io, "\n    ⋮")
        print(io, "\n  ", i == s.selected ? "* " : "  ", rpad(labels[k], wl), "  ", lpad(objs[k], wo),
              "  ")
        show(io, s.stats[i])
        prev = i
    end
    rows[end] < n && print(io, "\n    ⋮ (", n - rows[end], " more)")
    return nothing
end
