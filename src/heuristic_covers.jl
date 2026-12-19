# Fast hard-cover heuristics `symcover` and `cover`, together with the
# tightening and initialization routines they (and the soft covers) build on.

# ============================================================
# Public interface
# ============================================================

"""
    a = symcover(ρ, A; maxiter=3, pow2=false)
    a = symcover(A; maxiter=3, pow2=false)

Return a vector `a` whose outer product `a*a'` is a hard cover of the square,
symmetric matrix `A`: `a[i] * a[j] >= abs(A[i, j])` for all `i`, `j`. This is a
fast heuristic; for the cover that minimizes a penalty `ρ`, use
[`symcover_min`](@ref).

The heuristic starts from the per-row geometric means of the diagonally
normalized entries `abs(A[i, j]) / sqrt(abs(A[i, i] * A[j, j]))`, rescaled by
`sqrt(abs(A[i, i]))` (the `:diagonal` start of [`initialize_symcover`](@ref)).
It then raises the scales until every entry is covered and applies `maxiter`
tightening iterations. The cost is proportional to the number of stored
entries of `A`.

With `pow2=true`, every factor is an integer power of two (or zero), so
`A ./ (a .* a')` is computed without rounding, and the cover is exactly
covariant under power-of-two rescaling (see the extended help). The factors
are those of [`MatrixCovers.symcover_exponents`](@ref symcover_exponents),
which describes the method; an exponent outside the normal range of the
element type of `a` throws an error.

`ρ` is accepted for API compatibility but is ignored.

See also: [`symcover!`](@ref), [`symcover_min`](@ref), [`soft_symcover`](@ref), [`cover`](@ref).

# Examples

```jldoctest
julia> A = [4 1; 1 4];

julia> a = symcover(A)
2-element Vector{Float64}:
 2.0
 2.0

julia> a * a'   # covers |A|: a[i]*a[j] >= abs(A[i, j])
2×2 Matrix{Float64}:
 4.0  4.0
 4.0  4.0
```

# Extended help

The result is scale-covariant up to floating-point round-off (covering
`D * A * D` for positive diagonal `D` gives `diag(D) .* a`) whenever every
connected component of the support has a nonzero diagonal entry; rows with a
zero diagonal take their reference from neighbors that have one. With the
default `pow2=false`, covariance is not exact even for power-of-two scalings,
because the method works with logarithms of the entries. With `pow2=true` and
the same condition on the support, it is exact for power-of-two scalings:
if `D = Diagonal(2.0 .^ k)` for an integer vector `k`, and `D * A * D` is
computed without overflow or underflow, then covering `D * A * D` gives exactly
`diag(D) .* a`.

With `pow2=false`, the result is also permutation-equivariant up to
floating-point round-off: covering `A[p, p]` for a permutation `p` gives
`a[p]`.
"""
symcover(ρ::AbstractCoverPenalty, A::AbstractMatrix; kwargs...) = symcover(A; kwargs...)

function symcover(A::AbstractMatrix; kwargs...)
    axes(A, 2) == axes(A, 1) || throw(ArgumentError("symcover requires a square matrix"))
    T = float(real(eltype(A)))
    a = similar(Array{T}, axes(A, 1))
    return symcover!(a, A; kwargs...)
end

"""
    a = symcover!(ρ, a, A; maxiter=3, pow2=false)
    a = symcover!(a, A; maxiter=3, pow2=false)

Mutating counterpart of [`symcover`](@ref): writes the symmetric hard cover
into `a` and returns it, rather than allocating a new vector. `eachindex(a)`
must match `axes(A, 1)` (and `A` must be square). `ρ` has the same meaning as in
[`symcover`](@ref), and is likewise ignored by the current heuristic covers.

See also: [`symcover`](@ref).
"""
symcover!(ρ::AbstractCoverPenalty, a::AbstractVector, A::AbstractMatrix; kwargs...) = symcover!(a, A; kwargs...)

function symcover!(a::AbstractVector, A::AbstractMatrix; kwargs...)
    ax = axes(A, 1)
    axes(A, 2) == ax || throw(ArgumentError("symcover! requires a square matrix"))
    require_abs_symmetric(A, :symcover!)
    eachindex(a) == ax || throw(DimensionMismatch("indices of `a` must match the indexing of `A`, got eachindex(a)=$(string(eachindex(a))), axes(A, 1)=$(string(ax))"))
    return _symcover!(a, A; kwargs...)
end

function _symcover!(a::AbstractVector, A::AbstractMatrix; maxiter::Int=3, pow2::Bool=false)
    pow2 && return _pow2_factors!(a, _symcover_exponents(A, maxiter, :symcover), :symcover)
    T = float(real(eltype(a)))
    if _use_dense_grid(A, T)
        _symcover_dense!(a, A, T, maxiter)
    else
        sup = flat_support_sym(A, T)
        unconstrained_min!(AbsLog{2}(), a, sup)
        boost_feasible!(a, sup)
        tighten_cover!(a, sup; maxiter)
    end
    # Certify against `A` after log-domain tightening.
    return _certify_cover!(a, A, :symcover)
end

"""
    a, b = cover(ρ, A; maxiter, cgiter, start=:auto, pow2=false)
    a, b = cover(A; maxiter, cgiter, start=:auto, pow2=false)

Given a matrix `A`, return vectors `a` and `b` such that `a[i] * b[j] >=
abs(A[i, j])` for all `i`, `j`. This is a fast heuristic; for the cover that
minimizes a penalty `ρ`, use [`cover_min`](@ref).

The heuristic refines a starting point with up to `cgiter` conjugate-gradient
iterations (`cgiter=0` disables refinement), raises the scales until every
entry is covered, and then applies `maxiter` improvement passes. Each of these
steps costs time proportional to the number of stored entries of `A`; the
`:transversal` start also searches for a maximum-product transversal.

`start` selects the kind of cover and the point the refinement begins from:

- `:transversal` returns a cover that is tight on every maximum-product
  transversal of the square matrix `A` (see the extended help), a heuristic
  counterpart of [`cover_transversal`](@ref). `A` must be square and structurally
  nonsingular. Defaults: `cgiter=20`, `maxiter=5`.
- `:unconstrained` approximates the unconstrained least-squares fit of the log
  scales and is scale-covariant (typically at the cost of
  permutation-equivariance). Defaults: `cgiter=16`, `maxiter=3`.
- `:geomean` makes the result permutation-equivariant up to floating-point
  round-off (typically at the cost of scale-covariance). Defaults as for
  `:unconstrained`.
- `:auto` (the default) uses `:transversal` when `A` is square and
  structurally nonsingular, and `:unconstrained` otherwise.

The factors use the per-component balance convention described by
[`cover_min`](@ref). `ρ` is accepted for API compatibility but is ignored.

With `pow2=true`, every factor is an integer power of two (or zero), so
`A ./ (a .* b')` is computed without rounding, and the cover products are
exactly covariant under power-of-two rescaling. The factors are those of
[`MatrixCovers.cover_exponents`](@ref cover_exponents), which describes the
method; `start=:geomean` is not supported, and an exponent outside the normal
range of the element type of `a` or `b` throws an error.

See also: [`cover!`](@ref), [`cover_transversal`](@ref), [`cover_min`](@ref), [`symcover`](@ref).

# Examples

```jldoctest; filter = r"(\\d+\\.\\d{6})\\d+" => s"\\1"
julia> A = [1 2 3; 6 5 4];

julia> a, b = cover(A)
([1.2605791487949616, 3.475905976751536], [1.7261686708847903, 1.6168981055127307, 2.3798584982725366])

julia> a * b'
2×3 Matrix{Float64}:
 2.17597  2.03823  3.0
 6.0      5.62019  8.27216
```

# Extended help

For square `A`, every hard cover has `prod(a) * prod(b) >= P*`, where `P*` is
the largest product `∏ᵢ |A[i,π(i)]|` over permutations `π`. Equality holds
exactly when the cover is tight on every entry of every transversal attaining
`P*`, and these covers maximize `|det(A ./ (a .* b'))|`. A cover that leaves
such a transversal loose can make the scaled matrix far more ill-conditioned
than necessary. The `:transversal` start prevents this; the `:unconstrained` start
does not.

The `:transversal` start first finds a maximum-product transversal by shortest
augmenting paths. Tightness on the maximum-product transversals fixes every row
and column scale up to one unknown per group of rows and columns joined by
their entries. These unknowns are then fitted to the remaining entries by a
layer-average start on the graph of groups, `cgiter` conjugate-gradient
iterations on the least-squares fit, a feasibility boost, and `maxiter`
projected Gauss–Seidel sweeps that keep every entry covered. The transversal
search typically dominates the cost.

With `start=:unconstrained`, initialization and refinement approximate the
least-squares fit of `log(a[i]) + log(b[j])` to `log(abs(A[i, j]))` over
nonzero entries; coverage is then restored by boosting and `maxiter`
tightening passes. The initialization roots each connected component of the
bipartite support graph at a row or column with the most nonzeros (on ties, the
first row, or the first column if no row ties) and works outward from it one
layer at a time, setting each row or column from its neighbors in the
preceding layer. When the root is not unique, the result can depend on the
order of the rows and columns. The initialization alone gives the exact
least-squares fit when each connected component of the support is a tree or is
complete bipartite, so complete support needs no refinement. Each refinement
iteration makes one pass over the support. The `:unconstrained` and `:geomean` starts
coincide on complete support, where the geometric mean already solves the
least-squares problem.

With `start=:transversal` or `:unconstrained` the cover products are
scale-covariant on the support: for positive diagonal `D1`, `D2`, covering
`D1 * A * D2` multiplies each supported product by `D1[i, i] * D2[j, j]`. This
holds in exact arithmetic for every `cgiter` and `maxiter`. In floating point,
the products are covariant to within the roundoff accumulated by the
conjugate-gradient iterations, typically near machine precision. `cgiter` caps the iterations,
which stop earlier once the residual is at roundoff.

With `start=:geomean` the cover is permutation-equivariant up to floating-point
round-off: covering `A[p, q]` for permutations `p`, `q` gives `a[p]` and `b[q]`.
"""
cover(ρ::AbstractCoverPenalty, A::AbstractMatrix; kwargs...) = cover(A; kwargs...)

function cover(A::AbstractMatrix; kwargs...)
    T = float(real(eltype(A)))
    a = similar(Array{T}, axes(A, 1))
    b = similar(Array{T}, axes(A, 2))
    return cover!(a, b, A; kwargs...)
end

# Adjoint/Transpose wrappers for cover.
function cover(A::Adjoint; kwargs...)
    a, b = cover(parent(A); kwargs...)
    return b, a
end
function cover(A::Transpose; kwargs...)
    a, b = cover(parent(A); kwargs...)
    return b, a
end

"""
    a, b = cover!(ρ, a, b, A; maxiter, cgiter, start=:auto, pow2=false)
    a, b = cover!(a, b, A; maxiter, cgiter, start=:auto, pow2=false)

Mutating counterpart of [`cover`](@ref): writes the hard cover into `a` and
`b` and returns them, rather than allocating new vectors. `eachindex(a)` must
match `axes(A, 1)` and `eachindex(b)` must match `axes(A, 2)`. `ρ` has the same
meaning as in [`cover`](@ref), and is likewise ignored by the current heuristic
covers.

See also: [`cover`](@ref).
"""
cover!(ρ::AbstractCoverPenalty, a::AbstractVector, b::AbstractVector, A::AbstractMatrix; kwargs...) =
    cover!(a, b, A; kwargs...)

function cover!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix; kwargs...)
    axes(A, 1) == eachindex(a) || throw(DimensionMismatch("indices of `a` must match row-indexing of `A`, got eachindex(a)=$(string(eachindex(a))), axes(A, 1)=$(string(axes(A, 1)))"))
    axes(A, 2) == eachindex(b) || throw(DimensionMismatch("indices of `b` must match column-indexing of `A`, got eachindex(b)=$(string(eachindex(b))), axes(A, 2)=$(string(axes(A, 2)))"))
    return _cover!(a, b, A; kwargs...)
end

function _cover!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix;
                 maxiter::Union{Int,Nothing}=nothing, cgiter::Union{Int,Nothing}=nothing,
                 start::Symbol=:auto, fname::Symbol=:cover, pow2::Bool=false)
    if pow2
        α, β = _cover_exponents(A, maxiter, cgiter, start, fname)
        _pow2_factors!(a, α, fname, "row")
        _pow2_factors!(b, β, fname, "column")
        return a, b
    end
    _check_cover_start(start)
    T = float(promote_type(eltype(a), eltype(b)))
    if start === :auto || start === :transversal
        if length(axes(A, 1)) == length(axes(A, 2))
            tcg, tsweeps = something(cgiter, 20), something(maxiter, 5)
            tcg >= 0 || throw(ArgumentError("cgiter must be nonnegative, got $tcg"))
            tsweeps >= 0 || throw(ArgumentError("maxiter must be nonnegative, got $tsweeps"))
            _cover_transversal_heuristic!(a, b, A, T, tcg, tsweeps, fname) &&
                return _certify_cover!(a, b, A, fname)
            start === :transversal &&
                throw(ArgumentError("$fname with start=:transversal requires a structurally nonsingular matrix, but no transversal of nonzero entries exists"))
        elseif start === :transversal
            throw(ArgumentError("$fname with start=:transversal requires a square matrix, got size $(size(A))"))
        end
        start = :unconstrained
    end
    cgiter = something(cgiter, 16)
    maxiter = something(maxiter, 3)
    cgiter >= 0 || throw(ArgumentError("cgiter must be nonnegative, got $cgiter"))
    # The geometric-mean start propagates scales only locally.
    hint = fname === :cover && start === :unconstrained ? "; `start=:geomean` may also avoid it" : ""
    if _use_dense_grid(A, T)
        _cover_dense!(a, b, A, T, maxiter, cgiter, start, fname, hint)
    else
        sup = flat_support(A, T)
        if start === :unconstrained
            covariant_start!(a, b, sup; fname, hint)
        else
            unconstrained_min!(AbsLog{2}(), a, b, sup)
        end
        # On complete support both starts already solve the normal equations.
        _complete_support(sup, length(a), length(b)) || cg_refine_start!(a, b, sup, cgiter; fname, hint)
        boost_feasible!(a, b, sup)
        tighten_cover!(a, b, sup; maxiter)
        # Apply the package's balance convention, then restore coverage lost to rounding.
        _balance_cover!(a, b, A)
        inflate_feasible!(a, b, sup)
    end
    return _certify_cover!(a, b, A, fname)
end

# Adjoint/Transpose wrappers for cover!.
function cover!(a::AbstractVector, b::AbstractVector, A::Adjoint; kwargs...)
    cover!(b, a, parent(A); kwargs...)
    return a, b
end
function cover!(a::AbstractVector, b::AbstractVector, A::Transpose; kwargs...)
    cover!(b, a, parent(A); kwargs...)
    return a, b
end

# ============================================================
# Internal helpers
# ============================================================

# The starting points `cover!` accepts.
const COVER_STARTS = (:auto, :transversal, :unconstrained, :geomean)

function _check_cover_start(start::Symbol)
    start in COVER_STARTS ||
        throw(ArgumentError("unknown start :$start; expected one of :auto, :transversal, :unconstrained, :geomean"))
    return start
end

# Matrix support flattened in traversal order as row, column, and `log|A_ij|`
# arrays.
struct FlatSupport{Ti<:Integer,Tj<:Integer,T}
    is::Vector{Ti}
    js::Vector{Tj}
    lv::Vector{T}
end

# Use `Int32` when it contains the axis; otherwise preserve the axis index type.
function _flat_index_type(ax)
    I = eltype(ax)
    I <: Integer || return I
    isempty(ax) && return Int32
    return (typemin(Int32) <= first(ax) && last(ax) <= typemax(Int32)) ? Int32 : I
end
function _flat_index_type(ax1, ax2)
    I1, I2 = _flat_index_type(ax1), _flat_index_type(ax2)
    return I1 === I2 ? I1 : promote_type(I1, I2)
end

# Storage-specific upper bounds for `sizehint!`; zero means unknown.
_support_sizehint(::AbstractMatrix) = 0
_support_sizehint_sym(::AbstractMatrix) = 0

# The outer methods select concrete index types for the traversal.
flat_support_sym(A::AbstractMatrix, ::Type{T}) where T =
    _flat_support_sym(A, T, _flat_index_type(axes(A, 1)))

function _flat_support_sym(A::AbstractMatrix, ::Type{T}, ::Type{Ti}) where {T,Ti}
    is, js, lv = Ti[], Ti[], T[]
    hint = _support_sizehint_sym(A)
    if hint > 0
        sizehint!(is, hint); sizehint!(js, hint); sizehint!(lv, hint)
    end
    foreach_support_sym(A) do i, j, v
        push!(is, i); push!(js, j); push!(lv, T(v))
    end
    _fastlog!(lv)   # one vectorized pass over the collected magnitudes
    return FlatSupport(is, js, lv)
end

# Rows and columns share one index type so that the result has one of two
# concrete types, which keeps the callers statically resolvable.
flat_support(A::AbstractMatrix, ::Type{T}) where T =
    _flat_support(A, T, _flat_index_type(axes(A, 1), axes(A, 2)))
_flat_support(A::AbstractMatrix, ::Type{T}, ::Type{Ti}) where {T,Ti} = _flat_support(A, T, Ti, Ti)

function _flat_support(A::AbstractMatrix, ::Type{T}, ::Type{Ti}, ::Type{Tj}) where {T,Ti,Tj}
    is, js, lv = Ti[], Tj[], T[]
    hint = _support_sizehint(A)
    if hint > 0
        sizehint!(is, hint); sizehint!(js, hint); sizehint!(lv, hint)
    end
    foreach_support(A) do i, j, v
        push!(is, i); push!(js, j); push!(lv, T(v))
    end
    _fastlog!(lv)   # one vectorized pass over the collected magnitudes
    return FlatSupport(is, js, lv)
end

# Apply the row/column balance convention independently to each support
# component. Rounding the shift to a power of two preserves cover products
# exactly, at the cost of balancing only within a factor of `sqrt(2)`.
function _balance_cover!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix)
    rowcomp, colcomp, ncomp, nzrow, nzcol = _support_components(A)
    return _balance_cover!(a, b, rowcomp, colcomp, ncomp, nzrow, nzcol)
end

# Balance from precomputed component labels and support counts.
function _balance_cover!(a::AbstractVector, b::AbstractVector, rowcomp::Vector{Int},
                         colcomp::Vector{Int}, ncomp::Int, nzrow::Vector{Int},
                         nzcol::Vector{Int})
    T = float(promote_type(eltype(a), eltype(b)))
    iszero(ncomp) && return a, b
    Lα = zeros(T, ncomp)
    Lβ = zeros(T, ncomp)
    nnz = zeros(Int, ncomp)
    # Weight each scale by its support count.
    for (p, i) in enumerate(eachindex(a))
        c = rowcomp[p]
        c == 0 && continue
        Lα[c] += nzrow[p] * log2(T(a[i]))
        nnz[c] += nzrow[p]
    end
    for (q, j) in enumerate(eachindex(b))
        c = colcomp[q]
        c == 0 && continue
        Lβ[c] += nzcol[q] * log2(T(b[j]))
    end
    # An integer base-2 exponent makes the rescaling exact.
    gamma = [exp2(round((Lβ[c] - Lα[c]) / (2 * nnz[c]))) for c in 1:ncomp]
    for (p, i) in enumerate(eachindex(a))
        c = rowcomp[p]
        c == 0 && continue
        a[i] *= gamma[c]
    end
    for (q, j) in enumerate(eachindex(b))
        c = colcomp[q]
        c == 0 && continue
        b[j] /= gamma[c]
    end
    return a, b
end


# Symmetric unconstrained `AbsLog{2}` start. The objective
#   ∑_{i,j: A[i,j]≠0} (log(a[i]*a[j]) - log|A[i,j]|)²
# is stationary where (diag(n) + S) α = 𝔞, with `n` the row support counts, `S`
# the support indicator, and 𝔞 the row sums of log|A_ij|. The start is one
# Jacobi-type sweep of that system, α = diag(n)⁻¹(𝔞 - S·logref) + c e, from
# the reference log-scales `logref` of `_sym_reference!`, with the constant `c`
# fixed by the balance nᵀα = eᵀ𝔞/2 that every exact solution satisfies.
# Equivalently, it is the per-row geometric mean of the diagonally normalized
# entries |A_ij| / sqrt(|A_ii A_jj|), scaled back by sqrt|A_ii|. On complete
# support the sweep is exact (Sherman–Morrison), and because `logref`
# co-varies with `A`, the start is exactly scale-covariant on any support whose
# components each hold a nonzero diagonal entry.
#
# Returns the row support counts.
function _sym_unconstrained!(a::AbstractVector{T}, foreach_entries::F) where {T,F}
    loga = similar(a, T)
    nza = _sym_unconstrained_log!(loga, foreach_entries)
    for i in eachindex(a, loga)
        # Keep supported scales positive when `exp` underflows.
        a[i] = iszero(nza[i]) ? zero(T) : max(exp(loga[i]), floatmin(T))
    end
    return nza
end

# The start of `_sym_unconstrained!` as log scales, zero on unsupported rows.
# Returns the row support counts.
function _sym_unconstrained_log!(loga::AbstractVector{T}, foreach_entries::F) where {T,F}
    ax = eachindex(loga)
    nza = _fill(0, ax)
    logref = fill!(similar(loga, T), T(NaN))   # NaN marks a row without a reference
    foreach_entries() do i, j, lv
        nza[i] += 1
        if i == j
            logref[i] = lv / 2
        else
            nza[j] += 1
        end
    end
    nmissing = count(i -> !iszero(nza[i]) && isnan(logref[i]), ax)
    _sym_reference!(logref, foreach_entries, nmissing)
    fill!(loga, zero(T))
    foreach_entries() do i, j, lv
        l = lv - logref[i] - logref[j]
        loga[i] += l
        i == j || (loga[j] += l)
    end
    nztotal = sum(nza)
    halfmu = iszero(nztotal) ? zero(T) : sum(loga) / (2 * nztotal)
    for i in ax
        loga[i] = iszero(nza[i]) ? zero(T) : loga[i] / nza[i] - halfmu + logref[i]
    end
    return nza
end

# Keep supported scales positive when `exp` underflows.
_uncon_scale(si::T, ni::Int, halfmu::T, logrefi::T) where {T} =
    iszero(ni) ? zero(T) : max(exp(si / ni - halfmu + logrefi), floatmin(T))

# Covariant reference log-scales. The caller is expected to initialize
#                {log|A_ii|/2    if A_ii ≠ 0
#    logref[i] = {
#                {NaN            otherwise
# `nmissing` counts supported rows (those with some A_ij ≠ 0)  for which
# A_ii == 0.
#
# A breadth-first search from all rows with a nonzero diagonal entry assigns
# every other reachable row the mean of `log|A_ik| - logref[k]` over its neighbors
# `k` in the preceding layer, so the reference spreads outward by graph distance
# from the diagonal. The cost is proportional to the number of entries.
#
# Rows in components with no nonzero diagonal entry never receive a reference
# and are set to zero, on which the start is not covariant.
function _sym_reference!(logref::AbstractVector{T}, foreach_entries::F, nmissing::Int) where {T,F}
    if nmissing > 0
        # Adjacency lists of the off-diagonal support, by position.
        o = first(eachindex(logref)) - 1
        n = length(logref)
        deg = zeros(Int, n)
        foreach_entries() do i, j, lv
            i == j && return
            deg[i-o] += 1
            deg[j-o] += 1
        end
        ptr = Vector{Int}(undef, n + 1)
        ptr[1] = 1
        for p in 1:n
            ptr[p+1] = ptr[p] + deg[p]
        end
        nbr = Vector{Int}(undef, ptr[end] - 1)
        nlv = Vector{T}(undef, ptr[end] - 1)
        cursor = ptr[1:n]
        foreach_entries() do i, j, lv
            i == j && return
            p, q = i - o, j - o
            nbr[cursor[p]], nlv[cursor[p]] = q, lv
            cursor[p] += 1
            nbr[cursor[q]], nlv[cursor[q]] = p, lv
            cursor[q] += 1
        end
        dist = fill(-1, n)
        queue = Vector{Int}(undef, n)
        qend = 0
        for p in 1:n
            if !isnan(logref[p+o])
                dist[p] = 0
                qend += 1
                queue[qend] = p
            end
        end
        # Vertices leave the queue in order of distance, so the preceding layer
        # of each vertex has been assigned by the time it is reached.
        head = 1
        while head <= qend
            v = queue[head]
            head += 1
            if dist[v] > 0
                tot, cnt = zero(T), 0
                for s in ptr[v]:ptr[v+1]-1
                    u = nbr[s]
                    if dist[u] == dist[v] - 1
                        tot += nlv[s] - logref[u+o]
                        cnt += 1
                    end
                end
                logref[v+o] = tot / cnt
            end
            for s in ptr[v]:ptr[v+1]-1
                u = nbr[s]
                if dist[u] < 0
                    dist[u] = dist[v] + 1
                    qend += 1
                    queue[qend] = u
                end
            end
        end
    end
    for i in eachindex(logref)
        isnan(logref[i]) && (logref[i] = zero(T))
    end
    return logref
end

function unconstrained_min!(::AbsLog{2}, a::AbstractVector{T}, A::AbstractMatrix) where T
    ax = eachindex(a)
    axes(A) == (ax, ax) || throw(DimensionMismatch("`unconstrained_min!(ρ, a, A)` requires a square matrix with matching axes to `a` (got axes(A)=$(string(axes(A))), axes(a)=$(string(axes(a)))"))
    foreach_entries(f) = foreach_support_sym((i, j, v) -> f(i, j, log(T(v))), A)
    return _sym_unconstrained!(a, foreach_entries)
end

# The symmetric objective over a flattened support: `sup` must have been built
# by `flat_support_sym` over a matrix whose axes match `eachindex(a)`.
function unconstrained_min!(::AbsLog{2}, a::AbstractVector{T}, sup::FlatSupport) where T
    is, js, lv = sup.is, sup.js, sup.lv
    function foreach_entries(f)
        for k in _eachindex(is, js, lv)
            f(is[k], js[k], lv[k])
        end
    end
    return _sym_unconstrained!(a, foreach_entries)
end

function unconstrained_min!(::AbsLog{2}, a::AbstractVector, b::AbstractVector, A::AbstractMatrix)
    T = float(promote_type(eltype(a), eltype(b)))
    axes(A, 1) == eachindex(a) || throw(DimensionMismatch("`unconstrained_min!(ρ, a, b, A)` requires row indices of `A` to match `a`, got axes(A, 1)=$(string(axes(A, 1))), axes(a)=$(string(axes(a)))"))
    axes(A, 2) == eachindex(b) || throw(DimensionMismatch("`unconstrained_min!(ρ, a, b, A)` requires column indices of `A` to match `b`, got axes(A, 2)=$(string(axes(A, 2))), axes(b)=$(string(axes(b)))"))
    loga = fill!(similar(a, T), zero(T))
    logb = fill!(similar(b, T), zero(T))
    nza  = _fill(0, axes(A, 1))
    nzb  = _fill(0, axes(A, 2))
    foreach_support(A) do i, j, v
        lAij = log(T(v))
        loga[i] += lAij
        logb[j] += lAij
        nza[i]  += 1
        nzb[j]  += 1
    end
    # Each stored entry contributes lAij to loga exactly once and increments
    # nza exactly once, so these sums equal the per-entry running totals.
    nztotal = sum(nza)
    halfmu = iszero(nztotal) ? zero(T) : sum(loga) / (2 * nztotal)
    for i in axes(A, 1)
        # exp can underflow for extreme dynamic range; a zero scale on a
        # supported row would make the boost's log-deficits infinite, so
        # clamp to the smallest normal positive value.
        a[i] = iszero(nza[i]) ? zero(T) : max(exp(loga[i] / nza[i] - halfmu), floatmin(T))
    end
    for j in axes(A, 2)
        b[j] = iszero(nzb[j]) ? zero(T) : max(exp(logb[j] / nzb[j] - halfmu), floatmin(T))
    end
    return nza, nzb
end

# The asymmetric objective over a flattened support: `sup` must have been
# built by `flat_support` over a matrix whose row and column axes match
# `eachindex(a)` and `eachindex(b)`.
function unconstrained_min!(::AbsLog{2}, a::AbstractVector, b::AbstractVector, sup::FlatSupport)
    T = float(promote_type(eltype(a), eltype(b)))
    is, js, lv = sup.is, sup.js, sup.lv
    loga = fill!(similar(a, T), zero(T))
    logb = fill!(similar(b, T), zero(T))
    nza  = _fill(0, eachindex(a))
    nzb  = _fill(0, eachindex(b))
    for k in _eachindex(is, js, lv)
        i, j, lAij = is[k], js[k], lv[k]
        loga[i] += lAij
        logb[j] += lAij
        nza[i]  += 1
        nzb[j]  += 1
    end
    # Each stored entry contributes lAij to loga exactly once and increments
    # nza exactly once, so these sums equal the per-entry running totals.
    nztotal = sum(nza)
    halfmu = iszero(nztotal) ? zero(T) : sum(loga) / (2 * nztotal)
    for i in eachindex(a)
        # exp can underflow for extreme dynamic range; a zero scale on a
        # supported row would make the boost's log-deficits infinite, so
        # clamp to the smallest normal positive value.
        a[i] = iszero(nza[i]) ? zero(T) : max(exp(loga[i] / nza[i] - halfmu), floatmin(T))
    end
    for j in eachindex(b)
        b[j] = iszero(nzb[j]) ? zero(T) : max(exp(logb[j] / nzb[j] - halfmu), floatmin(T))
    end
    return nza, nzb
end

# Group indices by endpoint: `ent[ptr[p]:ptr[p+1]-1]` lists the indices `k`
# with `idxs[k] == p + off`. `cnt[p]` gives the group size.
function _entry_groups(idxs::AbstractVector{<:Integer}, cnt::Vector{Int}, off::Integer)
    ptr = Vector{Int}(undef, length(cnt) + 1)
    ptr[1] = 1
    for p in eachindex(cnt)
        ptr[p+1] = ptr[p] + cnt[p]
    end
    ent = Vector{Int}(undef, ptr[end] - 1)
    cursor = ptr[1:end-1]          # next free slot of each group
    for k in eachindex(idxs)
        p = idxs[k] - off
        ent[cursor[p]] = k
        cursor[p] += 1
    end
    return ptr, ent
end

# Counting sort by decreasing degree, breaking ties by vertex number.
# Rows are vertices `1:m`, columns `m+1:m+n`.
function _degree_order(na::Vector{Int}, nb::Vector{Int})
    m, n = length(na), length(nb)
    deg(v) = v <= m ? na[v] : nb[v-m]
    dmax = max(isempty(na) ? 0 : maximum(na), isempty(nb) ? 0 : maximum(nb))
    cnt = zeros(Int, dmax + 2)
    for v in 1:(m+n)
        cnt[dmax-deg(v)+2] += 1    # the key `dmax - deg` sorts by decreasing degree
    end
    cnt[1] = 1
    cumsum!(cnt, cnt)
    order = Vector{Int}(undef, m + n)
    for v in 1:(m+n)
        k = dmax - deg(v) + 1
        order[cnt[k]] = v
        cnt[k] += 1
    end
    return order
end

# Mutable traversal state avoids boxed captures in the closures below.
mutable struct _BFSWork{T}
    qend::Int      # last filled slot of the queue
    level::Int     # distance assigned to the vertices being discovered
    dprev::Int     # distance of the layer a value is averaged over
    tot::T         # running layer sum
    cnt::Int       # number of terms in it
end

# Mean of `cnt` layer terms summing to `tot`. Integer values take the floored
# mean, which keeps them integers and shifts by exactly `k` when every term
# shifts by the integer `k`.
_layer_mean(tot::Integer, cnt::Int) = fld(tot, cnt)
_layer_mean(tot, cnt::Int) = tot / cnt

# Root each support component at its highest-degree vertex (lowest index on
# ties), with value zero. Other vertices average `log|A_uv| - value[u]` over
# neighbors in the preceding BFS layer (see `_layer_mean`). Fill `comp` and
# return its count.
function _bfs_levels!(value::Vector{T}, comp::Vector{Int}, na::Vector{Int},
                      nb::Vector{Int}, foreach_neighbor::F) where {T,F}
    m, n = length(na), length(nb)
    deg(v) = v <= m ? na[v] : nb[v-m]
    dist = fill(-1, m + n)
    queue = Vector{Int}(undef, m + n)
    work = _BFSWork{T}(0, 0, 0, zero(T), 0)
    discover(w, _) = begin
        if dist[w] < 0
            dist[w] = work.level
            work.qend += 1
            queue[work.qend] = w
        end
    end
    layerterm(u, lv) = begin
        if dist[u] == work.dprev
            work.tot += lv - value[u]
            work.cnt += 1
        end
    end
    ncomp = 0
    for root in _degree_order(na, nb)
        (iszero(deg(root)) || comp[root] != 0) && continue
        ncomp += 1
        cstart = work.qend + 1
        work.qend = cstart
        queue[cstart] = root
        dist[root] = 0
        value[root] = zero(T)
        head = cstart
        while head <= work.qend
            u = queue[head]
            head += 1
            work.level = dist[u] + 1
            foreach_neighbor(discover, u)
        end
        # Breadth-first order, so a vertex's preceding layer is already valued.
        for c in cstart:work.qend
            v = queue[c]
            comp[v] = ncomp
            v == root && continue
            work.dprev = dist[v] - 1
            work.tot = zero(T)
            work.cnt = 0
            foreach_neighbor(layerterm, v)
            work.cnt > 0 || error("support graph vertex $(string(v)) has no neighbor in the preceding breadth-first layer")
            value[v] = _layer_mean(work.tot, work.cnt)
        end
    end
    return ncomp
end

# Scale-covariant start for ∑_{A[i,j]≠0} (α[i] + β[j] - log|A[i,j]|)².
# `α`, `β` receive log scales; `na`, `nb` are support counts, all by position.
# `foreach_entries(f)` calls `f(ip, jp, log|A_ij|)` for each nonzero entry.
# `foreach_neighbor(f, v)` calls `f(u, log|A_uv|)` for each neighbor, with
# rows numbered `1:m` and columns `m+1:m+n`.
#
# BFS initialization followed by one Jacobi sweep preserves invariance of the
# edge residuals. Per-component shifts then zero the residual sum and enforce
# ∑ᵢ nᵢ αᵢ = ∑ⱼ nⱼ βⱼ. Unsupported log scales stay zero; callers zero the scales.
function _covariant_start!(α::Vector{T}, β::Vector{T}, na::Vector{Int}, nb::Vector{Int},
                           foreach_entries::F, foreach_neighbor::G) where {T,F,G}
    m, n = length(α), length(β)
    value = zeros(T, m + n)
    comp = zeros(Int, m + n)
    ncomp = _bfs_levels!(value, comp, na, nb, foreach_neighbor)
    # Jacobi sweep of the normal equations; collect log sums per component.
    fill!(α, zero(T))
    fill!(β, zero(T))
    sL = zeros(T, ncomp)
    nent = zeros(Int, ncomp)
    foreach_entries() do ip, jp, lv
        α[ip] += lv - value[m+jp]
        β[jp] += lv - value[ip]
        c = comp[ip]
        sL[c] += lv
        nent[c] += 1
    end
    for ip in 1:m
        iszero(na[ip]) || (α[ip] /= na[ip])
    end
    for jp in 1:n
        iszero(nb[jp]) || (β[jp] /= nb[jp])
    end
    # The two conditions give c1 + c2 = (∑L - nᵀα - nᵀβ)/nent for the level and
    # c1 - c2 = (nᵀβ - nᵀα)/nent for the gauge, both per component.
    wα = zeros(T, ncomp)
    wβ = zeros(T, ncomp)
    for ip in 1:m
        iszero(na[ip]) || (wα[comp[ip]] += na[ip] * α[ip])
    end
    for jp in 1:n
        iszero(nb[jp]) || (wβ[comp[m+jp]] += nb[jp] * β[jp])
    end
    for ip in 1:m
        iszero(na[ip]) && continue
        c = comp[ip]
        α[ip] += (sL[c] / 2 - wα[c]) / nent[c]
    end
    for jp in 1:n
        iszero(nb[jp]) && continue
        c = comp[m+jp]
        β[jp] += (sL[c] / 2 - wβ[c]) / nent[c]
    end
    return α, β
end

# Whether every one of the `m * n` row/column pairs carries a stored entry.
_complete_support(sup::FlatSupport, m::Int, n::Int) = length(sup.lv) == m * n

# `sup` must match the axes of `a` and `b`. Unsupported scales are zero;
# supported scales are bounded below by floatmin(T). `fname` names the caller in
# the error thrown when the scales exceed the exponent range of `T`; `hint` is
# appended to it.
function covariant_start!(a::AbstractVector, b::AbstractVector, sup::FlatSupport;
                          fname::Symbol=:cover, hint::String="")
    T = float(promote_type(eltype(a), eltype(b)))
    axa, axb = eachindex(a), eachindex(b)
    m, n = length(axa), length(axb)
    if _complete_support(sup, m, n)
        # Geometric means solve the normal equations on complete support.
        unconstrained_min!(AbsLog{2}(), a, b, sup)
        return a, b
    end
    α, β, na, nb = _covariant_start_log(sup, axa, axb, T)
    _check_representable(α, p -> na[p] > 0, β, q -> nb[q] > 0, T, fname; gauge=true, hint)
    for (p, i) in enumerate(axa)
        a[i] = iszero(na[p]) ? zero(T) : max(exp(α[p]), floatmin(T))
    end
    for (q, j) in enumerate(axb)
        b[j] = iszero(nb[q]) ? zero(T) : max(exp(β[q]), floatmin(T))
    end
    return a, b
end

# The start of `covariant_start!` as log scales by position, zero on unsupported
# rows and columns. `sup` must have been built over a matrix with axes
# `(axa, axb)`. Returns `α`, `β` and the row and column support counts.
function _covariant_start_log(sup::FlatSupport, axa, axb, ::Type{T}) where {T}
    is, js, lv = sup.is, sup.js, sup.lv
    m, n = length(axa), length(axb)
    or, oc = first(axa) - 1, first(axb) - 1
    na = zeros(Int, m)
    nb = zeros(Int, n)
    for k in _eachindex(is, js, lv)
        na[is[k]-or] += 1
        nb[js[k]-oc] += 1
    end
    α = zeros(T, m)
    β = zeros(T, n)
    if _complete_support(sup, m, n)
        # Geometric means solve the normal equations on complete support.
        for k in _eachindex(is, js, lv)
            α[is[k]-or] += lv[k]
            β[js[k]-oc] += lv[k]
        end
        halfmu = isempty(lv) ? zero(T) : sum(α) / (2 * length(lv))
        α .= α ./ n .- halfmu
        β .= β ./ m .- halfmu
        return α, β, na, nb
    end
    rowptr, rowent = _entry_groups(is, na, or)
    colptr, colent = _entry_groups(js, nb, oc)
    function foreach_entries(f)
        for k in _eachindex(is, js, lv)
            f(is[k] - or, js[k] - oc, lv[k])
        end
    end
    function foreach_neighbor(f, v)
        if v <= m
            for s in rowptr[v]:rowptr[v+1]-1
                k = rowent[s]
                f(m + (js[k] - oc), lv[k])
            end
        else
            q = v - m
            for s in colptr[q]:colptr[q+1]-1
                k = colent[s]
                f(is[k] - or, lv[k])
            end
        end
    end
    _covariant_start!(α, β, na, nb, foreach_entries, foreach_neighbor)
    return α, β, na, nb
end

# Refine the log scales by Jacobi-preconditioned CG on the normal equations for
# ∑_{ij ∈ support} (lα[i] + lβ[j] - log|A_ij|)².
# `foreach_entries(f)` calls `f(i, j, log|A_ij|)` over the support.
# The preconditioner is the diagonal of the normal equations, the support counts
# of each row and column; it depends only on the support, so the iteration
# remains scale-covariant in exact arithmetic. Updates preserve each support
# component's count-weighted gauge `∑ na[i] lα[i] - ∑ nb[j] lβ[j]` and leave
# unsupported log scales at -Inf.
function _cg_refine!(lα::AbstractVector{T}, lβ::AbstractVector{T}, foreach_entries::F, maxiter::Int) where {T,F}
    maxiter > 0 || return lα, lβ
    axa, axb = eachindex(lα), eachindex(lβ)
    na = _fill(0, axa)
    nb = _fill(0, axb)
    ra = fill!(similar(lα, T), zero(T))
    rb = fill!(similar(lβ, T), zero(T))
    # Accumulate support counts and off-diagonal residuals.
    foreach_entries() do i, j, lv
        na[i] += 1
        nb[j] += 1
        ra[i] += lv - lβ[j]
        rb[j] += lv - lα[i]
    end
    za = fill!(similar(lα, T), zero(T))
    zb = fill!(similar(lβ, T), zero(T))
    rz = zero(T)     # residual norm squared in the inverse preconditioner
    for i in axa
        if iszero(na[i])
            ra[i] = zero(T)
        else
            ra[i] -= na[i] * lα[i]
            za[i] = ra[i] / na[i]
            rz += ra[i] * za[i]
        end
    end
    for j in axb
        if iszero(nb[j])
            rb[j] = zero(T)
        else
            rb[j] -= nb[j] * lβ[j]
            zb[j] = rb[j] / nb[j]
            rz += rb[j] * zb[j]
        end
    end
    # Relative residuals give a scale-invariant stopping rule.
    tol = eps(T) * rz
    pa = copy(za)
    pb = copy(zb)
    Apa = similar(ra)
    Apb = similar(rb)
    for _ in 1:maxiter
        rz <= tol && break
        pMp = zero(T)
        for i in axa
            Apa[i] = na[i] * pa[i]
            pMp += pa[i] * Apa[i]
        end
        for j in axb
            Apb[j] = nb[j] * pb[j]
            pMp += pb[j] * Apb[j]
        end
        foreach_entries() do i, j, _
            Apa[i] += pb[j]
            Apb[j] += pa[i]
        end
        pAp = LinearAlgebra.dot(pa, Apa) + LinearAlgebra.dot(pb, Apb)
        # Stop when a search direction lies numerically in the gauge null space.
        pAp > eps(T) * pMp || break
        γ = rz / pAp
        lα .+= γ .* pa
        lβ .+= γ .* pb
        ra .-= γ .* Apa
        rb .-= γ .* Apb
        rz2 = zero(T)
        for i in axa
            iszero(na[i]) && continue
            za[i] = ra[i] / na[i]
            rz2 += ra[i] * za[i]
        end
        for j in axb
            iszero(nb[j]) && continue
            zb[j] = rb[j] / nb[j]
            rz2 += rb[j] * zb[j]
        end
        δ = rz2 / rz
        pa .= za .+ δ .* pa
        pb .= zb .+ δ .* pb
        rz = rz2
    end
    return lα, lβ
end

# Apply log-space refinement to `a`, `b`, preserving zeros and clamping underflow.
function cg_refine_start!(a::AbstractVector, b::AbstractVector, sup::FlatSupport, maxiter::Int;
                          fname::Symbol=:cover, hint::String="")
    maxiter > 0 || return a, b
    T = float(promote_type(eltype(a), eltype(b)))
    lα = map(x -> log(T(x)), a)
    lβ = map(x -> log(T(x)), b)
    is, js, lv = sup.is, sup.js, sup.lv
    function foreach_entries(f)
        for k in _eachindex(is, js, lv)
            f(is[k], js[k], lv[k])
        end
    end
    _cg_refine!(lα, lβ, foreach_entries, maxiter)
    _check_representable(lα, i -> !iszero(a[i]), lβ, j -> !iszero(b[j]), T, fname; gauge=true, hint)
    for i in eachindex(a)
        iszero(a[i]) || (a[i] = max(exp(lα[i]), floatmin(T)))
    end
    for j in eachindex(b)
        iszero(b[j]) || (b[j] = max(exp(lβ[j]), floatmin(T)))
    end
    return a, b
end

# Feasible cover starting from the diagonal alone, resolved by
# `boost_feasible_seq!`. Unlike `boost_feasible!`, a zero entry of `a` going
# into that call means "not yet resolved", not "permanently unsupported" —
# every diagonal-zero row is deferred until an off-diagonal neighbor supplies
# a scale for it (see `boost_feasible_seq!`).
function init_feasible_diag!(a::AbstractVector{T}, A::AbstractMatrix) where T
    ax = eachindex(a)
    axes(A) == (ax, ax) || throw(DimensionMismatch("`init_feasible_diag!(a, A)` requires a square matrix with matching axes to `a` (got axes(A)=$(string(axes(A))), axes(a)=$(string(axes(a))))"))
    # A diagonal entry the traversal skips is zero, which is the "not yet resolved"
    # value `boost_feasible_seq!` expects.
    fill!(a, zero(T))
    foreach_support_sym(A) do i, j, v
        i == j && (a[i] = sqrt(T(v)))
    end
    return boost_feasible_seq!(a, A)
end

# Shrink `x` by `exp(lr/2)` in log space, clamping supported scales at
# `floatmin` on underflow.
function _tighten_shrink(x, lr)
    T = float(promote_type(typeof(x), typeof(lr)))
    y = T(x) / exp(T(lr) / 2)
    if iszero(y) && !iszero(x)
        y = max(exp(log(T(x)) - T(lr) / 2), floatmin(T))
    end
    return y
end

function tighten_cover!(a::AbstractVector{T}, A::AbstractMatrix; maxiter::Int=3) where T
    ax = axes(A, 1)
    axes(A, 2) == ax || throw(ArgumentError("`tighten_cover!(a, A)` requires a square matrix `A`"))
    eachindex(a) == ax || throw(DimensionMismatch("indices of `a` must match the indexing of `A`"))
    lratio = similar(a)
    la = similar(a)
    for _ in 1:maxiter
        map!(log, la, a)   # log(0) = -Inf marks zero scales; see below
        fill!(lratio, T(Inf))
        # A is assumed symmetric-valued; entries not visited by `foreach_support_sym`
        # (zero, or the redundant triangle) leave lratio at +Inf, a no-op below. Working
        # in log-ratio (rather than a[i]*a[j]/v) keeps the comparison finite even when
        # the linear-space product would overflow for extreme dynamic range; a zero
        # scale gives lr = -Inf, marking the row uncoverable by any finite rescale.
        foreach_support_sym(A) do i, j, v
            lr = la[i] + la[j] - log(T(v))
            lratio[i] = min(lratio[i], lr)
            i == j || (lratio[j] = min(lratio[j], lr))
        end
        for i in eachindex(a)
            lr = lratio[i]
            # lr == -Inf marks a row whose cover product vanishes on some entry; no
            # finite rescale covers it, so leave the scale unchanged. lr == +Inf marks
            # a row untouched this pass (a[i] is already 0 there), likewise a no-op.
            isinf(lr) || (a[i] = _tighten_shrink(a[i], lr))
        end
    end
    return a
end

# Symmetric tightening over a flattened support; the log-ratio convention is
# that of the matrix method. The `ifelse` minimum rejects NaN (an infinite
# entry against a zero scale), leaving such rows at the +Inf no-op, and lets
# the loop run branch-free; a diagonal entry updates its row twice, which the
# minimum absorbs.
function tighten_cover!(a::AbstractVector{T}, sup::FlatSupport; maxiter::Int=3) where T
    is, js, lv = sup.is, sup.js, sup.lv
    lratio = similar(a)
    la = similar(a)
    for _ in 1:maxiter
        map!(log, la, a)   # log(0) = -Inf marks zero scales; see the matrix method
        fill!(lratio, T(Inf))
        for k in _eachindex(is, js, lv)
            i, j = is[k], js[k]
            lr = la[i] + la[j] - lv[k]
            lratio[i] = ifelse(lr < lratio[i], lr, lratio[i])
            lratio[j] = ifelse(lr < lratio[j], lr, lratio[j])
        end
        for i in eachindex(a)
            lr = lratio[i]
            isinf(lr) || (a[i] = _tighten_shrink(a[i], lr))
        end
    end
    return a
end

function tighten_cover!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix; maxiter::Int=3)
    T = float(promote_type(eltype(a), eltype(b)))
    eachindex(a) == axes(A, 1) || throw(DimensionMismatch("indices of a must match row-indexing of A"))
    eachindex(b) == axes(A, 2) || throw(DimensionMismatch("indices of b must match column-indexing of A"))
    lratioa = _fill(T(Inf), eachindex(a))
    lratiob = _fill(T(Inf), eachindex(b))
    la, lb = similar(a, T), similar(b, T)
    for _ in 1:maxiter
        map!(log, la, a)   # log(0) = -Inf marks zero scales; see below
        map!(log, lb, b)
        fill!(lratioa, T(Inf))
        fill!(lratiob, T(Inf))
        # Working in log-ratio (rather than a[i]*b[j]/v) keeps the comparison
        # finite even when the linear-space product would overflow for extreme
        # dynamic range; a zero scale gives lr = -Inf, marking the row or column
        # uncoverable by any finite rescale.
        foreach_support(A) do i, j, v
            lr = la[i] + lb[j] - log(T(v))
            lratioa[i] = min(lratioa[i], lr)
            lratiob[j] = min(lratiob[j], lr)
        end
        for i in eachindex(a)
            lr = lratioa[i]
            # lr == -Inf marks a row whose cover product vanishes on some entry;
            # no finite rescale covers it, so leave the scale unchanged.
            isinf(lr) || (a[i] = _tighten_shrink(a[i], lr))
        end
        for j in eachindex(b)
            lr = lratiob[j]
            # lr == -Inf marks a column whose cover product vanishes on some
            # entry; no finite rescale covers it, so leave the scale unchanged.
            isinf(lr) || (b[j] = _tighten_shrink(b[j], lr))
        end
    end
    return a, b
end

# Asymmetric tightening over a flattened support; see the symmetric flat
# method for the `ifelse`-minimum convention.
function tighten_cover!(a::AbstractVector, b::AbstractVector, sup::FlatSupport; maxiter::Int=3)
    T = float(promote_type(eltype(a), eltype(b)))
    is, js, lv = sup.is, sup.js, sup.lv
    lratioa = _fill(T(Inf), eachindex(a))
    lratiob = _fill(T(Inf), eachindex(b))
    la, lb = similar(a, T), similar(b, T)
    for _ in 1:maxiter
        map!(log, la, a)   # log(0) = -Inf marks zero scales; see the matrix method
        map!(log, lb, b)
        fill!(lratioa, T(Inf))
        fill!(lratiob, T(Inf))
        for k in _eachindex(is, js, lv)
            i, j = is[k], js[k]
            lr = la[i] + lb[j] - lv[k]
            lratioa[i] = ifelse(lr < lratioa[i], lr, lratioa[i])
            lratiob[j] = ifelse(lr < lratiob[j], lr, lratiob[j])
        end
        for i in eachindex(a)
            lr = lratioa[i]
            isinf(lr) || (a[i] = _tighten_shrink(a[i], lr))
        end
        for j in eachindex(b)
            lr = lratiob[j]
            isinf(lr) || (b[j] = _tighten_shrink(b[j], lr))
        end
    end
    return a, b
end

# Adjoint/Transpose wrappers for tighten_cover!.
function tighten_cover!(a::AbstractVector, b::AbstractVector, A::Adjoint; kwargs...)
    tighten_cover!(b, a, parent(A); kwargs...)
    return a, b
end
function tighten_cover!(a::AbstractVector, b::AbstractVector, A::Transpose; kwargs...)
    tighten_cover!(b, a, parent(A); kwargs...)
    return a, b
end

# Symmetric-contract feasibility boost: scale `a` in place so that
# `a[i]*a[j] >= |A[i,j]|`, up to the round-off of the log-domain updates,
# for every entry visited by `foreach_support_sym`
# (the diagonal included, so no separate clamp step is needed). Requires a
# start with strictly positive scale on every supported row (the geometric-mean
# init from `unconstrained_min!` guarantees this).
#
# Write z = log|A_ij| - log(a[i]) - log(a[j]) for the log deficit of an entry
# and z⁺ = max(z, 0). The first pass accumulates s[i] = ∑ z⁺ over the entries
# touching row `i`. The second splits each positive deficit between its two
# endpoints in proportion to sqrt(s), zi = z*√s[i]/(√s[i] + √s[j]) and
# zj = z - zi, and keeps r[i], the largest share row `i` is asked for. Raising
# every log-scale by r[i] then restores feasibility: the two shares of an entry
# sum to its deficit, and each endpoint rises by at least its own share. The
# weighting gives the row with the larger accumulated deficit the larger share,
# since raising it repairs more entries at once.
#
# Both passes combine entries with `+` and `max` alone, so the result depends
# on the support and not on the traversal order.
function boost_feasible!(a::AbstractVector{T}, A::AbstractMatrix) where T
    # `la` caches log.(a); log(0) = -Inf on unsupported rows is never read.
    # Growing log-scales directly (rather than multiplying by exp(z)) stays
    # finite even when exp(z) alone would overflow.
    la = map(log, a)
    s = _fill(zero(T), eachindex(a))
    foreach_support_sym(A) do i, j, v
        z = _pos_deficit(log(T(v)), la[i], la[j])
        s[i] += z
        # A diagonal entry has one endpoint and contributes once.
        s[j] += ifelse(i == j, zero(T), z)
    end
    # A zero scale on a supported row gives that row an infinite deficit.
    all(isfinite, s) ||
        throw(ArgumentError("boost_feasible! requires a start with positive scale on every supported row"))
    map!(sqrt, s, s)
    r = _fill(zero(T), eachindex(a))
    foreach_support_sym(A) do i, j, v
        z = _pos_deficit(log(T(v)), la[i], la[j])
        zi, zj = _split_deficit(z, s[i], s[j])
        r[i] = ifelse(zi > r[i], zi, r[i])
        r[j] = ifelse(zj > r[j], zj, r[j])
    end
    _apply_boost!(a, la, r)
    return a
end

# Symmetric boost over a flattened support; see the matrix method. The loops
# are branch-free because about half of a fresh start's entries violate, so a
# data-dependent branch would mispredict constantly. A diagonal entry has
# `is[k] == js[k]`, so its two shares are each half its deficit and the two
# `max` updates coincide.
function boost_feasible!(a::AbstractVector{T}, sup::FlatSupport) where T
    is, js, lv = sup.is, sup.js, sup.lv
    la = map(log, a)
    s = _fill(zero(T), eachindex(a))
    for k in _eachindex(is, js, lv)
        i, j = is[k], js[k]
        z = _pos_deficit(lv[k], la[i], la[j])
        s[i] += z
        s[j] += ifelse(i == j, zero(T), z)
    end
    all(isfinite, s) ||
        throw(ArgumentError("boost_feasible! requires a start with positive scale on every supported row"))
    map!(sqrt, s, s)
    r = _fill(zero(T), eachindex(a))
    for k in _eachindex(is, js, lv)
        i, j = is[k], js[k]
        z = _pos_deficit(lv[k], la[i], la[j])
        zi, zj = _split_deficit(z, s[i], s[j])
        r[i] = ifelse(zi > r[i], zi, r[i])
        r[j] = ifelse(zj > r[j], zj, r[j])
    end
    _apply_boost!(a, la, r)
    return a
end

# Asymmetric feasibility boost: scale `a`, `b` in place so that
# `a[i]*b[j] >= |A[i,j]|`, up to the round-off of the log-domain updates,
# for every entry visited by `foreach_support`. The diagonal is treated as an
# ordinary entry. Requires a start with strictly positive scale on every
# supported row of `a` and column of `b`. The update is the two-sided form of
# the symmetric method: each deficit is split between its row and its column in
# proportion to sqrt of their accumulated deficits.
function boost_feasible!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix)
    T = float(promote_type(eltype(a), eltype(b)))
    la, lb = map(log, a), map(log, b)
    sa = _fill(zero(T), eachindex(a))
    sb = _fill(zero(T), eachindex(b))
    foreach_support(A) do i, j, v
        z = _pos_deficit(log(T(v)), la[i], lb[j])
        sa[i] += z
        sb[j] += z
    end
    (all(isfinite, sa) && all(isfinite, sb)) ||
        throw(ArgumentError("boost_feasible! requires a start with positive scale on every supported row/column"))
    map!(sqrt, sa, sa)
    map!(sqrt, sb, sb)
    ra = _fill(zero(T), eachindex(a))
    rb = _fill(zero(T), eachindex(b))
    foreach_support(A) do i, j, v
        z = _pos_deficit(log(T(v)), la[i], lb[j])
        zi, zj = _split_deficit(z, sa[i], sb[j])
        ra[i] = ifelse(zi > ra[i], zi, ra[i])
        rb[j] = ifelse(zj > rb[j], zj, rb[j])
    end
    _apply_boost!(a, la, ra)
    _apply_boost!(b, lb, rb)
    return a, b
end

# Asymmetric boost over a flattened support; see the matrix method.
function boost_feasible!(a::AbstractVector, b::AbstractVector, sup::FlatSupport)
    T = float(promote_type(eltype(a), eltype(b)))
    is, js, lv = sup.is, sup.js, sup.lv
    la, lb = map(log, a), map(log, b)
    sa = _fill(zero(T), eachindex(a))
    sb = _fill(zero(T), eachindex(b))
    for k in _eachindex(is, js, lv)
        z = _pos_deficit(lv[k], la[is[k]], lb[js[k]])
        sa[is[k]] += z
        sb[js[k]] += z
    end
    (all(isfinite, sa) && all(isfinite, sb)) ||
        throw(ArgumentError("boost_feasible! requires a start with positive scale on every supported row/column"))
    map!(sqrt, sa, sa)
    map!(sqrt, sb, sb)
    ra = _fill(zero(T), eachindex(a))
    rb = _fill(zero(T), eachindex(b))
    for k in _eachindex(is, js, lv)
        i, j = is[k], js[k]
        z = _pos_deficit(lv[k], la[i], lb[j])
        zi, zj = _split_deficit(z, sa[i], sb[j])
        ra[i] = ifelse(zi > ra[i], zi, ra[i])
        rb[j] = ifelse(zj > rb[j], zj, rb[j])
    end
    _apply_boost!(a, la, ra)
    _apply_boost!(b, lb, rb)
    return a, b
end

# The shortfall of one entry, clamped at zero. A NaN (an unstored magnitude of
# zero on a zero scale) fails the comparison and so contributes nothing.
function _pos_deficit(lv, li, lj)
    z = lv - li - lj
    return ifelse(z > zero(z), z, zero(z))
end

# Divide a nonnegative deficit between its two endpoints, weighted by `wi` and
# `wj`. The weights are positive whenever `z` is, so the guard is needed only
# to keep `0/0` out of a zero deficit's share.
function _split_deficit(z, wi, wj)
    f = ifelse(z > zero(z), wi / (wi + wj), zero(z))
    zi = f * z
    return zi, z - zi
end

# Raise the log-scales by their accumulated shares. Scales with no share keep
# their exact value rather than being rebuilt from their log.
function _apply_boost!(a::AbstractVector, la::AbstractVector, r::AbstractVector)
    for i in _eachindex(a, la, r)
        ri = r[i]
        ri > zero(ri) || continue
        la[i] += ri
        a[i] = exp(la[i])
    end
    return a
end

# Sequential nearest-neighbor feasibility propagation by diagonal offset.
function boost_feasible_seq!(a::AbstractVector{T}, A::AbstractMatrix) where T
    ax = eachindex(a)
    axes(A) == (ax, ax) || throw(DimensionMismatch("`boost_feasible_seq!(a, A)` requires a square matrix with matching axes to `a` (got axes(A)=$(string(axes(A))), axes(a)=$(string(axes(a))))"))
    I = eltype(ax)

    # The support gathered as off-diagonal pairs, ordered by increasing offset and
    # then by row, which is the propagation order the heuristic is defined by.
    pairs = Tuple{I,I,T}[]
    foreach_support_sym(A) do i, j, v
        i == j || push!(pairs, (i, j, T(v)))
    end
    sort!(pairs; by = ((k, l, _),) -> (l - k, k))

    deferred = Tuple{I,I,T}[]
    for (k, l, Akl) in pairs
        ak, al = a[k], a[l]
        if !iszero(ak) && !iszero(al)
            aprod = ak * al
            if aprod < Akl
                s = sqrt(Akl / aprod)
                a[k] *= s; a[l] *= s
            end
        elseif !iszero(ak)
            a[l] = Akl / ak
        elseif !iszero(al)
            a[k] = Akl / al
        else
            push!(deferred, (k, l, Akl))
        end
    end

    # Each vertex is assigned at most once, so worklist resolution is linear in
    # the number of deferred pairs.
    if !isempty(deferred)
        o = first(ax) - 1
        inc = [Int[] for _ in eachindex(ax)]   # deferred pairs touching each vertex
        for (e, (k, l, _)) in enumerate(deferred)
            push!(inc[k-o], e)
            push!(inc[l-o], e)
        end
        done = falses(length(deferred))
        queue = collect(eachindex(deferred))
        qi = firstindex(queue)
        while qi <= lastindex(queue)
            e = queue[qi]
            qi += 1
            done[e] && continue
            k, l, v = deferred[e]
            ak, al = a[k], a[l]
            if iszero(ak) && iszero(al)
                continue
            elseif iszero(al)
                a[l] = v / ak
                done[e] = true
                append!(queue, inc[l-o])
            elseif iszero(ak)
                a[k] = v / al
                done[e] = true
                append!(queue, inc[k-o])
            else
                aprod = ak * al
                if aprod < v
                    s = sqrt(v / aprod)
                    a[k] *= s; a[l] *= s
                end
                done[e] = true
            end
        end
        # Split components that no diagonal scale reached, preserving order.
        for (e, (k, l, v)) in enumerate(deferred)
            done[e] && continue
            ak, al = a[k], a[l]
            if iszero(ak) && iszero(al)
                a[k] = a[l] = sqrt(v)
            elseif iszero(ak)
                a[k] = v / al
            elseif iszero(al)
                a[l] = v / ak
            else
                aprod = ak * al
                if aprod < v
                    s = sqrt(v / aprod)
                    a[k] *= s; a[l] *= s
                end
            end
        end
    end

    return a
end

# Apply the smallest uniform inflation that covers `A`. This preserves the
# starting point's shape and works in log space to avoid overflow.
function inflate_feasible!(a::AbstractVector{T}, A::AbstractMatrix) where T
    la = map(log, a)
    tref = Ref(zero(T))
    foreach_support_sym(A) do i, j, v
        tref[] = max(tref[], (log(T(v)) - la[i] - la[j]) / 2)
    end
    t = tref[]
    # A supported row with zero scale gives la = -Inf, hence t = +Inf.
    isfinite(t) ||
        throw(ArgumentError("inflate_feasible! requires a start with positive scale on every supported row"))
    iszero(t) && return a
    for i in eachindex(a)
        iszero(a[i]) || (a[i] = exp(la[i] + t))
    end
    return a
end

# Asymmetric counterpart: multiply every scale of `a` and `b` by the same factor
# until `a[i]*b[j] >= |A[i,j]|` for every entry visited by `foreach_support`.
# Requires a start with strictly positive scale on every supported row and column.
# The shift is covariant under an independent row/column rescaling `D_r*A*D_c`,
# and is accumulated in the log domain for the reasons given in the symmetric method.
function inflate_feasible!(a::AbstractVector, b::AbstractVector, A::AbstractMatrix)
    T = float(promote_type(eltype(a), eltype(b)))
    la, lb = map(log, a), map(log, b)
    tref = Ref(zero(T))
    foreach_support(A) do i, j, v
        tref[] = max(tref[], (log(T(v)) - la[i] - lb[j]) / 2)
    end
    t = tref[]
    # A supported row or column with zero scale gives la (or lb) = -Inf, hence t = +Inf.
    isfinite(t) ||
        throw(ArgumentError("inflate_feasible! requires a start with positive scale on every supported row/column"))
    iszero(t) && return a, b
    for i in eachindex(a)
        iszero(a[i]) || (a[i] = exp(la[i] + t))
    end
    for j in eachindex(b)
        iszero(b[j]) || (b[j] = exp(lb[j] + t))
    end
    return a, b
end

# Asymmetric uniform inflation over a flattened support; the shift convention
# is that of the matrix method.
function inflate_feasible!(a::AbstractVector, b::AbstractVector, sup::FlatSupport)
    T = float(promote_type(eltype(a), eltype(b)))
    is, js, lv = sup.is, sup.js, sup.lv
    la, lb = map(log, a), map(log, b)
    t = zero(T)
    for k in _eachindex(is, js, lv)
        u = (lv[k] - la[is[k]] - lb[js[k]]) / 2
        t = ifelse(u > t, u, t)
    end
    # A supported row or column with zero scale gives la (or lb) = -Inf, hence t = +Inf.
    isfinite(t) ||
        throw(ArgumentError("inflate_feasible! requires a start with positive scale on every supported row/column"))
    iszero(t) && return a, b
    for i in eachindex(a)
        iszero(a[i]) || (a[i] = exp(la[i] + t))
    end
    for j in eachindex(b)
        iszero(b[j]) || (b[j] = exp(lb[j] + t))
    end
    return a, b
end
