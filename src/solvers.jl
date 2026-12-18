"""
    EigDefault(which = :LR)
    EigDefault(; which = :LR)

Direct eigen solver based on `LinearAlgebra.eigen`. It computes the full spectrum and then
returns the `nev` eigenpairs selected by `which` (one of [`TARGETS`](@ref)). Sparse matrices
are converted to dense ones first, so this solver is meant for small problems and as a
reference for the iterative solvers.

Supports the generalized eigenvalue problem through [`gev`](@ref).
"""
struct EigDefault <: AbstractDirectEigenSolver
    "Which eigenvalues are looked for, one of [`TARGETS`](@ref)"
    which::Symbol

    EigDefault(which::Symbol) = new(checktarget(EigDefault, which))
end

EigDefault(; which::Symbol = :LR) = EigDefault(which)

eigsolve(l::EigDefault, J, nev::Int) = matrixrequired(l, J)
geneigsolve(l::EigDefault, A, B, nev::Int) = matrixrequired(l, A, B)

function eigsolve(l::EigDefault, J::AbstractMatrix, nev::Int)
    F = eigen(toarray(J))
    λ, ϕ = sortselect(F.values, F.vectors, nev, l.which)
    return λ, ϕ, length(λ) == min(nev, size(J, 1)), 1
end

function geneigsolve(l::EigDefault, A::AbstractMatrix, B::AbstractMatrix, nev::Int)
    F = eigen(toarray(A), toarray(B))
    λ, ϕ = sortselect(F.values, F.vectors, nev, l.which)
    return λ, ϕ, length(λ) == min(nev, size(A, 1)), 1
end

"""
    EigArpack(sigma = nothing, which = :LR; kwargs...)
    EigArpack(; sigma = nothing, which = :LR, kwargs...)

Iterative eigen solver based on [Arpack.jl](https://github.com/JuliaLinearAlgebra/Arpack.jl).
Requires `using Arpack`.

`sigma` and `which` can be given positionally or as keywords, and must agree if both are given.

If `sigma` is given, the shift-invert method `(J - sigma⋅I)⁻¹` is used and the `nev`
eigenvalues closest to `sigma` are computed. `which` then only sets the order of the result.
`EigArpack(; sigma = 0.0, which = :SR)` therefore gives the smallest eigenvalues only if the
spectrum is positive, e.g. for a stiffness matrix. Use a slightly negative shift if it has rigid
body modes. Without a shift, `which` selects the eigenvalues as documented in
[`TARGETS`](@ref), but ARPACK converges poorly for the smallest ones (`:SM`, and `:SR` for
generalized problems), so prefer a shift for them.

For real problems, `:LI`/`:SI` throw if all eigenvalues are real, i.e. for a symmetric problem
(with positive definite `B` if generalized), and they need `2nev ≤ n - 2`.

The eigenvalues are real for symmetric problems, also for generalized ones with a shift if `B`
is positive definite. For other real problems they are real if all computed ones are, and complex
otherwise, so the element type can depend on the data.

Symmetry and definiteness are tested exactly (`issymmetric`, `isposdef`), so matrices that are
symmetric only up to roundoff are treated as nonsymmetric. If `B` is not positive definite,
B⁻¹A is solved instead, since ARPACK's generalized modes require it. This throws if `B` is
singular, use a shift then.

Additional `kwargs` are forwarded to `Arpack.eigs`, except for `nev`, `ritzvec` and
`explicittransform`, which are set by the solver.

Supports the generalized eigenvalue problem through [`gev`](@ref).
"""
struct EigArpack{Tsigma, Tkw} <: AbstractIterativeEigenSolver
    "Shift for the shift-invert method `(J - sigma⋅I)⁻¹`, or `nothing`"
    sigma::Tsigma

    "Which eigenvalues are looked for, one of [`TARGETS`](@ref)"
    which::Symbol

    "Keyword arguments passed to `Arpack.eigs`"
    kwargs::Tkw
end

function EigArpack(
        sigma_pos = nothing, which_pos::Union{Nothing, Symbol} = nothing;
        sigma = sigma_pos, which::Symbol = something(which_pos, :LR), kwargs...
    )
    @argcheck isnothing(sigma_pos) || sigma == sigma_pos "`sigma` given positionally and as a keyword"
    @argcheck isnothing(which_pos) || which == which_pos "`which` given positionally and as a keyword"
    reserved = (:nev, :ritzvec, :explicittransform)
    return EigArpack(sigma, checktarget(EigArpack, which), checkreserved(EigArpack, kwargs, reserved))
end

backend(::EigArpack) = :Arpack

"""
    EigArnoldiMethod(; sigma = nothing, which = :LR, x₀ = nothing, factorize = lu, kwargs...)

Iterative eigen solver based on
[ArnoldiMethod.jl](https://github.com/JuliaLinearAlgebra/ArnoldiMethod.jl). Requires
`using ArnoldiMethod`.

If `sigma` is given, the shift-invert method `(sigma⋅I - J)⁻¹` is used and the `nev`
eigenvalues closest to `sigma` are computed. `which` then only sets the order of the result.
Without a shift, `which` selects the eigenvalues as documented in [`TARGETS`](@ref).

The shifted matrix is factorized with the `factorize` function. See the field documentation
below for how to use a different sparse direct solver.

Additional `kwargs` are forwarded to `ArnoldiMethod.partialschur`.

Supports the generalized eigenvalue problem through [`gev`](@ref), which always uses the
shift-invert method with a shift of `sigma === nothing ? 0 : sigma`.
"""
struct EigArnoldiMethod{Tsigma, Tkw, Tvec, Tfac} <: AbstractIterativeEigenSolver
    "Shift for the shift-invert method `(sigma⋅I - J)⁻¹`, or `nothing`"
    sigma::Tsigma

    "Which eigenvalues are looked for, one of [`TARGETS`](@ref)"
    which::Symbol

    "Keyword arguments passed to `ArnoldiMethod.partialschur`"
    kwargs::Tkw

    "Vector used to start the Krylov iterations, or `nothing`"
    x₀::Tvec

    """
    Function used to factorize the shifted matrix, defaults to `LinearAlgebra.lu`.

    It is called as `factorize(M)` and its result `F` only has to support
    `LinearAlgebra.ldiv!(y, F, x)`. Examples:

    - `cholesky`, if the shifted matrix is positive definite
    - a wrapper around another sparse direct solver (e.g. Pardiso.jl or MUMPS.jl) for
      large problems
    - a closure returning a cached factorization, to reuse it across solver calls
    """
    factorize::Tfac
end

function EigArnoldiMethod(;
        sigma = nothing, which::Symbol = :LR, x₀ = nothing, factorize = lu, kwargs...
    )
    kwargs = checkreserved(EigArnoldiMethod, kwargs, (:nev, :v1))
    return EigArnoldiMethod(sigma, checktarget(EigArnoldiMethod, which), kwargs, x₀, factorize)
end

backend(::EigArnoldiMethod) = :ArnoldiMethod

"""
    EigKrylovKit(; dim = 30, tol = 1e-4, maxiter = 100, verbose = 0, which = :LR, kwargs...)

Matrix-free iterative eigen solver based on
[KrylovKit.jl](https://github.com/Jutho/KrylovKit.jl). Requires `using KrylovKit`.

Unlike the other solvers, `J` does not have to be an `AbstractMatrix`. Any object that
supports `J * x` works, but then a starting vector `x₀` is required. The eigenvectors are
returned as a vector of vectors, use [`geteigenvector`](@ref) to access them.

Supports the generalized eigenvalue problem through [`gev`](@ref), which requires `B` to be
positive definite and `ishermitian` and `isposdef` to be set. `A` and `B` may be arbitrary
operators there as well, again provided that `x₀` is supplied.

See the fields below for the available keyword arguments. Additional `kwargs` are forwarded
to `KrylovKit.eigsolve` and `KrylovKit.geneigsolve`, except for `krylovdim` and `verbosity`,
which are set through `dim` and `verbose`.
"""
struct EigKrylovKit{T, Tvec, Tkw} <: AbstractMFEigenSolver
    "Krylov dimension"
    dim::Int

    "Tolerance"
    tol::T

    "Maximum number of iterations"
    maxiter::Int

    "Verbosity ∈ {0, 1, 2, 3}"
    verbose::Int

    "Which eigenvalues are looked for, one of [`TARGETS`](@ref)"
    which::Symbol

    "Whether the linear map is symmetric, only meaningful if the eltype is real"
    issymmetric::Bool

    "Whether the linear map is hermitian"
    ishermitian::Bool

    "Whether `B` in the generalized eigenvalue problem is positive definite, see [`gev`](@ref)"
    isposdef::Bool

    "Vector used to start the Krylov iterations, required if `J` is not an `AbstractMatrix`"
    x₀::Tvec

    "Keyword arguments passed to `KrylovKit.eigsolve` and `KrylovKit.geneigsolve`"
    kwargs::Tkw
end

function EigKrylovKit(;
        dim::Int = 30,
        tol = 1.0e-4,
        maxiter::Int = 100,
        verbose::Int = 0,
        which::Symbol = :LR,
        issymmetric::Bool = false,
        ishermitian::Bool = false,
        isposdef::Bool = false,
        x₀ = nothing,
        kwargs...,
    )
    @argcheck dim > 0
    @argcheck maxiter > 0
    @argcheck tol > 0
    return EigKrylovKit(
        dim, tol, maxiter, verbose, checktarget(EigKrylovKit, which),
        issymmetric, ishermitian, isposdef, x₀,
        checkreserved(EigKrylovKit, kwargs, (:krylovdim, :verbosity))
    )
end

backend(::EigKrylovKit) = :KrylovKit

"""
    EigLOBPCG(; which = :SR, tol = nothing, maxiter = 200, P = nothing, C = nothing, X₀ = nothing, kwargs...)

Iterative eigen solver based on the LOBPCG implementation of
[IterativeSolvers.jl](https://github.com/JuliaLinearAlgebra/IterativeSolvers.jl). Requires
`using IterativeSolvers`.

LOBPCG only handles symmetric or hermitian problems, with a positive definite `B` in the
generalized case. It computes the smallest eigenvalues without factorizing the matrix. This
makes it useful for large sparse problems where the shift-invert methods of
[`EigArpack`](@ref) and [`EigArnoldiMethod`](@ref) run out of memory, ideally with a
preconditioner `P`.

Because LOBPCG selects eigenvalues by algebraic value, only the targets `:LR` and `:SR` are
supported, see [`supportedtargets`](@ref).

The matrix has to be at least three times as large as the block size (`nev`, or the width of
`X₀`), otherwise LOBPCG is unstable and throws. Use [`EigDefault`](@ref) for such small
problems.

Two numerical caveats: a very tight `tol` (below roughly `1e-9`) often makes the
Rayleigh-Ritz step fail with a `PosDefException`, because the search space becomes
numerically rank deficient. And without an explicit `X₀`, LOBPCG starts from a `rand` block.
Its columns are all close to the all-ones vector, which is poorly conditioned, and the
result depends on the global random number generator. Pass `X₀` for reproducible runs.

Supports the generalized eigenvalue problem through [`gev`](@ref).
"""
struct EigLOBPCG{T, TP, TC, TX, Tkw} <: AbstractIterativeEigenSolver
    "Which eigenvalues are looked for, either `:LR` or `:SR`"
    which::Symbol

    "Tolerance, or `nothing` for the IterativeSolvers default"
    tol::T

    "Maximum number of iterations"
    maxiter::Int

    "Preconditioner, applied as `ldiv!(P, x)`, or `nothing`"
    P::TP

    "Constraint matrix the eigenvectors are kept orthogonal to, or `nothing`"
    C::TC

    "Block of vectors used to start the iterations, or `nothing`"
    X₀::TX

    "Keyword arguments passed to `IterativeSolvers.lobpcg`"
    kwargs::Tkw
end

function EigLOBPCG(;
        which::Symbol = :SR, tol = nothing, maxiter::Int = 200,
        P = nothing, C = nothing, X₀ = nothing, kwargs...
    )
    @argcheck maxiter > 0
    return EigLOBPCG(checktarget(EigLOBPCG, which), tol, maxiter, P, C, X₀, kwargs)
end

supportedtargets(::Type{<:EigLOBPCG}) = (:LR, :SR)
backend(::EigLOBPCG) = :IterativeSolvers

"""
    EigGenericArpack(; which = :LR, kwargs...)

Iterative eigen solver based on
[GenericArpack.jl](https://github.com/dgleich/GenericArpack.jl), a pure Julia translation of
ARPACK. Requires `using GenericArpack`.

Compared to [`EigArpack`](@ref), it needs no compiled ARPACK library and is not restricted to
the four BLAS element types. It runs in `Float32`, `BigFloat` or any other `AbstractFloat`,
which helps when a problem is too ill-conditioned for double precision.

It only handles symmetric or hermitian problems, so `:LI` and `:SI` are not supported, see
[`supportedtargets`](@ref). It also has no shift. Use [`EigArpack`](@ref) or
[`EigArnoldiMethod`](@ref) for the shift-invert method.

Additional `kwargs` are forwarded to `GenericArpack.symeigs`.

Supports the generalized eigenvalue problem through [`gev`](@ref), which requires `B` to be
positive definite.
"""
struct EigGenericArpack{Tkw} <: AbstractIterativeEigenSolver
    "Which eigenvalues are looked for, one of `:LM`, `:SM`, `:LR` and `:SR`"
    which::Symbol

    "Keyword arguments passed to `GenericArpack.symeigs`"
    kwargs::Tkw
end

function EigGenericArpack(; which::Symbol = :LR, kwargs...)
    reserved = (:stats, :ritzvec, :failonmaxiter)
    return EigGenericArpack(checktarget(EigGenericArpack, which), checkreserved(EigGenericArpack, kwargs, reserved))
end

supportedtargets(::Type{<:EigGenericArpack}) = (:LM, :SM, :LR, :SR)
backend(::EigGenericArpack) = :GenericArpack
