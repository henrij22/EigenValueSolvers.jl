# Changelog

## Unreleased

## v1.0.0

First release registered in the General registry.

### Breaking

- The package was renamed from `EigenValueSolvers` to `EigenvalueSolvers` ("eigenvalue" is
  one word). Replace `using EigenValueSolvers` with `using EigenvalueSolvers`; the UUID is
  unchanged, the package extensions are renamed accordingly.
- Solver calls `l(J, nev)` and `gev(l, A, B, nev)` no longer accept keyword arguments. They
  were silently ignored by every solver, so a misspelled or misplaced option went unnoticed;
  passing one now throws a `MethodError`. Set options in the solver constructor instead. The
  extension points `eigsolve`/`geneigsolve` lost their keyword arguments as well.

### Added

- `EigKrylovKit` forwards additional keyword arguments to `KrylovKit.eigsolve` and
  `KrylovKit.geneigsolve` (e.g. `orth`, `eager`), like the other iterative solvers already do.
  `krylovdim` and `verbosity` are rejected, use `dim` and `verbose`.

## v0.2.1

### Fixed

- `EigArpack` returned wrong eigenvalues for `:LI`/`:SI` of real nonsymmetric problems (ARPACK
  sorts by `|imag|`) and for `gev` with a shift (`Arpack.eigs(A, B; sigma)` swaps `:LM`/`:SM`).
- `EigArpack(which = :SR)` kept `:LR` as its target. `sigma` and `which` are now also keywords.
- `gev` with an indefinite `B` (buckling) is solved as B⁻¹A, since ARPACK needs a positive
  definite `B`; this also computes `:LI`/`:SI` for a symmetric `A` instead of rejecting them.

### Changed

- `EigArpack`, `EigArnoldiMethod` and `EigGenericArpack` throw for forwarded keywords the package
  sets itself (`nev`, `v1`, `stats`, `failonmaxiter`, ...). `EigArpack` also throws for complex
  shifts on real problems, for `:LI`/`:SI` with `2nev > n - 2` and for a singular `B` without shift.
- A non-matrix operator passed to a matrix-based solver throws an `ArgumentError` that names the
  solver and the matrix-free alternatives.

## v0.2.0

### Breaking

- `DefaultEig` was renamed to `EigDefault`, so that every solver in the package shares the
  `Eig*` prefix. There is no deprecated alias; rename the uses.
- `Arpack.jl`, `ArnoldiMethod.jl` and `KrylovKit.jl` moved to *weak* dependencies. The solver
  types are still exported from the package itself, but `EigArpack`, `EigArnoldiMethod` and
  `EigKrylovKit` now require the corresponding package to be loaded. Using one without its
  backend raises an error naming the missing package.
- `LinearMaps.jl` and `Parameters.jl` are no longer dependencies. `ArgCheck.jl` and
  `LinearAlgebra` are the only remaining ones.
- `which` is now a `Symbol` out of `:LM`, `:SM`, `:LR`, `:SR`, `:LI`, `:SI` for *every*
  solver, and it determines both the selected part of the spectrum and the order of the
  result. In particular:
  - `EigDefault` took a sorting function before and always returned the eigenvalues in
    ascending order; `EigDefault(:SR)` reproduces the old behaviour.
  - `EigArnoldiMethod` took an `ArnoldiMethod.Target` before; pass the matching symbol
    instead.
  - The separate `by` field of `EigArpack` and `EigArnoldiMethod` is gone.
- All solvers now return *at most* `nev` eigenpairs, and `gev` returns the same four
  elements as a solver call (`values`, `vectors`, `converged`, `numops`) instead of only
  two.
- With a shift `sigma`, `EigArpack` and `EigArnoldiMethod` now compute the eigenvalues
  *closest to* `sigma`, and `which` only orders the result. Previously `which` was passed on
  to the shift-inverted problem, where it selected an unrelated part of the spectrum.
- `converged` is now `true` only if at least `nev` eigenpairs converged. `EigDefault` and
  `EigArpack` previously returned `true` unconditionally.

### Fixed

- `EigKrylovKit()` threw an `UndefVarError` because `KrylovDefaults` was never imported.
- The `x₀` field of `EigArnoldiMethod` was ignored and is now used as the starting vector.
- `numops` is now the number of operator applications reported by the backend instead of a
  hard-coded `1`.

### Added

- `EigLOBPCG`, backed by `IterativeSolvers.lobpcg`. LOBPCG reaches the smallest eigenvalues
  of a large sparse symmetric problem without factorizing anything, and takes a
  preconditioner, which makes it the option of choice once shift-invert runs out of memory.
- `EigGenericArpack`, backed by `GenericArpack.jl`: ARPACK without the compiled dependency,
  and usable in `Float32`, `BigFloat` or any other `AbstractFloat`.
- `supportedtargets(solver)` reports which of `TARGETS` a solver can honour. The two new
  solvers are symmetric-only and reject the targets they cannot express instead of
  answering with the wrong part of the spectrum.
- `EigArnoldiMethod` gained a `factorize` field (default `lu`) so the shift-invert
  factorization can be swapped for Pardiso, MUMPS, HSL, `cholesky` or anything else
  supporting `ldiv!`. See the documentation for which package suits which situation.
- Loading `GenericSchur.jl` makes `EigDefault` work on non-BLAS element types such as
  `BigFloat`. This needs no extension, it follows from `EigDefault` calling
  `LinearAlgebra.eigen`.
- Documentation at <https://henrij22.github.io/EigenvalueSolvers.jl>.
- `gev` support for `EigKrylovKit` via `KrylovKit.geneigsolve`, along with the new
  `isposdef` field.
- `geteigenvector`, `getsolver` and `gev` are now exported.
