```@meta
CurrentModule = EigenvalueSolvers
```

# API Reference

## Exported

```@docs
EigenvalueSolvers
gev
geteigenvector
getsolver
supportedtargets
```

## Not exported

These have to be qualified with `EigenvalueSolvers.`. Except for [`TARGETS`](@ref), they are
not part of the public interface, but a new solver builds on them.

```@docs
TARGETS
EigenvalueSolvers.eigsolve
EigenvalueSolvers.geneigsolve
EigenvalueSolvers.checktarget
EigenvalueSolvers.sortselect
EigenvalueSolvers.ordering
EigenvalueSolvers.backend
EigenvalueSolvers.matrixrequired
```

## Index

```@index
```
