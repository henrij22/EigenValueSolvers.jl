using Documenter, DocumenterCodeBlocks, EigenvalueSolvers

# Load the weak dependencies so that the package extensions are available
using ArnoldiMethod, Arpack, GenericArpack, IterativeSolvers, KrylovKit

const liveserver = "liveserver" in ARGS

if liveserver
    using Revise
    Revise.revise()
end

DocMeta.setdocmeta!(
    EigenvalueSolvers, :DocTestSetup, :(using EigenvalueSolvers, LinearAlgebra); recursive = true
)

makedocs(;
    format = Documenter.HTML(;
        canonical = "https://henrij22.github.io/EigenvalueSolvers.jl/stable",
        collapselevel = 1,
    ),
    repo = Documenter.Remotes.GitHub("henrij22", "EigenvalueSolvers.jl"),
    plugins = [CodeBlocks()],
    modules = [EigenvalueSolvers],
    sitename = "EigenvalueSolvers.jl",
    checkdocs = :exports,
    pages = [
        "Home" => "index.md",
        "Solvers" => "solvers.md",
        "API Reference" => "api_reference.md",
    ],
)

if !liveserver
    deploydocs(;
        repo = "github.com/henrij22/EigenvalueSolvers.jl.git",
        push_preview = true,
        versions = [
            "stable" => "v^",
            "dev" => "dev",
        ],
    )
end
