using Documenter
using DifferentiableHybridization

DocMeta.setdocmeta!(DifferentiableHybridization, :DocTestSetup, :(using DifferentiableHybridization); recursive=true)

makedocs(;
    modules=[DifferentiableHybridization],
    authors="精准肉羊育种研究团队",
    repo="https://github.com/your-repo/DifferentiableHybridization.jl/blob/{commit}{path}#{line}",
    sitename="DifferentiableHybridization.jl",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://your-repo.github.io/DifferentiableHybridization.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "首页" => "index.md",
        "快速入门" => "quickstart.md",
        "模块指南" => [
            "双曲嵌入" => "modules/hyperbolic.md",
            "上位性分析" => "modules/epistasis.md",
            "精准选配" => "modules/mating.md",
        ],
        "API 参考" => "api.md",
    ],
)

deploydocs(;
    repo="github.com/your-repo/DifferentiableHybridization.jl",
    devbranch="main",
)
