# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                    DifferentiableHybridization.jl                             ║
# ║           可微虚拟杂交网络系统 - 主入口模块                                      ║
# ║                                                                               ║
# ║  基于双曲流形嵌入与可微虚拟杂交网络的肉羊跨品种上位性互作解析及精准选配研究          ║
# ║  Deciphering Cross-Breed Epistasis via Hyperbolic Manifold Embedding          ║
# ║  and Differentiable In Silico Hybridization: Towards Precision Mating         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

module DifferentiableHybridization

# ═══════════════════════════════════════════════════════════════════════════════
# 标准库导入
# ═══════════════════════════════════════════════════════════════════════════════
using LinearAlgebra          # 线性代数基础运算
using Statistics             # 统计计算
using Random                 # 随机数生成
using SparseArrays           # 稀疏矩阵支持

# ═══════════════════════════════════════════════════════════════════════════════
# 核心依赖包导入
# ═══════════════════════════════════════════════════════════════════════════════
using Reexport              # 模块重导出

# ═══════════════════════════════════════════════════════════════════════════════
# 内部模块包含与导出
# ═══════════════════════════════════════════════════════════════════════════════

# --- 常量定义 ---
include("Constants.jl")
@reexport using .Constants

# --- 核心类型系统 ---
include("Types/Types.jl")
@reexport using .Types

# --- 工具模块 ---
include("Utils/Utils.jl")
@reexport using .Utils

# --- 模块一：双曲嵌入与几何重构 ---
include("HyperbolicEmbedding/HyperbolicEmbedding.jl")
@reexport using .HyperbolicEmbedding

# --- 模块二：上位性分析与机制解析 ---
include("EpistasisAnalysis/EpistasisAnalysis.jl")
@reexport using .EpistasisAnalysis

# --- 模块三：精准选配与应用落地 ---
include("PrecisionMating/PrecisionMating.jl")
@reexport using .PrecisionMating

# ═══════════════════════════════════════════════════════════════════════════════
# 版本信息
# ═══════════════════════════════════════════════════════════════════════════════

"""
    VERSION_INFO

系统版本信息字典，包含版本号、发布日期、作者等元数据。
"""
const VERSION_INFO = Dict{Symbol, Any}(
    :version => v"1.0.0",
    :release_date => "2026-01-15",
    :julia_version => v"1.12.4",
    :authors => ["精准肉羊育种研究团队"],
    :description => "基于双曲流形嵌入与可微虚拟杂交网络的肉羊跨品种上位性互作解析及精准选配系统",
    :modules => [:HyperbolicEmbedding, :EpistasisAnalysis, :PrecisionMating]
)

"""
    version()

返回系统版本字符串。

# 返回值
- `String`: 版本号字符串

# 示例
```julia
julia> DifferentiableHybridization.version()
"1.0.0"
```
"""
version() = string(VERSION_INFO[:version])

"""
    system_info()

打印系统完整信息，包括版本、模块列表、Julia版本等。

# 示例
```julia
julia> DifferentiableHybridization.system_info()
```
"""
function system_info()
    println("╔══════════════════════════════════════════════════════════════════════════╗")
    println("║             DifferentiableHybridization.jl - 可微虚拟杂交网络系统           ║")
    println("╠══════════════════════════════════════════════════════════════════════════╣")
    println("║  版本号: $(VERSION_INFO[:version])")
    println("║  发布日期: $(VERSION_INFO[:release_date])")
    println("║  Julia版本: $(VERSION_INFO[:julia_version])")
    println("║  ")
    println("║  核心模块:")
    println("║    ├─ HyperbolicEmbedding   (双曲流形嵌入)")
    println("║    ├─ EpistasisAnalysis     (上位性互作分析)")
    println("║    └─ PrecisionMating       (精准选配系统)")
    println("║  ")
    println("║  $(VERSION_INFO[:description])")
    println("╚══════════════════════════════════════════════════════════════════════════╝")
end

# ═══════════════════════════════════════════════════════════════════════════════
# 便捷工作流函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
    run_full_pipeline(sire_genotypes, dam_genotypes, dam_mitogenomes; kwargs...)

运行完整的精准选配分析流程。

# 参数
- `sire_genotypes::Matrix{Float64}`: 父本基因型矩阵 (n_sires × n_markers)
- `dam_genotypes::Matrix{Float64}`: 母本基因型矩阵 (n_dams × n_markers)
- `dam_mitogenomes::Matrix{Float64}`: 母本线粒体基因组编码 (n_dams × n_mito_features)

# 关键字参数
- `embedding_dim::Int=32`: 双曲嵌入维度
- `curvature::Float64=-1.0`: 双曲空间曲率
- `n_epochs::Int=100`: 训练轮数
- `top_k::Int=3`: 每只母羊推荐的最优公羊数量
- `verbose::Bool=true`: 是否打印详细信息

# 返回值
- `PipelineResult`: 包含嵌入、互作分析和选配推荐的完整结果

# 示例
```julia
# 加载数据
sires = load_genotypes("sires.vcf")
dams = load_genotypes("dams.vcf")
mito = load_mitogenome("dams_mito.fasta")

# 运行完整流程
result = run_full_pipeline(sires, dams, mito; 
    embedding_dim=64, 
    top_k=5,
    verbose=true
)

# 获取推荐结果
recommendations = result.recommendations
```
"""
function run_full_pipeline(
    sire_genotypes::Matrix{Float64},
    dam_genotypes::Matrix{Float64},
    dam_mitogenomes::Matrix{Float64};
    sire_ids::Vector{String} = String[],
    dam_ids::Vector{String} = String[],
    embedding_dim::Int = 32,
    curvature::Float64 = 1.0,
    n_epochs::Int = 100,
    top_k::Int = 3,
    verbose::Bool = true
)
    n_sires = size(sire_genotypes, 1)
    n_dams = size(dam_genotypes, 1)
    
    if isempty(sire_ids)
        sire_ids = ["S$i" for i in 1:n_sires]
    end
    if isempty(dam_ids)
        dam_ids = ["D$j" for j in 1:n_dams]
    end
    
    verbose && println("═══ 开始精准选配分析流程 ═══")
    verbose && println("  父本数: $n_sires, 母本数: $n_dams")
    
    # 步骤1：双曲嵌入
    verbose && println("\n[1/4] 构建双曲空间基因组兼容性地图...")
    sire_embeddings = embed_to_poincare_ball(sire_genotypes; dim=embedding_dim, curvature=curvature)
    dam_embeddings = embed_to_poincare_ball(dam_genotypes; dim=embedding_dim, curvature=curvature)
    
    # 步骤2：计算双曲兼容距离
    verbose && println("[2/4] 计算双曲兼容距离矩阵...")
    compatibility_result = compute_compatibility_matrix(
        Matrix{Int8}(round.(sire_genotypes)),
        Matrix{Int8}(round.(dam_genotypes)),
        sire_embeddings,
        dam_embeddings;
        sire_ids=sire_ids,
        dam_ids=dam_ids,
        verbose=verbose
    )
    
    # 步骤3：上位性互作分析（使用双塔网络）
    verbose && println("[3/4] 分析核-质协同上位性互作...")
    config = DualTowerConfig(
        sire_input_dim = size(sire_genotypes, 2),
        dam_input_dim = size(dam_genotypes, 2),
        mito_input_dim = size(dam_mitogenomes, 2)
    )
    
    network = build_dual_tower_network(config)
    
    # 步骤4：生成选配推荐
    verbose && println("[4/4] 生成个体精准选配推荐...")
    optimizer = MatingOptimizer()
    recommendations = generate_recommendations(
        Matrix{Int8}(round.(sire_genotypes)),
        Matrix{Int8}(round.(dam_genotypes)),
        dam_mitogenomes;
        sire_ids=sire_ids,
        dam_ids=dam_ids,
        compatibility_matrix=compatibility_result.compatibility_scores,
        optimizer=optimizer,
        top_k=top_k,
        verbose=verbose
    )
    
    verbose && println("\n═══ 分析完成 ═══")
    
    return PipelineResult(
        sire_embeddings = sire_embeddings,
        dam_embeddings = dam_embeddings,
        compatibility_result = compatibility_result,
        recommendations = recommendations,
        metadata = Dict{Symbol, Any}(
            :n_sires => n_sires,
            :n_dams => n_dams,
            :embedding_dim => embedding_dim,
            :curvature => curvature,
            :top_k => top_k
        )
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# 模块初始化
# ═══════════════════════════════════════════════════════════════════════════════

function __init__()
    # 设置默认随机种子以保证可重复性
    Random.seed!(42)
    
    # 检查BLAS线程数
    n_threads = Threads.nthreads()
    if n_threads > 1
        LinearAlgebra.BLAS.set_num_threads(n_threads)
    end
end

end # module DifferentiableHybridization
