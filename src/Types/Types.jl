# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              Types.jl                                         ║
# ║                         核心类型系统入口模块                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
    Types

核心类型系统模块，定义系统中使用的所有数据结构。

## 子模块
- `GenomicTypes`: 基因组数据类型（等位基因、基因型、单倍型等）
- `NetworkTypes`: 网络结构类型（基因调控网络、互作网络等）
- `HyperbolicTypes`: 双曲几何类型（庞加莱球点、切向量等）
- `ModelTypes`: 模型相关类型（神经网络模型、ODE模型等）
- `ResultTypes`: 结果输出类型（分析结果、推荐结果等）

## 设计原则
1. **不可变性优先**: 大多数类型为不可变结构，保证线程安全
2. **参数化类型**: 使用泛型支持不同数值精度
3. **层次化继承**: 通过抽象类型建立类型层次
4. **完整验证**: 构造函数包含数据有效性验证
"""
module Types

# ═══════════════════════════════════════════════════════════════════════════════
# 依赖导入
# ═══════════════════════════════════════════════════════════════════════════════
using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 子模块包含
# ═══════════════════════════════════════════════════════════════════════════════

include("GenomicTypes.jl")
include("NetworkTypes.jl")
include("HyperbolicTypes.jl")
include("ModelTypes.jl")
include("ResultTypes.jl")

# ═══════════════════════════════════════════════════════════════════════════════
# 统一导出
# ═══════════════════════════════════════════════════════════════════════════════

# 从 GenomicTypes 导出
export 
    # 抽象类型
    AbstractAllele, AbstractGenotype, AbstractHaplotype, AbstractGenome,
    AbstractIndividual, AbstractPopulation,
    # 具体类型
    Allele, BiAllelicGenotype, MultiAllelicGenotype, SNPGenotype,
    Haplotype, DiploidGenome, MitochondrialGenome,
    Individual, SheepIndividual, Population, SheepPopulation,
    # 工具函数
    is_homozygous, is_heterozygous, genotype_to_dosage, minor_allele_frequency,
    n_individuals, n_markers, get_genotype_matrix

# 从 NetworkTypes 导出
export
    AbstractNetwork, AbstractNode, AbstractEdge,
    GeneNode, RegulatoryEdge, GeneRegulatoryNetwork,
    InteractionNode, EpistaticEdge, EpistasisNetwork,
    network_adjacency_matrix, get_node_degrees, get_hub_genes

# 从 HyperbolicTypes 导出
export
    AbstractHyperbolicPoint, AbstractHyperbolicManifold,
    PoincarePoint, PoincareBall, LorentzPoint, HyperbolicEmbedding,
    TangentVector, GeodesicPath,
    get_curvature, get_dimension, point_norm, is_valid_point

# 从 ModelTypes 导出
export
    AbstractModel, AbstractNeuralModel, AbstractODEModel,
    DualTowerConfig, DualTowerModel, NeuralODEConfig, GrowthODEModel,
    EmbeddingModel, HyperbolicEmbeddingModel,
    ModelState, TrainingConfig, OptimizerConfig

# 从 ResultTypes 导出
export
    AbstractResult,
    EmbeddingResult, CompatibilityResult, DistanceMatrix,
    EpistasisResult, InteractionSite, HessianAnalysisResult,
    GrowthPrediction, GrowthCurve, ResilienceScore,
    MatingRecommendation, SCAScore, PipelineResult

end # module Types
