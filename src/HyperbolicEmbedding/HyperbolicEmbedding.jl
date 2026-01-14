# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      HyperbolicEmbedding.jl                                   ║
# ║                    双曲嵌入与几何重构模块入口                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
    HyperbolicEmbedding

模块一：几何重构——双曲空间下的"基因组兼容性地图"

## 核心功能
1. 庞加莱球模型实现 (PoincareBall)
2. 双曲距离度量 (HyperbolicMetrics)
3. 基因组网络嵌入 (NetworkEmbedding)
4. 双曲兼容距离 (CompatibilityDistance)
5. 多组学数据集成 (MultiOmicsIntegration)

## 科学创新
定义"双曲兼容距离"指标，证明相比传统距离，该指标能精准识别
"遗传距离远但网络拓扑兼容"的最佳杂交组合，规避杂交衰退。

## 数学背景
双曲空间具有指数增长的体积，天然适合编码层次结构和树状图。
庞加莱球模型 B^n = {x ∈ R^n : ||x|| < 1} 提供了便于计算的双曲空间表示。
"""
module HyperbolicEmbedding

using LinearAlgebra
using Statistics
using Random

# 父模块依赖
using ..Constants
using ..Types

# ═══════════════════════════════════════════════════════════════════════════════
# 子模块包含
# ═══════════════════════════════════════════════════════════════════════════════

include("PoincareBall.jl")
include("HyperbolicMetrics.jl")
include("NetworkEmbedding.jl")
include("CompatibilityDistance.jl")
include("MultiOmicsIntegration.jl")

# ═══════════════════════════════════════════════════════════════════════════════
# 统一导出
# ═══════════════════════════════════════════════════════════════════════════════

# 从 PoincareBall 导出
export
    # 基本运算
    mobius_add, mobius_scalar_mul, mobius_gyration,
    # 映射
    exp_map, log_map, exp_map_zero, log_map_zero,
    # 并行传输
    parallel_transport,
    # 黎曼几何
    conformal_factor, riemannian_gradient,
    # 工具函数
    random_poincare_point, project_to_ball

# 从 HyperbolicMetrics 导出
export
    poincare_distance, poincare_distance_matrix,
    hyperbolic_midpoint, hyperbolic_centroid,
    hyperbolic_variance, geodesic_interpolation

# 从 NetworkEmbedding 导出
export
    embed_to_poincare_ball, EmbeddingOptimizer,
    train_embedding!, compute_distortion, compute_map_score,
    riemannian_sgd_step!

# 从 CompatibilityDistance 导出
export
    compute_compatibility_distance, compute_compatibility_matrix,
    genetic_distance, topology_distance, functional_distance,
    find_optimal_pairs

# 从 MultiOmicsIntegration 导出
export
    integrate_multi_omics, normalize_omics_data,
    construct_gene_network, extract_network_features

end # module HyperbolicEmbedding
