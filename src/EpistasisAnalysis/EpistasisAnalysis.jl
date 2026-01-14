# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       EpistasisAnalysis.jl                                    ║
# ║                    上位性分析与机制解析模块入口                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
    EpistasisAnalysis

模块二：机制解析——核-质协同与稀有变异"特洛伊木马"

## 核心功能
1. 双塔神经网络 (DualTowerNetwork)
2. Hessian 矩阵自动微分分析 (HessianAnalysis)
3. 核-质协同分析 (NuclearMitoInteraction)
4. 稀有变异检测 (RareVariantDetection)
5. 上位性互作检测 (EpistasisDetection)

## 科学创新
利用自动微分计算 Hessian 矩阵，专门捕捉"父本特有稀有变异 × 母本线粒体背景"
的高强度互作位点，揭示引进种公羊的核基因变异能与本地母羊线粒体"完美适配"的机制。

## 技术特点
- 完全可微的神经网络设计，支持端到端训练
- Hessian 矩阵稀疏计算优化
- GPU 加速支持（通过 Flux/Lux）
"""
module EpistasisAnalysis

using LinearAlgebra
using Statistics
using Random

# 父模块依赖
using ..Constants
using ..Types

# ═══════════════════════════════════════════════════════════════════════════════
# 子模块包含
# ═══════════════════════════════════════════════════════════════════════════════

include("DualTowerNetwork.jl")
include("HessianAnalysis.jl")
include("NuclearMitoInteraction.jl")
include("RareVariantDetection.jl")
include("EpistasisDetection.jl")

# ═══════════════════════════════════════════════════════════════════════════════
# 统一导出
# ═══════════════════════════════════════════════════════════════════════════════

# 从 DualTowerNetwork 导出
export
    build_dual_tower_network, create_sire_tower, create_dam_tower,
    create_mito_encoder, create_interaction_layer,
    forward_pass, predict_phenotype, train_model!

# 从 HessianAnalysis 导出
export
    compute_hessian_matrix, compute_interaction_hessian,
    sparse_hessian, hessian_eigenanalysis,
    identify_significant_interactions

# 从 NuclearMitoInteraction 导出
export
    analyze_nuclear_mito_epistasis, classify_mito_haplogroup,
    identify_nemp_genes, analyze_oxphos_interaction,
    predict_atp_efficiency

# 从 RareVariantDetection 导出
export
    detect_rare_variants, classify_breed_specific_variants,
    annotate_variant_function, assess_trojan_horse_effect,
    filter_rare_variants

# 从 EpistasisDetection 导出  
export
    detect_epistasis_genome_wide, screen_pairwise_interactions,
    identify_interaction_modules, visualize_epistasis_network,
    calculate_epistasis_statistics

end # module EpistasisAnalysis
