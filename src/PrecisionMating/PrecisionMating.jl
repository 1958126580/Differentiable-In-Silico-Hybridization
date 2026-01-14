# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         PrecisionMating.jl                                    ║
# ║                      精准选配与应用落地模块入口                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
    PrecisionMating

模块三：应用落地——从"群体杂交"到"个体精准设计"

## 核心功能
1. 虚拟杂交引擎 (VirtualCrossEngine)
2. Neural ODE 生长预测 (GrowthPrediction)
3. 抗逆性评估 (ResiliencePredictor)
4. 特殊配合力计算 (SpecificCombiningAbility)
5. 选配推荐算法 (MatingRecommendation)

## 产业价值
为每一只基础母羊推荐 SCA 最高且核-质兼容性最好的公羊：
- 输入：母羊基因型 + 线粒体单倍型
- 输出：Top3 推荐公羊 + 预期后代表现

## 技术亮点
- Neural ODE 动态预测生长曲线和抗逆方差
- 综合考虑遗传距离、拓扑兼容性、核-质互作
- 风险预警机制避免杂交衰退
"""
module PrecisionMating

using LinearAlgebra
using Statistics
using Random

# 父模块依赖
using ..Constants
using ..Types

# ═══════════════════════════════════════════════════════════════════════════════
# 子模块包含
# ═══════════════════════════════════════════════════════════════════════════════

include("VirtualCrossEngine.jl")
include("GrowthPrediction.jl")
include("ResiliencePredictor.jl")
include("SpecificCombiningAbility.jl")
include("MatingRecommendation.jl")

# ═══════════════════════════════════════════════════════════════════════════════
# 统一导出
# ═══════════════════════════════════════════════════════════════════════════════

# 从 VirtualCrossEngine 导出
export
    simulate_mating, create_virtual_offspring,
    exhaustive_cross_simulation, sample_cross_simulation,
    mendel_segregation, recombination_simulation

# 从 GrowthPrediction 导出
export
    build_growth_ode, predict_growth_curve,
    train_growth_model!, NeuralODEGrowthModel,
    gompertz_growth, logistic_growth

# 从 ResiliencePredictor 导出
export
    predict_resilience, estimate_reaction_norm,
    simulate_environmental_stress, calculate_gxe_variance,
    assess_extreme_survival

# 从 SpecificCombiningAbility 导出
export
    calculate_sca, calculate_gca,
    estimate_combining_abilities, diallel_analysis,
    predict_hybrid_performance

# 从 MatingRecommendation 导出
export
    recommend_sire, generate_recommendations,
    optimize_population_mating, MatingOptimizer,
    generate_mating_report

end # module PrecisionMating
