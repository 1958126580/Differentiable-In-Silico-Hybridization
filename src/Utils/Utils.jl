# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              Utils.jl                                         ║
# ║                           工具模块入口                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
    Utils

工具模块，提供数据输入输出、数值稳定性、数据验证和可视化功能。

## 子模块
- `DataIO`: 多种基因组数据格式的读写
- `NumericalStability`: log空间计算和数值保护
- `Validation`: 数据完整性验证
- `Visualization`: 双曲嵌入、热图、生长曲线可视化
"""
module Utils

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 子模块包含
# ═══════════════════════════════════════════════════════════════════════════════

include("NumericalStability.jl")
include("Validation.jl")
include("DataIO.jl")
include("Visualization.jl")

# ═══════════════════════════════════════════════════════════════════════════════
# 统一导出
# ═══════════════════════════════════════════════════════════════════════════════

# 从 NumericalStability 导出
export 
    log_sum_exp, log_subtract_exp, safe_log, safe_exp, safe_divide,
    clamp_to_ball, project_to_tangent, numerical_gradient,
    is_numerically_stable, check_nan_inf

# 从 Validation 导出
export
    validate_genotype_matrix, validate_probability, validate_poincare_point,
    validate_population, validate_model_input, ValidationError

# 从 DataIO 导出
export
    load_genotypes, save_genotypes, load_vcf, load_plink,
    load_phenotypes, save_results, export_recommendations

# 从 Visualization 导出
export
    plot_poincare_embedding, plot_compatibility_heatmap, plot_growth_curves,
    plot_epistasis_network, plot_mating_recommendations, create_report

end # module Utils
