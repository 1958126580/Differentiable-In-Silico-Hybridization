# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       ResiliencePredictor.jl                                  ║
# ║                        抗逆性预测模块                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
抗逆性预测模块

预测后代在环境应激下的表现：
- 反应规范（基因型×环境互作）
- 表型可塑性
- 极端环境生存能力
- 表型方差稳定性

对于巴彦淖尔地区的肉羊，抗逆性包括：
- 耐寒（冬季 -30°C）
- 耐热（夏季 +40°C）
- 耐粗饲
- 抗病力
"""

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 环境类型定义
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EnvironmentType

环境类型枚举。
"""
@enum EnvironmentType begin
    ENV_OPTIMAL       # 最优环境
    ENV_COLD_STRESS   # 冷应激
    ENV_HEAT_STRESS   # 热应激
    ENV_FEED_RESTRICT # 限饲
    ENV_DISEASE       # 疾病挑战
end

"""
    EnvironmentProfile

环境条件配置。

# 字段
- `type::EnvironmentType`: 环境类型
- `intensity::Float64`: 应激强度 [0, 1]
- `duration::Float64`: 持续时间（天）
- `temperature::Float64`: 温度（°C）
- `feed_quality::Float64`: 饲料质量 [0, 1]
"""
struct EnvironmentProfile
    type::EnvironmentType
    intensity::Float64
    duration::Float64
    temperature::Float64
    feed_quality::Float64
    
    function EnvironmentProfile(;
        type::EnvironmentType = ENV_OPTIMAL,
        intensity::Float64 = 0.0,
        duration::Float64 = 30.0,
        temperature::Float64 = 20.0,
        feed_quality::Float64 = 1.0
    )
        @assert 0 <= intensity <= 1 "强度必须在 [0, 1] 范围"
        @assert 0 <= feed_quality <= 1 "饲料质量必须在 [0, 1] 范围"
        new(type, intensity, duration, temperature, feed_quality)
    end
end

# 预定义环境
const ENV_BAYANNUR_WINTER = EnvironmentProfile(
    type=ENV_COLD_STRESS, intensity=0.8, temperature=-20.0, feed_quality=0.6
)
const ENV_BAYANNUR_SUMMER = EnvironmentProfile(
    type=ENV_HEAT_STRESS, intensity=0.5, temperature=35.0, feed_quality=0.8
)
const ENV_INTENSIVE = EnvironmentProfile(
    type=ENV_OPTIMAL, intensity=0.0, temperature=20.0, feed_quality=1.0
)

# ═══════════════════════════════════════════════════════════════════════════════
# 反应规范估计
# ═══════════════════════════════════════════════════════════════════════════════

"""
    ReactionNorm

反应规范结构。

反应规范描述基因型在不同环境下的表型表达：
y = a + b × E

其中 a 是截距（平均表型），b 是斜率（环境敏感性）。

# 字段
- `intercept::Float64`: 截距
- `slope::Float64`: 斜率（环境敏感性）
- `residual_var::Float64`: 残差方差
"""
struct ReactionNorm
    intercept::Float64
    slope::Float64
    residual_var::Float64
    
    function ReactionNorm(; intercept::Float64 = 0.0, slope::Float64 = 0.0, residual_var::Float64 = 1.0)
        new(intercept, slope, residual_var)
    end
end

"""
    estimate_reaction_norm(phenotypes::Vector{Float64}, environments::Vector{Float64}) -> ReactionNorm

从多环境表型数据估计反应规范。

# 参数
- `phenotypes`: 不同环境下的表型值
- `environments`: 环境指数（标准化）

# 方法
简单线性回归：y = a + b × E
"""
function estimate_reaction_norm(
    phenotypes::Vector{Float64},
    environments::Vector{Float64}
)
    n = length(phenotypes)
    @assert length(environments) == n
    
    # OLS 回归
    mean_e = mean(environments)
    mean_y = mean(phenotypes)
    
    numerator = sum((environments .- mean_e) .* (phenotypes .- mean_y))
    denominator = sum((environments .- mean_e).^2)
    
    if abs(denominator) < 1e-10
        slope = 0.0
    else
        slope = numerator / denominator
    end
    
    intercept = mean_y - slope * mean_e
    
    # 残差方差
    predicted = intercept .+ slope .* environments
    residuals = phenotypes .- predicted
    residual_var = var(residuals)
    
    return ReactionNorm(intercept=intercept, slope=slope, residual_var=residual_var)
end

"""
    predict_phenotype_in_environment(rn::ReactionNorm, env_index::Float64) -> Tuple{Float64, Float64}

在特定环境下预测表型。

# 返回值
(预期表型, 标准差)
"""
function predict_phenotype_in_environment(rn::ReactionNorm, env_index::Float64)
    expected = rn.intercept + rn.slope * env_index
    std_dev = sqrt(rn.residual_var)
    return (expected, std_dev)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 环境应激模拟
# ═══════════════════════════════════════════════════════════════════════════════

"""
    simulate_environmental_stress(baseline_phenotype::Float64, geno::AbstractVector, env::EnvironmentProfile; ...) -> Float64

模拟环境应激对表型的影响。

# 参数
- `baseline_phenotype`: 基准表型（最优环境）
- `geno`: 基因型
- `env`: 环境配置
- `stress_genes`: 应激响应基因索引

# 返回值
应激环境下的表型值
"""
function simulate_environmental_stress(
    baseline_phenotype::Float64,
    geno::AbstractVector,
    env::EnvironmentProfile;
    stress_genes::Vector{Int} = Int[],
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    # 基于环境类型的基础效应
    env_effect = _calculate_environment_effect(env)
    
    # 遗传抗性（基于特定基因）
    if !isempty(stress_genes)
        valid_indices = filter(i -> i <= length(geno), stress_genes)
        if !isempty(valid_indices)
            resistance_score = mean(Float64.(geno[valid_indices])) / 2.0
        else
            resistance_score = 0.5
        end
    else
        # 使用基因型整体水平估计
        resistance_score = mean(Float64.(filter(g -> g >= 0, geno))) / 2.0
    end
    
    # 应激效应 = 基础效应 × (1 - 抗性)
    stress_reduction = env_effect * (1 - resistance_score)
    
    # 随机噪声
    noise = 0.05 * baseline_phenotype * randn(rng)
    
    stressed_phenotype = baseline_phenotype * (1 - stress_reduction) + noise
    
    return max(stressed_phenotype, 0.0)
end

"""
计算环境基础效应（内部函数）。
"""
function _calculate_environment_effect(env::EnvironmentProfile)
    base_effect = env.intensity * 0.3  # 最多 30% 表型损失
    
    # 温度效应
    if env.type == ENV_COLD_STRESS
        temp_effect = max(0, (0 - env.temperature) / 50.0) * 0.1
    elseif env.type == ENV_HEAT_STRESS
        temp_effect = max(0, (env.temperature - 30) / 20.0) * 0.1
    else
        temp_effect = 0.0
    end
    
    # 饲料效应
    feed_effect = (1 - env.feed_quality) * 0.15
    
    return min(base_effect + temp_effect + feed_effect, 0.5)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 基因型×环境方差估计
# ═══════════════════════════════════════════════════════════════════════════════

"""
    calculate_gxe_variance(phenotypes_matrix::Matrix{Float64}) -> Float64

计算基因型×环境交互方差。

# 参数
- `phenotypes_matrix`: (n_genotypes × n_environments) 表型矩阵

# 返回值
G×E 方差分量
"""
function calculate_gxe_variance(phenotypes_matrix::Matrix{Float64})
    n_geno, n_env = size(phenotypes_matrix)
    
    # 总均值
    grand_mean = mean(phenotypes_matrix)
    
    # 基因型均值
    geno_means = vec(mean(phenotypes_matrix, dims=2))
    
    # 环境均值
    env_means = vec(mean(phenotypes_matrix, dims=1))
    
    # G×E 效应
    gxe_effects = []
    for i in 1:n_geno
        for j in 1:n_env
            gxe = phenotypes_matrix[i, j] - geno_means[i] - env_means[j] + grand_mean
            push!(gxe_effects, gxe)
        end
    end
    
    return var(gxe_effects)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 极端环境生存评估
# ═══════════════════════════════════════════════════════════════════════════════

"""
    assess_extreme_survival(geno::AbstractVector; stress_type::Symbol=:cold) -> Float64

评估极端环境生存概率。

# 参数
- `geno`: 基因型
- `stress_type`: 应激类型 (:cold, :heat, :disease, :famine)

# 返回值
生存概率 [0, 1]
"""
function assess_extreme_survival(
    geno::AbstractVector;
    stress_type::Symbol = :cold,
    survival_genes::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
)
    # 基础生存率
    base_survival = 0.7
    
    # 获取相关基因索引
    relevant_genes = get(survival_genes, stress_type, Int[])
    
    if !isempty(relevant_genes)
        valid_genes = filter(i -> i <= length(geno), relevant_genes)
        if !isempty(valid_genes)
            genetic_contribution = mean(Float64.(geno[valid_genes])) / 2.0
        else
            genetic_contribution = 0.5
        end
    else
        # 默认使用基因型整体水平
        genetic_contribution = mean(Float64.(filter(g -> g >= 0, geno))) / 2.0
    end
    
    # 生存概率
    survival_prob = base_survival + 0.25 * genetic_contribution
    
    return clamp(survival_prob, 0.0, 0.99)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 综合抗逆性评分
# ═══════════════════════════════════════════════════════════════════════════════

"""
    predict_resilience(geno::AbstractVector, base_phenotypes::Dict{String, Float64}; environments::Vector{EnvironmentProfile}) -> ResilienceScore

预测综合抗逆性评分。

# 参数
- `geno`: 基因型
- `base_phenotypes`: 基准表型字典
- `environments`: 测试环境列表

# 评估维度
1. 环境敏感性（反应规范斜率）
2. 表型可塑性
3. 应激恢复能力
4. 极端生存概率
5. 表型方差稳定性
"""
function predict_resilience(
    geno::AbstractVector,
    base_phenotypes::Dict{String, Float64};
    environments::Vector{EnvironmentProfile} = [ENV_INTENSIVE, ENV_BAYANNUR_WINTER, ENV_BAYANNUR_SUMMER],
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    # 主表型（体重）
    base_weight = get(base_phenotypes, "weight", 50.0)
    
    # 1. 在不同环境下模拟表型
    env_phenotypes = Float64[]
    env_indices = Float64[]
    
    for env in environments
        stressed_pheno = simulate_environmental_stress(base_weight, geno, env; rng=rng)
        push!(env_phenotypes, stressed_pheno)
        push!(env_indices, env.intensity)
    end
    
    # 2. 估计反应规范
    rn = estimate_reaction_norm(env_phenotypes, env_indices)
    environmental_sensitivity = abs(rn.slope) / base_weight  # 归一化
    
    # 3. 表型可塑性（响应范围）
    plasticity = (maximum(env_phenotypes) - minimum(env_phenotypes)) / base_weight
    
    # 4. 应激恢复（假设从最差到基准的恢复能力）
    worst_pheno = minimum(env_phenotypes)
    stress_recovery = 1 - (base_weight - worst_pheno) / base_weight
    
    # 5. 极端生存
    extreme_cold = assess_extreme_survival(geno; stress_type=:cold)
    extreme_heat = assess_extreme_survival(geno; stress_type=:heat)
    extreme_survival = (extreme_cold + extreme_heat) / 2
    
    # 6. 方差稳定性
    variance_stability = 1 - std(env_phenotypes) / mean(env_phenotypes)
    
    return ResilienceScore(
        environmental_sensitivity = environmental_sensitivity,
        phenotypic_plasticity = clamp(plasticity, 0.0, 1.0),
        stress_recovery = clamp(stress_recovery, 0.0, 1.0),
        extreme_survival = extreme_survival,
        variance_stability = clamp(variance_stability, 0.0, 1.0)
    )
end
