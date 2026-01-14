# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                            ResultTypes.jl                                     ║
# ║                        结果输出类型定义                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
结果类型模块

定义各分析模块输出的结果数据结构，包括：
- 嵌入结果
- 兼容性分析结果
- 上位性分析结果
- 生长预测结果
- 选配推荐结果
- 完整流程结果

所有结果类型都设计为不可变结构，便于序列化和共享。
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 抽象基类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    AbstractResult

结果抽象基类型。
"""
abstract type AbstractResult end

# ═══════════════════════════════════════════════════════════════════════════════
# 嵌入结果类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EmbeddingResult

双曲嵌入分析结果。

# 字段
- `sire_embeddings::Matrix{Float64}`: 父本群嵌入矩阵 (n_sires × dim)
- `dam_embeddings::Matrix{Float64}`: 母本群嵌入矩阵 (n_dams × dim)
- `sire_ids::Vector{String}`: 父本个体ID
- `dam_ids::Vector{String}`: 母本个体ID
- `dimension::Int`: 嵌入维度
- `curvature::Float64`: 双曲空间曲率
- `training_loss::Vector{Float64}`: 训练损失历史
- `distortion_score::Float64`: 嵌入失真度
- `mean_average_precision::Float64`: MAP 评分

# 示例
```julia
result = EmbeddingResult(
    sire_embeddings = sire_emb,
    dam_embeddings = dam_emb,
    sire_ids = sire_ids,
    dam_ids = dam_ids
)

# 获取失真度
result.distortion_score
```
"""
struct EmbeddingResult <: AbstractResult
    sire_embeddings::Matrix{Float64}
    dam_embeddings::Matrix{Float64}
    sire_ids::Vector{String}
    dam_ids::Vector{String}
    dimension::Int
    curvature::Float64
    training_loss::Vector{Float64}
    distortion_score::Float64
    mean_average_precision::Float64
    
    function EmbeddingResult(;
        sire_embeddings::Matrix{Float64},
        dam_embeddings::Matrix{Float64},
        sire_ids::Vector{String},
        dam_ids::Vector{String},
        curvature::Float64 = -1.0,
        training_loss::Vector{Float64} = Float64[],
        distortion_score::Float64 = 0.0,
        mean_average_precision::Float64 = 0.0
    )
        @assert size(sire_embeddings, 1) == length(sire_ids) "父本嵌入行数必须等于ID数量"
        @assert size(dam_embeddings, 1) == length(dam_ids) "母本嵌入行数必须等于ID数量"
        @assert size(sire_embeddings, 2) == size(dam_embeddings, 2) "嵌入维度必须一致"
        
        dim = size(sire_embeddings, 2)
        new(sire_embeddings, dam_embeddings, sire_ids, dam_ids, dim, curvature,
            training_loss, distortion_score, mean_average_precision)
    end
end

n_sires(r::EmbeddingResult) = length(r.sire_ids)
n_dams(r::EmbeddingResult) = length(r.dam_ids)

"""
    DistanceMatrix

距离矩阵结果。

# 字段
- `distances::Matrix{Float64}`: 距离矩阵 (n_sires × n_dams)
- `sire_ids::Vector{String}`: 父本ID（行）
- `dam_ids::Vector{String}`: 母本ID（列）
- `distance_type::Symbol`: 距离类型 (:euclidean, :hyperbolic, :compatibility)
- `statistics::Dict{Symbol, Float64}`: 统计信息（均值、标准差、最大最小值）
"""
struct DistanceMatrix <: AbstractResult
    distances::Matrix{Float64}
    sire_ids::Vector{String}
    dam_ids::Vector{String}
    distance_type::Symbol
    statistics::Dict{Symbol, Float64}
    
    function DistanceMatrix(
        distances::Matrix{Float64},
        sire_ids::Vector{String},
        dam_ids::Vector{String};
        distance_type::Symbol = :hyperbolic
    )
        @assert size(distances) == (length(sire_ids), length(dam_ids)) "距离矩阵维度不匹配"
        
        stats = Dict{Symbol, Float64}(
            :mean => mean(distances),
            :std => std(distances),
            :min => minimum(distances),
            :max => maximum(distances),
            :median => median(vec(distances))
        )
        
        new(distances, sire_ids, dam_ids, distance_type, stats)
    end
end

Base.getindex(dm::DistanceMatrix, i::Int, j::Int) = dm.distances[i, j]
Base.size(dm::DistanceMatrix) = size(dm.distances)

"""
    CompatibilityResult

双曲兼容性分析结果。

# 字段
- `compatibility_scores::Matrix{Float64}`: 兼容性评分矩阵 (n_sires × n_dams)
- `genetic_distance::DistanceMatrix`: 遗传距离分量
- `topology_distance::DistanceMatrix`: 拓扑距离分量
- `functional_distance::DistanceMatrix`: 功能距离分量
- `weights::NamedTuple`: 各分量权重
- `sire_ids::Vector{String}`: 父本ID
- `dam_ids::Vector{String}`: 母本ID
- `optimal_pairs::Vector{Tuple{String, String, Float64}}`: 最优配对列表

# 兼容性计算
d_compat = α·d_genetic + β·d_topology + γ·d_functional

高兼容性（低距离）表示遗传距离远但网络拓扑兼容的最佳杂交组合。
"""
struct CompatibilityResult <: AbstractResult
    compatibility_scores::Matrix{Float64}
    genetic_distance::DistanceMatrix
    topology_distance::DistanceMatrix
    functional_distance::DistanceMatrix
    weights::NamedTuple{(:α, :β, :γ), Tuple{Float64, Float64, Float64}}
    sire_ids::Vector{String}
    dam_ids::Vector{String}
    optimal_pairs::Vector{Tuple{String, String, Float64}}
    
    function CompatibilityResult(;
        compatibility_scores::Matrix{Float64},
        genetic_distance::DistanceMatrix,
        topology_distance::DistanceMatrix,
        functional_distance::DistanceMatrix,
        weights::NamedTuple{(:α, :β, :γ), Tuple{Float64, Float64, Float64}} = (α=0.3, β=0.4, γ=0.3),
        sire_ids::Vector{String},
        dam_ids::Vector{String},
        top_k::Int = 10
    )
        # 计算最优配对
        n_sires, n_dams = size(compatibility_scores)
        pairs = Tuple{String, String, Float64}[]
        
        for i in 1:n_sires, j in 1:n_dams
            push!(pairs, (sire_ids[i], dam_ids[j], compatibility_scores[i, j]))
        end
        
        # 按兼容性分数排序（低距离=高兼容性）
        sort!(pairs, by=x->x[3])
        optimal_pairs = pairs[1:min(top_k, length(pairs))]
        
        new(compatibility_scores, genetic_distance, topology_distance,
            functional_distance, weights, sire_ids, dam_ids, optimal_pairs)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 上位性分析结果类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    InteractionSite

单个上位性互作位点对。

# 字段
- `sire_locus::String`: 父本位点ID
- `dam_locus::String`: 母本位点ID
- `hessian_value::Float64`: Hessian 矩阵元素值
- `effect_size::Float64`: 互作效应大小
- `pvalue::Float64`: 统计显著性
- `interaction_type::Symbol`: 互作类型
- `genes::Tuple{String, String}`: 相关基因对
- `is_nuclear_mito::Bool`: 是否为核-质互作
"""
struct InteractionSite <: AbstractResult
    sire_locus::String
    dam_locus::String
    hessian_value::Float64
    effect_size::Float64
    pvalue::Float64
    interaction_type::Symbol
    genes::Tuple{String, String}
    is_nuclear_mito::Bool
    
    function InteractionSite(;
        sire_locus::String,
        dam_locus::String,
        hessian_value::Float64,
        effect_size::Float64 = abs(hessian_value),
        pvalue::Float64 = 1.0,
        interaction_type::Symbol = :unknown,
        genes::Tuple{String, String} = ("", ""),
        is_nuclear_mito::Bool = false
    )
        new(sire_locus, dam_locus, hessian_value, effect_size, pvalue,
            interaction_type, genes, is_nuclear_mito)
    end
end

"""
    HessianAnalysisResult

Hessian 矩阵分析结果。

# 字段
- `hessian_matrix::Matrix{Float64}`: 完整 Hessian 矩阵
- `sire_loci::Vector{String}`: 父本位点ID（行）
- `dam_loci::Vector{String}`: 母本位点ID（列）
- `significant_interactions::Vector{InteractionSite}`: 显著互作列表
- `n_significant::Int`: 显著互作数量
- `threshold::Float64`: 显著性阈值
- `sparsity::Float64`: 稀疏度（显著元素比例）
- `eigenvalues::Vector{Float64}`: 特征值（用于分析曲率）
"""
struct HessianAnalysisResult <: AbstractResult
    hessian_matrix::Matrix{Float64}
    sire_loci::Vector{String}
    dam_loci::Vector{String}
    significant_interactions::Vector{InteractionSite}
    n_significant::Int
    threshold::Float64
    sparsity::Float64
    eigenvalues::Vector{Float64}
    
    function HessianAnalysisResult(;
        hessian_matrix::Matrix{Float64},
        sire_loci::Vector{String},
        dam_loci::Vector{String},
        significant_interactions::Vector{InteractionSite},
        threshold::Float64 = 0.05
    )
        n_total = length(hessian_matrix)
        n_sig = length(significant_interactions)
        sparsity = n_sig / n_total
        
        # 计算特征值（仅对方阵，否则使用SVD）
        m, n = size(hessian_matrix)
        if m == n
            eigenvalues = eigvals(Symmetric(hessian_matrix))
        else
            eigenvalues = svdvals(hessian_matrix)
        end
        
        new(hessian_matrix, sire_loci, dam_loci, significant_interactions,
            n_sig, threshold, sparsity, eigenvalues)
    end
end

"""
    EpistasisResult

完整的上位性分析结果。

# 字段
- `hessian_analysis::HessianAnalysisResult`: Hessian 分析结果
- `nuclear_mito_interactions::Vector{InteractionSite}`: 核-质互作
- `top_interactions::Vector{InteractionSite}`: 最强互作位点对
- `pathway_enrichment::Dict{String, Float64}`: 通路富集结果
- `model_metrics::Dict{Symbol, Float64}`: 模型指标

# 核心发现
揭示引进种公羊的哪些核基因变异能与本地母羊的线粒体"完美适配"，
驱动高效的能量代谢（ATP生成）。
"""
struct EpistasisResult <: AbstractResult
    hessian_analysis::HessianAnalysisResult
    nuclear_mito_interactions::Vector{InteractionSite}
    top_interactions::Vector{InteractionSite}
    pathway_enrichment::Dict{String, Float64}
    model_metrics::Dict{Symbol, Float64}
    
    function EpistasisResult(;
        hessian_analysis::HessianAnalysisResult,
        nuclear_mito_interactions::Vector{InteractionSite} = InteractionSite[],
        top_k::Int = 20,
        pathway_enrichment::Dict{String, Float64} = Dict{String, Float64}(),
        model_metrics::Dict{Symbol, Float64} = Dict{Symbol, Float64}()
    )
        # 选择 top 互作
        all_interactions = hessian_analysis.significant_interactions
        sorted_interactions = sort(all_interactions, by=x->abs(x.effect_size), rev=true)
        top_interactions = sorted_interactions[1:min(top_k, length(sorted_interactions))]
        
        new(hessian_analysis, nuclear_mito_interactions, top_interactions,
            pathway_enrichment, model_metrics)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 生长预测结果类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    GrowthCurve

单个个体的生长曲线。

# 字段
- `time_points::Vector{Float64}`: 时间点（日龄）
- `weights::Vector{Float64}`: 对应体重（kg）
- `daily_gains::Vector{Float64}`: 日增重
- `inflection_point::Float64`: 生长拐点（最大日增重时间）
- `inflection_weight::Float64`: 拐点体重
- `mature_weight::Float64`: 预测成熟体重
- `confidence_interval::Matrix{Float64}`: 95% 置信区间 (n_points × 2)
"""
struct GrowthCurve <: AbstractResult
    time_points::Vector{Float64}
    weights::Vector{Float64}
    daily_gains::Vector{Float64}
    inflection_point::Float64
    inflection_weight::Float64
    mature_weight::Float64
    confidence_interval::Matrix{Float64}
    
    function GrowthCurve(;
        time_points::Vector{Float64},
        weights::Vector{Float64},
        confidence_interval::Matrix{Float64} = Matrix{Float64}(undef, 0, 0)
    )
        @assert length(time_points) == length(weights) "时间点和体重数量必须相等"
        
        # 计算日增重
        n = length(time_points)
        daily_gains = zeros(n)
        if n > 1
            for i in 2:n
                dt = time_points[i] - time_points[i-1]
                if dt > 0
                    daily_gains[i] = (weights[i] - weights[i-1]) / dt
                end
            end
            daily_gains[1] = daily_gains[2]  # 外推第一个点
        end
        
        # 找到拐点（最大日增重）
        max_idx = argmax(daily_gains)
        inflection_point = time_points[max_idx]
        inflection_weight = weights[max_idx]
        
        # 估计成熟体重（取最后10%的平均值）
        last_n = max(1, n ÷ 10)
        mature_weight = mean(weights[end-last_n+1:end])
        
        # 处理置信区间
        if isempty(confidence_interval)
            ci = hcat(weights .* 0.9, weights .* 1.1)  # 默认 ±10%
        else
            ci = confidence_interval
        end
        
        new(time_points, weights, daily_gains, inflection_point,
            inflection_weight, mature_weight, ci)
    end
end

"""
    ResilienceScore

抗逆性评分。

# 字段
- `overall_score::Float64`: 综合抗逆评分
- `environmental_sensitivity::Float64`: 环境敏感性（反应规范斜率）
- `phenotypic_plasticity::Float64`: 表型可塑性
- `stress_recovery::Float64`: 应激恢复能力
- `extreme_survival::Float64`: 极端环境生存概率
- `variance_stability::Float64`: 表型方差稳定性
"""
struct ResilienceScore <: AbstractResult
    overall_score::Float64
    environmental_sensitivity::Float64
    phenotypic_plasticity::Float64
    stress_recovery::Float64
    extreme_survival::Float64
    variance_stability::Float64
    
    function ResilienceScore(;
        environmental_sensitivity::Float64 = 0.0,
        phenotypic_plasticity::Float64 = 0.0,
        stress_recovery::Float64 = 0.0,
        extreme_survival::Float64 = 0.0,
        variance_stability::Float64 = 0.0
    )
        # 综合评分（加权平均）
        overall = 0.2 * (1.0 - environmental_sensitivity) +  # 低敏感性更好
                  0.2 * phenotypic_plasticity +
                  0.2 * stress_recovery +
                  0.2 * extreme_survival +
                  0.2 * variance_stability
        
        new(overall, environmental_sensitivity, phenotypic_plasticity,
            stress_recovery, extreme_survival, variance_stability)
    end
end

"""
    GrowthPrediction

虚拟后代的完整生长预测结果。

# 字段
- `sire_id::String`: 父本ID
- `dam_id::String`: 母本ID
- `offspring_id::String`: 虚拟后代ID
- `growth_curve::GrowthCurve`: 生长曲线
- `resilience::ResilienceScore`: 抗逆性评分
- `feed_efficiency::Float64`: 饲料转化效率预测
- `genotype_contribution::Dict{String, Float64}`: 基因型贡献分解
"""
struct GrowthPrediction <: AbstractResult
    sire_id::String
    dam_id::String
    offspring_id::String
    growth_curve::GrowthCurve
    resilience::ResilienceScore
    feed_efficiency::Float64
    genotype_contribution::Dict{String, Float64}
    
    function GrowthPrediction(;
        sire_id::String,
        dam_id::String,
        growth_curve::GrowthCurve,
        resilience::ResilienceScore = ResilienceScore(),
        feed_efficiency::Float64 = 0.0,
        genotype_contribution::Dict{String, Float64} = Dict{String, Float64}()
    )
        offspring_id = "$(sire_id)_x_$(dam_id)"
        new(sire_id, dam_id, offspring_id, growth_curve, resilience,
            feed_efficiency, genotype_contribution)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 选配推荐结果类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    SCAScore

特殊配合力（SCA）评分。

# 字段
- `sire_id::String`: 父本ID
- `dam_id::String`: 母本ID
- `sca_value::Float64`: SCA 值
- `compatibility_score::Float64`: 双曲兼容性分数
- `epistasis_score::Float64`: 上位性互作强度
- `nuclear_mito_score::Float64`: 核-质兼容性分数
- `inbreeding_coefficient::Float64`: 预计后代近交系数
- `composite_score::Float64`: 综合评分

# SCA 计算公式
SCA_{ij} = Y_{ij} - GCA_i - GCA_j - μ
"""
struct SCAScore <: AbstractResult
    sire_id::String
    dam_id::String
    sca_value::Float64
    compatibility_score::Float64
    epistasis_score::Float64
    nuclear_mito_score::Float64
    inbreeding_coefficient::Float64
    composite_score::Float64
    
    function SCAScore(;
        sire_id::String,
        dam_id::String,
        sca_value::Float64,
        compatibility_score::Float64 = 0.0,
        epistasis_score::Float64 = 0.0,
        nuclear_mito_score::Float64 = 0.0,
        inbreeding_coefficient::Float64 = 0.0,
        weights::NamedTuple = (sca=0.4, compat=0.3, epi=0.2, nm=0.1)
    )
        # 计算综合评分（越高越好）
        composite = weights.sca * sca_value +
                   weights.compat * (1.0 - compatibility_score) +  # 低距离=高兼容
                   weights.epi * epistasis_score +
                   weights.nm * nuclear_mito_score
        
        new(sire_id, dam_id, sca_value, compatibility_score, epistasis_score,
            nuclear_mito_score, inbreeding_coefficient, composite)
    end
end

"""
    MatingRecommendation

单只母羊的选配推荐结果。

# 字段
- `dam_id::String`: 母羊ID
- `dam_breed::String`: 母羊品种
- `recommended_sires::Vector{SCAScore}`: 推荐公羊列表（按综合评分排序）
- `top_sire::SCAScore`: 最优推荐公羊
- `expected_offspring::GrowthPrediction`: 预期后代表现
- `explanation::String`: 推荐理由
- `warnings::Vector{String}`: 风险警告

# 推荐逻辑
为每一只基础母羊推荐 SCA 最高且核-质兼容性最好的公羊，
规避杂交衰退风险，实现从"群体杂交"到"个体精准设计"的跨越。
"""
struct MatingRecommendation <: AbstractResult
    dam_id::String
    dam_breed::String
    recommended_sires::Vector{SCAScore}
    top_sire::SCAScore
    expected_offspring::Union{GrowthPrediction, Nothing}
    explanation::String
    warnings::Vector{String}
    
    function MatingRecommendation(;
        dam_id::String,
        dam_breed::String = "",
        recommended_sires::Vector{SCAScore},
        expected_offspring::Union{GrowthPrediction, Nothing} = nothing
    )
        @assert !isempty(recommended_sires) "必须至少有一个推荐公羊"
        
        # 按综合评分排序
        sorted_sires = sort(recommended_sires, by=x->x.composite_score, rev=true)
        top_sire = sorted_sires[1]
        
        # 生成推荐理由
        explanation = "推荐公羊 $(top_sire.sire_id) - " *
            "综合评分: $(round(top_sire.composite_score, digits=3)), " *
            "SCA: $(round(top_sire.sca_value, digits=3)), " *
            "核-质兼容性: $(round(top_sire.nuclear_mito_score, digits=3))"
        
        # 生成警告
        warnings = String[]
        if top_sire.inbreeding_coefficient > 0.0625
            push!(warnings, "⚠️ 预计后代近交系数较高 ($(round(top_sire.inbreeding_coefficient, digits=4)))，建议慎重考虑")
        end
        if top_sire.compatibility_score > 0.8
            push!(warnings, "⚠️ 双曲兼容距离较大，可能存在杂交衰退风险")
        end
        
        new(dam_id, dam_breed, sorted_sires, top_sire, expected_offspring, explanation, warnings)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 完整流程结果类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    PipelineResult

完整分析流程的汇总结果。

# 字段
- `sire_embeddings::Matrix{Float64}`: 父本嵌入矩阵
- `dam_embeddings::Matrix{Float64}`: 母本嵌入矩阵
- `compatibility_matrix::Matrix{Float64}`: 兼容性矩阵
- `epistasis_result::EpistasisResult`: 上位性分析结果
- `recommendations::Vector{MatingRecommendation}`: 所有母羊的选配推荐
- `summary::Dict{Symbol, Any}`: 分析摘要
- `runtime::Float64`: 运行时间（秒）

# 示例
```julia
# 运行完整流程
result = run_full_pipeline(sires, dams, mito)

# 获取特定母羊的推荐
rec = filter(r -> r.dam_id == "D001", result.recommendations)[1]
println(rec.explanation)
```
"""
struct PipelineResult <: AbstractResult
    sire_embeddings::Matrix{Float64}
    dam_embeddings::Matrix{Float64}
    compatibility_matrix::Matrix{Float64}
    compatibility_result::Union{CompatibilityResult, Nothing}
    epistasis_result::Union{EpistasisResult, Nothing}
    recommendations::Vector{MatingRecommendation}
    summary::Dict{Symbol, Any}
    metadata::Dict{Symbol, Any}
    runtime::Float64
    
    function PipelineResult(;
        sire_embeddings::Matrix{Float64},
        dam_embeddings::Matrix{Float64},
        compatibility_matrix::Matrix{Float64} = Matrix{Float64}(undef, 0, 0),
        compatibility_result::Union{CompatibilityResult, Nothing} = nothing,
        epistasis_result::Union{EpistasisResult, Nothing} = nothing,
        recommendations::Vector{MatingRecommendation} = MatingRecommendation[],
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}(),
        runtime::Float64 = 0.0
    )
        # 从 compatibility_result 获取兼容性矩阵（如果提供）
        compat_mat = if compatibility_result !== nothing && isempty(compatibility_matrix)
            compatibility_result.compatibility_scores
        else
            compatibility_matrix
        end
        
        summary = Dict{Symbol, Any}(
            :n_sires => size(sire_embeddings, 1),
            :n_dams => size(dam_embeddings, 1),
            :embedding_dim => size(sire_embeddings, 2),
            :n_recommendations => length(recommendations),
            :mean_compatibility => isempty(compat_mat) ? 0.0 : mean(compat_mat),
            :n_significant_interactions => epistasis_result !== nothing ? 
                epistasis_result.hessian_analysis.n_significant : 0
        )
        
        new(sire_embeddings, dam_embeddings, compat_mat, compatibility_result,
            epistasis_result, recommendations, summary, metadata, runtime)
    end
end

# 便捷方法
n_sires(r::PipelineResult) = size(r.sire_embeddings, 1)
n_dams(r::PipelineResult) = size(r.dam_embeddings, 1)

"""
    get_recommendation(result::PipelineResult, dam_id::String) -> MatingRecommendation

获取特定母羊的选配推荐。
"""
function get_recommendation(result::PipelineResult, dam_id::String)
    idx = findfirst(r -> r.dam_id == dam_id, result.recommendations)
    if idx === nothing
        error("未找到母羊 $dam_id 的推荐")
    end
    return result.recommendations[idx]
end
