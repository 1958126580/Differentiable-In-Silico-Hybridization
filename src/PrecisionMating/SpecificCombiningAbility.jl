# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                    SpecificCombiningAbility.jl                                ║
# ║                     特殊配合力计算模块                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
特殊配合力（SCA）计算模块

配合力理论（Combining Ability）：
- GCA (General Combining Ability)：一般配合力，反映加性遗传效应
- SCA (Specific Combining Ability)：特殊配合力，反映非加性（上位性/显性）效应

SCA 高的配对能产生超越双亲平均的杂种优势。
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 配合力结构
# ═══════════════════════════════════════════════════════════════════════════════

"""
    CombiningAbility

配合力结果结构。

# 字段
- `gca_sires::Vector{Float64}`: 各父本的 GCA
- `gca_dams::Vector{Float64}`: 各母本的 GCA
- `sca_matrix::Matrix{Float64}`: SCA 矩阵 (n_sires × n_dams)
- `grand_mean::Float64`: 总均值
- `va_gca::Float64`: GCA 方差
- `va_sca::Float64`: SCA 方差
"""
struct CombiningAbility
    gca_sires::Vector{Float64}
    gca_dams::Vector{Float64}
    sca_matrix::Matrix{Float64}
    grand_mean::Float64
    va_gca::Float64
    va_sca::Float64
    sire_ids::Vector{String}
    dam_ids::Vector{String}
    
    function CombiningAbility(;
        gca_sires::Vector{Float64},
        gca_dams::Vector{Float64},
        sca_matrix::Matrix{Float64},
        grand_mean::Float64 = 0.0,
        va_gca::Float64 = 0.0,
        va_sca::Float64 = 0.0,
        sire_ids::Vector{String} = String[],
        dam_ids::Vector{String} = String[]
    )
        new(gca_sires, gca_dams, sca_matrix, grand_mean, va_gca, va_sca, sire_ids, dam_ids)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 双列杂交分析
# ═══════════════════════════════════════════════════════════════════════════════

"""
    diallel_analysis(phenotype_matrix::Matrix{Float64}; method::Symbol=:griffing_4) -> CombiningAbility

双列杂交分析，估计 GCA 和 SCA。

# 模型（Griffing Method 4：无亲本无反交）
y_ij = μ + g_i + g_j + s_ij + ε_ij

其中：
- μ: 总均值
- g_i: 父本 i 的 GCA
- g_j: 母本 j 的 GCA
- s_ij: 配对 (i,j) 的 SCA
- ε_ij: 残差

# 参数
- `phenotype_matrix`: 表型矩阵 (n_sires × n_dams)
- `method`: 分析方法 (:griffing_4 或 :simplified)

# 约束
Σg_i = 0, Σg_j = 0, Σs_ij (每行/每列) = 0
"""
function diallel_analysis(
    phenotype_matrix::Matrix{Float64};
    method::Symbol = :griffing_4,
    sire_ids::Vector{String} = String[],
    dam_ids::Vector{String} = String[]
)
    n_sires, n_dams = size(phenotype_matrix)
    
    if isempty(sire_ids)
        sire_ids = ["S$i" for i in 1:n_sires]
    end
    if isempty(dam_ids)
        dam_ids = ["D$j" for j in 1:n_dams]
    end
    
    # 总均值
    grand_mean = mean(phenotype_matrix)
    
    # 父本均值（GCA 估计）
    sire_means = vec(mean(phenotype_matrix, dims=2))
    gca_sires = sire_means .- grand_mean
    
    # 母本均值（GCA 估计）
    dam_means = vec(mean(phenotype_matrix, dims=1))
    gca_dams = dam_means .- grand_mean
    
    # SCA 矩阵
    sca_matrix = zeros(n_sires, n_dams)
    for i in 1:n_sires
        for j in 1:n_dams
            sca_matrix[i, j] = phenotype_matrix[i, j] - grand_mean - gca_sires[i] - gca_dams[j]
        end
    end
    
    # 方差分量估计
    va_gca = (var(gca_sires) + var(gca_dams)) / 2
    va_sca = var(vec(sca_matrix))
    
    return CombiningAbility(
        gca_sires = gca_sires,
        gca_dams = gca_dams,
        sca_matrix = sca_matrix,
        grand_mean = grand_mean,
        va_gca = va_gca,
        va_sca = va_sca,
        sire_ids = sire_ids,
        dam_ids = dam_ids
    )
end

"""
    estimate_combining_abilities(phenotype_matrix::Matrix{Float64}; ...) -> CombiningAbility

估计配合力（diallel_analysis 的别名）。
"""
function estimate_combining_abilities(
    phenotype_matrix::Matrix{Float64};
    sire_ids::Vector{String} = String[],
    dam_ids::Vector{String} = String[]
)
    return diallel_analysis(phenotype_matrix; sire_ids=sire_ids, dam_ids=dam_ids)
end

# ═══════════════════════════════════════════════════════════════════════════════
# GCA 和 SCA 计算
# ═══════════════════════════════════════════════════════════════════════════════

"""
    calculate_gca(phenotype_matrix::Matrix{Float64}, individual_type::Symbol) -> Vector{Float64}

计算一般配合力。

# 参数
- `phenotype_matrix`: 杂交表型矩阵
- `individual_type`: :sire（父本）或 :dam（母本）
"""
function calculate_gca(phenotype_matrix::Matrix{Float64}, individual_type::Symbol)
    grand_mean = mean(phenotype_matrix)
    
    if individual_type == :sire
        individual_means = vec(mean(phenotype_matrix, dims=2))
    elseif individual_type == :dam
        individual_means = vec(mean(phenotype_matrix, dims=1))
    else
        error("individual_type 必须是 :sire 或 :dam")
    end
    
    return individual_means .- grand_mean
end

"""
    calculate_sca(phenotype_matrix::Matrix{Float64}, gca_sires::Vector{Float64}, gca_dams::Vector{Float64}) -> Matrix{Float64}

计算特殊配合力矩阵。

# 公式
SCA_ij = y_ij - μ - GCA_i - GCA_j
"""
function calculate_sca(
    phenotype_matrix::Matrix{Float64},
    gca_sires::Vector{Float64},
    gca_dams::Vector{Float64}
)
    n_sires, n_dams = size(phenotype_matrix)
    grand_mean = mean(phenotype_matrix)
    
    sca_matrix = zeros(n_sires, n_dams)
    for i in 1:n_sires
        for j in 1:n_dams
            sca_matrix[i, j] = phenotype_matrix[i, j] - grand_mean - gca_sires[i] - gca_dams[j]
        end
    end
    
    return sca_matrix
end

# ═══════════════════════════════════════════════════════════════════════════════
# 杂种表现预测
# ═══════════════════════════════════════════════════════════════════════════════

"""
    predict_hybrid_performance(ca::CombiningAbility, sire_idx::Int, dam_idx::Int) -> Float64

预测特定配对的杂种表现。

# 公式
ŷ_ij = μ + GCA_i + GCA_j + SCA_ij
"""
function predict_hybrid_performance(ca::CombiningAbility, sire_idx::Int, dam_idx::Int)
    return ca.grand_mean + ca.gca_sires[sire_idx] + ca.gca_dams[dam_idx] + ca.sca_matrix[sire_idx, dam_idx]
end

"""
    predict_hybrid_performance(ca::CombiningAbility, sire_id::String, dam_id::String) -> Float64

按 ID 预测杂种表现。
"""
function predict_hybrid_performance(ca::CombiningAbility, sire_id::String, dam_id::String)
    sire_idx = findfirst(==(sire_id), ca.sire_ids)
    dam_idx = findfirst(==(dam_id), ca.dam_ids)
    
    if sire_idx === nothing || dam_idx === nothing
        error("未找到指定的父本或母本 ID")
    end
    
    return predict_hybrid_performance(ca, sire_idx, dam_idx)
end

"""
    rank_sca_pairs(ca::CombiningAbility; top_k::Int=10) -> Vector{Tuple{String, String, Float64}}

按 SCA 排名配对。

# 返回值
(sire_id, dam_id, sca_value) 元组列表，按 SCA 降序排列
"""
function rank_sca_pairs(ca::CombiningAbility; top_k::Int = 10)
    n_sires, n_dams = size(ca.sca_matrix)
    
    pairs = Tuple{String, String, Float64}[]
    
    for i in 1:n_sires
        for j in 1:n_dams
            push!(pairs, (ca.sire_ids[i], ca.dam_ids[j], ca.sca_matrix[i, j]))
        end
    end
    
    # 按 SCA 降序排序
    sort!(pairs, by=x->x[3], rev=true)
    
    return pairs[1:min(top_k, length(pairs))]
end

# ═══════════════════════════════════════════════════════════════════════════════
# 综合 SCA 评分
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_comprehensive_sca(sire_geno, dam_geno, dam_mito, compatibility_score, epistasis_score; weights::NamedTuple) -> SCAScore

计算综合 SCA 评分，整合多个信息源。

# 组成
1. 传统 SCA（基于表型预测）
2. 双曲兼容性分数
3. 上位性互作强度
4. 核-质兼容性
5. 近交系数

# 权重
默认：SCA 40%, 兼容性 30%, 上位性 20%, 核-质 10%
"""
function compute_comprehensive_sca(
    sire_id::String,
    dam_id::String,
    sca_value::Float64,
    compatibility_score::Float64,
    epistasis_score::Float64,
    nuclear_mito_score::Float64,
    inbreeding_coefficient::Float64;
    weights::NamedTuple = (sca=0.4, compat=0.3, epi=0.2, nm=0.1)
)
    return SCAScore(
        sire_id = sire_id,
        dam_id = dam_id,
        sca_value = sca_value,
        compatibility_score = compatibility_score,
        epistasis_score = epistasis_score,
        nuclear_mito_score = nuclear_mito_score,
        inbreeding_coefficient = inbreeding_coefficient,
        weights = weights
    )
end

"""
    estimate_inbreeding_coefficient(sire_geno::AbstractVector, dam_geno::AbstractVector) -> Float64

估计后代预期近交系数。

# 简化方法
基于亲本基因型相似度估计。
实际应使用系谱信息或基因组关系矩阵。
"""
function estimate_inbreeding_coefficient(
    sire_geno::AbstractVector,
    dam_geno::AbstractVector
)
    n = length(sire_geno)
    @assert length(dam_geno) == n
    
    # 计算 IBS（同源状态率）
    ibs_sum = 0.0
    valid_count = 0
    
    for i in 1:n
        if sire_geno[i] >= 0 && dam_geno[i] >= 0
            ibs = 1.0 - abs(sire_geno[i] - dam_geno[i]) / 2.0
            ibs_sum += ibs
            valid_count += 1
        end
    end
    
    if valid_count == 0
        return 0.0
    end
    
    avg_ibs = ibs_sum / valid_count
    
    # IBS 转换为近交系数估计
    # 高 IBS 暗示可能的共祖
    # F ≈ (IBS - expected_random) / (1 - expected_random)
    expected_random = 0.5
    f_est = (avg_ibs - expected_random) / (1 - expected_random)
    
    return clamp(f_est, 0.0, 0.5)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 遗传力估计
# ═══════════════════════════════════════════════════════════════════════════════

"""
    estimate_heritability_from_ca(ca::CombiningAbility) -> NamedTuple

从配合力分析估计遗传力。

# 公式
- 狭义遗传力 h² = 4 × σ²_GCA / σ²_P（假设半同胞设计）
- 广义遗传力 H² = (4 × σ²_GCA + σ²_SCA) / σ²_P

# 注意
这是简化估计，完整分析需要更多信息。
"""
function estimate_heritability_from_ca(ca::CombiningAbility)
    # 总表型方差
    va_phenotypic = ca.va_gca * 4 + ca.va_sca  # 假设残差方差较小
    
    if va_phenotypic <= 0
        return (narrow_sense = 0.0, broad_sense = 0.0)
    end
    
    # 狭义遗传力（加性效应）
    h2_narrow = (4 * ca.va_gca) / va_phenotypic
    
    # 广义遗传力（总遗传效应）
    h2_broad = (4 * ca.va_gca + ca.va_sca) / va_phenotypic
    
    return (
        narrow_sense = clamp(h2_narrow, 0.0, 1.0),
        broad_sense = clamp(h2_broad, 0.0, 1.0),
        va_gca = ca.va_gca,
        va_sca = ca.va_sca,
        sca_gca_ratio = ca.va_sca / max(ca.va_gca, 1e-10)
    )
end
