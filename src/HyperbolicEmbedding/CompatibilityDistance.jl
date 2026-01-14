# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      CompatibilityDistance.jl                                 ║
# ║                      双曲兼容距离计算                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
双曲兼容距离模块

核心创新：定义"双曲兼容距离"指标

d_compat(sire, dam) = α * d_genetic + β * d_topology + γ * d_functional

该指标能精准识别"遗传距离远但网络拓扑兼容"的最佳杂交组合，规避杂交衰退。

科学意义：
- 传统遗传距离仅考虑基因型相似度
- 双曲兼容距离综合考虑遗传背景、调控网络拓扑和功能模块兼容性
- 在双曲空间中测量，更好地捕捉层次关系
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 兼容距离权重配置
# ═══════════════════════════════════════════════════════════════════════════════

"""
    CompatibilityWeights

兼容距离的权重配置。

# 字段
- `α::Float64`: 遗传距离权重
- `β::Float64`: 拓扑距离权重
- `γ::Float64`: 功能距离权重

# 默认值
α = 0.3, β = 0.4, γ = 0.3

拓扑距离权重最高，因为网络拓扑兼容性是杂交成功的关键。
"""
struct CompatibilityWeights
    α::Float64  # 遗传距离权重
    β::Float64  # 拓扑距离权重
    γ::Float64  # 功能距离权重
    
    function CompatibilityWeights(; α::Float64 = 0.3, β::Float64 = 0.4, γ::Float64 = 0.3)
        @assert α + β + γ ≈ 1.0 "权重之和必须为 1"
        @assert all([α, β, γ] .>= 0) "权重必须非负"
        new(α, β, γ)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 单项距离计算
# ═══════════════════════════════════════════════════════════════════════════════

"""
    genetic_distance(sire_geno::AbstractVector, dam_geno::AbstractVector; method::Symbol=:ibs) -> Float64

计算遗传距离。

# 方法
- `:ibs`: Identity by State (IBS) 距离
- `:hamming`: Hamming 距离（不一致位点比例）
- `:nei`: Nei's 遗传距离

# 参数
- `sire_geno`: 父本基因型向量（0/1/2编码）
- `dam_geno`: 母本基因型向量

# 返回值
归一化遗传距离 ∈ [0, 1]
"""
function genetic_distance(
    sire_geno::AbstractVector,
    dam_geno::AbstractVector;
    method::Symbol = :ibs
)
    @assert length(sire_geno) == length(dam_geno) "基因型向量长度必须相同"
    
    n = length(sire_geno)
    
    if method == :ibs
        # IBS 距离：1 - IBS 相似度
        # IBS = 2 - |a - b| / 2 对于每个位点
        ibs_sum = 0.0
        valid_count = 0
        
        for i in 1:n
            s = sire_geno[i]
            d = dam_geno[i]
            
            # 跳过缺失值
            if s >= 0 && d >= 0
                ibs = 1.0 - abs(s - d) / 2.0
                ibs_sum += ibs
                valid_count += 1
            end
        end
        
        if valid_count == 0
            return 0.5  # 默认中等距离
        end
        
        return 1.0 - ibs_sum / valid_count
        
    elseif method == :hamming
        # Hamming 距离：不一致位点比例
        diff_count = 0
        valid_count = 0
        
        for i in 1:n
            if sire_geno[i] >= 0 && dam_geno[i] >= 0
                if sire_geno[i] != dam_geno[i]
                    diff_count += 1
                end
                valid_count += 1
            end
        end
        
        return valid_count > 0 ? diff_count / valid_count : 0.5
        
    elseif method == :nei
        # Nei's 遗传距离（简化版）
        # D = -ln(I) 其中 I 是遗传相似度
        # 这里使用 IBS 作为相似度指标
        ibs_dist = genetic_distance(sire_geno, dam_geno; method=:ibs)
        similarity = 1.0 - ibs_dist
        
        if similarity <= 0
            return 5.0  # 最大距离阈值
        end
        
        return -log(max(similarity, 1e-10))
    else
        error("不支持的遗传距离方法: $method")
    end
end

"""
    topology_distance(sire_embedding::AbstractVector, dam_embedding::AbstractVector; c::Float64=1.0) -> Float64

计算拓扑距离（在双曲空间中测量）。

拓扑距离衡量两个个体在调控网络层次结构中的相似性。
在双曲空间中，层次关系被保留，因此双曲距离能反映拓扑相似性。

# 参数
- `sire_embedding`: 父本的庞加莱球嵌入
- `dam_embedding`: 母本的庞加莱球嵌入
- `c`: 曲率参数

# 返回值
归一化拓扑距离 ∈ [0, 1]
"""
function topology_distance(
    sire_embedding::AbstractVector{T},
    dam_embedding::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    # 计算双曲距离
    hyp_dist = poincare_distance(sire_embedding, dam_embedding; c=c)
    
    # 归一化到 [0, 1]，使用 sigmoid 型变换
    # 距离远时趋近 1，距离近时趋近 0
    normalized = 2.0 / (1.0 + exp(-hyp_dist)) - 1.0
    
    return normalized
end

"""
    functional_distance(sire_features::AbstractVector, dam_features::AbstractVector) -> Float64

计算功能距离。

功能距离衡量两个个体在功能模块（如代谢通路、蛋白质相互作用）上的互补性/兼容性。

# 参数
- `sire_features`: 父本功能特征向量
- `dam_features`: 母本功能特征向量

# 返回值
功能距离 ∈ [0, 1]
- 低值表示功能互补（好）
- 高值表示功能冲突（坏）
"""
function functional_distance(
    sire_features::AbstractVector{T},
    dam_features::AbstractVector{T}
) where T<:AbstractFloat
    @assert length(sire_features) == length(dam_features) "特征向量长度必须相同"
    
    # 功能互补性：相反的功能特征可能互补
    # 使用余弦相似度的变体
    
    norm_sire = norm(sire_features)
    norm_dam = norm(dam_features)
    
    if norm_sire < 1e-10 || norm_dam < 1e-10
        return 0.5  # 默认中等距离
    end
    
    # 余弦相似度
    cos_sim = dot(sire_features, dam_features) / (norm_sire * norm_dam)
    
    # 对于杂交，我们既不希望完全相同（可能导致近交）
    # 也不希望完全相反（可能导致冲突）
    # 最佳位置在中等相似度
    
    # 转换：中等相似度 -> 低距离，极端相似度 -> 高距离
    # 使用二次函数：d = 4 * (sim - 0.5)^2
    functional_dist = 4.0 * (cos_sim - 0.5)^2
    
    return clamp(functional_dist, 0.0, 1.0)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 综合兼容距离
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_compatibility_distance(sire_geno, dam_geno, sire_embedding, dam_embedding, sire_features, dam_features; weights::CompatibilityWeights=CompatibilityWeights()) -> Float64

计算综合双曲兼容距离。

# 数学定义
d_compat = α * d_genetic + β * d_topology + γ * d_functional

# 参数
- `sire_geno`: 父本基因型
- `dam_geno`: 母本基因型
- `sire_embedding`: 父本双曲嵌入
- `dam_embedding`: 母本双曲嵌入
- `sire_features`: 父本功能特征
- `dam_features`: 母本功能特征
- `weights`: 权重配置

# 返回值
综合兼容距离 ∈ [0, 1]
- 低值表示高兼容性（最佳杂交组合）
- 高值表示低兼容性（应避免）
"""
function compute_compatibility_distance(
    sire_geno::AbstractVector,
    dam_geno::AbstractVector,
    sire_embedding::AbstractVector{T},
    dam_embedding::AbstractVector{T},
    sire_features::AbstractVector{T},
    dam_features::AbstractVector{T};
    weights::CompatibilityWeights = CompatibilityWeights()
) where T<:AbstractFloat
    
    d_gen = genetic_distance(sire_geno, dam_geno)
    d_top = topology_distance(sire_embedding, dam_embedding)
    d_fun = functional_distance(sire_features, dam_features)
    
    d_compat = weights.α * d_gen + weights.β * d_top + weights.γ * d_fun
    
    return d_compat
end

"""
    compute_compatibility_matrix(sire_pop, dam_pop, sire_embeddings, dam_embeddings; ...) -> CompatibilityResult

计算父本群与母本群之间的完整兼容性矩阵。

# 参数
- `sire_pop`: 父本群体（包含基因型等数据）
- `dam_pop`: 母本群体
- `sire_embeddings`: 父本嵌入矩阵
- `dam_embeddings`: 母本嵌入矩阵
- `sire_features`: 父本功能特征矩阵（可选）
- `dam_features`: 母本功能特征矩阵（可选）
- `weights`: 权重配置

# 返回值
CompatibilityResult 对象

# 示例
```julia
result = compute_compatibility_matrix(
    sire_pop, dam_pop, 
    sire_emb, dam_emb;
    weights = CompatibilityWeights(α=0.2, β=0.5, γ=0.3)
)

# 获取最优配对
result.optimal_pairs[1]  # (sire_id, dam_id, score)
```
"""
function compute_compatibility_matrix(
    sire_genotypes::Matrix,
    dam_genotypes::Matrix,
    sire_embeddings::Matrix{T},
    dam_embeddings::Matrix{T};
    sire_features::Union{Matrix{T}, Nothing} = nothing,
    dam_features::Union{Matrix{T}, Nothing} = nothing,
    sire_ids::Vector{String} = String[],
    dam_ids::Vector{String} = String[],
    weights::CompatibilityWeights = CompatibilityWeights(),
    verbose::Bool = true
) where T<:AbstractFloat
    
    n_sires = size(sire_genotypes, 1)
    n_dams = size(dam_genotypes, 1)
    
    # 生成默认 ID
    if isempty(sire_ids)
        sire_ids = ["S$i" for i in 1:n_sires]
    end
    if isempty(dam_ids)
        dam_ids = ["D$i" for i in 1:n_dams]
    end
    
    # 如果没有提供功能特征，使用嵌入作为替代
    if sire_features === nothing
        sire_features = sire_embeddings
    end
    if dam_features === nothing
        dam_features = dam_embeddings
    end
    
    verbose && println("计算兼容性矩阵 ($n_sires 父本 × $n_dams 母本)...")
    
    # 初始化结果矩阵
    compatibility = Matrix{T}(undef, n_sires, n_dams)
    genetic_dists = Matrix{T}(undef, n_sires, n_dams)
    topology_dists = Matrix{T}(undef, n_sires, n_dams)
    functional_dists = Matrix{T}(undef, n_sires, n_dams)
    
    @inbounds for i in 1:n_sires
        sire_g = @view sire_genotypes[i, :]
        sire_e = sire_embeddings[i, :]
        sire_f = sire_features[i, :]
        
        for j in 1:n_dams
            dam_g = @view dam_genotypes[j, :]
            dam_e = dam_embeddings[j, :]
            dam_f = dam_features[j, :]
            
            # 计算各分量距离
            d_gen = genetic_distance(Vector(sire_g), Vector(dam_g))
            d_top = topology_distance(sire_e, dam_e)
            d_fun = functional_distance(sire_f, dam_f)
            
            genetic_dists[i, j] = d_gen
            topology_dists[i, j] = d_top
            functional_dists[i, j] = d_fun
            
            # 综合兼容距离
            compatibility[i, j] = weights.α * d_gen + weights.β * d_top + weights.γ * d_fun
        end
    end
    
    verbose && println("兼容性矩阵计算完成")
    verbose && println("  均值: $(round(mean(compatibility), digits=4))")
    verbose && println("  范围: [$(round(minimum(compatibility), digits=4)), $(round(maximum(compatibility), digits=4))]")
    
    # 构建距离矩阵对象
    gen_dm = DistanceMatrix(genetic_dists, sire_ids, dam_ids; distance_type=:genetic)
    top_dm = DistanceMatrix(topology_dists, sire_ids, dam_ids; distance_type=:topology)
    fun_dm = DistanceMatrix(functional_dists, sire_ids, dam_ids; distance_type=:functional)
    
    return CompatibilityResult(
        compatibility_scores = compatibility,
        genetic_distance = gen_dm,
        topology_distance = top_dm,
        functional_distance = fun_dm,
        weights = (α=weights.α, β=weights.β, γ=weights.γ),
        sire_ids = sire_ids,
        dam_ids = dam_ids,
        top_k = 20
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# 最优配对搜索
# ═══════════════════════════════════════════════════════════════════════════════

"""
    find_optimal_pairs(compatibility_matrix::Matrix{Float64}, sire_ids::Vector{String}, dam_ids::Vector{String}; top_k::Int=10, constraint::Symbol=:none) -> Vector{Tuple{String, String, Float64}}

从兼容性矩阵中找到最优配对。

# 参数
- `compatibility_matrix`: 兼容性矩阵（低值=高兼容性）
- `sire_ids`: 父本ID
- `dam_ids`: 母本ID
- `top_k`: 返回前 k 个最优配对
- `constraint`: 配对约束
  - `:none`: 无约束
  - `:one_to_one`: 一对一匹配（每个父本/母本只能出现一次）

# 返回值
配对列表 [(sire_id, dam_id, compatibility_score), ...]
"""
function find_optimal_pairs(
    compatibility_matrix::Matrix{Float64},
    sire_ids::Vector{String},
    dam_ids::Vector{String};
    top_k::Int = 10,
    constraint::Symbol = :none
)
    n_sires, n_dams = size(compatibility_matrix)
    
    if constraint == :none
        # 简单按分数排序
        pairs = Tuple{String, String, Float64}[]
        
        for i in 1:n_sires
            for j in 1:n_dams
                push!(pairs, (sire_ids[i], dam_ids[j], compatibility_matrix[i, j]))
            end
        end
        
        sort!(pairs, by=x->x[3])
        return pairs[1:min(top_k, length(pairs))]
        
    elseif constraint == :one_to_one
        # 匈牙利算法的贪婪近似
        pairs = Tuple{String, String, Float64}[]
        used_sires = Set{Int}()
        used_dams = Set{Int}()
        
        # 按兼容性排序所有配对
        all_pairs = [(i, j, compatibility_matrix[i, j]) for i in 1:n_sires for j in 1:n_dams]
        sort!(all_pairs, by=x->x[3])
        
        for (i, j, score) in all_pairs
            if i ∉ used_sires && j ∉ used_dams
                push!(pairs, (sire_ids[i], dam_ids[j], score))
                push!(used_sires, i)
                push!(used_dams, j)
                
                if length(pairs) >= min(n_sires, n_dams, top_k)
                    break
                end
            end
        end
        
        return pairs
    else
        error("不支持的配对约束: $constraint")
    end
end

"""
    identify_hybrid_decline_risk(sire_geno, dam_geno, sire_mito, dam_mito) -> Float64

识别杂交衰退风险。

# 风险因素
1. 遗传距离过远
2. 核-质不兼容
3. 上位性负互作

# 返回值
风险分数 ∈ [0, 1]，越高风险越大
"""
function identify_hybrid_decline_risk(
    sire_geno::AbstractVector,
    dam_geno::AbstractVector,
    dam_mito_haplogroup::String = ""
)
    risk_score = 0.0
    
    # 因素1：遗传距离过远
    gen_dist = genetic_distance(sire_geno, dam_geno)
    if gen_dist > 0.8  # 非常远的遗传距离
        risk_score += 0.4
    elseif gen_dist > 0.6
        risk_score += 0.2
    end
    
    # 因素2：基于基因型模式检测潜在不兼容
    # 检测高度分化的位点
    n_markers = length(sire_geno)
    divergent_sites = 0
    for i in 1:n_markers
        if sire_geno[i] >= 0 && dam_geno[i] >= 0
            if abs(sire_geno[i] - dam_geno[i]) == 2  # 完全不同的纯合子
                divergent_sites += 1
            end
        end
    end
    
    divergent_ratio = divergent_sites / n_markers
    if divergent_ratio > 0.3
        risk_score += 0.3
    elseif divergent_ratio > 0.15
        risk_score += 0.15
    end
    
    return clamp(risk_score, 0.0, 1.0)
end
