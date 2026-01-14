# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       MatingRecommendation.jl                                 ║
# ║                        选配推荐算法模块                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
选配推荐算法模块

核心功能：为每一只基础母羊推荐最佳公羊
- 输入：母羊基因型 + 线粒体单倍型
- 输出：Top-K 推荐公羊 + 预期后代表现

从"群体杂交"到"个体精准设计"的跨越！
"""

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 选配优化器
# ═══════════════════════════════════════════════════════════════════════════════

"""
    MatingOptimizer

选配优化器配置。

# 字段
- `objective::Symbol`: 优化目标 (:maximize_sca, :maximize_growth, :minimize_inbreeding)
- `constraints::Dict{Symbol, Float64}`: 约束条件
- `weights::NamedTuple`: 各目标权重
"""
mutable struct MatingOptimizer
    objective::Symbol
    constraints::Dict{Symbol, Float64}
    weights::NamedTuple{(:sca, :compatibility, :epistasis, :nuclear_mito, :growth, :resilience), NTuple{6, Float64}}
    max_inbreeding::Float64
    min_genetic_distance::Float64
    
    function MatingOptimizer(;
        objective::Symbol = :maximize_sca,
        constraints::Dict{Symbol, Float64} = Dict{Symbol, Float64}(),
        weights::NamedTuple = (sca=0.30, compatibility=0.25, epistasis=0.15, nuclear_mito=0.15, growth=0.10, resilience=0.05),
        max_inbreeding::Float64 = 0.0625,
        min_genetic_distance::Float64 = 0.1
    )
        new(objective, constraints, weights, max_inbreeding, min_genetic_distance)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 单只母羊推荐
# ═══════════════════════════════════════════════════════════════════════════════

"""
    recommend_sire(dam_geno, dam_mito, sires_data; optimizer::MatingOptimizer, top_k::Int=3) -> MatingRecommendation

为单只母羊推荐最佳公羊。

# 参数
- `dam_geno`: 母羊基因型
- `dam_mito`: 母羊线粒体特征
- `sires_data`: 公羊数据 (基因型矩阵, IDs)
- `compatibility_matrix`: 预计算的兼容性矩阵（可选）
- `epistasis_result`: 上位性分析结果（可选）
- `optimizer`: 优化器配置
- `top_k`: 返回前 K 个推荐

# 算法
1. 计算每个公羊的综合评分
2. 检查约束条件
3. 按评分排序
4. 返回 Top-K 推荐

# 返回值
MatingRecommendation 对象
"""
function recommend_sire(
    dam_id::String,
    dam_geno::AbstractVector,
    dam_mito::AbstractVector,
    sires_geno::Matrix,
    sire_ids::Vector{String};
    dam_breed::String = "",
    compatibility_row::Union{Vector{Float64}, Nothing} = nothing,
    epistasis_scores::Union{Vector{Float64}, Nothing} = nothing,
    nuclear_mito_scores::Union{Vector{Float64}, Nothing} = nothing,
    optimizer::MatingOptimizer = MatingOptimizer(),
    top_k::Int = 3,
    verbose::Bool = false
)
    n_sires = size(sires_geno, 1)
    
    # 初始化评分
    scores = SCAScore[]
    
    for i in 1:n_sires
        sire_geno = sires_geno[i, :]
        sire_id = sire_ids[i]
        
        # 1. 计算近交系数
        f = estimate_inbreeding_coefficient(sire_geno, Vector{Int8}(dam_geno))
        
        # 跳过近交过高的配对
        if f > optimizer.max_inbreeding
            continue
        end
        
        # 2. 遗传距离检查
        gen_dist = _quick_genetic_distance(sire_geno, dam_geno)
        if gen_dist < optimizer.min_genetic_distance
            continue
        end
        
        # 3. 各分量评分
        # 兼容性
        if compatibility_row !== nothing && i <= length(compatibility_row)
            compat_score = compatibility_row[i]
        else
            compat_score = 0.5  # 默认中等
        end
        
        # 上位性
        if epistasis_scores !== nothing && i <= length(epistasis_scores)
            epi_score = epistasis_scores[i]
        else
            epi_score = 0.5
        end
        
        # 核-质兼容性
        if nuclear_mito_scores !== nothing && i <= length(nuclear_mito_scores)
            nm_score = nuclear_mito_scores[i]
        else
            nm_score = _estimate_nuclear_mito_compatibility(sire_geno, dam_mito)
        end
        
        # 4. 估计 SCA（简化版：基于遗传互补性）
        sca_value = _estimate_sca_from_genotypes(sire_geno, dam_geno)
        
        # 5. 综合评分
        score = SCAScore(
            sire_id = sire_id,
            dam_id = dam_id,
            sca_value = sca_value,
            compatibility_score = compat_score,
            epistasis_score = epi_score,
            nuclear_mito_score = nm_score,
            inbreeding_coefficient = f,
            weights = (sca=optimizer.weights.sca, 
                      compat=optimizer.weights.compatibility, 
                      epi=optimizer.weights.epistasis, 
                      nm=optimizer.weights.nuclear_mito)
        )
        
        push!(scores, score)
    end
    
    if isempty(scores)
        error("未找到符合条件的公羊")
    end
    
    # 按综合评分排序
    sort!(scores, by=x->x.composite_score, rev=true)
    
    # 取 Top-K
    recommended_sires = scores[1:min(top_k, length(scores))]
    
    return MatingRecommendation(
        dam_id = dam_id,
        dam_breed = dam_breed,
        recommended_sires = recommended_sires
    )
end

"""
快速遗传距离计算（内部函数）。
"""
function _quick_genetic_distance(geno1::AbstractVector, geno2::AbstractVector)
    n = min(length(geno1), length(geno2))
    diff_count = 0
    valid_count = 0
    
    for i in 1:n
        if geno1[i] >= 0 && geno2[i] >= 0
            if geno1[i] != geno2[i]
                diff_count += 1
            end
            valid_count += 1
        end
    end
    
    return valid_count > 0 ? diff_count / valid_count : 0.5
end

"""
从基因型估计 SCA（内部函数）。
"""
function _estimate_sca_from_genotypes(sire_geno::AbstractVector, dam_geno::AbstractVector)
    # 基于杂合度增加的估计
    # 更多杂合子位点 -> 更高杂种优势潜力
    n = min(length(sire_geno), length(dam_geno))
    het_count = 0
    valid_count = 0
    
    for i in 1:n
        s = sire_geno[i]
        d = dam_geno[i]
        
        if s >= 0 && d >= 0
            # 预期后代杂合概率
            if (s == 0 && d == 2) || (s == 2 && d == 0)
                het_count += 1  # 100% 杂合
            elseif s == 1 || d == 1
                het_count += 0.5  # 50% 杂合
            end
            valid_count += 1
        end
    end
    
    if valid_count == 0
        return 0.0
    end
    
    het_rate = het_count / valid_count
    
    # 转换为 SCA 值（居中）
    sca = (het_rate - 0.5) * 2  # 范围 [-1, 1]
    
    return sca
end

"""
估计核-质兼容性（内部函数）。
"""
function _estimate_nuclear_mito_compatibility(sire_geno::AbstractVector, dam_mito::AbstractVector)
    # 简化估计：基于特征相关性
    if isempty(dam_mito)
        return 0.5
    end
    
    # 假设兼容性与某些特定位点相关
    # 这里使用基因型均值作为代理
    sire_mean = mean(Float64.(filter(g -> g >= 0, sire_geno)))
    mito_mean = mean(dam_mito)
    
    # 中等相关 -> 高兼容性
    diff = abs(sire_mean - mito_mean)
    compatibility = 1.0 - min(diff, 1.0)
    
    return compatibility
end

# ═══════════════════════════════════════════════════════════════════════════════
# 群体选配
# ═══════════════════════════════════════════════════════════════════

"""
    generate_recommendations(sires_geno, dams_geno, dams_mito; ...) -> Vector{MatingRecommendation}

为整个母羊群生成选配推荐。

# 参数
- `sires_geno`: 公羊基因型矩阵
- `dams_geno`: 母羊基因型矩阵
- `dams_mito`: 母羊线粒体特征矩阵
- `sire_ids`: 公羊 ID
- `dam_ids`: 母羊 ID
- `compatibility_matrix`: 兼容性矩阵（可选）
- `optimizer`: 优化器配置
- `top_k`: 每只母羊的推荐数

# 返回值
所有母羊的推荐列表
"""
function generate_recommendations(
    sires_geno::Matrix,
    dams_geno::Matrix,
    dams_mito::AbstractMatrix;
    sire_ids::Vector{String} = String[],
    dam_ids::Vector{String} = String[],
    dam_breeds::Vector{String} = String[],
    compatibility_matrix::Union{Matrix{Float64}, Nothing} = nothing,
    epistasis_result::Union{EpistasisResult, Nothing} = nothing,
    optimizer::MatingOptimizer = MatingOptimizer(),
    top_k::Int = 3,
    verbose::Bool = true
)
    n_sires = size(sires_geno, 1)
    n_dams = size(dams_geno, 1)
    
    # 默认 ID
    if isempty(sire_ids)
        sire_ids = ["S$i" for i in 1:n_sires]
    end
    if isempty(dam_ids)
        dam_ids = ["D$j" for j in 1:n_dams]
    end
    if isempty(dam_breeds)
        dam_breeds = fill("Bayannur", n_dams)
    end
    
    verbose && println("生成选配推荐...")
    verbose && println("  公羊数: $n_sires, 母羊数: $n_dams")
    
    recommendations = MatingRecommendation[]
    
    for j in 1:n_dams
        dam_geno = dams_geno[j, :]
        dam_mito = dams_mito[j, :]
        dam_id = dam_ids[j]
        dam_breed = dam_breeds[j]
        
        # 获取兼容性行
        if compatibility_matrix !== nothing
            compat_row = compatibility_matrix[:, j]
        else
            compat_row = nothing
        end
        
        # 生成推荐
        rec = recommend_sire(
            dam_id,
            dam_geno,
            dam_mito,
            Matrix{Int8}(sires_geno),
            sire_ids;
            dam_breed = dam_breed,
            compatibility_row = compat_row,
            optimizer = optimizer,
            top_k = top_k
        )
        
        push!(recommendations, rec)
        
        if verbose && j % 100 == 0
            println("  完成 $j / $n_dams 只母羊")
        end
    end
    
    verbose && println("推荐生成完成！")
    
    return recommendations
end

# ═══════════════════════════════════════════════════════════════════════════════
# 群体优化选配
# ═══════════════════════════════════════════════════════════════════════════════

"""
    optimize_population_mating(sires_geno, dams_geno, dams_mito; strategy::Symbol=:greedy) -> Vector{Tuple{String, String}}

优化整体群体选配方案。

# 策略
- `:greedy`: 贪婪算法，按评分顺序分配
- `:hungarian`: 匈牙利算法，最大化总评分
- `:genetic`: 遗传算法优化

# 约束
- 公羊使用限制（可选）
- 近交限制
- 遗传多样性保持

# 返回值
最优选配方案 [(sire_id, dam_id), ...]
"""
function optimize_population_mating(
    sires_geno::Matrix,
    dams_geno::Matrix,
    dams_mito::AbstractMatrix;
    sire_ids::Vector{String} = String[],
    dam_ids::Vector{String} = String[],
    strategy::Symbol = :greedy,
    max_matings_per_sire::Int = 50,
    optimizer::MatingOptimizer = MatingOptimizer(),
    verbose::Bool = true
)
    n_sires = size(sires_geno, 1)
    n_dams = size(dams_geno, 1)
    
    if isempty(sire_ids)
        sire_ids = ["S$i" for i in 1:n_sires]
    end
    if isempty(dam_ids)
        dam_ids = ["D$j" for j in 1:n_dams]
    end
    
    verbose && println("优化群体选配方案 (策略: $strategy)...")
    
    if strategy == :greedy
        return _greedy_mating_optimization(
            sires_geno, dams_geno, dams_mito,
            sire_ids, dam_ids,
            max_matings_per_sire, optimizer
        )
    else
        error("不支持的策略: $strategy")
    end
end

"""
贪婪选配优化（内部函数）。
"""
function _greedy_mating_optimization(
    sires_geno::Matrix,
    dams_geno::Matrix,
    dams_mito::AbstractMatrix,
    sire_ids::Vector{String},
    dam_ids::Vector{String},
    max_matings_per_sire::Int,
    optimizer::MatingOptimizer
)
    n_sires = size(sires_geno, 1)
    n_dams = size(dams_geno, 1)
    
    # 计算所有配对评分
    pair_scores = []
    
    for i in 1:n_sires
        for j in 1:n_dams
            sire_geno = sires_geno[i, :]
            dam_geno = dams_geno[j, :]
            dam_mito = dams_mito[j, :]
            
            # 检查近交
            f = estimate_inbreeding_coefficient(sire_geno, Vector{Int8}(dam_geno))
            if f > optimizer.max_inbreeding
                continue
            end
            
            # 计算评分
            sca = _estimate_sca_from_genotypes(sire_geno, dam_geno)
            nm_compat = _estimate_nuclear_mito_compatibility(sire_geno, dam_mito)
            
            score = optimizer.weights.sca * sca + optimizer.weights.nuclear_mito * nm_compat
            
            push!(pair_scores, (i=i, j=j, score=score))
        end
    end
    
    # 按评分排序
    sort!(pair_scores, by=x->x.score, rev=true)
    
    # 贪婪分配
    sire_usage = zeros(Int, n_sires)
    dam_assigned = falses(n_dams)
    mating_plan = Tuple{String, String}[]
    
    for pair in pair_scores
        if dam_assigned[pair.j]
            continue
        end
        if sire_usage[pair.i] >= max_matings_per_sire
            continue
        end
        
        push!(mating_plan, (sire_ids[pair.i], dam_ids[pair.j]))
        sire_usage[pair.i] += 1
        dam_assigned[pair.j] = true
        
        if length(mating_plan) >= n_dams
            break
        end
    end
    
    return mating_plan
end

# ═══════════════════════════════════════════════════════════════════════════════
# 报告生成
# ═══════════════════════════════════════════════════════════════════════════════

"""
    generate_mating_report(recommendations::Vector{MatingRecommendation}; output_path::String) -> Dict

生成选配推荐报告。

# 报告内容
1. 总体统计
2. 各母羊的推荐详情
3. 公羊使用频率统计
4. 风险预警汇总
"""
function generate_mating_report(
    recommendations::Vector{MatingRecommendation};
    output_path::Union{String, Nothing} = nothing
)
    n_dams = length(recommendations)
    
    # 统计
    sire_usage = Dict{String, Int}()
    total_warnings = 0
    avg_composite_score = 0.0
    
    for rec in recommendations
        sire_id = rec.top_sire.sire_id
        sire_usage[sire_id] = get(sire_usage, sire_id, 0) + 1
        total_warnings += length(rec.warnings)
        avg_composite_score += rec.top_sire.composite_score
    end
    avg_composite_score /= n_dams
    
    # 最常用公羊
    top_sires = sort(collect(sire_usage), by=x->x[2], rev=true)
    
    report = Dict{Symbol, Any}(
        :n_dams => n_dams,
        :n_sires_used => length(sire_usage),
        :avg_composite_score => round(avg_composite_score, digits=4),
        :total_warnings => total_warnings,
        :top_5_sires => top_sires[1:min(5, length(top_sires))],
        :recommendations => recommendations
    )
    
    if output_path !== nothing
        # 保存报告（简化输出）
        open(output_path, "w") do io
            println(io, "=" ^ 60)
            println(io, "        精准选配推荐报告")
            println(io, "=" ^ 60)
            println(io)
            println(io, "总体统计:")
            println(io, "  母羊数量: $(report[:n_dams])")
            println(io, "  使用公羊数: $(report[:n_sires_used])")
            println(io, "  平均综合评分: $(report[:avg_composite_score])")
            println(io, "  警告总数: $(report[:total_warnings])")
            println(io)
            println(io, "最常用公羊 (Top 5):")
            for (sire, count) in report[:top_5_sires]
                println(io, "  $sire: $count 次")
            end
        end
        
        @info "报告已保存至 $output_path"
    end
    
    return report
end
