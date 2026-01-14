# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        EpistasisDetection.jl                                  ║
# ║                       上位性互作检测模块                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
上位性互作检测模块

全基因组上位性扫描和互作模块识别：
1. 成对互作检测
2. 高阶互作检测
3. 互作网络构建
4. 功能模块识别

上位性类型：
- 加性×加性 (A×A)
- 显性×显性 (D×D)
- 加性×显性 (A×D)
"""

using LinearAlgebra
using Statistics
using SparseArrays

# ═══════════════════════════════════════════════════════════════════════════════
# 上位性类型定义
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EpistasisType

上位性互作类型枚举。
"""
@enum EpistasisType begin
    ADDITIVE_ADDITIVE    # 加性×加性
    ADDITIVE_DOMINANCE   # 加性×显性
    DOMINANCE_ADDITIVE   # 显性×加性
    DOMINANCE_DOMINANCE  # 显性×显性
end

"""
    PairwiseEpistasis

成对上位性结果。

# 字段
- `locus1::String`: 位点1 ID
- `locus2::String`: 位点2 ID
- `epistasis_type::EpistasisType`: 互作类型
- `effect::Float64`: 互作效应大小
- `variance_explained::Float64`: 解释的表型方差比例
- `pvalue::Float64`: 统计显著性
- `beta_interaction::Float64`: 互作回归系数
"""
struct PairwiseEpistasis
    locus1::String
    locus2::String
    epistasis_type::EpistasisType
    effect::Float64
    variance_explained::Float64
    pvalue::Float64
    beta_interaction::Float64
    
    function PairwiseEpistasis(;
        locus1::String,
        locus2::String,
        epistasis_type::EpistasisType = ADDITIVE_ADDITIVE,
        effect::Float64 = 0.0,
        variance_explained::Float64 = 0.0,
        pvalue::Float64 = 1.0,
        beta_interaction::Float64 = 0.0
    )
        new(locus1, locus2, epistasis_type, effect, variance_explained, pvalue, beta_interaction)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 成对上位性检测
# ═══════════════════════════════════════════════════════════════════════════════

"""
    screen_pairwise_interactions(genotypes::Matrix, phenotypes::Vector, marker_ids::Vector{String}; ...) -> Vector{PairwiseEpistasis}

全基因组成对上位性扫描。

# 参数
- `genotypes`: 基因型矩阵 (n × p)
- `phenotypes`: 表型向量 (n)
- `marker_ids`: 标记ID
- `method`: 检测方法 (:wald, :lrt, :exhaustive)
- `pvalue_threshold`: p值阈值
- `maf_filter`: MAF过滤阈值

# 模型
y = μ + β₁g₁ + β₂g₂ + β₁₂(g₁×g₂) + ε

检验 H₀: β₁₂ = 0

# 返回值
显著上位性互作列表
"""
function screen_pairwise_interactions(
    genotypes::AbstractMatrix{T},
    phenotypes::AbstractVector{T},
    marker_ids::Vector{String};
    method::Symbol = :wald,
    pvalue_threshold::Float64 = 1e-5,
    maf_filter::Float64 = 0.01,
    max_pairs::Int = 100000,
    verbose::Bool = true
) where T<:AbstractFloat
    n, p = size(genotypes)
    @assert length(phenotypes) == n "表型长度必须等于个体数"
    
    # 预筛选：移除低 MAF 位点
    valid_markers = Int[]
    for j in 1:p
        maf = _calculate_maf(genotypes[:, j])
        if maf >= maf_filter
            push!(valid_markers, j)
        end
    end
    
    verbose && println("通过 MAF 筛选的位点数: $(length(valid_markers)) / $p")
    
    # 计算总配对数
    n_pairs = length(valid_markers) * (length(valid_markers) - 1) ÷ 2
    
    if n_pairs > max_pairs
        verbose && println("配对数超过限制，随机采样 $max_pairs 对")
        sample_pairs = true
    else
        sample_pairs = false
    end
    
    significant_pairs = PairwiseEpistasis[]
    n_tested = 0
    
    # 标准化表型
    y = (phenotypes .- mean(phenotypes)) ./ std(phenotypes)
    
    for (idx1, i) in enumerate(valid_markers)
        for j in valid_markers[(idx1+1):end]
            if sample_pairs && rand() > max_pairs / n_pairs
                continue
            end
            
            n_tested += 1
            
            # 获取基因型
            g1 = genotypes[:, i]
            g2 = genotypes[:, j]
            
            # 计算互作项
            g_int = g1 .* g2
            
            # 构建设计矩阵
            X = hcat(ones(n), g1, g2, g_int)
            
            # 拟合模型并检验互作效应
            result = _test_interaction(X, y, method)
            
            if result.pvalue < pvalue_threshold
                epi = PairwiseEpistasis(
                    locus1 = marker_ids[i],
                    locus2 = marker_ids[j],
                    epistasis_type = ADDITIVE_ADDITIVE,
                    effect = abs(result.beta),
                    variance_explained = result.r2,
                    pvalue = result.pvalue,
                    beta_interaction = result.beta
                )
                push!(significant_pairs, epi)
            end
            
            if verbose && n_tested % 10000 == 0
                println("  已测试 $n_tested 对，发现 $(length(significant_pairs)) 个显著互作")
            end
        end
    end
    
    # 按 p 值排序
    sort!(significant_pairs, by=x->x.pvalue)
    
    verbose && println("检测完成。总计测试 $n_tested 对，发现 $(length(significant_pairs)) 个显著互作")
    
    return significant_pairs
end

"""
互作效应检验（内部函数）。
"""
function _test_interaction(X::AbstractMatrix, y::AbstractVector, method::Symbol)
    n, p = size(X)
    
    try
        # OLS 拟合
        beta = X \ y
        y_pred = X * beta
        residuals = y - y_pred
        
        # 残差方差
        sigma2 = sum(residuals.^2) / (n - p)
        
        # 计算 R²
        ss_total = sum((y .- mean(y)).^2)
        ss_residual = sum(residuals.^2)
        r2 = 1 - ss_residual / ss_total
        
        if method == :wald
            # Wald 检验：检验最后一个系数（互作项）
            XtX_inv = inv(X' * X)
            se = sqrt(sigma2 * XtX_inv[p, p])
            
            if se > 1e-10
                z = beta[p] / se
                pvalue = 2 * (1 - _normal_cdf(abs(z)))
            else
                pvalue = 1.0
            end
        elseif method == :lrt
            # 似然比检验
            # 完整模型 vs 无互作项模型
            X_reduced = X[:, 1:p-1]
            beta_reduced = X_reduced \ y
            y_pred_reduced = X_reduced * beta_reduced
            ss_residual_reduced = sum((y - y_pred_reduced).^2)
            
            # LRT 统计量
            lrt = n * log(ss_residual_reduced / ss_residual)
            pvalue = 1 - _chi2_cdf(lrt, 1)
        else
            pvalue = 1.0
        end
        
        return (beta=beta[p], pvalue=pvalue, r2=r2)
        
    catch e
        return (beta=0.0, pvalue=1.0, r2=0.0)
    end
end

"""
正态分布 CDF。
"""
function _normal_cdf(x::Float64)
    return 0.5 * (1 + erf(x / sqrt(2)))
end

"""
卡方分布 CDF (df=1 的近似)。
"""
function _chi2_cdf(x::Float64, df::Int)
    if x <= 0
        return 0.0
    end
    # 使用正态近似 (Wilson-Hilferty 变换)
    z = ((x / df)^(1/3) - (1 - 2/(9*df))) / sqrt(2/(9*df))
    return _normal_cdf(z)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 全基因组上位性分析
# ═══════════════════════════════════════════════════════════════════════════════

"""
    detect_epistasis_genome_wide(sires_geno, dams_geno, phenotypes, marker_ids; ...) -> EpistasisResult

全基因组上位性检测（整合双塔网络和 Hessian 分析）。

# 策略
1. 使用双塔网络学习父本-母本互作模式
2. 通过 Hessian 矩阵识别显著互作位点
3. 验证统计显著性
4. 功能注释和通路分析
"""
function detect_epistasis_genome_wide(
    sires_geno::Matrix{Float64},
    dams_geno::Matrix{Float64},
    mito_features::Matrix{Float64},
    phenotypes::Vector{Float64},
    sire_marker_ids::Vector{String},
    dam_marker_ids::Vector{String};
    config::DualTowerConfig = DualTowerConfig(
        sire_input_dim = size(sires_geno, 2),
        dam_input_dim = size(dams_geno, 2),
        mito_input_dim = size(mito_features, 2)
    ),
    n_train_epochs::Int = 50,
    verbose::Bool = true
)
    verbose && println("=" ^ 60)
    verbose && println("全基因组上位性检测")
    verbose && println("=" ^ 60)
    
    n_pairs = size(phenotypes, 1)
    
    # 1. 构建和训练双塔网络
    verbose && println("\n1. 构建双塔神经网络...")
    network = build_dual_tower_network(config)
    
    verbose && println("\n2. 训练网络...")
    train_model!(
        network,
        sires_geno, dams_geno, mito_features, phenotypes;
        config = TrainingConfig(n_epochs=n_train_epochs),
        verbose = verbose
    )
    
    # 2. 批量 Hessian 分析
    verbose && println("\n3. 计算互作 Hessian 矩阵...")
    hessian_result = batch_hessian_analysis(
        network,
        sires_geno, dams_geno, mito_features;
        sire_loci = sire_marker_ids,
        dam_loci = dam_marker_ids,
        verbose = verbose
    )
    
    # 3. 核-质互作分析
    verbose && println("\n4. 提取核-质上位性...")
    nuclear_mito = analyze_nuclear_mito_epistasis(hessian_result)
    
    verbose && println("  发现 $(length(nuclear_mito)) 个核-质互作")
    
    # 4. 构建结果
    verbose && println("\n5. 整合分析结果...")
    
    # 通路富集（简化版）
    pathway_enrichment = _simple_pathway_enrichment(hessian_result.significant_interactions)
    
    # 模型指标
    model_metrics = Dict{Symbol, Float64}(
        :n_significant => Float64(hessian_result.n_significant),
        :sparsity => hessian_result.sparsity,
        :mean_effect => mean([abs(i.effect_size) for i in hessian_result.significant_interactions])
    )
    
    result = EpistasisResult(
        hessian_analysis = hessian_result,
        nuclear_mito_interactions = nuclear_mito,
        pathway_enrichment = pathway_enrichment,
        model_metrics = model_metrics
    )
    
    verbose && println("\n分析完成！")
    verbose && println("  显著互作数: $(hessian_result.n_significant)")
    verbose && println("  核-质互作数: $(length(nuclear_mito))")
    verbose && println("=" ^ 60)
    
    return result
end

"""
简单通路富集分析（内部函数）。
"""
function _simple_pathway_enrichment(interactions::Vector{InteractionSite})
    pathway_counts = Dict{String, Int}()
    
    # 预定义通路关键词
    pathways = Dict(
        "energy_metabolism" => ["atp", "cox", "nd", "cytb", "oxphos"],
        "growth" => ["gh", "igf", "gdf", "myostatin"],
        "muscle_development" => ["myo", "actin", "myosin"],
        "immune" => ["mhc", "hla", "il", "tnf"],
        "reproduction" => ["fsh", "lh", "gdf9", "bmp15"]
    )
    
    for interaction in interactions
        loci = lowercase(interaction.sire_locus * " " * interaction.dam_locus)
        
        for (pathway, keywords) in pathways
            if any(kw -> occursin(kw, loci), keywords)
                pathway_counts[pathway] = get(pathway_counts, pathway, 0) + 1
            end
        end
    end
    
    # 转换为富集分数
    total = length(interactions)
    enrichment = Dict{String, Float64}()
    
    for (pathway, count) in pathway_counts
        enrichment[pathway] = count / max(total, 1)
    end
    
    return enrichment
end

# ═══════════════════════════════════════════════════════════════════════════════
# 互作模块识别
# ═══════════════════════════════════════════════════════════════════════════════

"""
    identify_interaction_modules(epistasis_pairs::Vector{PairwiseEpistasis}; ...) -> Vector{Vector{String}}

识别上位性互作模块（高度互联的位点群）。

# 方法
基于图聚类识别密集连接的互作子网络。
"""
function identify_interaction_modules(
    epistasis_pairs::Vector{PairwiseEpistasis};
    min_module_size::Int = 3,
    correlation_threshold::Float64 = 0.5
)
    if length(epistasis_pairs) < min_module_size
        return Vector{Vector{String}}()
    end
    
    # 构建邻接图
    all_loci = unique(vcat([p.locus1 for p in epistasis_pairs], [p.locus2 for p in epistasis_pairs]))
    locus_to_idx = Dict(locus => i for (i, locus) in enumerate(all_loci))
    n = length(all_loci)
    
    adj = zeros(n, n)
    for pair in epistasis_pairs
        i = locus_to_idx[pair.locus1]
        j = locus_to_idx[pair.locus2]
        adj[i, j] = abs(pair.effect)
        adj[j, i] = abs(pair.effect)
    end
    
    # 简单聚类：贪婪模块扩展
    modules = Vector{Vector{String}}()
    assigned = falses(n)
    
    # 按度数降序处理
    degrees = vec(sum(adj .> 0, dims=2))
    order = sortperm(degrees, rev=true)
    
    for seed in order
        if assigned[seed]
            continue
        end
        
        # 从种子开始扩展模块
        module_indices = [seed]
        assigned[seed] = true
        
        # 贪婪加入邻居
        for _ in 1:(n-1)
            best_neighbor = 0
            best_score = 0.0
            
            for j in 1:n
                if assigned[j]
                    continue
                end
                
                # 计算与当前模块的连接强度
                connections = sum(adj[module_indices, j])
                if connections > best_score
                    best_score = connections
                    best_neighbor = j
                end
            end
            
            if best_neighbor > 0 && best_score > correlation_threshold * length(module_indices)
                push!(module_indices, best_neighbor)
                assigned[best_neighbor] = true
            else
                break
            end
        end
        
        if length(module_indices) >= min_module_size
            push!(modules, [all_loci[i] for i in module_indices])
        end
    end
    
    return modules
end

"""
    calculate_epistasis_statistics(result::EpistasisResult) -> Dict{Symbol, Any}

计算上位性分析的汇总统计。
"""
function calculate_epistasis_statistics(result::EpistasisResult)
    interactions = result.hessian_analysis.significant_interactions
    
    if isempty(interactions)
        return Dict{Symbol, Any}(
            :n_interactions => 0,
            :n_synergistic => 0,
            :n_antagonistic => 0,
            :mean_effect => 0.0,
            :max_effect => 0.0
        )
    end
    
    effects = [abs(i.effect_size) for i in interactions]
    synergistic = count(i -> i.interaction_type == :synergistic, interactions)
    antagonistic = count(i -> i.interaction_type == :antagonistic, interactions)
    
    return Dict{Symbol, Any}(
        :n_interactions => length(interactions),
        :n_synergistic => synergistic,
        :n_antagonistic => antagonistic,
        :mean_effect => mean(effects),
        :median_effect => length(effects) > 0 ? sort(effects)[length(effects) ÷ 2 + 1] : 0.0,
        :max_effect => maximum(effects),
        :std_effect => std(effects),
        :n_nuclear_mito => length(result.nuclear_mito_interactions),
        :top_pathways => sort(collect(result.pathway_enrichment), by=x->x[2], rev=true)
    )
end

"""
    visualize_epistasis_network(result::EpistasisResult) -> Dict{Symbol, Any}

生成上位性网络可视化数据。
"""
function visualize_epistasis_network(result::EpistasisResult; max_edges::Int = 100)
    interactions = result.hessian_analysis.significant_interactions
    
    # 限制边数
    if length(interactions) > max_edges
        interactions = interactions[1:max_edges]
    end
    
    # 构建节点和边
    nodes = Set{String}()
    edges = []
    
    for i in interactions
        push!(nodes, i.sire_locus)
        push!(nodes, i.dam_locus)
        push!(edges, Dict(
            :source => i.sire_locus,
            :target => i.dam_locus,
            :weight => abs(i.effect_size),
            :type => i.interaction_type,
            :is_nuclear_mito => i.is_nuclear_mito
        ))
    end
    
    return Dict{Symbol, Any}(
        :nodes => collect(nodes),
        :edges => edges,
        :n_nodes => length(nodes),
        :n_edges => length(edges)
    )
end
