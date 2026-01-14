# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      RareVariantDetection.jl                                  ║
# ║                       稀有变异检测与分析                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
稀有变异检测模块

核心概念："特洛伊木马"效应
- 引进品种携带的特有稀有变异，在本地群体中不存在
- 这些变异可能与本地母羊的遗传背景产生意外的互作
- 有利互作：杂种优势增强
- 不利互作：杂交衰退风险

稀有变异定义：MAF < 0.01（或自定义阈值）
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 稀有变异定义
# ═══════════════════════════════════════════════════════════════════════════════

"""
    RareVariant

稀有变异结构。

# 字段
- `id::String`: 变异ID (chr:pos:ref:alt 或 rsID)
- `chromosome::String`: 染色体
- `position::Int`: 位置
- `ref_allele::String`: 参考等位基因
- `alt_allele::String`: 替代等位基因
- `maf::Float64`: 次等位基因频率
- `gene::String`: 所在基因
- `annotation::String`: 功能注释
- `impact::Symbol`: 影响程度 (:high, :moderate, :low, :modifier)
- `breed_specific::Bool`: 是否为品种特有
"""
struct RareVariant
    id::String
    chromosome::String
    position::Int
    ref_allele::String
    alt_allele::String
    maf::Float64
    gene::String
    annotation::String
    impact::Symbol
    breed_specific::Bool
    
    function RareVariant(;
        id::String,
        chromosome::String = "",
        position::Int = 0,
        ref_allele::String = "",
        alt_allele::String = "",
        maf::Float64 = 0.0,
        gene::String = "",
        annotation::String = "",
        impact::Symbol = :modifier,
        breed_specific::Bool = false
    )
        @assert 0 <= maf <= 0.5 "MAF 必须在 [0, 0.5] 范围内"
        @assert impact ∈ [:high, :moderate, :low, :modifier] "无效的影响程度"
        new(id, chromosome, position, ref_allele, alt_allele, maf, gene, annotation, impact, breed_specific)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 稀有变异检测
# ═══════════════════════════════════════════════════════════════════════════════

"""
    detect_rare_variants(genotypes::Matrix, marker_ids::Vector{String}; maf_threshold::Float64=0.01) -> Vector{RareVariant}

从基因型矩阵中检测稀有变异。

# 参数
- `genotypes`: 基因型矩阵 (n_individuals × n_markers)
- `marker_ids`: 标记ID列表
- `maf_threshold`: MAF 阈值（默认 0.01）

# 返回值
稀有变异列表

# 示例
```julia
rare = detect_rare_variants(G, marker_ids; maf_threshold=0.01)
println("检测到 \$(length(rare)) 个稀有变异")
```
"""
function detect_rare_variants(
    genotypes::AbstractMatrix,
    marker_ids::Vector{String};
    maf_threshold::Float64 = 0.01,
    min_call_rate::Float64 = 0.9
)
    n_ind, n_markers = size(genotypes)
    rare_variants = RareVariant[]
    
    for j in 1:n_markers
        col = genotypes[:, j]
        
        # 计算 call rate
        if eltype(col) <: Integer
            valid_mask = col .>= 0
        else
            valid_mask = .!isnan.(col)
        end
        call_rate = sum(valid_mask) / n_ind
        
        if call_rate < min_call_rate
            continue
        end
        
        # 计算 MAF
        valid_geno = col[valid_mask]
        if eltype(valid_geno) <: Integer
            allele_sum = sum(valid_geno)
            total_alleles = 2 * sum(valid_mask)
        else
            allele_sum = sum(valid_geno)
            total_alleles = 2 * sum(valid_mask)
        end
        
        af = allele_sum / total_alleles
        maf = min(af, 1.0 - af)
        
        if maf <= maf_threshold && maf > 0
            # 解析标记ID获取位置信息
            chr, pos, ref, alt, gene = _parse_marker_id(marker_ids[j])
            
            # 确定影响程度（简化逻辑）
            impact = _infer_impact(marker_ids[j])
            
            rv = RareVariant(
                id = marker_ids[j],
                chromosome = chr,
                position = pos,
                ref_allele = ref,
                alt_allele = alt,
                maf = maf,
                gene = gene,
                annotation = "",
                impact = impact,
                breed_specific = false
            )
            push!(rare_variants, rv)
        end
    end
    
    # 按 MAF 排序
    sort!(rare_variants, by=x->x.maf)
    
    return rare_variants
end

"""
解析标记ID（内部函数）。
"""
function _parse_marker_id(marker_id::String)
    # 尝试解析格式: chr:pos:ref:alt 或 chr:pos 或 gene:variant
    parts = split(marker_id, ":")
    
    if length(parts) >= 2
        chr = String(parts[1])
        try
            pos = parse(Int, parts[2])
        catch
            pos = 0
        end
        ref = length(parts) >= 3 ? String(parts[3]) : ""
        alt = length(parts) >= 4 ? String(parts[4]) : ""
        gene = length(parts) >= 5 ? String(parts[5]) : ""
    else
        chr = ""
        pos = 0
        ref = ""
        alt = ""
        gene = marker_id
    end
    
    return chr, pos, ref, alt, gene
end

"""
推断变异影响程度（内部函数）。
"""
function _infer_impact(marker_id::String)
    marker_lower = lowercase(marker_id)
    
    if occursin("frameshift", marker_lower) || occursin("stop", marker_lower) ||
       occursin("splice", marker_lower)
        return :high
    elseif occursin("missense", marker_lower) || occursin("nonsynonymous", marker_lower)
        return :moderate
    elseif occursin("synonymous", marker_lower)
        return :low
    else
        return :modifier
    end
end

"""
    filter_rare_variants(variants::Vector{RareVariant}; criteria...) -> Vector{RareVariant}

根据条件筛选稀有变异。

# 可选条件
- `max_maf::Float64`: 最大 MAF
- `min_impact::Symbol`: 最小影响程度
- `genes::Vector{String}`: 目标基因列表
- `breed_specific_only::Bool`: 仅品种特有变异
"""
function filter_rare_variants(
    variants::Vector{RareVariant};
    max_maf::Float64 = 0.01,
    min_impact::Union{Symbol, Nothing} = nothing,
    genes::Vector{String} = String[],
    breed_specific_only::Bool = false
)
    filtered = copy(variants)
    
    # MAF 筛选
    filter!(v -> v.maf <= max_maf, filtered)
    
    # 影响程度筛选
    if min_impact !== nothing
        impact_order = Dict(:high => 4, :moderate => 3, :low => 2, :modifier => 1)
        min_level = impact_order[min_impact]
        filter!(v -> impact_order[v.impact] >= min_level, filtered)
    end
    
    # 基因筛选
    if !isempty(genes)
        filter!(v -> v.gene ∈ genes, filtered)
    end
    
    # 品种特有筛选
    if breed_specific_only
        filter!(v -> v.breed_specific, filtered)
    end
    
    return filtered
end

# ═══════════════════════════════════════════════════════════════════════════════
# 品种特有变异分类
# ═══════════════════════════════════════════════════════════════════════════════

"""
    classify_breed_specific_variants(sire_pop_geno, dam_pop_geno, marker_ids) -> NamedTuple

分类品种特有变异。

# 返回值
- `sire_specific`: 父本品种特有变异（在母本群中 MAF = 0）
- `dam_specific`: 母本品种特有变异
- `shared_rare`: 双方都有的稀有变异
- `divergent`: 双方频率显著不同的变异
"""
function classify_breed_specific_variants(
    sire_pop_geno::AbstractMatrix,
    dam_pop_geno::AbstractMatrix,
    marker_ids::Vector{String};
    maf_threshold::Float64 = 0.01,
    divergence_threshold::Float64 = 0.3
)
    n_markers = size(sire_pop_geno, 2)
    @assert size(dam_pop_geno, 2) == n_markers "标记数必须相同"
    
    sire_specific = RareVariant[]
    dam_specific = RareVariant[]
    shared_rare = RareVariant[]
    divergent = String[]
    
    for j in 1:n_markers
        # 计算各群体的 MAF
        sire_maf = _calculate_maf(sire_pop_geno[:, j])
        dam_maf = _calculate_maf(dam_pop_geno[:, j])
        
        # 分类
        if sire_maf > 0 && sire_maf <= maf_threshold && dam_maf == 0
            # 父本特有
            chr, pos, ref, alt, gene = _parse_marker_id(marker_ids[j])
            push!(sire_specific, RareVariant(
                id=marker_ids[j], chromosome=chr, position=pos,
                ref_allele=ref, alt_allele=alt, maf=sire_maf,
                gene=gene, breed_specific=true, impact=_infer_impact(marker_ids[j])
            ))
        elseif dam_maf > 0 && dam_maf <= maf_threshold && sire_maf == 0
            # 母本特有
            chr, pos, ref, alt, gene = _parse_marker_id(marker_ids[j])
            push!(dam_specific, RareVariant(
                id=marker_ids[j], chromosome=chr, position=pos,
                ref_allele=ref, alt_allele=alt, maf=dam_maf,
                gene=gene, breed_specific=true, impact=_infer_impact(marker_ids[j])
            ))
        elseif sire_maf > 0 && sire_maf <= maf_threshold && dam_maf > 0 && dam_maf <= maf_threshold
            # 共有稀有
            chr, pos, ref, alt, gene = _parse_marker_id(marker_ids[j])
            push!(shared_rare, RareVariant(
                id=marker_ids[j], chromosome=chr, position=pos,
                ref_allele=ref, alt_allele=alt, maf=(sire_maf + dam_maf) / 2,
                gene=gene, breed_specific=false, impact=_infer_impact(marker_ids[j])
            ))
        end
        
        # 频率显著分化
        if abs(sire_maf - dam_maf) > divergence_threshold
            push!(divergent, marker_ids[j])
        end
    end
    
    return (
        sire_specific = sire_specific,
        dam_specific = dam_specific,
        shared_rare = shared_rare,
        divergent = divergent
    )
end

"""
计算 MAF（内部函数）。
"""
function _calculate_maf(geno_col::AbstractVector)
    if eltype(geno_col) <: Integer
        valid = geno_col[geno_col .>= 0]
    else
        valid = geno_col[.!isnan.(geno_col)]
    end
    
    if isempty(valid)
        return 0.0
    end
    
    af = sum(valid) / (2 * length(valid))
    return min(af, 1.0 - af)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 特洛伊木马效应评估
# ═══════════════════════════════════════════════════════════════════════════════

"""
    assess_trojan_horse_effect(sire_specific_variants, hessian_result) -> Dict{String, Float64}

评估"特洛伊木马"效应。

父本特有稀有变异进入母本遗传背景后的潜在影响。

# 分析内容
1. 与显著互作位点的重叠
2. 在代谢/发育通路中的富集
3. 与核-质互作基因的关联

# 返回值
各变异的"特洛伊木马"风险/收益评分
"""
function assess_trojan_horse_effect(
    sire_specific_variants::Vector{RareVariant},
    hessian_result::HessianAnalysisResult;
    beneficial_pathways::Vector{String} = ["growth", "muscle", "feed_efficiency"],
    harmful_pathways::Vector{String} = ["stress", "disease", "inflammation"]
)
    trojan_scores = Dict{String, Float64}()
    
    significant_interactions = hessian_result.significant_interactions
    sire_loci_in_hessian = Set(hessian_result.sire_loci)
    
    for variant in sire_specific_variants
        score = 0.0
        
        # 检查是否参与显著互作
        if variant.id ∈ sire_loci_in_hessian
            related_interactions = filter(i -> i.sire_locus == variant.id, significant_interactions)
            
            for interaction in related_interactions
                if interaction.interaction_type == :synergistic
                    score += interaction.effect_size  # 有利
                else
                    score -= interaction.effect_size  # 不利
                end
            end
        end
        
        # 根据影响程度调整
        impact_modifier = Dict(:high => 2.0, :moderate => 1.5, :low => 1.0, :modifier => 0.5)
        score *= impact_modifier[variant.impact]
        
        # 根据基因功能调整
        gene_lower = lowercase(variant.gene)
        for pathway in beneficial_pathways
            if occursin(pathway, gene_lower)
                score += 0.5
            end
        end
        for pathway in harmful_pathways
            if occursin(pathway, gene_lower)
                score -= 0.5
            end
        end
        
        trojan_scores[variant.id] = score
    end
    
    return trojan_scores
end

"""
    annotate_variant_function(variant::RareVariant; database::Symbol=:default) -> String

注释变异功能。

# 数据库
- `:default`: 内置基因功能数据库
- `:go`: Gene Ontology
- `:kegg`: KEGG Pathway
"""
function annotate_variant_function(
    variant::RareVariant;
    database::Symbol = :default
)
    # 简化实现：基于基因名称推断功能
    gene_lower = lowercase(variant.gene)
    
    # 生长相关
    if any(g -> occursin(g, gene_lower), ["gh", "igf", "myostatin", "gdf", "growth"])
        return "生长调控"
    end
    
    # 肌肉发育
    if any(g -> occursin(g, gene_lower), ["myo", "actin", "myosin", "muscle"])
        return "肌肉发育"
    end
    
    # 能量代谢
    if any(g -> occursin(g, gene_lower), ["atp", "cox", "nd", "cytb", "oxphos"])
        return "能量代谢"
    end
    
    # 免疫相关
    if any(g -> occursin(g, gene_lower), ["mhc", "hla", "il", "tnf", "immune"])
        return "免疫功能"
    end
    
    # 繁殖相关
    if any(g -> occursin(g, gene_lower), ["fsh", "lh", "gdf9", "bmp15", "reprod"])
        return "繁殖功能"
    end
    
    return "功能未知"
end
