# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                     NuclearMitoInteraction.jl                                 ║
# ║                       核-质协同分析                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
核-质协同分析模块

核心科学问题：
揭示引进种公羊的核基因变异如何与蒙古系母羊的线粒体"完美适配"，
驱动高效的能量代谢（ATP生成）。

核-质互作（Nuclear-Mitochondrial Epistasis, NEMP）机制：
1. 线粒体编码的氧化磷酸化复合物亚基
2. 核编码的线粒体蛋白
3. 协调呼吸链效率的调控网络

关键基因：
- 复合物 I: ND1-6, NDUFA, NDUFB 等
- 复合物 III: CYTB, UQCRB 等
- 复合物 IV: COX1-3, COX4-8 等
- 复合物 V: ATP6, ATP8, ATP5A-G 等
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 线粒体单倍群分类
# ═══════════════════════════════════════════════════════════════════════════════

"""
    MitoHaplogroup

线粒体单倍群结构。

# 字段
- `name::String`: 单倍群名称
- `defining_snps::Dict{String, Char}`: 定义性 SNP
- `geographic_origin::String`: 地理起源
- `adaptation_traits::Vector{String}`: 相关适应性状
"""
struct MitoHaplogroup
    name::String
    defining_snps::Dict{String, Char}
    geographic_origin::String
    adaptation_traits::Vector{String}
    
    function MitoHaplogroup(;
        name::String,
        defining_snps::Dict{String, Char} = Dict{String, Char}(),
        geographic_origin::String = "",
        adaptation_traits::Vector{String} = String[]
    )
        new(name, defining_snps, geographic_origin, adaptation_traits)
    end
end

# 预定义绵羊主要单倍群
const SHEEP_HAPLOGROUPS = Dict{String, MitoHaplogroup}(
    "A" => MitoHaplogroup(
        name = "A",
        geographic_origin = "亚洲",
        adaptation_traits = ["耐寒", "高海拔适应"]
    ),
    "B" => MitoHaplogroup(
        name = "B",
        geographic_origin = "中东/近东",
        adaptation_traits = ["耐热", "干旱适应"]
    ),
    "C" => MitoHaplogroup(
        name = "C",
        geographic_origin = "欧洲",
        adaptation_traits = ["温带适应"]
    ),
    "D" => MitoHaplogroup(
        name = "D",
        geographic_origin = "非洲",
        adaptation_traits = ["热带适应"]
    ),
    "E" => MitoHaplogroup(
        name = "E",
        geographic_origin = "中亚",
        adaptation_traits = ["高原适应", "强健体质"]
    )
)

"""
    classify_mito_haplogroup(mito_sequence::String) -> MitoHaplogroup

根据线粒体序列分类单倍群。

# 分类策略
基于控制区 (D-loop) 和编码区关键位点的 SNP 组合判定。
"""
function classify_mito_haplogroup(
    mito_snps::Dict{String, Char}
)
    # 简化的单倍群分类逻辑
    # 实际应基于大量已知序列的系统发育分析
    
    for (hg_name, hg) in SHEEP_HAPLOGROUPS
        if !isempty(hg.defining_snps)
            match_count = 0
            for (pos, allele) in hg.defining_snps
                if get(mito_snps, pos, ' ') == allele
                    match_count += 1
                end
            end
            if match_count == length(hg.defining_snps)
                return hg
            end
        end
    end
    
    # 默认返回单倍群 A（蒙古系）
    return SHEEP_HAPLOGROUPS["A"]
end

"""
    classify_mito_haplogroup(mito_features::AbstractVector) -> String

基于特征向量推断单倍群（简化版本）。
"""
function classify_mito_haplogroup(mito_features::AbstractVector{T}) where T<:AbstractFloat
    # 使用特征向量的前几个主成分进行分类
    # 简化：基于特征均值判断
    mean_val = mean(mito_features)
    
    if mean_val < -0.5
        return "A"
    elseif mean_val < 0.0
        return "B"
    elseif mean_val < 0.5
        return "C"
    else
        return "E"
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 氧化磷酸化复合物分析
# ═══════════════════════════════════════════════════════════════════════════════

# OXPHOS 复合物基因列表
const COMPLEX_I_MITO = ["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"]
const COMPLEX_I_NUCLEAR = ["NDUFA1", "NDUFA2", "NDUFA3", "NDUFB1", "NDUFB2", "NDUFS1", "NDUFS2"]
const COMPLEX_III_MITO = ["CYTB"]
const COMPLEX_III_NUCLEAR = ["UQCRB", "UQCRC1", "UQCRC2", "UQCRFS1"]
const COMPLEX_IV_MITO = ["COX1", "COX2", "COX3"]
const COMPLEX_IV_NUCLEAR = ["COX4I1", "COX5A", "COX5B", "COX6A1", "COX6B1", "COX7A1"]
const COMPLEX_V_MITO = ["ATP6", "ATP8"]
const COMPLEX_V_NUCLEAR = ["ATP5A1", "ATP5B", "ATP5C1", "ATP5D", "ATP5E", "ATP5F1"]

"""
    OXPHOSComplex

氧化磷酸化复合物。

# 字段
- `name::String`: 复合物名称
- `mito_genes::Vector{String}`: 线粒体编码基因
- `nuclear_genes::Vector{String}`: 核编码基因
- `function_desc::String`: 功能描述
"""
struct OXPHOSComplex
    name::String
    mito_genes::Vector{String}
    nuclear_genes::Vector{String}
    function_desc::String
end

const OXPHOS_COMPLEXES = [
    OXPHOSComplex("Complex I (NADH:ubiquinone oxidoreductase)", 
        COMPLEX_I_MITO, COMPLEX_I_NUCLEAR, "NADH 氧化，泵出质子"),
    OXPHOSComplex("Complex III (Cytochrome bc1)", 
        COMPLEX_III_MITO, COMPLEX_III_NUCLEAR, "电子传递，泵出质子"),
    OXPHOSComplex("Complex IV (Cytochrome c oxidase)", 
        COMPLEX_IV_MITO, COMPLEX_IV_NUCLEAR, "电子传递至氧，泵出质子"),
    OXPHOSComplex("Complex V (ATP synthase)", 
        COMPLEX_V_MITO, COMPLEX_V_NUCLEAR, "利用质子梯度合成 ATP")
]

"""
    identify_nemp_genes(sire_variants::Vector{String}, dam_mito_variants::Vector{String}) -> Vector{Tuple{String, String, String}}

识别核-质上位性（NEMP）候选基因对。

# 返回值
(核基因, 线粒体基因, 复合物名称) 元组列表
"""
function identify_nemp_genes(
    sire_variants::Vector{String},
    dam_mito_variants::Vector{String}
)
    nemp_pairs = Tuple{String, String, String}[]
    
    for complex in OXPHOS_COMPLEXES
        # 检查父本是否携带该复合物的核编码基因变异
        sire_complex_variants = filter(v -> v ∈ complex.nuclear_genes, sire_variants)
        
        # 检查母本是否携带该复合物的线粒体变异
        dam_complex_variants = filter(v -> v ∈ complex.mito_genes, dam_mito_variants)
        
        # 如果都有变异，则为潜在 NEMP 对
        for nuc_gene in sire_complex_variants
            for mito_gene in dam_complex_variants
                push!(nemp_pairs, (nuc_gene, mito_gene, complex.name))
            end
        end
    end
    
    return nemp_pairs
end

"""
    analyze_oxphos_interaction(sire_geno, dam_mito, oxphos_loci) -> Dict{String, Float64}

分析氧化磷酸化相关位点的互作效应。

# 返回值
各复合物的互作强度分数
"""
function analyze_oxphos_interaction(
    sire_geno::AbstractVector,
    dam_mito::AbstractVector,
    nuclear_loci::Vector{String},
    mito_loci::Vector{String}
)
    results = Dict{String, Float64}()
    
    for complex in OXPHOS_COMPLEXES
        # 找到属于该复合物的位点索引
        nuclear_indices = findall(l -> l ∈ complex.nuclear_genes, nuclear_loci)
        mito_indices = findall(l -> l ∈ complex.mito_genes, mito_loci)
        
        if isempty(nuclear_indices) || isempty(mito_indices)
            results[complex.name] = 0.0
            continue
        end
        
        # 计算互作强度（简化：相关性）
        nuclear_vals = Float64.(sire_geno[nuclear_indices])
        mito_vals = Float64.(dam_mito[mito_indices])
        
        # 如果维度不同，取均值后计算
        nuclear_mean = mean(nuclear_vals)
        mito_mean = mean(mito_vals)
        
        # 互作强度：基于乘积效应
        interaction_strength = nuclear_mean * mito_mean * 0.5 + 0.5
        
        results[complex.name] = interaction_strength
    end
    
    return results
end

# ═══════════════════════════════════════════════════════════════════════════════
# ATP 效率预测
# ═══════════════════════════════════════════════════════════════════════════════

"""
    predict_atp_efficiency(sire_geno, dam_mito, haplogroup::String; model=nothing) -> Float64

预测核-质组合的 ATP 生成效率。

# 模型
1. 基于 OXPHOS 复合物组装效率
2. 考虑单倍群背景的适应性
3. 整合已知的核-质互作数据

# 返回值
ATP 效率评分 ∈ [0, 1]，越高越好
"""
function predict_atp_efficiency(
    sire_geno::AbstractVector,
    dam_mito::AbstractVector,
    haplogroup::String;
    nuclear_loci::Vector{String} = String[],
    mito_loci::Vector{String} = String[]
)
    # 基础效率（基于单倍群）
    base_efficiency = get(Dict(
        "A" => 0.85,  # 亚洲单倍群，适应寒冷，能量代谢强
        "B" => 0.80,
        "C" => 0.75,
        "D" => 0.70,
        "E" => 0.88   # 中亚单倍群，高原适应性强
    ), haplogroup, 0.75)
    
    # 计算各复合物互作效应
    if !isempty(nuclear_loci) && !isempty(mito_loci)
        oxphos_effects = analyze_oxphos_interaction(sire_geno, dam_mito, nuclear_loci, mito_loci)
        
        # 综合各复合物效应
        complex_weights = Dict(
            "Complex I" => 0.35,
            "Complex III" => 0.20,
            "Complex IV" => 0.25,
            "Complex V" => 0.20
        )
        
        total_effect = 0.0
        total_weight = 0.0
        
        for (name, effect) in oxphos_effects
            for (pattern, weight) in complex_weights
                if occursin(pattern, name)
                    total_effect += weight * effect
                    total_weight += weight
                end
            end
        end
        
        if total_weight > 0
            oxphos_modifier = total_effect / total_weight
        else
            oxphos_modifier = 1.0
        end
    else
        oxphos_modifier = 1.0
    end
    
    # 最终效率
    efficiency = base_efficiency * oxphos_modifier
    
    return clamp(efficiency, 0.0, 1.0)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 核-质上位性综合分析
# ═══════════════════════════════════════════════════════════════════════════════

"""
    analyze_nuclear_mito_epistasis(sire_pop, dam_pop, hessian_result) -> Vector{InteractionSite}

从 Hessian 分析结果中提取核-质上位性互作。

# 筛选标准
1. 位点位于核编码的线粒体蛋白基因
2. 与线粒体编码位点存在显著互作
3. 互作强度超过阈值
"""
function analyze_nuclear_mito_epistasis(
    hessian_result::HessianAnalysisResult;
    nuclear_mito_genes::Vector{String} = vcat(COMPLEX_I_NUCLEAR, COMPLEX_III_NUCLEAR, COMPLEX_IV_NUCLEAR, COMPLEX_V_NUCLEAR),
    mito_genes::Vector{String} = vcat(COMPLEX_I_MITO, COMPLEX_III_MITO, COMPLEX_IV_MITO, COMPLEX_V_MITO)
)
    nuclear_mito_interactions = InteractionSite[]
    
    for interaction in hessian_result.significant_interactions
        sire_is_nuclear_mito = any(g -> occursin(g, interaction.sire_locus), nuclear_mito_genes)
        dam_is_mito = any(g -> occursin(g, interaction.dam_locus), mito_genes) ||
                      occursin("MT-", interaction.dam_locus)
        
        if sire_is_nuclear_mito || dam_is_mito
            # 更新为核-质互作标记
            updated = InteractionSite(
                sire_locus = interaction.sire_locus,
                dam_locus = interaction.dam_locus,
                hessian_value = interaction.hessian_value,
                effect_size = interaction.effect_size,
                pvalue = interaction.pvalue,
                interaction_type = interaction.interaction_type,
                is_nuclear_mito = true
            )
            push!(nuclear_mito_interactions, updated)
        end
    end
    
    return nuclear_mito_interactions
end

"""
    score_nuclear_mito_compatibility(sire_nuclear_geno, dam_mito_geno, haplogroup) -> Float64

评估特定核-质组合的兼容性分数。

# 评估维度
1. ATP 生成效率
2. 活性氧（ROS）产生水平
3. 线粒体动态平衡
4. 应激响应能力

# 返回值
兼容性分数 ∈ [0, 1]
"""
function score_nuclear_mito_compatibility(
    sire_nuclear_geno::AbstractVector,
    dam_mito_geno::AbstractVector,
    haplogroup::String;
    nuclear_loci::Vector{String} = String[],
    mito_loci::Vector{String} = String[]
)
    # 1. ATP 效率
    atp_efficiency = predict_atp_efficiency(
        sire_nuclear_geno, dam_mito_geno, haplogroup;
        nuclear_loci=nuclear_loci, mito_loci=mito_loci
    )
    
    # 2. 预测 ROS 水平（基于复合物 I 变异）
    # 高 ROS = 低分数
    complex_i_nuclear = filter(l -> any(g -> occursin(g, l), COMPLEX_I_NUCLEAR), nuclear_loci)
    if !isempty(complex_i_nuclear)
        complex_i_indices = findall(l -> l ∈ complex_i_nuclear, nuclear_loci)
        complex_i_variants = sum(abs.(sire_nuclear_geno[complex_i_indices]))
        ros_score = 1.0 - min(complex_i_variants / 10.0, 0.5)  # 变异多则 ROS 风险高
    else
        ros_score = 0.8
    end
    
    # 3. 线粒体动态（简化评估）
    mito_dynamics_score = 0.85  # 默认值
    
    # 4. 综合兼容性分数
    weights = (atp=0.4, ros=0.3, dynamics=0.3)
    compatibility = weights.atp * atp_efficiency +
                   weights.ros * ros_score +
                   weights.dynamics * mito_dynamics_score
    
    return clamp(compatibility, 0.0, 1.0)
end
