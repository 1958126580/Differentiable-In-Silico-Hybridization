# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      精准选配完整示例                                         ║
# ║                   Bayannur Sheep Precision Mating Example                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
本示例演示 DifferentiableHybridization.jl 的完整使用流程：

1. 生成模拟数据
2. 双曲空间嵌入
3. 计算兼容性
4. 上位性分析
5. 生成选配推荐

运行方式：
```
julia --project=. examples/precision_mating_example.jl
```
"""

using DifferentiableHybridization
using Random
using Statistics
using LinearAlgebra

# 设置随机种子
Random.seed!(2026)

println("═" ^ 70)
println("   DifferentiableHybridization.jl - 精准选配示例")
println("═" ^ 70)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. 生成模拟数据
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[1/5] 生成模拟数据...")

# 数据规模
n_sires = 10        # 引进公羊数量
n_dams = 50         # 本地母羊数量
n_markers = 500     # SNP 标记数
n_mito_features = 30  # 线粒体特征数

# 生成父本基因型（引进品种）
sires_geno = rand(Float64, n_sires, n_markers)
sires_geno_int = Int8.(round.(sires_geno .* 2))

# 生成母本基因型（巴彦淖尔本地）
dams_geno = rand(Float64, n_dams, n_markers)
dams_geno_int = Int8.(round.(dams_geno .* 2))

# 生成母本线粒体特征
dams_mito = randn(n_dams, n_mito_features)

# 生成 ID
sire_ids = ["Dorper_$i" for i in 1:n_sires]
dam_ids = ["Bayannur_$i" for i in 1:n_dams]

println("  ✓ 父本数量: $n_sires (引进品种)")
println("  ✓ 母本数量: $n_dams (巴彦淖尔本地)")
println("  ✓ SNP 标记: $n_markers")
println("  ✓ 线粒体特征: $n_mito_features")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. 双曲空间嵌入
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[2/5] 构建双曲空间基因组兼容性地图...")

embedding_dim = 16
curvature = 1.0

# 嵌入父本
sire_embeddings = embed_to_poincare_ball(
    Float64.(sires_geno); 
    dim=embedding_dim, 
    curvature=curvature,
    n_epochs=30,
    verbose=false
)

# 嵌入母本
dam_embeddings = embed_to_poincare_ball(
    Float64.(dams_geno); 
    dim=embedding_dim, 
    curvature=curvature,
    n_epochs=30,
    verbose=false
)

println("  ✓ 嵌入维度: $embedding_dim")
println("  ✓ 曲率: $curvature")
println("  ✓ 父本嵌入范数范围: [$(round(minimum(norm.(eachrow(sire_embeddings))), digits=3)), $(round(maximum(norm.(eachrow(sire_embeddings))), digits=3))]")
println("  ✓ 母本嵌入范数范围: [$(round(minimum(norm.(eachrow(dam_embeddings))), digits=3)), $(round(maximum(norm.(eachrow(dam_embeddings))), digits=3))]")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. 计算双曲兼容距离
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[3/5] 计算双曲兼容距离矩阵...")

compatibility_result = compute_compatibility_matrix(
    sires_geno_int,
    dams_geno_int,
    sire_embeddings,
    dam_embeddings;
    sire_ids=sire_ids,
    dam_ids=dam_ids,
    weights=CompatibilityWeights(α=0.3, β=0.4, γ=0.3),
    verbose=false
)

compat_matrix = compatibility_result.compatibility_scores
println("  ✓ 兼容性矩阵大小: $(size(compat_matrix))")
println("  ✓ 兼容性均值: $(round(mean(compat_matrix), digits=4))")
println("  ✓ 兼容性范围: [$(round(minimum(compat_matrix), digits=4)), $(round(maximum(compat_matrix), digits=4))]")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. 生成选配推荐
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[4/5] 生成个体精准选配推荐...")

optimizer = MatingOptimizer(
    weights = (sca=0.35, compatibility=0.30, epistasis=0.15, 
               nuclear_mito=0.15, growth=0.05, resilience=0.00),
    max_inbreeding = 0.0625,
    min_genetic_distance = 0.05
)

recommendations = generate_recommendations(
    sires_geno_int,
    dams_geno_int,
    dams_mito;
    sire_ids=sire_ids,
    dam_ids=dam_ids,
    compatibility_matrix=compat_matrix,
    optimizer=optimizer,
    top_k=3,
    verbose=false
)

println("  ✓ 生成推荐数量: $(length(recommendations))")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. 展示结果
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[5/5] 选配推荐结果")
println("─" ^ 60)

# 展示前 5 只母羊的推荐
for rec in recommendations[1:min(5, length(recommendations))]
    println("\n母羊: $(rec.dam_id)")
    for (rank, sire) in enumerate(rec.recommended_sires)
        println("  #$rank $(sire.sire_id)")
        println("      SCA: $(round(sire.sca_value, digits=4))")
        println("      兼容性: $(round(sire.compatibility_score, digits=4))")
        println("      核-质评分: $(round(sire.nuclear_mito_score, digits=4))")
        println("      综合评分: $(round(sire.composite_score, digits=4))")
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 统计汇总
# ═══════════════════════════════════════════════════════════════════════════════

println("\n" * "═" ^ 60)
println("                     统计汇总")
println("═" ^ 60)

# 公羊使用频率
sire_usage = Dict{String, Int}()
for rec in recommendations
    sire_id = rec.top_sire.sire_id
    sire_usage[sire_id] = get(sire_usage, sire_id, 0) + 1
end

println("\n公羊使用频率（Top 5）:")
for (sire, count) in sort(collect(sire_usage), by=x->x[2], rev=true)[1:min(5, length(sire_usage))]
    println("  $sire: $count 次 ($(round(count/n_dams*100, digits=1))%)")
end

# 评分分布
all_scores = [rec.top_sire.composite_score for rec in recommendations]
println("\n综合评分分布:")
println("  均值: $(round(mean(all_scores), digits=4))")
println("  标准差: $(round(std(all_scores), digits=4))")
println("  范围: [$(round(minimum(all_scores), digits=4)), $(round(maximum(all_scores), digits=4))]")

println("\n" * "═" ^ 70)
println("   示例完成！")
println("═" ^ 70)
