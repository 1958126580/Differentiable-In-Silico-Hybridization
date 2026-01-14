# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      上位性分析示例                                           ║
# ║                   Epistasis Analysis Example                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
本示例演示上位性分析功能：

1. 构建双塔神经网络
2. 计算 Hessian 矩阵
3. 识别显著互作
4. 分析核-质协同

运行方式：
```
julia --project=. examples/epistasis_analysis_demo.jl
```
"""

using DifferentiableHybridization
using Random
using LinearAlgebra
using Statistics

Random.seed!(42)

println("═" ^ 60)
println("   上位性分析示例")
println("═" ^ 60)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. 生成模拟数据
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[1/5] 生成模拟数据...")

n_sires = 5
n_dams = 20
n_markers = 100
n_mito = 20

sires_geno = rand(n_sires, n_markers)
dams_geno = rand(n_dams, n_markers)
mito_features = randn(n_dams, n_mito)

# 模拟表型（带上位性效应）
phenotypes = Float64[]
for i in 1:n_sires
    for j in 1:n_dams
        # 加性效应
        sire_effect = mean(sires_geno[i, :])
        dam_effect = mean(dams_geno[j, :])
        
        # 上位性效应（位点互作）
        epistasis = sires_geno[i, 1] * dams_geno[j, 1] * 0.5
        
        # 核-质互作
        nm_interaction = mean(sires_geno[i, 1:10]) * mean(mito_features[j, :]) * 0.3
        
        pheno = 50 + sire_effect * 5 + dam_effect * 5 + epistasis * 2 + nm_interaction + randn() * 2
        push!(phenotypes, pheno)
    end
end

println("  ✓ 父本: $n_sires, 母本: $n_dams")
println("  ✓ 标记数: $n_markers, 线粒体特征: $n_mito")
println("  ✓ 表型均值: $(round(mean(phenotypes), digits=2))")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. 构建双塔神经网络
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[2/5] 构建双塔神经网络...")

config = DualTowerConfig(
    sire_input_dim = n_markers,
    dam_input_dim = n_markers,
    mito_input_dim = n_mito,
    embedding_dim = 16,
    hidden_dims = [64, 32],
    output_dim = 1
)

network = build_dual_tower_network(config)

println("  ✓ 父本塔输入维度: $(config.sire_input_dim)")
println("  ✓ 母本塔输入维度: $(config.dam_input_dim)")
println("  ✓ 嵌入维度: $(config.embedding_dim)")
println("  ✓ 隐藏层: $(config.hidden_dims)")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Hessian 矩阵分析
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[3/5] 计算 Hessian 矩阵...")

# 选取一对父母本进行分析
sire_idx, dam_idx = 1, 1
sire = sires_geno[sire_idx, :]
dam = dams_geno[dam_idx, :]
mito = mito_features[dam_idx, :]

# 计算互作 Hessian（限制位点数以提高速度）
sire_indices = 1:20
dam_indices = 1:20

H = compute_interaction_hessian(
    network, sire, dam, mito;
    sire_indices = collect(sire_indices),
    dam_indices = collect(dam_indices)
)

println("  ✓ Hessian 矩阵大小: $(size(H))")
println("  ✓ Hessian 均值: $(round(mean(H), digits=6))")
println("  ✓ Hessian 范围: [$(round(minimum(H), digits=4)), $(round(maximum(H), digits=4))]")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. 识别显著互作
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[4/5] 识别显著互作...")

sire_loci = ["S_$i" for i in sire_indices]
dam_loci = ["D_$j" for j in dam_indices]

interactions = identify_significant_interactions(
    H, sire_loci, dam_loci;
    threshold = 2 * std(vec(H))
)

println("  ✓ 发现显著互作: $(length(interactions))")

if !isempty(interactions)
    println("\n  Top 互作:")
    for (i, int) in enumerate(interactions[1:min(5, length(interactions))])
        println("    $i. $(int.sire_locus) × $(int.dam_locus)")
        println("       效应: $(round(int.effect_size, digits=4)), 类型: $(int.interaction_type)")
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Hessian 结构分析
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[5/5] Hessian 结构分析...")

structure = analyze_hessian_structure(H)

println("  稀疏度: $(round(structure[:sparsity] * 100, digits=1))%")
println("  Frobenius 范数: $(round(structure[:frobenius_norm], digits=4))")
println("  最大元素位置: $(structure[:max_element][:position])")
println("  最大元素值: $(round(structure[:max_element][:value], digits=4))")

# 特征分析
eigen_result = hessian_eigenanalysis(H)

println("\n  特征值分析:")
println("    正特征值数: $(eigen_result.n_positive)")
println("    负特征值数: $(eigen_result.n_negative)")
println("    迹: $(round(eigen_result.trace, digits=4))")

println("\n  Top 5 特征值:")
for (i, λ) in enumerate(eigen_result.eigenvalues[1:min(5, length(eigen_result.eigenvalues))])
    println("    λ$i = $(round(λ, digits=6))")
end

println("\n" * "═" ^ 60)
println("   示例完成！")
println("═" ^ 60)
