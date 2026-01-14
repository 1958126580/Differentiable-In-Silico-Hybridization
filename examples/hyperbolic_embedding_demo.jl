# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      双曲嵌入可视化示例                                        ║
# ║                   Hyperbolic Embedding Visualization                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
本示例演示双曲空间嵌入的可视化功能：

1. 生成模拟数据
2. 嵌入到庞加莱球
3. 可视化 2D 投影
4. 分析嵌入质量

运行方式：
```
julia --project=. examples/hyperbolic_embedding_demo.jl
```
"""

using DifferentiableHybridization
using Random
using LinearAlgebra
using Statistics

Random.seed!(42)

println("═" ^ 60)
println("   双曲嵌入示例")
println("═" ^ 60)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. 生成层次结构数据
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[1/4] 生成模拟层次数据...")

# 模拟一个树状结构
# 3 个群体，每群体 10 个个体
n_groups = 3
n_per_group = 10
n_features = 100

data = zeros(n_groups * n_per_group, n_features)

for g in 1:n_groups
    # 群体中心
    group_center = randn(n_features) .* 0.5
    
    for i in 1:n_per_group
        idx = (g - 1) * n_per_group + i
        data[idx, :] = group_center + randn(n_features) .* 0.1
    end
end

labels = vcat([fill(i, n_per_group) for i in 1:n_groups]...)
println("  ✓ 生成 $(size(data, 1)) 个样本，$(n_groups) 个群体")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. 嵌入到庞加莱球
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[2/4] 嵌入到 2D 庞加莱球...")

embeddings = embed_to_poincare_ball(data; dim=2, n_epochs=50, verbose=false)

println("  ✓ 嵌入完成")
println("  ✓ 嵌入形状: $(size(embeddings))")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. 分析嵌入
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[3/4] 分析嵌入质量...")

# 计算各群体的质心
centroids = zeros(n_groups, 2)
for g in 1:n_groups
    mask = labels .== g
    centroids[g, :] = vec(mean(embeddings[mask, :], dims=1))
end

# 计算群间距离和群内距离
intra_distances = Float64[]
inter_distances = Float64[]

for g in 1:n_groups
    mask = labels .== g
    group_points = embeddings[mask, :]
    
    # 群内距离
    for i in 1:n_per_group
        for j in (i+1):n_per_group
            d = poincare_distance(group_points[i, :], group_points[j, :])
            push!(intra_distances, d)
        end
    end
end

for g1 in 1:n_groups
    for g2 in (g1+1):n_groups
        d = poincare_distance(centroids[g1, :], centroids[g2, :])
        push!(inter_distances, d)
    end
end

println("  群内平均距离: $(round(mean(intra_distances), digits=4))")
println("  群间平均距离: $(round(mean(inter_distances), digits=4))")
println("  分离度 (群间/群内): $(round(mean(inter_distances)/mean(intra_distances), digits=2))")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. 输出嵌入坐标
# ═══════════════════════════════════════════════════════════════════════════════

println("\n[4/4] 嵌入坐标 (2D 庞加莱球)")
println("─" ^ 40)
println("群体\t  X\t\t  Y\t\t范数")
println("─" ^ 40)

for i in 1:size(embeddings, 1)
    x, y = embeddings[i, :]
    r = norm([x, y])
    println("  $(labels[i])\t$(round(x, digits=4))\t\t$(round(y, digits=4))\t\t$(round(r, digits=4))")
end

println("\n质心坐标:")
for g in 1:n_groups
    x, y = centroids[g, :]
    r = norm([x, y])
    println("  群体 $g: ($( round(x, digits=4)), $(round(y, digits=4))), 范数=$(round(r, digits=4))")
end

# ═══════════════════════════════════════════════════════════════════════════════
# 5. 庞加莱球基本操作演示
# ═══════════════════════════════════════════════════════════════════════════════

println("\n" * "═" ^ 60)
println("   庞加莱球几何操作演示")
println("═" ^ 60)

x = [0.3, 0.0]
y = [0.0, 0.4]
c = 1.0

println("\n点 x = $x")
println("点 y = $y")

# Möbius 加法
z = mobius_add(x, y; c=c)
println("\n➤ Möbius 加法 x ⊕ y = $(round.(z, digits=4))")

# 距离
d = poincare_distance(x, y; c=c)
println("➤ 庞加莱距离 d(x, y) = $(round(d, digits=4))")

# 中点
m = hyperbolic_midpoint(x, y; c=c)
println("➤ 双曲中点 = $(round.(m, digits=4))")

# 验证：中点到两端点距离相等
d1 = poincare_distance(x, m; c=c)
d2 = poincare_distance(m, y; c=c)
println("  验证: d(x,m) = $(round(d1, digits=4)), d(m,y) = $(round(d2, digits=4))")

# 指数映射和对数映射
v = [0.1, 0.05]
exp_result = exp_map(x, v; c=c)
println("\n➤ 指数映射 exp_x(v) = $(round.(exp_result, digits=4))")

log_result = log_map(x, exp_result; c=c)
println("➤ 对数映射 log_x(exp_x(v)) = $(round.(log_result, digits=4))")
println("  原始 v = $v")

println("\n" * "═" ^ 60)
println("   示例完成！")
println("═" ^ 60)
