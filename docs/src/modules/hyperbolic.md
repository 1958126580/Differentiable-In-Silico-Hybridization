# 双曲嵌入模块

`HyperbolicEmbedding` 模块实现基于庞加莱球的基因组网络嵌入。

## 核心概念

### 庞加莱球模型

庞加莱球是一种双曲空间的几何模型，特别适合表示层次/树状结构：

- 中心区域表示层次顶部（如主调控因子）
- 边界区域表示层次底部（如效应基因）
- 距离在边界附近指数增长

### 双曲兼容距离

$$d_{compat} = \alpha \cdot d_{genetic} + \beta \cdot d_{topology} + \gamma \cdot d_{functional}$$

## 主要函数

### 庞加莱球操作

```julia
# Möbius 加法
z = mobius_add(x, y; c=1.0)

# 指数映射（切空间 → 流形）
exp_x = exp_map(x, v; c=1.0)

# 对数映射（流形 → 切空间）
log_x = log_map(x, y; c=1.0)

# 平行移动
transported = parallel_transport(x, y, v; c=1.0)
```

### 距离计算

```julia
# 两点距离
d = poincare_distance(x, y; c=1.0)

# 距离矩阵
D = poincare_distance_matrix(X, Y; c=1.0)

# 质心
centroid = hyperbolic_centroid(X; c=1.0)
```

### 网络嵌入

```julia
# 嵌入数据到庞加莱球
embeddings = embed_to_poincare_ball(data; 
    dim=32, 
    curvature=1.0,
    n_epochs=100
)

# 嵌入基因调控网络
result = embed_network_to_poincare_ball(network; dim=32)
```

### 兼容性计算

```julia
# 计算兼容性矩阵
result = compute_compatibility_matrix(
    sires_geno, dams_geno,
    sire_emb, dam_emb;
    weights=CompatibilityWeights(α=0.3, β=0.4, γ=0.3)
)

# 找最优配对
pairs = find_optimal_pairs(result.compatibility_scores, sire_ids, dam_ids)
```

## API 参考

```@docs
mobius_add
exp_map
log_map
poincare_distance
embed_to_poincare_ball
compute_compatibility_matrix
```
