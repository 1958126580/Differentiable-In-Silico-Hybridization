# 精准选配模块

`PrecisionMating` 模块实现从个体推荐到群体优化的完整选配系统。

## 核心概念

### 综合 SCA 评分

$$SCA_{composite} = w_1 \cdot SCA + w_2 \cdot Compat + w_3 \cdot Epistasis + w_4 \cdot NM_{score}$$

### 选配优化目标

1. 最大化杂种优势 (SCA)
2. 避免杂交衰退 (核-质兼容性)
3. 控制近交 (遗传距离)
4. 预测后代表现 (生长+抗逆)

## 主要函数

### 虚拟杂交

```julia
# 创建虚拟后代
offspring = create_virtual_offspring(sire_geno, dam_geno, dam_mito)

# 批量模拟
offspring_matrix = exhaustive_cross_simulation(sires_geno, dams_geno, dams_mito)

# 预测育种值
ebv = predict_offspring_breeding_value(sire_ebv, dam_ebv)
```

### 生长预测

```julia
# Neural ODE 模型
config = NeuralODEConfig(genotype_dim=1000, state_dim=16)
model = build_growth_ode(config)

# 预测生长曲线
curve = predict_growth_curve(model, geno; time_range=(0, 365))

# 经典模型
w = gompertz_growth(t, A=80, B=2.5, k=0.01)
```

### 抗逆性评估

```julia
# 反应规范估计
rn = estimate_reaction_norm(phenotypes, environments)

# 环境应激模拟
stressed = simulate_environmental_stress(baseline, geno, env)

# 综合抗逆评分
resilience = predict_resilience(geno, base_phenotypes)
```

### 配合力分析

```julia
# 双列杂交分析
ca = diallel_analysis(phenotype_matrix)

# 预测杂种表现
performance = predict_hybrid_performance(ca, sire_idx, dam_idx)

# 按 SCA 排名
pairs = rank_sca_pairs(ca; top_k=10)
```

### 选配推荐

```julia
# 单只母羊推荐
rec = recommend_sire(dam_id, dam_geno, dam_mito, sires_geno, sire_ids)

# 全群推荐
recommendations = generate_recommendations(
    sires_geno, dams_geno, dams_mito;
    top_k=3
)

# 群体优化
plan = optimize_population_mating(sires_geno, dams_geno, dams_mito)

# 生成报告
report = generate_mating_report(recommendations; output_path="report.txt")
```

## 配置选项

### MatingOptimizer

```julia
optimizer = MatingOptimizer(
    objective = :maximize_sca,
    weights = (sca=0.3, compatibility=0.25, epistasis=0.15, 
               nuclear_mito=0.15, growth=0.1, resilience=0.05),
    max_inbreeding = 0.0625,
    min_genetic_distance = 0.1
)
```

## API 参考

```@docs
create_virtual_offspring
predict_growth_curve
predict_resilience
recommend_sire
generate_recommendations
```
