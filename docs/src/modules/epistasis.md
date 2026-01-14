# 上位性分析模块

`EpistasisAnalysis` 模块实现基于可微神经网络的上位性互作检测。

## 核心概念

### 双塔神经网络

```
┌─────────────────┐     ┌─────────────────┐
│   Tower A       │     │   Tower B       │
│  (父本核基因组) │     │ (母本核+线粒体) │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └──────────┬────────────┘
                    ↓
          [Interaction Layer]
                    ↓
          [Phenotype Predictor]
```

### Hessian 矩阵分析

$$H_{ij} = \frac{\partial^2 f}{\partial x_i \partial y_j}$$

- 对角元素：独立效应曲率
- 非对角元素：上位性互作强度

## 主要函数

### 双塔网络

```julia
# 构建网络
config = DualTowerConfig(
    sire_input_dim=1000,
    dam_input_dim=1000,
    mito_input_dim=50
)
network = build_dual_tower_network(config)

# 训练
loss_history = train_model!(network, sires, dams, mito, phenotypes)

# 预测
pred = predict_phenotype(network, sire, dam, mito)
```

### Hessian 分析

```julia
# 计算 Hessian 矩阵
H = compute_hessian_matrix(f, x)

# 父-母互作 Hessian
H_int = compute_interaction_hessian(network, sire, dam, mito)

# 特征分析
analysis = hessian_eigenanalysis(H)

# 识别显著互作
interactions = identify_significant_interactions(H, sire_loci, dam_loci)
```

### 核-质互作

```julia
# OXPHOS 复合物分析
effects = analyze_oxphos_interaction(sire_geno, dam_mito, loci)

# ATP 效率预测
efficiency = predict_atp_efficiency(sire_geno, dam_mito, haplogroup)

# 核-质上位性提取
nm_interactions = analyze_nuclear_mito_epistasis(hessian_result)
```

### 稀有变异

```julia
# 检测稀有变异
rare = detect_rare_variants(genotypes, markers; maf_threshold=0.01)

# 分类品种特有变异
classified = classify_breed_specific_variants(sires_geno, dams_geno, markers)

# 评估特洛伊木马效应
scores = assess_trojan_horse_effect(sire_specific, hessian_result)
```

## API 参考

```@docs
build_dual_tower_network
compute_hessian_matrix
identify_significant_interactions
detect_rare_variants
```
