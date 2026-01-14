# 快速入门

本教程将指导您完成 DifferentiableHybridization.jl 的基本使用流程。

## 1. 准备数据

### 基因型数据

支持 VCF、PLINK 和 CSV 格式：

```julia
using DifferentiableHybridization

# 从 VCF 加载
sires_geno = load_vcf("sires.vcf")
dams_geno = load_vcf("dams.vcf")

# 从 PLINK 加载
sires_geno = load_plink("sires")

# 从 CSV 加载
sires_geno = load_genotypes_csv("sires.csv")
```

### 线粒体数据

```julia
# 从 FASTA 加载（自动提取特征）
dams_mito = load_mitogenome("dams_mito.fasta")

# 或直接提供特征矩阵
dams_mito = Matrix{Float64}(CSV.read("mito_features.csv", DataFrame))
```

## 2. 运行分析流程

### 完整流程

```julia
result = run_full_pipeline(
    sires_geno, 
    dams_geno, 
    dams_mito;
    embedding_dim=32,    # 嵌入维度
    top_k=3,             # 每只母羊推荐前3公羊
    verbose=true         # 打印进度
)
```

### 分步执行

```julia
# 步骤1：双曲嵌入
sire_emb = embed_to_poincare_ball(sires_geno; dim=32)
dam_emb = embed_to_poincare_ball(dams_geno; dim=32)

# 步骤2：计算兼容性
compat = compute_compatibility_matrix(
    sires_geno, dams_geno,
    sire_emb, dam_emb
)

# 步骤3：生成推荐
recommendations = generate_recommendations(
    sires_geno, dams_geno, dams_mito;
    top_k=3
)
```

## 3. 查看结果

### 推荐列表

```julia
for rec in result.recommendations
    println("母羊 $(rec.dam_id):")
    for sire in rec.recommended_sires
        println("  $(sire.sire_id): SCA=$(round(sire.sca_value, digits=3))")
    end
end
```

### 导出报告

```julia
# 生成文本报告
generate_mating_report(recommendations; output_path="report.txt")

# 导出 JSON
save_results("results.json", result)
```

## 4. 高级配置

### 自定义权重

```julia
optimizer = MatingOptimizer(
    weights = (sca=0.4, compatibility=0.3, epistasis=0.2, 
               nuclear_mito=0.1, growth=0.0, resilience=0.0),
    max_inbreeding = 0.0625
)

recommendations = generate_recommendations(
    sires_geno, dams_geno, dams_mito;
    optimizer=optimizer
)
```

### 上位性分析

```julia
config = DualTowerConfig(
    sire_input_dim = size(sires_geno, 2),
    dam_input_dim = size(dams_geno, 2),
    mito_input_dim = size(dams_mito, 2)
)

epistasis = detect_epistasis_genome_wide(
    sires_geno, dams_geno, dams_mito, phenotypes,
    sire_markers, dam_markers;
    config=config
)
```

## 下一步

- 阅读 [模块指南](modules/hyperbolic.md) 了解详细功能
- 查看 [API 参考](api.md) 获取完整函数列表
