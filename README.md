# DifferentiableHybridization.jl

<div align="center">

**基于双曲流形嵌入与可微虚拟杂交网络的肉羊跨品种上位性互作解析及精准选配系统**

*Deciphering Cross-Breed Epistasis via Hyperbolic Manifold Embedding and Differentiable In Silico Hybridization: Towards Precision Mating*

[![Julia](https://img.shields.io/badge/Julia-1.12+-blue.svg)](https://julialang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/Tests-Passing-green.svg)]()

</div>

## 📋 概述

DifferentiableHybridization.jl 是一个创新性的精准选配系统，专为肉羊跨品种杂交设计。系统整合了双曲流形几何、可微神经网络和定量遗传学理论，实现从**"群体杂交"到"个体精准设计"**的跨越。

### 核心创新

1. **双曲空间兼容性度量**：利用庞加莱球模型编码基因组调控网络的层次结构，定义"双曲兼容距离"
2. **可微上位性解析**：通过 Hessian 矩阵捕捉"父本稀有变异 × 母本核-质背景"的高强度互作
3. **Neural ODE 动态预测**：预测后代生长曲线和抗逆性方差
4. **精准选配推荐**：为每只基础母羊推荐 SCA 最高且核-质兼容的最优公羊

## 🚀 快速开始

### 安装

```julia
using Pkg
Pkg.add(url="https://github.com/your-repo/DifferentiableHybridization.jl")
```

### 基础使用

```julia
using DifferentiableHybridization

# 加载数据
sires_geno = load_genotypes("sires.vcf")
dams_geno = load_genotypes("dams.vcf")
dams_mito = load_mitogenome("dams_mito.fasta")

# 运行完整流程
result = run_full_pipeline(sires_geno, dams_geno, dams_mito;
    embedding_dim=32,
    top_k=3
)

# 查看推荐结果
for rec in result.recommendations
    println("母羊 $(rec.dam_id) 推荐公羊:")
    for sire in rec.recommended_sires
        println("  - $(sire.sire_id): SCA=$(round(sire.sca_value, digits=3))")
    end
end
```

## 📦 模块结构

```
DifferentiableHybridization.jl
├── Types/                    # 核心类型系统
├── Utils/                    # 工具函数
├── HyperbolicEmbedding/      # 模块一：双曲嵌入
│   ├── PoincareBall.jl       #   庞加莱球几何操作
│   ├── HyperbolicMetrics.jl  #   距离度量
│   ├── NetworkEmbedding.jl   #   网络嵌入训练
│   ├── CompatibilityDistance.jl  # 双曲兼容距离
│   └── MultiOmicsIntegration.jl  # 多组学集成
├── EpistasisAnalysis/        # 模块二：上位性分析
│   ├── DualTowerNetwork.jl   #   双塔神经网络
│   ├── HessianAnalysis.jl    #   Hessian 矩阵分析
│   ├── NuclearMitoInteraction.jl # 核-质互作
│   ├── RareVariantDetection.jl   # 稀有变异检测
│   └── EpistasisDetection.jl     # 上位性检测
└── PrecisionMating/          # 模块三：精准选配
    ├── VirtualCrossEngine.jl #   虚拟杂交引擎
    ├── GrowthPrediction.jl   #   Neural ODE 生长预测
    ├── ResiliencePredictor.jl #  抗逆性预测
    ├── SpecificCombiningAbility.jl # SCA 计算
    └── MatingRecommendation.jl # 选配推荐
```

## 🔬 技术细节

### 双曲兼容距离

```math
d_{compat}(s, d) = \alpha \cdot d_{genetic} + \beta \cdot d_{topology} + \gamma \cdot d_{functional}
```

- **遗传距离** (α=0.3)：IBS 距离
- **拓扑距离** (β=0.4)：庞加莱球距离
- **功能距离** (γ=0.3)：功能模块互补性

### Hessian 矩阵上位性分析

```math
H_{ij} = \frac{\partial^2 f}{\partial x_i \partial y_j}
```

捕捉父本位点 $x_i$ 与母本位点 $y_j$ 的互作效应。

### SCA 综合评分

```math
SCA_{composite} = w_1 \cdot SCA + w_2 \cdot Compat + w_3 \cdot NM_{score}
```

## 📊 输入数据格式

| 数据类型 | 格式 | 说明 |
|---------|------|------|
| 基因型 | VCF/PLINK/CSV | SNP 基因型 (0/1/2 编码) |
| 线粒体 | FASTA/特征矩阵 | mtDNA 序列或预计算特征 |
| 表型 | CSV | 生长、繁殖等性状 |

## 📈 示例应用

### 巴彦淖尔肉羊选配

```julia
# 加载数据
bayannur_dams = load_population("bayannur_dams.vcf")
introduced_sires = load_population("introduced_sires.vcf")

# 分析核-质互作
epistasis = detect_epistasis_genome_wide(
    introduced_sires.genotypes,
    bayannur_dams.genotypes,
    bayannur_dams.mitogenomes,
    phenotypes
)

# 生成推荐
recommendations = generate_recommendations(
    introduced_sires.genotypes,
    bayannur_dams.genotypes,
    bayannur_dams.mitogenomes;
    top_k=3
)

# 导出报告
generate_mating_report(recommendations; output_path="mating_plan.txt")
```

## 🧪 测试

```julia
using Pkg
Pkg.test("DifferentiableHybridization")
```

## 📖 引用

如果您在研究中使用了本软件，请引用：

```bibtex
@software{DifferentiableHybridization2026,
  title={DifferentiableHybridization.jl: Precision Mating via Hyperbolic Embeddings},
  author={精准肉羊育种研究团队},
  year={2026},
  url={https://github.com/your-repo/DifferentiableHybridization.jl}
}
```

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

<div align="center">
<i>从群体杂交到个体精准设计——开启肉羊育种新纪元</i>
</div>
