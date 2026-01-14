# DifferentiableHybridization.jl

## 概述

DifferentiableHybridization.jl 是一个创新性的精准选配系统，专为肉羊跨品种杂交设计。

## 核心功能

- **双曲空间兼容性度量**：利用庞加莱球模型编码基因组调控网络
- **可微上位性解析**：通过 Hessian 矩阵捕捉高强度互作
- **Neural ODE 动态预测**：预测后代生长曲线和抗逆性
- **精准选配推荐**：为每只母羊推荐最优公羊

## 安装

```julia
using Pkg
Pkg.add(url="https://github.com/your-repo/DifferentiableHybridization.jl")
```

## 快速开始

```julia
using DifferentiableHybridization

# 运行完整流程
result = run_full_pipeline(sires_geno, dams_geno, dams_mito)
```

## 模块

```@contents
Pages = ["modules/hyperbolic.md", "modules/epistasis.md", "modules/mating.md"]
Depth = 2
```

## API 参考

详见 [API 文档](api.md)
