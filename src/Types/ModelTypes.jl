# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                            ModelTypes.jl                                      ║
# ║                        模型相关类型定义                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
模型类型模块

定义神经网络模型和微分方程模型相关的数据结构，包括：
- 双塔神经网络配置和模型
- Neural ODE 生长预测模型
- 嵌入模型
- 训练配置

所有模型设计遵循可微编程原则，支持自动微分。
"""

using LinearAlgebra

# ═══════════════════════════════════════════════════════════════════════════════
# 抽象类型层次
# ═══════════════════════════════════════════════════════════════════════════════

"""
    AbstractModel

模型抽象基类型。
"""
abstract type AbstractModel end

"""
    AbstractNeuralModel <: AbstractModel

神经网络模型抽象基类型。
"""
abstract type AbstractNeuralModel <: AbstractModel end

"""
    AbstractODEModel <: AbstractModel

微分方程模型抽象基类型。
"""
abstract type AbstractODEModel <: AbstractModel end

# ═══════════════════════════════════════════════════════════════════════════════
# 双塔神经网络类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DualTowerConfig

双塔神经网络配置。

# 字段
- `sire_input_dim::Int`: 父本输入维度（核基因组标记数）
- `dam_input_dim::Int`: 母本输入维度（核基因组标记数）
- `mito_input_dim::Int`: 线粒体输入维度
- `embedding_dim::Int`: 嵌入维度
- `hidden_dims::Vector{Int}`: 隐藏层维度序列
- `output_dim::Int`: 输出维度（表型数量）
- `dropout_rate::Float64`: Dropout 比率
- `activation::Symbol`: 激活函数 (:relu, :tanh, :gelu, :swish)
- `use_batch_norm::Bool`: 是否使用批归一化
- `l2_reg::Float64`: L2 正则化强度

# 网络架构
```
父本塔:                    母本塔:
[核基因组] →               [核基因组] →
[编码器] →                  [编码器] →
[特征向量] ──┐         ┌── [特征向量]
             ↓         ↓
           [交互层]←[线粒体编码]
               ↓
          [表型预测]
```
"""
struct DualTowerConfig
    sire_input_dim::Int
    dam_input_dim::Int
    mito_input_dim::Int
    embedding_dim::Int
    hidden_dims::Vector{Int}
    output_dim::Int
    dropout_rate::Float64
    activation::Symbol
    use_batch_norm::Bool
    l2_reg::Float64
    
    function DualTowerConfig(;
        sire_input_dim::Int,
        dam_input_dim::Int,
        mito_input_dim::Int = 64,
        embedding_dim::Int = 128,
        hidden_dims::Vector{Int} = [256, 128, 64],
        output_dim::Int = 1,
        dropout_rate::Float64 = 0.2,
        activation::Symbol = :gelu,
        use_batch_norm::Bool = true,
        l2_reg::Float64 = 1e-4
    )
        @assert activation ∈ (:relu, :tanh, :gelu, :swish, :leaky_relu) "不支持的激活函数"
        @assert 0.0 <= dropout_rate < 1.0 "Dropout 比率必须在 [0, 1) 范围内"
        new(sire_input_dim, dam_input_dim, mito_input_dim, embedding_dim,
            hidden_dims, output_dim, dropout_rate, activation, use_batch_norm, l2_reg)
    end
end

"""
    DualTowerModel

双塔神经网络模型，用于捕捉父本-母本基因组互作。

# 字段
- `config::DualTowerConfig`: 模型配置
- `sire_tower::Any`: 父本编码塔（Flux.Chain 或 Lux.Chain）
- `dam_tower::Any`: 母本编码塔
- `mito_encoder::Any`: 线粒体编码器
- `interaction_layer::Any`: 交互层
- `predictor::Any`: 最终预测层
- `parameters::Any`: 模型参数（Lux 风格）
- `state::Any`: 模型状态

# 核心功能
1. 编码父本核基因组
2. 编码母本核基因组 + 线粒体基因组
3. 计算交互效应
4. 预测后代表型

# 自动微分支持
模型完全可微，支持通过 Hessian 矩阵分析上位性互作。
"""
mutable struct DualTowerModel <: AbstractNeuralModel
    config::DualTowerConfig
    sire_tower::Any
    dam_tower::Any
    mito_encoder::Any
    interaction_layer::Any
    predictor::Any
    parameters::Any
    state::Any
    
    function DualTowerModel(config::DualTowerConfig)
        # 模型结构将在实际构建时初始化
        new(config, nothing, nothing, nothing, nothing, nothing, nothing, nothing)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Neural ODE 类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    NeuralODEConfig

Neural ODE 模型配置。

# 字段
- `genotype_dim::Int`: 基因型编码维度
- `state_dim::Int`: 状态空间维度（如体重的隐状态表示）
- `hidden_dims::Vector{Int}`: 动力学网络隐藏层维度
- `time_span::Tuple{Float64, Float64}`: 时间范围 (t₀, t₁)
- `solver::Symbol`: ODE 求解器 (:Tsit5, :Vern7, :VCABM)
- `abstol::Float64`: 绝对容差
- `reltol::Float64`: 相对容差
- `sensealg::Symbol`: 敏感性算法 (:BacksolveAdjoint, :InterpolatingAdjoint)

# 数学模型
dx/dt = f_θ(x, t, g)

其中：
- x: 状态向量（隐状态表示体重等）
- t: 时间（日龄）
- g: 基因型编码
- f_θ: 神经网络参数化的动力学函数
"""
struct NeuralODEConfig
    genotype_dim::Int
    state_dim::Int
    hidden_dims::Vector{Int}
    time_span::Tuple{Float64, Float64}
    solver::Symbol
    abstol::Float64
    reltol::Float64
    sensealg::Symbol
    
    function NeuralODEConfig(;
        genotype_dim::Int,
        state_dim::Int = 4,
        hidden_dims::Vector{Int} = [64, 32],
        time_span::Tuple{Float64, Float64} = (0.0, 365.0),
        solver::Symbol = :Tsit5,
        abstol::Float64 = 1e-6,
        reltol::Float64 = 1e-3,
        sensealg::Symbol = :InterpolatingAdjoint
    )
        @assert solver ∈ (:Tsit5, :Vern7, :Vern9, :VCABM, :Rodas5) "不支持的ODE求解器"
        @assert sensealg ∈ (:BacksolveAdjoint, :InterpolatingAdjoint, :QuadratureAdjoint) "不支持的敏感性算法"
        new(genotype_dim, state_dim, hidden_dims, time_span, solver, abstol, reltol, sensealg)
    end
end

"""
    GrowthODEModel

基于 Neural ODE 的生长曲线预测模型。

# 字段
- `config::NeuralODEConfig`: 模型配置
- `genotype_encoder::Any`: 基因型编码网络
- `dynamics_net::Any`: 动力学网络 f_θ
- `output_decoder::Any`: 从隐状态解码体重
- `parameters::Any`: 模型参数
- `state::Any`: 模型状态

# 生长曲线预测
给定虚拟后代的基因型，预测其完整生长曲线：
1. 编码基因型 g → 嵌入向量
2. 积分 ODE：x(t) = x₀ + ∫f_θ(x, s, g)ds
3. 解码体重：weight(t) = decode(x(t))

# 关键输出
- 生长曲线
- 生长拐点（最大日增重时间）
- 成熟体重预测
"""
mutable struct GrowthODEModel <: AbstractODEModel
    config::NeuralODEConfig
    genotype_encoder::Any
    dynamics_net::Any
    output_decoder::Any
    parameters::Any
    state::Any
    
    function GrowthODEModel(config::NeuralODEConfig)
        new(config, nothing, nothing, nothing, nothing, nothing)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 嵌入模型类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EmbeddingModel

通用嵌入模型基础配置。

# 字段
- `input_dim::Int`: 输入维度
- `embedding_dim::Int`: 嵌入维度
- `n_layers::Int`: 编码器层数
- `hidden_dim::Int`: 隐藏层维度
"""
struct EmbeddingModel <: AbstractNeuralModel
    input_dim::Int
    embedding_dim::Int
    n_layers::Int
    hidden_dim::Int
    encoder::Any
    
    function EmbeddingModel(;
        input_dim::Int,
        embedding_dim::Int = 32,
        n_layers::Int = 2,
        hidden_dim::Int = 128
    )
        new(input_dim, embedding_dim, n_layers, hidden_dim, nothing)
    end
end

"""
    HyperbolicEmbeddingModel

双曲空间嵌入模型，将数据嵌入到庞加莱球中。

# 字段
- `base_model::EmbeddingModel`: 基础编码器
- `curvature::Float64`: 目标双曲空间曲率
- `project_to_ball::Bool`: 是否投影到庞加莱球
- `use_riemannian_optim::Bool`: 是否使用黎曼优化

# 特殊功能
- 指数映射投影确保输出在庞加莱球内
- 支持黎曼 SGD 优化
- 保持层次结构的嵌入
"""
mutable struct HyperbolicEmbeddingModel <: AbstractNeuralModel
    base_model::EmbeddingModel
    curvature::Float64
    project_to_ball::Bool
    use_riemannian_optim::Bool
    encoder::Any
    parameters::Any
    
    function HyperbolicEmbeddingModel(;
        input_dim::Int,
        embedding_dim::Int = 32,
        curvature::Float64 = -1.0,
        n_layers::Int = 2,
        hidden_dim::Int = 128,
        project_to_ball::Bool = true,
        use_riemannian_optim::Bool = true
    )
        base = EmbeddingModel(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            n_layers=n_layers,
            hidden_dim=hidden_dim
        )
        new(base, curvature, project_to_ball, use_riemannian_optim, nothing, nothing)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 训练配置类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    ModelState

模型训练状态。

# 字段
- `epoch::Int`: 当前轮数
- `step::Int`: 总步数
- `best_loss::Float64`: 最佳损失
- `best_epoch::Int`: 最佳轮数
- `loss_history::Vector{Float64}`: 损失历史
- `val_loss_history::Vector{Float64}`: 验证损失历史
- `early_stop_counter::Int`: 早停计数器
"""
mutable struct ModelState
    epoch::Int
    step::Int
    best_loss::Float64
    best_epoch::Int
    loss_history::Vector{Float64}
    val_loss_history::Vector{Float64}
    early_stop_counter::Int
    
    function ModelState()
        new(0, 0, Inf, 0, Float64[], Float64[], 0)
    end
end

"""
    TrainingConfig

训练配置。

# 字段
- `n_epochs::Int`: 训练轮数
- `batch_size::Int`: 批次大小
- `learning_rate::Float64`: 学习率
- `weight_decay::Float64`: 权重衰减
- `lr_scheduler::Symbol`: 学习率调度器
- `early_stopping_patience::Int`: 早停耐心值
- `gradient_clip_norm::Float64`: 梯度裁剪范数
- `use_mixed_precision::Bool`: 是否使用混合精度
- `log_interval::Int`: 日志打印间隔
"""
struct TrainingConfig
    n_epochs::Int
    batch_size::Int
    learning_rate::Float64
    weight_decay::Float64
    lr_scheduler::Symbol
    early_stopping_patience::Int
    gradient_clip_norm::Float64
    use_mixed_precision::Bool
    log_interval::Int
    
    function TrainingConfig(;
        n_epochs::Int = 100,
        batch_size::Int = 64,
        learning_rate::Float64 = 1e-3,
        weight_decay::Float64 = 1e-4,
        lr_scheduler::Symbol = :cosine,
        early_stopping_patience::Int = 10,
        gradient_clip_norm::Float64 = 1.0,
        use_mixed_precision::Bool = false,
        log_interval::Int = 10
    )
        @assert lr_scheduler ∈ (:constant, :cosine, :step, :exponential) "不支持的学习率调度器"
        new(n_epochs, batch_size, learning_rate, weight_decay, lr_scheduler,
            early_stopping_patience, gradient_clip_norm, use_mixed_precision, log_interval)
    end
end

"""
    OptimizerConfig

优化器配置。

# 字段
- `optimizer::Symbol`: 优化器类型 (:adam, :adamw, :sgd, :rsgd)
- `learning_rate::Float64`: 学习率
- `beta1::Float64`: Adam β₁ 参数
- `beta2::Float64`: Adam β₂ 参数
- `momentum::Float64`: SGD 动量
- `weight_decay::Float64`: 权重衰减
- `use_nesterov::Bool`: 是否使用 Nesterov 动量

# Riemannian SGD (RSGD)
对于双曲嵌入，使用 RSGD 在流形上直接优化：
x_{t+1} = exp_x(-η · grad_x)
"""
struct OptimizerConfig
    optimizer::Symbol
    learning_rate::Float64
    beta1::Float64
    beta2::Float64
    momentum::Float64
    weight_decay::Float64
    use_nesterov::Bool
    
    function OptimizerConfig(;
        optimizer::Symbol = :adamw,
        learning_rate::Float64 = 1e-3,
        beta1::Float64 = 0.9,
        beta2::Float64 = 0.999,
        momentum::Float64 = 0.9,
        weight_decay::Float64 = 1e-4,
        use_nesterov::Bool = false
    )
        @assert optimizer ∈ (:adam, :adamw, :sgd, :rsgd, :radam) "不支持的优化器"
        new(optimizer, learning_rate, beta1, beta2, momentum, weight_decay, use_nesterov)
    end
end
