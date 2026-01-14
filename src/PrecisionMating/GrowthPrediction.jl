# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        GrowthPrediction.jl                                    ║
# ║                    Neural ODE 生长曲线预测                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
Neural ODE 生长预测模块

使用神经微分方程预测后代的动态生长曲线：
- 输入：虚拟后代基因型 + 环境因素
- 输出：体重-时间曲线、日增重、成熟体重

技术亮点：
- Neural ODE 能够捕捉非线性、时变的生长动态
- 可微分设计允许端到端优化
- 支持不确定性量化
"""

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 经典生长曲线模型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    gompertz_growth(t::Float64, A::Float64, B::Float64, k::Float64) -> Float64

Gompertz 生长曲线。

# 模型
W(t) = A × exp(-B × exp(-k × t))

# 参数
- `A`: 渐近（成熟）体重
- `B`: 积分常数
- `k`: 生长速率
- `t`: 时间（日龄）
"""
function gompertz_growth(t::Float64, A::Float64, B::Float64, k::Float64)
    return A * exp(-B * exp(-k * t))
end

"""
    logistic_growth(t::Float64, A::Float64, B::Float64, k::Float64) -> Float64

Logistic 生长曲线。

# 模型
W(t) = A / (1 + B × exp(-k × t))
"""
function logistic_growth(t::Float64, A::Float64, B::Float64, k::Float64)
    return A / (1 + B * exp(-k * t))
end

"""
    richards_growth(t::Float64, A::Float64, B::Float64, k::Float64, m::Float64) -> Float64

Richards 生长曲线（广义 Logistic）。

# 模型
W(t) = A × (1 + B × exp(-k × t))^(-1/m)
"""
function richards_growth(t::Float64, A::Float64, B::Float64, k::Float64, m::Float64)
    return A * (1 + B * exp(-k * t))^(-1/m)
end

# ═══════════════════════════════════════════════════════════════════════════════
# Neural ODE 生长模型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    NeuralODEGrowthModel

Neural ODE 生长模型结构。

# 组成
1. 基因型编码器：将基因型映射到潜在生长参数
2. 神经 ODE：定义 dW/dt = f_θ(W, t, z)
3. 时间解码器：从隐状态输出体重

# 字段
- `genotype_encoder::Vector{Matrix{Float64}}`: 编码器权重
- `ode_network::Vector{Matrix{Float64}}`: ODE 网络权重
- `output_layer::Matrix{Float64}`: 输出层权重
- `config::NeuralODEConfig`: 配置
"""
mutable struct NeuralODEGrowthModel
    genotype_encoder::Vector{Matrix{Float64}}
    ode_network::Vector{Matrix{Float64}}
    output_layer::Matrix{Float64}
    bias_output::Vector{Float64}
    config::NeuralODEConfig
    
    function NeuralODEGrowthModel(config::NeuralODEConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
        scale = 0.1
        
        # 基因型编码器（2层MLP）
        encoder = [
            scale * randn(rng, 64, config.genotype_dim),
            scale * randn(rng, config.state_dim, 64)
        ]
        
        # ODE 网络（2层MLP）
        # 输入：state_dim + 1 (时间)
        ode_net = [
            scale * randn(rng, 32, config.state_dim + 1),
            scale * randn(rng, config.state_dim, 32)
        ]
        
        # 输出层
        output = scale * randn(rng, 1, config.state_dim)
        bias = zeros(1)
        
        new(encoder, ode_net, output, bias, config)
    end
end

"""
    encode_genotype(model::NeuralODEGrowthModel, geno::AbstractVector) -> Vector{Float64}

将基因型编码为初始隐状态。
"""
function encode_genotype(model::NeuralODEGrowthModel, geno::AbstractVector)
    h = Float64.(geno)
    
    for W in model.genotype_encoder
        h = tanh.(W * h)
    end
    
    return h
end

"""
    ode_dynamics(model::NeuralODEGrowthModel, z::AbstractVector, t::Float64) -> Vector{Float64}

计算 ODE 动态 dz/dt。
"""
function ode_dynamics(model::NeuralODEGrowthModel, z::AbstractVector, t::Float64)
    # 拼接状态和时间
    input = vcat(z, [t / 365.0])  # 归一化时间
    
    h = input
    for W in model.ode_network
        h = tanh.(W * h)
    end
    
    return h
end

"""
    forward_ode(model::NeuralODEGrowthModel, z0::AbstractVector, time_points::Vector{Float64}) -> Matrix{Float64}

前向求解 ODE。

使用简单的 Euler 方法（可替换为更高阶求解器）。
"""
function forward_ode(
    model::NeuralODEGrowthModel,
    z0::AbstractVector,
    time_points::Vector{Float64};
    dt::Float64 = 1.0
)
    n_times = length(time_points)
    state_dim = length(z0)
    
    trajectory = Matrix{Float64}(undef, n_times, state_dim)
    
    z = copy(z0)
    current_t = 0.0
    
    for (i, target_t) in enumerate(time_points)
        # 积分到目标时间
        while current_t < target_t
            step = min(dt, target_t - current_t)
            dz = ode_dynamics(model, z, current_t)
            z = z + step * dz
            current_t += step
        end
        
        trajectory[i, :] = z
    end
    
    return trajectory
end

"""
    decode_weight(model::NeuralODEGrowthModel, z::AbstractVector) -> Float64

从隐状态解码体重。
"""
function decode_weight(model::NeuralODEGrowthModel, z::AbstractVector)
    # 线性输出 + 偏置，使用 softplus 确保非负
    raw = (model.output_layer * z)[1] + model.bias_output[1]
    return log(1 + exp(raw))  # softplus
end

# ═══════════════════════════════════════════════════════════════════════════════
# 生长曲线预测
# ═══════════════════════════════════════════════════════════════════════════════

"""
    predict_growth_curve(model::NeuralODEGrowthModel, geno::AbstractVector; time_range::Tuple=(0.0, 365.0), n_points::Int=100) -> GrowthCurve

预测个体的完整生长曲线。

# 参数
- `model`: Neural ODE 模型
- `geno`: 基因型向量（或期望基因型）
- `time_range`: 时间范围（日龄）
- `n_points`: 采样点数

# 返回值
GrowthCurve 对象
"""
function predict_growth_curve(
    model::NeuralODEGrowthModel,
    geno::AbstractVector;
    time_range::Tuple{Float64, Float64} = (0.0, 365.0),
    n_points::Int = 100
)
    # 编码基因型
    z0 = encode_genotype(model, geno)
    
    # 时间点
    time_points = collect(range(time_range[1], time_range[2], length=n_points))
    
    # 求解 ODE
    trajectory = forward_ode(model, z0, time_points)
    
    # 解码体重
    weights = [decode_weight(model, trajectory[i, :]) for i in 1:n_points]
    
    # 构建 GrowthCurve
    return GrowthCurve(
        time_points = time_points,
        weights = weights
    )
end

"""
    predict_growth_curve(geno::AbstractVector; model_type::Symbol=:gompertz, params::NamedTuple) -> GrowthCurve

使用经典模型预测生长曲线（备选方案）。
"""
function predict_growth_curve_classical(
    geno::AbstractVector;
    model_type::Symbol = :gompertz,
    base_params::NamedTuple = (A=80.0, B=2.5, k=0.01),
    genetic_effects::Vector{Float64} = Float64[],
    time_range::Tuple{Float64, Float64} = (0.0, 365.0),
    n_points::Int = 100
)
    # 根据基因型调整参数
    A = base_params.A
    k = base_params.k
    B = base_params.B
    
    if !isempty(genetic_effects) && length(geno) == length(genetic_effects)
        # 线性遗传效应
        genetic_adjustment = dot(Float64.(geno), genetic_effects)
        A *= (1 + 0.1 * genetic_adjustment)  # ±10% 成熟体重调整
        k *= (1 + 0.05 * genetic_adjustment)  # ±5% 生长速率调整
    end
    
    time_points = collect(range(time_range[1], time_range[2], length=n_points))
    
    if model_type == :gompertz
        weights = [gompertz_growth(t, A, B, k) for t in time_points]
    elseif model_type == :logistic
        weights = [logistic_growth(t, A, B, k) for t in time_points]
    else
        error("不支持的模型类型: $model_type")
    end
    
    return GrowthCurve(time_points=time_points, weights=weights)
end

"""
    build_growth_ode(config::NeuralODEConfig) -> NeuralODEGrowthModel

构建 Neural ODE 生长模型。
"""
function build_growth_ode(config::NeuralODEConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
    return NeuralODEGrowthModel(config; rng=rng)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 模型训练
# ═══════════════════════════════════════════════════════════════════════════════

"""
    train_growth_model!(model::NeuralODEGrowthModel, genotypes::Matrix, phenotypes::Matrix; ...) -> Vector{Float64}

训练 Neural ODE 生长模型。

# 参数
- `genotypes`: 基因型矩阵 (n_ind × n_markers)
- `phenotypes`: 表型矩阵 (n_ind × n_time_points)，每行是一个个体的生长曲线
- `time_points`: 测量时间点

# 返回值
训练损失历史
"""
function train_growth_model!(
    model::NeuralODEGrowthModel,
    genotypes::Matrix{Float64},
    phenotypes::Matrix{Float64},
    time_points::Vector{Float64};
    n_epochs::Int = 100,
    learning_rate::Float64 = 0.001,
    verbose::Bool = true
)
    n_ind, n_markers = size(genotypes)
    n_times = length(time_points)
    
    @assert size(phenotypes, 1) == n_ind
    @assert size(phenotypes, 2) == n_times
    
    loss_history = Float64[]
    
    verbose && println("开始训练 Neural ODE 生长模型...")
    
    for epoch in 1:n_epochs
        epoch_loss = 0.0
        
        for i in randperm(n_ind)
            geno = genotypes[i, :]
            observed_weights = phenotypes[i, :]
            
            # 预测
            curve = predict_growth_curve(model, geno; 
                time_range=(time_points[1], time_points[end]), 
                n_points=n_times
            )
            
            # MSE 损失
            loss = mean((curve.weights .- observed_weights).^2)
            epoch_loss += loss
            
            # 简化的数值梯度更新（实际应使用自动微分）
            _update_growth_model!(model, geno, observed_weights, time_points, learning_rate)
        end
        
        avg_loss = epoch_loss / n_ind
        push!(loss_history, avg_loss)
        
        if verbose && epoch % 10 == 0
            println("  Epoch $epoch: Loss = $(round(avg_loss, digits=6))")
        end
    end
    
    verbose && println("训练完成")
    
    return loss_history
end

"""
简化的梯度更新（内部函数）。
"""
function _update_growth_model!(
    model::NeuralODEGrowthModel,
    geno::AbstractVector,
    target_weights::AbstractVector,
    time_points::Vector{Float64},
    lr::Float64
)
    eps = 1e-5
    
    # 只更新输出层作为演示
    m, n = size(model.output_layer)
    
    for i in 1:m
        for j in 1:n
            old_val = model.output_layer[i, j]
            
            # 正向扰动
            model.output_layer[i, j] = old_val + eps
            curve_plus = predict_growth_curve(model, geno;
                time_range=(time_points[1], time_points[end]),
                n_points=length(time_points)
            )
            loss_plus = mean((curve_plus.weights .- target_weights).^2)
            
            # 负向扰动
            model.output_layer[i, j] = old_val - eps
            curve_minus = predict_growth_curve(model, geno;
                time_range=(time_points[1], time_points[end]),
                n_points=length(time_points)
            )
            loss_minus = mean((curve_minus.weights .- target_weights).^2)
            
            # 梯度
            grad = (loss_plus - loss_minus) / (2 * eps)
            
            # 更新
            model.output_layer[i, j] = old_val - lr * grad
        end
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 生长预测工具
# ═══════════════════════════════════════════════════════════════════════════════

"""
    estimate_mature_weight(curve::GrowthCurve) -> Float64

估计成熟体重。
"""
function estimate_mature_weight(curve::GrowthCurve)
    return curve.mature_weight
end

"""
    estimate_growth_rate(curve::GrowthCurve) -> Float64

估计最大日增重。
"""
function estimate_growth_rate(curve::GrowthCurve)
    return maximum(curve.daily_gains)
end

"""
    predict_weight_at_age(curve::GrowthCurve, target_age::Float64) -> Float64

预测特定日龄的体重。
"""
function predict_weight_at_age(curve::GrowthCurve, target_age::Float64)
    # 线性插值
    idx = searchsortedfirst(curve.time_points, target_age)
    
    if idx == 1
        return curve.weights[1]
    elseif idx > length(curve.time_points)
        return curve.weights[end]
    else
        t1, t2 = curve.time_points[idx-1], curve.time_points[idx]
        w1, w2 = curve.weights[idx-1], curve.weights[idx]
        alpha = (target_age - t1) / (t2 - t1)
        return w1 + alpha * (w2 - w1)
    end
end
