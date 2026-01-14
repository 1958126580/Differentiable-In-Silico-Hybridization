# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        DualTowerNetwork.jl                                    ║
# ║                       双塔神经网络架构                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
双塔神经网络模块

架构设计：
```
┌─────────────────┐     ┌─────────────────┐
│   Tower A        │     │   Tower B        │
│  (父本核基因组)   │     │ (母本核+线粒体)   │
│                  │     │                  │
│  [SNP Encoder]   │     │  [SNP Encoder]   │
│       ↓          │     │  [mtDNA Encoder] │
│  [Feature Map]   │     │       ↓          │
│                  │     │  [Feature Map]   │
└────────┬─────────┘     └────────┬─────────┘
         │                        │
         └──────────┬─────────────┘
                    ↓
          [Interaction Layer]
                    ↓
          [Phenotype Predictor]
```

核心：捕捉父本 × 母本的交互效应，通过 Hessian 矩阵分析检测上位性。
"""

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 网络层结构
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DenseLayer

全连接层实现。

# 字段
- `W::Matrix{Float64}`: 权重矩阵
- `b::Vector{Float64}`: 偏置向量
- `activation::Function`: 激活函数
"""
struct DenseLayer
    W::Matrix{Float64}
    b::Vector{Float64}
    activation::Function
    
    function DenseLayer(in_dim::Int, out_dim::Int; 
        activation::Function = identity,
        init_scale::Float64 = 0.01,
        rng::AbstractRNG = Random.GLOBAL_RNG
    )
        # Xavier/Glorot 初始化
        scale = sqrt(2.0 / (in_dim + out_dim)) * init_scale
        W = scale * randn(rng, out_dim, in_dim)
        b = zeros(out_dim)
        new(W, b, activation)
    end
end

"""
前向传播一个全连接层。
"""
function forward(layer::DenseLayer, x::AbstractVector)
    return layer.activation.(layer.W * x .+ layer.b)
end

function forward(layer::DenseLayer, X::AbstractMatrix)
    # X: (batch_size × input_dim) -> (batch_size × output_dim)
    return layer.activation.(X * layer.W' .+ layer.b')
end

"""
    DropoutLayer

Dropout 层实现（仅训练时生效）。
"""
struct DropoutLayer
    rate::Float64
    training::Bool
    
    DropoutLayer(rate::Float64 = 0.2) = new(rate, true)
end

function forward(layer::DropoutLayer, x::AbstractVector; training::Bool = true)
    if !training || layer.rate <= 0
        return x
    end
    mask = rand(length(x)) .> layer.rate
    return x .* mask ./ (1 - layer.rate)
end

"""
    BatchNormLayer

批归一化层（简化实现）。
"""
struct BatchNormLayer
    γ::Vector{Float64}  # 缩放参数
    β::Vector{Float64}  # 偏移参数
    eps::Float64
    
    function BatchNormLayer(dim::Int; eps::Float64 = 1e-5)
        new(ones(dim), zeros(dim), eps)
    end
end

function forward(layer::BatchNormLayer, x::AbstractVector)
    μ = mean(x)
    σ² = var(x)
    x_norm = (x .- μ) ./ sqrt(σ² + layer.eps)
    return layer.γ .* x_norm .+ layer.β
end

# ═══════════════════════════════════════════════════════════════════════════════
# 激活函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
ReLU 激活函数。
"""
relu(x) = max(zero(x), x)

"""
Leaky ReLU 激活函数。
"""
leaky_relu(x; α = 0.01) = x > 0 ? x : α * x

"""
GELU 激活函数（高斯误差线性单元）。
"""
function gelu(x)
    return 0.5 * x * (1 + tanh(sqrt(2 / π) * (x + 0.044715 * x^3)))
end

"""
Swish 激活函数。
"""
swish(x) = x * (1 / (1 + exp(-x)))

"""
根据名称获取激活函数。
"""
function get_activation(name::Symbol)
    if name == :relu
        return relu
    elseif name == :leaky_relu
        return leaky_relu
    elseif name == :gelu
        return gelu
    elseif name == :swish
        return swish
    elseif name == :tanh
        return tanh
    elseif name == :sigmoid
        return x -> 1 / (1 + exp(-x))
    else
        return identity
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 编码器塔
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EncoderTower

编码器塔：将高维基因型编码为低维特征向量。

# 字段
- `layers::Vector{DenseLayer}`: 全连接层列表
- `dropout::DropoutLayer`: Dropout 层
- `output_dim::Int`: 输出维度
"""
struct EncoderTower
    layers::Vector{DenseLayer}
    dropout::DropoutLayer
    output_dim::Int
    
    function EncoderTower(
        input_dim::Int,
        hidden_dims::Vector{Int},
        output_dim::Int;
        activation::Symbol = :gelu,
        dropout_rate::Float64 = 0.2,
        rng::AbstractRNG = Random.GLOBAL_RNG
    )
        act_fn = get_activation(activation)
        layers = DenseLayer[]
        
        dims = [input_dim; hidden_dims; output_dim]
        for i in 1:(length(dims) - 1)
            # 最后一层不使用激活函数
            act = i < length(dims) - 1 ? act_fn : identity
            push!(layers, DenseLayer(dims[i], dims[i+1]; activation=act, rng=rng))
        end
        
        dropout = DropoutLayer(dropout_rate)
        new(layers, dropout, output_dim)
    end
end

function forward(tower::EncoderTower, x::AbstractVector; training::Bool = true)
    h = x
    for (i, layer) in enumerate(tower.layers)
        h = forward(layer, h)
        # 在中间层应用 dropout
        if i < length(tower.layers)
            h = forward(tower.dropout, h; training=training)
        end
    end
    return h
end

function forward(tower::EncoderTower, X::AbstractMatrix; training::Bool = true)
    # X: (batch_size × input_dim)
    n = size(X, 1)
    output = Matrix{Float64}(undef, n, tower.output_dim)
    
    for i in 1:n
        output[i, :] = forward(tower, X[i, :]; training=training)
    end
    
    return output
end

"""
    create_sire_tower(config::DualTowerConfig) -> EncoderTower

创建父本编码塔。
"""
function create_sire_tower(config::DualTowerConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
    return EncoderTower(
        config.sire_input_dim,
        config.hidden_dims,
        config.embedding_dim;
        activation = config.activation,
        dropout_rate = config.dropout_rate,
        rng = rng
    )
end

"""
    create_dam_tower(config::DualTowerConfig) -> EncoderTower

创建母本编码塔。
"""
function create_dam_tower(config::DualTowerConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
    return EncoderTower(
        config.dam_input_dim,
        config.hidden_dims,
        config.embedding_dim;
        activation = config.activation,
        dropout_rate = config.dropout_rate,
        rng = rng
    )
end

"""
    create_mito_encoder(config::DualTowerConfig) -> EncoderTower

创建线粒体基因组编码器。
"""
function create_mito_encoder(config::DualTowerConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
    # 线粒体编码器使用较小的网络
    mito_hidden = [64, 32]
    return EncoderTower(
        config.mito_input_dim,
        mito_hidden,
        config.embedding_dim ÷ 2;  # 输出维度较小
        activation = config.activation,
        dropout_rate = config.dropout_rate,
        rng = rng
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# 交互层
# ═══════════════════════════════════════════════════════════════════════════════

"""
    InteractionLayer

交互层：融合父本和母本特征，捕捉互作效应。

# 交互方式
1. 拼接 (concatenation)
2. 元素乘积 (element-wise product)
3. 双线性变换 (bilinear)
4. 注意力机制 (attention)
"""
struct InteractionLayer
    W_bilinear::Matrix{Float64}
    W_out::Matrix{Float64}
    b_out::Vector{Float64}
    mode::Symbol
    
    function InteractionLayer(
        sire_dim::Int,
        dam_dim::Int,
        output_dim::Int;
        mode::Symbol = :bilinear,
        rng::AbstractRNG = Random.GLOBAL_RNG
    )
        # 双线性交互矩阵
        scale = sqrt(2.0 / (sire_dim + dam_dim))
        W_bilinear = scale * randn(rng, sire_dim, dam_dim)
        
        # 根据模式确定输入维度
        if mode == :concat
            interaction_dim = sire_dim + dam_dim
        elseif mode == :product
            @assert sire_dim == dam_dim "元素乘积模式要求维度相等"
            interaction_dim = sire_dim
        elseif mode == :bilinear
            interaction_dim = sire_dim + dam_dim + 1  # +1 for bilinear term
        else
            interaction_dim = sire_dim + dam_dim
        end
        
        W_out = scale * randn(rng, output_dim, interaction_dim)
        b_out = zeros(output_dim)
        
        new(W_bilinear, W_out, b_out, mode)
    end
end

"""
    create_interaction_layer(config::DualTowerConfig) -> InteractionLayer

创建交互层。
"""
function create_interaction_layer(config::DualTowerConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
    sire_dim = config.embedding_dim
    dam_dim = config.embedding_dim + config.embedding_dim ÷ 2  # 包含线粒体
    
    return InteractionLayer(
        sire_dim,
        dam_dim,
        config.hidden_dims[1];
        mode = :bilinear,
        rng = rng
    )
end

function forward(layer::InteractionLayer, sire_features::AbstractVector, dam_features::AbstractVector)
    if layer.mode == :concat
        combined = vcat(sire_features, dam_features)
    elseif layer.mode == :product
        combined = sire_features .* dam_features
    elseif layer.mode == :bilinear
        # 双线性项：sire' * W * dam
        bilinear_term = dot(sire_features, layer.W_bilinear * dam_features[1:size(layer.W_bilinear, 2)])
        combined = vcat(sire_features, dam_features, [bilinear_term])
    else
        combined = vcat(sire_features, dam_features)
    end
    
    return relu.(layer.W_out * combined .+ layer.b_out)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 完整双塔网络
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DualTowerNetworkImpl

双塔神经网络完整实现。

# 字段
- `config::DualTowerConfig`: 配置
- `sire_tower::EncoderTower`: 父本塔
- `dam_tower::EncoderTower`: 母本塔
- `mito_encoder::EncoderTower`: 线粒体编码器
- `interaction_layer::InteractionLayer`: 交互层
- `predictor::Vector{DenseLayer}`: 预测层
"""
mutable struct DualTowerNetworkImpl
    config::DualTowerConfig
    sire_tower::EncoderTower
    dam_tower::EncoderTower
    mito_encoder::EncoderTower
    interaction_layer::InteractionLayer
    predictor::Vector{DenseLayer}
    
    function DualTowerNetworkImpl(config::DualTowerConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
        sire_tower = create_sire_tower(config; rng=rng)
        dam_tower = create_dam_tower(config; rng=rng)
        mito_encoder = create_mito_encoder(config; rng=rng)
        interaction_layer = create_interaction_layer(config; rng=rng)
        
        # 预测层
        predictor = DenseLayer[]
        hidden_dim = config.hidden_dims[1]
        push!(predictor, DenseLayer(hidden_dim, hidden_dim ÷ 2; activation=relu, rng=rng))
        push!(predictor, DenseLayer(hidden_dim ÷ 2, config.output_dim; activation=identity, rng=rng))
        
        new(config, sire_tower, dam_tower, mito_encoder, interaction_layer, predictor)
    end
end

"""
    build_dual_tower_network(config::DualTowerConfig) -> DualTowerNetworkImpl

构建双塔神经网络。
"""
function build_dual_tower_network(config::DualTowerConfig; rng::AbstractRNG = Random.GLOBAL_RNG)
    return DualTowerNetworkImpl(config; rng=rng)
end

"""
    forward_pass(network::DualTowerNetworkImpl, sire_geno, dam_geno, mito_features; training=true) -> Vector{Float64}

执行前向传播。
"""
function forward_pass(
    network::DualTowerNetworkImpl,
    sire_geno::AbstractVector,
    dam_geno::AbstractVector,
    mito_features::AbstractVector;
    training::Bool = true
)
    # 编码父本
    sire_embedding = forward(network.sire_tower, sire_geno; training=training)
    
    # 编码母本
    dam_embedding = forward(network.dam_tower, dam_geno; training=training)
    
    # 编码线粒体
    mito_embedding = forward(network.mito_encoder, mito_features; training=training)
    
    # 融合母本核基因组和线粒体
    dam_combined = vcat(dam_embedding, mito_embedding)
    
    # 交互层
    interaction = forward(network.interaction_layer, sire_embedding, dam_combined)
    
    # 预测层
    h = interaction
    for layer in network.predictor
        h = forward(layer, h)
    end
    
    return h
end

"""
    predict_phenotype(network::DualTowerNetworkImpl, sire_geno, dam_geno, mito_features) -> Float64

预测后代表型。
"""
function predict_phenotype(
    network::DualTowerNetworkImpl,
    sire_geno::AbstractVector,
    dam_geno::AbstractVector,
    mito_features::AbstractVector
)
    output = forward_pass(network, sire_geno, dam_geno, mito_features; training=false)
    return output[1]  # 假设单一表型输出
end

# ═══════════════════════════════════════════════════════════════════════════════
# 训练函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
    train_model!(network::DualTowerNetworkImpl, train_data; config::TrainingConfig) -> Vector{Float64}

训练双塔网络。

# 参数
- `network`: 双塔网络
- `train_data`: 训练数据 (sire_genos, dam_genos, mito_features, phenotypes)
- `config`: 训练配置

# 返回值
训练损失历史
"""
function train_model!(
    network::DualTowerNetworkImpl,
    sire_genos::Matrix{Float64},
    dam_genos::Matrix{Float64},
    mito_features::Matrix{Float64},
    phenotypes::Vector{Float64};
    config::TrainingConfig = TrainingConfig(),
    verbose::Bool = true
)
    n_samples = length(phenotypes)
    loss_history = Float64[]
    
    verbose && println("开始训练双塔网络...")
    verbose && println("  样本数: $n_samples, 轮数: $(config.n_epochs)")
    
    for epoch in 1:config.n_epochs
        epoch_loss = 0.0
        
        # 随机打乱
        indices = randperm(n_samples)
        
        for i in indices
            # 前向传播
            pred = forward_pass(
                network,
                sire_genos[i, :],
                dam_genos[i, :],
                mito_features[i, :];
                training=true
            )[1]
            
            # 计算损失 (MSE)
            target = phenotypes[i]
            loss = (pred - target)^2
            epoch_loss += loss
            
            # 简化的梯度下降（实际应使用自动微分）
            # 这里使用数值梯度作为演示
            _update_network_parameters!(network, sire_genos[i, :], dam_genos[i, :],
                mito_features[i, :], target, config.learning_rate)
        end
        
        avg_loss = epoch_loss / n_samples
        push!(loss_history, avg_loss)
        
        if verbose && (epoch % config.log_interval == 0 || epoch == 1)
            println("  Epoch $epoch: Loss = $(round(avg_loss, digits=6))")
        end
        
        # 早停
        if epoch > config.early_stopping_patience
            recent_losses = loss_history[end-config.early_stopping_patience+1:end]
            if all(diff(recent_losses) .> 0)
                verbose && println("  早停于 epoch $epoch")
                break
            end
        end
    end
    
    verbose && println("训练完成。最终损失: $(round(loss_history[end], digits=6))")
    
    return loss_history
end

"""
参数更新（简化实现，实际应使用自动微分）。
"""
function _update_network_parameters!(
    network::DualTowerNetworkImpl,
    sire_geno::AbstractVector,
    dam_geno::AbstractVector,
    mito_features::AbstractVector,
    target::Float64,
    lr::Float64
)
    eps = 1e-5
    
    # 使用数值梯度更新每一层参数
    # 这是简化实现，实际应使用 Zygote 或 ForwardDiff
    
    # 只更新最后一层作为演示
    if !isempty(network.predictor)
        layer = network.predictor[end]
        out_dim, in_dim = size(layer.W)
        
        for i in 1:out_dim
            for j in 1:in_dim
                old_val = layer.W[i, j]
                
                layer.W[i, j] = old_val + eps
                loss_plus = (forward_pass(network, sire_geno, dam_geno, mito_features; training=false)[1] - target)^2
                
                layer.W[i, j] = old_val - eps
                loss_minus = (forward_pass(network, sire_geno, dam_geno, mito_features; training=false)[1] - target)^2
                
                grad = (loss_plus - loss_minus) / (2 * eps)
                layer.W[i, j] = old_val - lr * grad
            end
        end
    end
end
