# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        NetworkEmbedding.jl                                    ║
# ║                      基因组网络双曲嵌入                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
网络嵌入模块

将基因组数据和调控网络嵌入到庞加莱球中：
- 可微嵌入优化
- 黎曼 SGD 训练
- 嵌入质量评估
- 层次结构保持

核心思想：
双曲空间天然适合编码层次/树状结构。基因调控网络的层级关系
可以在双曲空间中得到更好的保留，从而提高下游分析的准确性。
"""

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 嵌入优化器配置
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EmbeddingOptimizer

嵌入优化器配置。

# 字段
- `learning_rate::Float64`: 学习率
- `n_epochs::Int`: 训练轮数
- `batch_size::Int`: 批次大小
- `n_negatives::Int`: 负采样数量
- `burn_in_epochs::Int`: 预热轮数（使用较大学习率）
- `curvature::Float64`: 目标空间曲率
- `margin::Float64`: 对比学习边际
- `early_stopping::Int`: 早停耐心值
"""
mutable struct EmbeddingOptimizer
    learning_rate::Float64
    n_epochs::Int
    batch_size::Int
    n_negatives::Int
    burn_in_epochs::Int
    curvature::Float64
    margin::Float64
    early_stopping::Int
    
    function EmbeddingOptimizer(;
        learning_rate::Float64 = 0.01,
        n_epochs::Int = 100,
        batch_size::Int = 64,
        n_negatives::Int = 10,
        burn_in_epochs::Int = 10,
        curvature::Float64 = 1.0,
        margin::Float64 = 0.1,
        early_stopping::Int = 10
    )
        new(learning_rate, n_epochs, batch_size, n_negatives,
            burn_in_epochs, curvature, margin, early_stopping)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 主嵌入函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
    embed_to_poincare_ball(data::Matrix{Float64}; 
        dim::Int=32, 
        curvature::Float64=1.0,
        n_epochs::Int=100,
        learning_rate::Float64=0.01,
        verbose::Bool=true) -> Matrix{Float64}

将数据嵌入到庞加莱球中。

# 参数
- `data`: 输入数据矩阵 (n_samples × n_features)
- `dim`: 嵌入维度
- `curvature`: 目标空间曲率
- `n_epochs`: 训练轮数
- `learning_rate`: 学习率
- `verbose`: 是否打印训练信息

# 返回值
嵌入矩阵 (n_samples × dim)

# 算法流程
1. 初始化：在原点附近随机初始化嵌入
2. 构建相似度矩阵：基于原始特征距离
3. 优化：最小化嵌入距离与原始距离的差异
4. 投影：使用黎曼 SGD 保持点在球内

# 示例
```julia
# 基因型数据
G = rand(Float64, 100, 10000)

# 嵌入到 32 维庞加莱球
embeddings = embed_to_poincare_ball(G; dim=32, n_epochs=50)
```
"""
function embed_to_poincare_ball(
    data::Matrix{Float64};
    dim::Int = 32,
    curvature::Float64 = 1.0,
    n_epochs::Int = 100,
    learning_rate::Float64 = 0.01,
    verbose::Bool = true,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    n_samples, n_features = size(data)
    
    verbose && println("开始庞加莱球嵌入...")
    verbose && println("  样本数: $n_samples, 特征维度: $n_features -> 嵌入维度: $dim")
    
    # 1. 计算原始距离矩阵（欧氏距离）
    original_distances = _compute_euclidean_distance_matrix(data)
    
    # 2. 初始化嵌入（接近原点）
    embeddings = 0.001 .* randn(rng, n_samples, dim)
    
    # 确保初始点在球内
    for i in 1:n_samples
        embeddings[i, :] = project_to_ball(embeddings[i, :])
    end
    
    # 3. 优化配置
    optimizer = EmbeddingOptimizer(
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        curvature=curvature
    )
    
    # 4. 训练
    loss_history = Float64[]
    best_loss = Inf
    patience_counter = 0
    
    for epoch in 1:n_epochs
        epoch_loss = 0.0
        
        # 随机打乱样本对
        sample_pairs = _generate_training_pairs(n_samples, rng)
        
        for (i, j) in sample_pairs
            # 计算当前嵌入距离
            x_i = embeddings[i, :]
            x_j = embeddings[j, :]
            
            hyperbolic_dist = poincare_distance(x_i, x_j; c=curvature)
            target_dist = original_distances[i, j]
            
            # 距离匹配损失
            loss = (hyperbolic_dist - target_dist)^2
            epoch_loss += loss
            
            # 计算梯度（简化的数值梯度）
            grad_i, grad_j = _compute_distance_gradients(
                x_i, x_j, hyperbolic_dist, target_dist, curvature
            )
            
            # 黎曼 SGD 更新
            lr = epoch <= optimizer.burn_in_epochs ? learning_rate * 10 : learning_rate
            
            embeddings[i, :] = riemannian_sgd_step(x_i, grad_i, lr; c=curvature)
            embeddings[j, :] = riemannian_sgd_step(x_j, grad_j, lr; c=curvature)
        end
        
        avg_loss = epoch_loss / length(sample_pairs)
        push!(loss_history, avg_loss)
        
        if verbose && (epoch % 10 == 0 || epoch == 1)
            println("  Epoch $epoch: Loss = $(round(avg_loss, digits=6))")
        end
        
        # 早停检查
        if avg_loss < best_loss
            best_loss = avg_loss
            patience_counter = 0
        else
            patience_counter += 1
            if patience_counter >= optimizer.early_stopping
                verbose && println("  早停于 epoch $epoch")
                break
            end
        end
    end
    
    # 5. 最终投影确保在球内
    for i in 1:n_samples
        embeddings[i, :] = project_to_ball(embeddings[i, :])
    end
    
    verbose && println("嵌入完成。最终损失: $(round(loss_history[end], digits=6))")
    
    return embeddings
end

"""
    embed_network_to_poincare_ball(network::GeneRegulatoryNetwork;
        dim::Int=32,
        curvature::Float64=1.0,
        n_epochs::Int=100) -> HyperbolicEmbedding

将基因调控网络嵌入到庞加莱球中。

# 参数
- `network`: 基因调控网络
- `dim`: 嵌入维度
- `curvature`: 曲率
- `n_epochs`: 训练轮数

# 嵌入策略
利用网络的层次结构：
- 调控因子（TF）倾向于靠近中心（层次顶部）
- 靶基因倾向于远离中心（层次底部）
- 直接连接的节点应该距离近

# 返回值
HyperbolicEmbedding 结果对象
"""
function embed_network_to_poincare_ball(
    network;
    dim::Int = 32,
    curvature::Float64 = 1.0,
    n_epochs::Int = 100,
    verbose::Bool = true
)
    n_nodes = length(network.nodes)
    
    # 从邻接矩阵提取连接关系
    A = network.adjacency_matrix
    
    # 计算节点层次（出度越高越接近根）
    out_degrees = vec(sum(A .!= 0, dims=2))
    in_degrees = vec(sum(A .!= 0, dims=1))
    
    # 层次分数：调控其他基因多的节点层次高
    hierarchy_scores = out_degrees ./ (in_degrees .+ 1)
    
    # 初始化嵌入
    embeddings = Matrix{Float64}(undef, n_nodes, dim)
    
    for i in 1:n_nodes
        # 层次高的节点靠近中心
        radius = 0.1 + 0.8 * (1 - hierarchy_scores[i] / maximum(hierarchy_scores))
        radius = min(radius, 0.99)
        
        # 随机方向
        direction = randn(dim)
        direction ./= norm(direction)
        
        embeddings[i, :] = radius .* direction
    end
    
    # 优化嵌入以保持网络邻接关系
    embeddings = _optimize_network_embedding(
        embeddings, A, curvature, n_epochs, verbose
    )
    
    # 计算嵌入质量
    distortion = compute_distortion(embeddings, Matrix(A), curvature)
    
    # 构建节点 ID 列表
    node_ids = [node.id for node in network.nodes]
    
    return HyperbolicEmbedding(
        embeddings,
        node_ids;
        curvature=curvature,
        distortion=distortion
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# 训练辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
生成训练样本对。
"""
function _generate_training_pairs(n::Int, rng::AbstractRNG)
    pairs = Tuple{Int, Int}[]
    for i in 1:n
        for j in (i+1):n
            push!(pairs, (i, j))
        end
    end
    shuffle!(rng, pairs)
    return pairs
end

"""
计算欧氏距离矩阵。
"""
function _compute_euclidean_distance_matrix(X::Matrix{Float64})
    n = size(X, 1)
    D = zeros(n, n)
    
    for i in 1:n
        for j in (i+1):n
            d = norm(X[i, :] - X[j, :])
            D[i, j] = d
            D[j, i] = d
        end
    end
    
    # 归一化到 [0, 1] 范围
    max_d = maximum(D)
    if max_d > 0
        D ./= max_d
    end
    
    return D
end

"""
计算距离损失的梯度。
"""
function _compute_distance_gradients(
    x::Vector{Float64},
    y::Vector{Float64},
    current_dist::Float64,
    target_dist::Float64,
    c::Float64
)
    eps = 1e-5
    dim = length(x)
    
    grad_x = zeros(dim)
    grad_y = zeros(dim)
    
    delta = 2.0 * (current_dist - target_dist)
    
    # 数值梯度
    for d in 1:dim
        x_plus = copy(x)
        x_plus[d] += eps
        x_plus = project_to_ball(x_plus)
        
        d_plus = poincare_distance(x_plus, y; c=c)
        grad_x[d] = delta * (d_plus - current_dist) / eps
        
        y_plus = copy(y)
        y_plus[d] += eps
        y_plus = project_to_ball(y_plus)
        
        d_plus = poincare_distance(x, y_plus; c=c)
        grad_y[d] = delta * (d_plus - current_dist) / eps
    end
    
    return grad_x, grad_y
end

"""
优化网络嵌入。
"""
function _optimize_network_embedding(
    embeddings::Matrix{Float64},
    adjacency::AbstractMatrix,
    curvature::Float64,
    n_epochs::Int,
    verbose::Bool
)
    n_nodes, dim = size(embeddings)
    lr = 0.01
    
    for epoch in 1:n_epochs
        epoch_loss = 0.0
        
        for i in 1:n_nodes
            for j in 1:n_nodes
                if i == j
                    continue
                end
                
                is_connected = adjacency[i, j] != 0 || adjacency[j, i] != 0
                
                x_i = embeddings[i, :]
                x_j = embeddings[j, :]
                
                d = poincare_distance(x_i, x_j; c=curvature)
                
                # 连接的节点应该距离近，不连接的应该距离远
                if is_connected
                    target_d = 0.1  # 目标距离小
                else
                    target_d = 2.0  # 目标距离大
                end
                
                loss = (d - target_d)^2 * (is_connected ? 5.0 : 0.1)
                epoch_loss += loss
                
                if is_connected
                    # 更新梯度
                    grad_i, grad_j = _compute_distance_gradients(
                        x_i, x_j, d, target_d, curvature
                    )
                    
                    embeddings[i, :] = riemannian_sgd_step(x_i, grad_i, lr; c=curvature)
                    embeddings[j, :] = riemannian_sgd_step(x_j, grad_j, lr; c=curvature)
                end
            end
        end
        
        if verbose && epoch % 20 == 0
            println("  Network embedding epoch $epoch: Loss = $(round(epoch_loss, digits=4))")
        end
    end
    
    return embeddings
end

# ═══════════════════════════════════════════════════════════════════════════════
# 嵌入质量评估
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_distortion(embeddings::Matrix{Float64}, original_distances::Matrix{Float64}, c::Float64) -> Float64

计算嵌入失真度。

# 数学定义
distortion = mean(|d_embedding(i,j) - d_original(i,j)| / d_original(i,j))

失真度越低，表示嵌入越好地保持了原始距离关系。
"""
function compute_distortion(
    embeddings::Matrix{Float64},
    original_distances::Matrix{Float64},
    c::Float64
)
    n = size(embeddings, 1)
    total_distortion = 0.0
    count = 0
    
    for i in 1:n
        for j in (i+1):n
            orig_d = original_distances[i, j]
            if orig_d > 0
                emb_d = poincare_distance(embeddings[i, :], embeddings[j, :]; c=c)
                rel_error = abs(emb_d - orig_d) / orig_d
                total_distortion += rel_error
                count += 1
            end
        end
    end
    
    return count > 0 ? total_distortion / count : 0.0
end

"""
    compute_map_score(embeddings::Matrix{Float64}, labels::Vector{Int}; k::Int=10, c::Float64=1.0) -> Float64

计算 Mean Average Precision (MAP@k)。

评估嵌入是否将同类样本映射到近邻位置。

# 参数
- `embeddings`: 嵌入矩阵
- `labels`: 样本标签
- `k`: 评估前 k 个近邻
- `c`: 曲率
"""
function compute_map_score(
    embeddings::Matrix{Float64},
    labels::Vector{Int};
    k::Int = 10,
    c::Float64 = 1.0
)
    n = size(embeddings, 1)
    D = poincare_distance_matrix(embeddings; c=c)
    
    ap_scores = Float64[]
    
    for i in 1:n
        # 获取距离排序（排除自身）
        distances = D[i, :]
        sorted_indices = sortperm(distances)
        filter!(x -> x != i, sorted_indices)
        
        # 计算 Precision@k
        neighbors = sorted_indices[1:min(k, length(sorted_indices))]
        same_label = [labels[j] == labels[i] for j in neighbors]
        
        # 计算 AP
        if sum(same_label) > 0
            precisions = Float64[]
            tp = 0
            for (rank, is_same) in enumerate(same_label)
                if is_same
                    tp += 1
                    push!(precisions, tp / rank)
                end
            end
            push!(ap_scores, mean(precisions))
        else
            push!(ap_scores, 0.0)
        end
    end
    
    return mean(ap_scores)
end

"""
    riemannian_sgd_step!(embeddings::Matrix{Float64}, gradients::Matrix{Float64}, lr::Float64; c::Float64=1.0)

批量黎曼 SGD 更新。
"""
function riemannian_sgd_step!(
    embeddings::Matrix{Float64},
    gradients::Matrix{Float64},
    lr::Float64;
    c::Float64 = 1.0
)
    n = size(embeddings, 1)
    
    for i in 1:n
        x = embeddings[i, :]
        g = gradients[i, :]
        embeddings[i, :] = riemannian_sgd_step(x, g, lr; c=c)
    end
end
