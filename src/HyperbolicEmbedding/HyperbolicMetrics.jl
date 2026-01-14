# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        HyperbolicMetrics.jl                                   ║
# ║                       双曲距离度量实现                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
双曲距离度量模块

实现庞加莱球和相关双曲空间模型中的距离度量：
- 庞加莱球距离
- 距离矩阵批量计算
- 双曲中点和质心
- 测地线插值

数学基础：
庞加莱球距离 d(x,y) = arcosh(1 + 2||x-y||² / ((1-||x||²)(1-||y||²)))
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 庞加莱球距离
# ═══════════════════════════════════════════════════════════════════════════════

"""
    poincare_distance(x::AbstractVector{T}, y::AbstractVector{T}; c::T=T(1.0)) where T -> T

计算庞加莱球中两点间的双曲距离。

# 数学定义
d_c(x, y) = (2/√c) · arctanh(√c ||(-x) ⊕_c y||)

等价形式（更直接的计算）：
d(x, y) = arcosh(1 + 2||x-y||² / ((1-||x||²)(1-||y||²)))

# 参数
- `x`: 第一个庞加莱球点
- `y`: 第二个庞加莱球点
- `c`: 曲率参数（默认 1.0）

# 返回值
非负距离值

# 性质
- 对称性：d(x, y) = d(y, x)
- 三角不等式：d(x, z) ≤ d(x, y) + d(y, z)
- 正定性：d(x, y) = 0 当且仅当 x = y
- 距离趋近边界时趋向无穷大

# 示例
```julia
x = [0.3, 0.0]
y = [0.0, 0.3]
d = poincare_distance(x, y)  # ≈ 0.693
```
"""
function poincare_distance(
    x::AbstractVector{T},
    y::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    @assert length(x) == length(y) "向量维度必须相同"
    
    # 计算各项
    x_sq = dot(x, x)
    y_sq = dot(y, y)
    diff_sq = sum((x .- y).^2)
    
    # 数值保护
    x_sq = min(x_sq, one(T) - T(1e-10))
    y_sq = min(y_sq, one(T) - T(1e-10))
    
    # arcosh 参数
    # 1 + 2 * ||x-y||² / ((1 - ||x||²)(1 - ||y||²))
    denominator = (one(T) - x_sq) * (one(T) - y_sq)
    denominator = max(denominator, T(1e-15))  # 防止除零
    
    arg = one(T) + T(2) * diff_sq / denominator
    arg = max(arg, one(T))  # arcosh 参数必须 >= 1
    
    # 计算距离
    sqrt_c = sqrt(c)
    distance = (T(2) / sqrt_c) * acosh(arg)
    
    return distance
end

"""
    poincare_distance_matrix(X::AbstractMatrix{T}, Y::AbstractMatrix{T}; c::T=T(1.0)) where T -> Matrix{T}

计算两组点之间的距离矩阵。

# 参数
- `X`: 第一组点 (n × dim)
- `Y`: 第二组点 (m × dim)
- `c`: 曲率参数

# 返回值
距离矩阵 D (n × m)，其中 D[i,j] = d(X[i,:], Y[j,:])

# 性能优化
使用向量化操作避免循环，适用于大规模计算。
"""
function poincare_distance_matrix(
    X::AbstractMatrix{T},
    Y::AbstractMatrix{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    n, dim_x = size(X)
    m, dim_y = size(Y)
    
    @assert dim_x == dim_y "点的维度必须相同"
    
    D = Matrix{T}(undef, n, m)
    
    # 预计算范数平方
    X_sq = vec(sum(X.^2, dims=2))
    Y_sq = vec(sum(Y.^2, dims=2))
    
    sqrt_c = sqrt(c)
    
    @inbounds for j in 1:m
        y_j = @view Y[j, :]
        y_sq_j = Y_sq[j]
        y_sq_j = min(y_sq_j, one(T) - T(1e-10))
        
        for i in 1:n
            x_i = @view X[i, :]
            x_sq_i = X_sq[i]
            x_sq_i = min(x_sq_i, one(T) - T(1e-10))
            
            # ||x_i - y_j||²
            diff_sq = sum((x_i .- y_j).^2)
            
            # arcosh 参数
            denom = (one(T) - x_sq_i) * (one(T) - y_sq_j)
            denom = max(denom, T(1e-15))
            
            arg = one(T) + T(2) * diff_sq / denom
            arg = max(arg, one(T))
            
            D[i, j] = (T(2) / sqrt_c) * acosh(arg)
        end
    end
    
    return D
end

"""
    poincare_distance_matrix(X::AbstractMatrix{T}; c::T=T(1.0)) where T -> Matrix{T}

计算单组点内部的距离矩阵（对称矩阵）。
"""
function poincare_distance_matrix(
    X::AbstractMatrix{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    n = size(X, 1)
    D = zeros(T, n, n)
    
    X_sq = vec(sum(X.^2, dims=2))
    sqrt_c = sqrt(c)
    
    @inbounds for i in 1:n
        for j in (i+1):n
            x_sq_i = min(X_sq[i], one(T) - T(1e-10))
            x_sq_j = min(X_sq[j], one(T) - T(1e-10))
            
            diff_sq = sum((X[i, :] .- X[j, :]).^2)
            
            denom = (one(T) - x_sq_i) * (one(T) - x_sq_j)
            denom = max(denom, T(1e-15))
            
            arg = one(T) + T(2) * diff_sq / denom
            arg = max(arg, one(T))
            
            d = (T(2) / sqrt_c) * acosh(arg)
            D[i, j] = d
            D[j, i] = d
        end
    end
    
    return D
end

# ═══════════════════════════════════════════════════════════════════════════════
# 双曲中点和质心
# ═══════════════════════════════════════════════════════════════════════════════

"""
    hyperbolic_midpoint(x::AbstractVector{T}, y::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

计算两点的双曲中点。

# 数学定义
midpoint = exp_x(0.5 · log_x(y))

# 几何意义
测地线 γ(x, y) 的中点，满足 d(x, m) = d(m, y) = d(x, y)/2
"""
function hyperbolic_midpoint(
    x::AbstractVector{T},
    y::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    # 使用测地线插值在 t=0.5 处
    return geodesic_interpolation(x, y, T(0.5); c=c)
end

"""
    hyperbolic_centroid(X::AbstractMatrix{T}; c::T=T(1.0), max_iter::Int=100, tol::T=T(1e-6)) where T -> Vector{T}

计算点集的双曲质心（Fréchet 均值）。

# 数学定义
质心 μ = argmin_p Σᵢ d(p, xᵢ)²

# 算法
迭代加权平均法：
1. 初始化 μ = 欧氏均值（投影到球内）
2. 重复：μ = exp_μ(Σᵢ log_μ(xᵢ) / n)
3. 直到收敛

# 参数
- `X`: 点集矩阵 (n × dim)
- `c`: 曲率
- `max_iter`: 最大迭代次数
- `tol`: 收敛容差
"""
function hyperbolic_centroid(
    X::AbstractMatrix{T};
    c::T = T(1.0),
    max_iter::Int = 100,
    tol::T = T(1e-6)
) where T<:AbstractFloat
    n, dim = size(X)
    
    if n == 1
        return Vector{T}(X[1, :])
    end
    
    # 初始化为欧氏均值
    mu = vec(mean(X, dims=1))
    norm_mu = norm(mu)
    if norm_mu >= one(T)
        mu .*= (T(0.9) / norm_mu)
    end
    
    for iter in 1:max_iter
        # 计算所有对数映射的平均
        log_sum = zeros(T, dim)
        for i in 1:n
            x_i = @view X[i, :]
            log_sum .+= log_map(mu, Vector{T}(x_i); c=c)
        end
        direction = log_sum ./ n
        
        # 检查收敛
        if norm(direction) < tol
            break
        end
        
        # 更新质心
        mu = exp_map(mu, direction; c=c)
    end
    
    return mu
end

"""
    hyperbolic_variance(X::AbstractMatrix{T}, mu::AbstractVector{T}; c::T=T(1.0)) where T -> T

计算点集相对于质心的双曲方差。

# 数学定义
Var = (1/n) Σᵢ d(μ, xᵢ)²
"""
function hyperbolic_variance(
    X::AbstractMatrix{T},
    mu::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    n = size(X, 1)
    total_sq_dist = zero(T)
    
    for i in 1:n
        x_i = @view X[i, :]
        d = poincare_distance(mu, Vector{T}(x_i); c=c)
        total_sq_dist += d^2
    end
    
    return total_sq_dist / n
end

# ═══════════════════════════════════════════════════════════════════════════════
# 测地线插值
# ═══════════════════════════════════════════════════════════════════════════════

"""
    geodesic_interpolation(x::AbstractVector{T}, y::AbstractVector{T}, t::T; c::T=T(1.0)) where T -> Vector{T}

测地线插值：在 x 和 y 之间的测地线上按比例 t 取点。

# 数学定义
γ(t) = exp_x(t · log_x(y))

# 参数
- `x`: 起点
- `y`: 终点
- `t`: 插值参数，t ∈ [0, 1]
- `c`: 曲率

# 返回值
测地线上 t 比例处的点

# 特殊情况
- t = 0: 返回 x
- t = 1: 返回 y
- t = 0.5: 返回中点
"""
function geodesic_interpolation(
    x::AbstractVector{T},
    y::AbstractVector{T},
    t::T;
    c::T = T(1.0)
) where T<:AbstractFloat
    @assert zero(T) <= t <= one(T) "插值参数 t 必须在 [0, 1] 范围内"
    
    if t < T(1e-10)
        return Vector{T}(x)
    elseif t > one(T) - T(1e-10)
        return Vector{T}(y)
    end
    
    # log_x(y)
    log_xy = log_map(x, y; c=c)
    
    # t * log_x(y)
    scaled_log = t .* log_xy
    
    # exp_x(t * log_x(y))
    return exp_map(x, scaled_log; c=c)
end

"""
    geodesic_path(x::AbstractVector{T}, y::AbstractVector{T}; n_points::Int=100, c::T=T(1.0)) where T -> Matrix{T}

生成测地线路径上的采样点。

# 返回值
路径点矩阵 (n_points × dim)
"""
function geodesic_path(
    x::AbstractVector{T},
    y::AbstractVector{T};
    n_points::Int = 100,
    c::T = T(1.0)
) where T<:AbstractFloat
    dim = length(x)
    path = Matrix{T}(undef, n_points, dim)
    
    t_values = range(zero(T), one(T), length=n_points)
    
    for (i, t) in enumerate(t_values)
        path[i, :] = geodesic_interpolation(x, y, T(t); c=c)
    end
    
    return path
end

# ═══════════════════════════════════════════════════════════════════════════════
# 相似度和核函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
    hyperbolic_similarity(x::AbstractVector{T}, y::AbstractVector{T}; c::T=T(1.0), sigma::T=T(1.0)) where T -> T

基于双曲距离的相似度。

# 数学定义
sim(x, y) = exp(-d(x, y)² / (2σ²))

# 返回值
相似度值 ∈ (0, 1]，距离越近越接近 1
"""
function hyperbolic_similarity(
    x::AbstractVector{T},
    y::AbstractVector{T};
    c::T = T(1.0),
    sigma::T = T(1.0)
) where T<:AbstractFloat
    d = poincare_distance(x, y; c=c)
    return exp(-d^2 / (T(2) * sigma^2))
end

"""
    hyperbolic_kernel_matrix(X::AbstractMatrix{T}, Y::AbstractMatrix{T}; c::T=T(1.0), sigma::T=T(1.0)) where T -> Matrix{T}

计算双曲核矩阵（相似度矩阵）。
"""
function hyperbolic_kernel_matrix(
    X::AbstractMatrix{T},
    Y::AbstractMatrix{T};
    c::T = T(1.0),
    sigma::T = T(1.0)
) where T<:AbstractFloat
    D = poincare_distance_matrix(X, Y; c=c)
    return exp.(-D.^2 ./ (T(2) * sigma^2))
end
