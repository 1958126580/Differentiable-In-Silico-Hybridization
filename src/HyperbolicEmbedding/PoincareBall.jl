# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           PoincareBall.jl                                     ║
# ║                      庞加莱球模型核心实现                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
庞加莱球模型模块

实现庞加莱球（Poincaré Ball）双曲空间模型的完整几何运算：
- Möbius 运算（加法、标量乘法、陀螺）
- 指数/对数映射
- 并行传输
- 黎曼梯度转换

数学基础：
庞加莱球 B^n = {x ∈ R^n : ||x|| < 1} 配备度量
ds² = (2/(1-||x||²))² ||dx||²
构成常曲率 K = -1 的双曲空间模型。

参考文献：
- Nickel & Kiela (2017): Poincaré Embeddings for Learning Hierarchical Representations
- Ganea et al. (2018): Hyperbolic Neural Networks
"""

using LinearAlgebra
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════════════════

const POINCARE_EPS = 1e-15
const POINCARE_MAX_NORM = 1.0 - 1e-5

# ═══════════════════════════════════════════════════════════════════════════════
# 基本几何量
# ═══════════════════════════════════════════════════════════════════════════════

"""
    conformal_factor(x::AbstractVector{T}) where T -> T

计算庞加莱球点 x 处的共形因子 λ_x。

# 数学定义
λ_x = 2 / (1 - ||x||²)

共形因子将欧氏度量缩放为双曲度量。

# 示例
```julia
x = [0.3, 0.4]
λ = conformal_factor(x)  # = 2 / (1 - 0.25) = 2.67
```
"""
function conformal_factor(x::AbstractVector{T}) where T<:AbstractFloat
    norm_sq = dot(x, x)
    # 数值保护：防止分母为零
    norm_sq = min(norm_sq, one(T) - POINCARE_EPS)
    return T(2) / (one(T) - norm_sq)
end

"""
    mobius_add(x::AbstractVector{T}, y::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

Möbius 加法：庞加莱球中的向量加法。

# 数学定义
对于曲率 c（负值用 |c| = 1/R² 表示），Möbius 加法为：

x ⊕_c y = ((1 + 2c⟨x,y⟩ + c||y||²)x + (1 - c||x||²)y) / (1 + 2c⟨x,y⟩ + c²||x||²||y||²)

# 参数
- `x`: 第一个庞加莱球点
- `y`: 第二个庞加莱球点
- `c`: 曲率参数（默认 1.0，对应 K = -1）

# 性质
- 非交换：x ⊕ y ≠ y ⊕ x
- 非结合
- 左消去：(-x) ⊕ (x ⊕ y) = y

# 示例
```julia
x = [0.3, 0.0]
y = [0.0, 0.4]
z = mobius_add(x, y)
```
"""
function mobius_add(
    x::AbstractVector{T},
    y::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    @assert length(x) == length(y) "向量维度必须相同"
    
    x_sq = dot(x, x)
    y_sq = dot(y, y)
    xy = dot(x, y)
    
    # 数值保护
    x_sq = min(x_sq, one(T) - POINCARE_EPS)
    y_sq = min(y_sq, one(T) - POINCARE_EPS)
    
    # 分子
    num_coef_x = one(T) + T(2) * c * xy + c * y_sq
    num_coef_y = one(T) - c * x_sq
    numerator = num_coef_x .* x .+ num_coef_y .* y
    
    # 分母
    denom = one(T) + T(2) * c * xy + c^2 * x_sq * y_sq
    denom = max(denom, POINCARE_EPS)  # 防止除零
    
    result = numerator ./ denom
    
    # 投影回球内
    return _clamp_to_ball(result)
end

"""
    mobius_scalar_mul(r::T, x::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

Möbius 标量乘法。

# 数学定义
r ⊗_c x = (1/√c) tanh(r · arctanh(√c ||x||)) · (x/||x||)

# 参数
- `r`: 标量
- `x`: 庞加莱球点
- `c`: 曲率参数

# 性质
- (r + s) ⊗ x = r ⊗ x ⊕ s ⊗ x
- r ⊗ (x ⊕ y) ≠ r ⊗ x ⊕ r ⊗ y（非分配）
"""
function mobius_scalar_mul(
    r::T,
    x::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    sqrt_c = sqrt(c)
    norm_x = norm(x)
    
    if norm_x < POINCARE_EPS
        return zeros(T, length(x))
    end
    
    # 数值稳定的 arctanh
    scaled_norm = sqrt_c * norm_x
    scaled_norm = min(scaled_norm, one(T) - POINCARE_EPS)
    
    # tanh(r · arctanh(√c ||x||)) / (√c ||x||)
    arctanh_val = atanh(scaled_norm)
    tanh_val = tanh(r * arctanh_val)
    
    # 结果
    result = (tanh_val / (sqrt_c * norm_x)) .* x
    
    return _clamp_to_ball(result)
end

"""
    mobius_gyration(a::AbstractVector{T}, b::AbstractVector{T}, v::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

计算 Möbius 陀螺（Gyration）运算。

陀螺描述了庞加莱球中的"旋转"效应，用于并行传输。

# 数学定义
gyr[a, b](v) = (-a) ⊕ (a ⊕ (b ⊕ v)) ⊖ b

这量化了从 b 到 a 的并行传输产生的旋转。
"""
function mobius_gyration(
    a::AbstractVector{T},
    b::AbstractVector{T},
    v::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    # 简化计算：使用直接公式
    a_sq = dot(a, a)
    b_sq = dot(b, b)
    ab = dot(a, b)
    av = dot(a, v)
    bv = dot(b, v)
    
    # 陀螺矩阵系数
    denom = one(T) + T(2) * c * ab + c^2 * a_sq * b_sq
    denom = max(denom, POINCARE_EPS)
    
    # 完整陀螺公式
    coef_v = one(T) + T(2) * c * ab + c * a_sq
    coef_a = -T(2) * c * bv * (one(T) + c * ab)
    coef_b = T(2) * c * av
    
    result = (coef_v .* v .+ coef_a .* a .+ coef_b .* b) ./ denom
    
    return Vector{T}(result)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 指数映射和对数映射
# ═══════════════════════════════════════════════════════════════════════════════

"""
    exp_map(x::AbstractVector{T}, v::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

指数映射：从切空间到庞加莱球。

# 数学定义
exp_x(v) = x ⊕_c (tanh(√c λ_x ||v|| / 2) · v / (√c ||v||))

将点 x 处切空间中的向量 v 映射到庞加莱球上的点。

# 参数
- `x`: 基点（球上的点）
- `v`: 切向量（切空间中的向量）
- `c`: 曲率参数

# 几何意义
沿着以 x 为起点、以 v 为初速度方向的测地线，移动距离 ||v||_x 后到达的点。

# 示例
```julia
x = [0.0, 0.0]  # 原点
v = [0.5, 0.0]  # 切向量
y = exp_map(x, v)  # 沿测地线到达的点
```
"""
function exp_map(
    x::AbstractVector{T},
    v::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    sqrt_c = sqrt(c)
    norm_v = norm(v)
    
    if norm_v < POINCARE_EPS
        return Vector{T}(x)
    end
    
    lambda_x = conformal_factor(x)
    
    # tanh((√c λ_x ||v||) / 2) / (√c ||v||)
    arg = sqrt_c * lambda_x * norm_v / T(2)
    tanh_factor = tanh(arg) / (sqrt_c * norm_v)
    
    # 方向向量
    direction = tanh_factor .* v
    
    # Möbius 加法
    result = mobius_add(x, direction; c=c)
    
    return result
end

"""
    log_map(x::AbstractVector{T}, y::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

对数映射：从庞加莱球到切空间。

# 数学定义
log_x(y) = (2 / (√c λ_x)) · arctanh(√c ||(-x) ⊕_c y||) · ((-x) ⊕_c y) / ||(-x) ⊕_c y||

是指数映射的逆运算。

# 参数
- `x`: 基点（球上的点）
- `y`: 目标点（球上的点）
- `c`: 曲率参数

# 返回值
x 处切空间中的向量，满足 exp_x(log_x(y)) = y

# 几何意义
从 x 到 y 的测地线的初始切向量，其范数等于 x 到 y 的双曲距离。
"""
function log_map(
    x::AbstractVector{T},
    y::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    sqrt_c = sqrt(c)
    
    # (-x) ⊕ y
    neg_x = -x
    diff = mobius_add(neg_x, y; c=c)
    norm_diff = norm(diff)
    
    if norm_diff < POINCARE_EPS
        return zeros(T, length(x))
    end
    
    lambda_x = conformal_factor(x)
    
    # arctanh(√c ||diff||)
    scaled_norm = sqrt_c * norm_diff
    scaled_norm = min(scaled_norm, one(T) - POINCARE_EPS)
    arctanh_val = atanh(scaled_norm)
    
    # (2 / (√c λ_x)) · arctanh / ||diff||
    scale = (T(2) / (sqrt_c * lambda_x)) * arctanh_val / norm_diff
    
    return scale .* diff
end

"""
    exp_map_zero(v::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

原点处的指数映射（简化版本）。

# 数学定义
exp_0(v) = tanh(√c ||v||) · v / (√c ||v||)

比一般指数映射更高效，常用于嵌入初始化。
"""
function exp_map_zero(v::AbstractVector{T}; c::T = T(1.0)) where T<:AbstractFloat
    sqrt_c = sqrt(c)
    norm_v = norm(v)
    
    if norm_v < POINCARE_EPS
        return zeros(T, length(v))
    end
    
    scale = tanh(sqrt_c * norm_v) / (sqrt_c * norm_v)
    result = scale .* v
    
    return _clamp_to_ball(result)
end

"""
    log_map_zero(y::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

原点处的对数映射（简化版本）。

# 数学定义
log_0(y) = arctanh(√c ||y||) · y / (√c ||y||)
"""
function log_map_zero(y::AbstractVector{T}; c::T = T(1.0)) where T<:AbstractFloat
    sqrt_c = sqrt(c)
    norm_y = norm(y)
    
    if norm_y < POINCARE_EPS
        return zeros(T, length(y))
    end
    
    scaled_norm = sqrt_c * norm_y
    scaled_norm = min(scaled_norm, one(T) - POINCARE_EPS)
    
    scale = atanh(scaled_norm) / (sqrt_c * norm_y)
    
    return scale .* y
end

# ═══════════════════════════════════════════════════════════════════════════════
# 并行传输
# ═══════════════════════════════════════════════════════════════════════════════

"""
    parallel_transport(x::AbstractVector{T}, y::AbstractVector{T}, v::AbstractVector{T}; c::T=T(1.0)) where T -> Vector{T}

沿测地线将切向量从 x 并行传输到 y。

# 数学定义
P_{x→y}(v) = (λ_x / λ_y) · gyr[y, -x](v)

# 参数
- `x`: 起点
- `y`: 终点
- `v`: x 处的切向量
- `c`: 曲率参数

# 返回值
y 处的切向量

# 几何意义
保持切向量与测地线的"夹角"不变地移动。
在黎曼优化中用于动量更新。
"""
function parallel_transport(
    x::AbstractVector{T},
    y::AbstractVector{T},
    v::AbstractVector{T};
    c::T = T(1.0)
) where T<:AbstractFloat
    lambda_x = conformal_factor(x)
    lambda_y = conformal_factor(y)
    
    # 陀螺运算
    neg_x = -x
    gyr_v = mobius_gyration(y, neg_x, v; c=c)
    
    # 缩放因子
    scale = lambda_x / lambda_y
    
    return scale .* gyr_v
end

# ═══════════════════════════════════════════════════════════════════════════════
# 黎曼梯度
# ═══════════════════════════════════════════════════════════════════════════════

"""
    riemannian_gradient(x::AbstractVector{T}, euclidean_grad::AbstractVector{T}) where T -> Vector{T}

将欧氏梯度转换为黎曼梯度。

# 数学定义
grad_R f(x) = (1/λ_x)² · grad_E f(x)

# 参数
- `x`: 庞加莱球上的点
- `euclidean_grad`: 欧氏梯度

# 返回值
黎曼梯度（切向量）

# 用途
在庞加莱球上进行梯度下降优化时，需要将自动微分得到的欧氏梯度
转换为黎曼梯度，以确保更新方向在切空间内。
"""
function riemannian_gradient(
    x::AbstractVector{T},
    euclidean_grad::AbstractVector{T}
) where T<:AbstractFloat
    lambda_x = conformal_factor(x)
    scale = one(T) / (lambda_x^2)
    return scale .* euclidean_grad
end

"""
    riemannian_sgd_step(x::AbstractVector{T}, grad::AbstractVector{T}, lr::T; c::T=T(1.0)) where T -> Vector{T}

执行一步黎曼 SGD 更新。

# 数学定义
x_{t+1} = exp_x(-η · grad)

# 参数
- `x`: 当前点
- `grad`: 欧氏梯度
- `lr`: 学习率
- `c`: 曲率

# 返回值
更新后的点（保证在庞加莱球内）
"""
function riemannian_sgd_step(
    x::AbstractVector{T},
    grad::AbstractVector{T},
    lr::T;
    c::T = T(1.0)
) where T<:AbstractFloat
    # 转换为黎曼梯度
    riem_grad = riemannian_gradient(x, grad)
    
    # 负梯度方向
    direction = -lr .* riem_grad
    
    # 指数映射更新
    return exp_map(x, direction; c=c)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
    random_poincare_point(dim::Int; scale::Float64=0.1, rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector{Float64}

生成庞加莱球内的随机点。

# 参数
- `dim`: 点的维度
- `scale`: 控制点到原点距离的缩放因子
- `rng`: 随机数生成器

# 生成策略
1. 生成标准正态向量
2. 缩放使范数服从均匀分布
3. 乘以 scale 控制距离
"""
function random_poincare_point(
    dim::Int;
    scale::Float64 = 0.1,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    # 生成均匀分布在球内的点
    x = randn(rng, dim)
    x ./= norm(x)  # 单位向量
    
    # 径向分布：r ~ U(0, scale)^(1/dim) 保证均匀分布
    r = scale * rand(rng)^(1/dim)
    
    return r .* x
end

"""
    project_to_ball(x::AbstractVector{T}; max_norm::T=T(POINCARE_MAX_NORM)) where T -> Vector{T}

将向量投影到庞加莱球内。

如果 ||x|| >= max_norm，则投影为 x × max_norm / ||x||
"""
function project_to_ball(
    x::AbstractVector{T};
    max_norm::T = T(POINCARE_MAX_NORM)
) where T<:AbstractFloat
    return _clamp_to_ball(x; max_norm=max_norm)
end

"""
内部函数：裁剪向量到球内
"""
function _clamp_to_ball(
    x::AbstractVector{T};
    max_norm::T = T(POINCARE_MAX_NORM)
) where T<:AbstractFloat
    norm_x = norm(x)
    if norm_x >= max_norm
        return x .* (max_norm / norm_x)
    end
    return Vector{T}(x)
end
