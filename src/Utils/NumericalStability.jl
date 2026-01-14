# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        NumericalStability.jl                                  ║
# ║                        数值稳定性工具函数                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
数值稳定性模块

提供在双曲空间计算和深度学习中常用的数值稳定性工具：
- Log空间运算（防止下溢）
- 安全的数学函数（防止NaN/Inf）
- 庞加莱球边界保护
- 梯度检验工具

这些函数对于确保可微编程的稳定性至关重要。
"""

using LinearAlgebra
using LogExpFunctions

# ═══════════════════════════════════════════════════════════════════════════════
# Log空间运算 (Log-Space Operations)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    log_sum_exp(a::T, b::T) where T<:Real -> T

计算 log(exp(a) + exp(b))，数值稳定版本。

# 数学原理
log(exp(a) + exp(b)) = max(a,b) + log(1 + exp(-|a-b|))

这避免了直接计算 exp(a) 可能导致的溢出。

# 示例
```julia
# 直接计算会溢出
log(exp(1000.0) + exp(1001.0))  # Inf

# 稳定版本
log_sum_exp(1000.0, 1001.0)  # ≈ 1001.31
```
"""
function log_sum_exp(a::T, b::T) where T<:Real
    m = max(a, b)
    return m + log1p(exp(-abs(a - b)))
end

"""
    log_sum_exp(x::AbstractVector{T}) where T<:Real -> T

计算向量元素的 log-sum-exp。

# 数学定义
LSE(x) = log(Σᵢ exp(xᵢ))
"""
function log_sum_exp(x::AbstractVector{T}) where T<:Real
    if isempty(x)
        return T(-Inf)
    end
    m = maximum(x)
    if isinf(m)
        return m
    end
    return m + log(sum(exp.(x .- m)))
end

"""
    log_subtract_exp(a::T, b::T) where T<:Real -> T

计算 log(exp(a) - exp(b))，要求 a > b。

# 数学原理
log(exp(a) - exp(b)) = a + log(1 - exp(b - a))

用于计算似然比等场景。
"""
function log_subtract_exp(a::T, b::T) where T<:Real
    if b >= a
        error("log_subtract_exp 要求 a > b, 但得到 a=$a, b=$b")
    end
    return a + log1p(-exp(b - a))
end

"""
    safe_log(x::T; eps::T=T(1e-15)) where T<:Real -> T

安全的对数函数，避免 log(0) 返回 -Inf。

# 参数
- `x`: 输入值
- `eps`: 最小值下界

# 返回
log(max(x, eps))
"""
function safe_log(x::T; eps::T = T(1e-15)) where T<:Real
    return log(max(x, eps))
end

"""
    safe_exp(x::T; max_val::T=T(700)) where T<:Real -> T

安全的指数函数，防止溢出。

# 参数
- `x`: 输入值
- `max_val`: 指数上界（Float64 约 700 时达到最大值）

# 返回
exp(min(x, max_val))
"""
function safe_exp(x::T; max_val::T = T(700)) where T<:Real
    return exp(min(x, max_val))
end

"""
    safe_divide(a::T, b::T; eps::T=T(1e-15)) where T<:Real -> T

安全的除法，防止除零错误。

# 返回
a / max(|b|, eps) × sign(b)
"""
function safe_divide(a::T, b::T; eps::T = T(1e-15)) where T<:Real
    return a / (sign(b) * max(abs(b), eps))
end

# ═══════════════════════════════════════════════════════════════════════════════
# 庞加莱球边界保护 (Poincaré Ball Boundary Protection)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    clamp_to_ball(x::AbstractVector{T}; max_norm::T=T(1.0-1e-5), min_norm::T=T(1e-15)) where T -> Vector{T}

将向量裁剪到庞加莱球内。

# 参数
- `x`: 输入向量
- `max_norm`: 最大允许范数（必须 < 1）
- `min_norm`: 最小允许范数

# 数学操作
如果 ||x|| >= max_norm，则 x ← x × max_norm / ||x||
如果 ||x|| < min_norm，则 x ← x × min_norm / ||x||（防止数值退化）

# 示例
```julia
# 超出边界的点
x = [0.8, 0.7, 0.6]
clamp_to_ball(x)  # 被投影回球内
```
"""
function clamp_to_ball(
    x::AbstractVector{T};
    max_norm::T = T(1.0 - 1e-5),
    min_norm::T = T(1e-15)
) where T<:AbstractFloat
    norm_x = norm(x)
    
    if norm_x < min_norm
        # 太接近原点，添加微小扰动
        return x .+ T(min_norm) .* normalize(randn(T, length(x)))
    elseif norm_x >= max_norm
        # 超出边界，投影回来
        return x .* (max_norm / norm_x)
    else
        return Vector{T}(x)
    end
end

"""
    clamp_to_ball!(x::AbstractVector{T}; max_norm::T=T(1.0-1e-5)) where T

原地裁剪向量到庞加莱球内。
"""
function clamp_to_ball!(
    x::AbstractVector{T};
    max_norm::T = T(1.0 - 1e-5),
    min_norm::T = T(1e-15)
) where T<:AbstractFloat
    norm_x = norm(x)
    
    if norm_x >= max_norm
        x .*= (max_norm / norm_x)
    elseif norm_x < min_norm && norm_x > 0
        x .*= (min_norm / norm_x)
    end
    return x
end

"""
    project_to_tangent(v::AbstractVector{T}, x::AbstractVector{T}) where T -> Vector{T}

将向量 v 投影到点 x 处的切空间。

对于庞加莱球，切空间是整个欧氏空间，所以这主要用于数值稳定性。

# 用途
在黎曼优化中，确保梯度在切空间内。
"""
function project_to_tangent(
    v::AbstractVector{T},
    x::AbstractVector{T}
) where T<:AbstractFloat
    # 对于庞加莱球，切空间是 R^n，无需特殊投影
    # 但我们确保数值稳定性
    return Vector{T}(v)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 数值检验工具 (Numerical Checking Utilities)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    check_nan_inf(x::AbstractArray; name::String="array") -> Bool

检查数组中是否包含 NaN 或 Inf，如有则抛出错误。

# 参数
- `x`: 待检查数组
- `name`: 数组名称（用于错误信息）

# 返回
`true` 如果数组数值正常
"""
function check_nan_inf(x::AbstractArray; name::String = "array")
    if any(isnan, x)
        error("检测到 NaN 值在 $name 中")
    end
    if any(isinf, x)
        error("检测到 Inf 值在 $name 中")
    end
    return true
end

"""
    is_numerically_stable(x::AbstractArray; tol::Float64=1e10) -> Bool

检查数值是否在合理范围内。

# 参数
- `x`: 待检查数组
- `tol`: 最大允许绝对值

# 返回
`true` 如果所有值都在 [-tol, tol] 范围内且无 NaN
"""
function is_numerically_stable(x::AbstractArray; tol::Float64 = 1e10)
    return !any(isnan, x) && !any(isinf, x) && maximum(abs, x) < tol
end

"""
    numerical_gradient(f, x::AbstractVector{T}; eps::T=T(1e-5)) where T -> Vector{T}

使用有限差分计算数值梯度（用于梯度检验）。

# 参数
- `f`: 标量函数 f: R^n → R
- `x`: 求梯度点
- `eps`: 差分步长

# 返回
数值梯度向量

# 示例
```julia
f(x) = sum(x.^2)
x = [1.0, 2.0, 3.0]
grad = numerical_gradient(f, x)  # ≈ [2.0, 4.0, 6.0]
```
"""
function numerical_gradient(
    f::Function,
    x::AbstractVector{T};
    eps::T = T(1e-5)
) where T<:AbstractFloat
    n = length(x)
    grad = zeros(T, n)
    
    for i in 1:n
        x_plus = copy(x)
        x_minus = copy(x)
        x_plus[i] += eps
        x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    end
    
    return grad
end

"""
    numerical_hessian(f, x::AbstractVector{T}; eps::T=T(1e-4)) where T -> Matrix{T}

使用有限差分计算数值 Hessian 矩阵。

# 参数
- `f`: 标量函数 f: R^n → R
- `x`: 求 Hessian 点
- `eps`: 差分步长

# 返回
Hessian 矩阵 H[i,j] = ∂²f/∂xᵢ∂xⱼ
"""
function numerical_hessian(
    f::Function,
    x::AbstractVector{T};
    eps::T = T(1e-4)
) where T<:AbstractFloat
    n = length(x)
    H = zeros(T, n, n)
    
    f0 = f(x)
    
    for i in 1:n
        for j in i:n
            x_pp = copy(x)
            x_pm = copy(x)
            x_mp = copy(x)
            x_mm = copy(x)
            
            x_pp[i] += eps
            x_pp[j] += eps
            
            x_pm[i] += eps
            x_pm[j] -= eps
            
            x_mp[i] -= eps
            x_mp[j] += eps
            
            x_mm[i] -= eps
            x_mm[j] -= eps
            
            H[i, j] = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * eps^2)
            H[j, i] = H[i, j]  # 对称
        end
    end
    
    return H
end

# ═══════════════════════════════════════════════════════════════════════════════
# 矩阵稳定性工具 (Matrix Stability Utilities)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    stabilize_covariance(Σ::AbstractMatrix{T}; eps::T=T(1e-6)) where T -> Matrix{T}

稳定协方差矩阵，确保正定性。

# 操作
1. 强制对称化：Σ ← (Σ + Σᵀ) / 2
2. 添加正则化：Σ ← Σ + εI
3. 检查正定性

# 用途
用于混合模型中的方差分量估计。
"""
function stabilize_covariance(
    Σ::AbstractMatrix{T};
    eps::T = T(1e-6)
) where T<:AbstractFloat
    n = size(Σ, 1)
    @assert size(Σ, 2) == n "协方差矩阵必须为方阵"
    
    # 对称化
    Σ_sym = (Σ + Σ') / 2
    
    # 添加正则化
    Σ_reg = Σ_sym + eps * I(n)
    
    # 确保正定（特征值分解修正）
    eigen_decomp = eigen(Symmetric(Σ_reg))
    eigenvalues = max.(eigen_decomp.values, eps)
    
    return eigen_decomp.vectors * Diagonal(eigenvalues) * eigen_decomp.vectors'
end

"""
    safe_cholesky(A::AbstractMatrix{T}; eps::T=T(1e-6)) where T -> LowerTriangular{T}

安全的 Cholesky 分解，自动处理数值问题。

如果直接分解失败，尝试添加正则化后重试。
"""
function safe_cholesky(
    A::AbstractMatrix{T};
    eps::T = T(1e-6)
) where T<:AbstractFloat
    try
        return cholesky(Symmetric(A)).L
    catch e
        if isa(e, PosDefException)
            # 矩阵不是正定的，添加正则化
            A_reg = stabilize_covariance(A; eps=eps)
            return cholesky(Symmetric(A_reg)).L
        else
            rethrow(e)
        end
    end
end

"""
    safe_inverse(A::AbstractMatrix{T}; eps::T=T(1e-10)) where T -> Matrix{T}

安全的矩阵求逆，处理奇异或病态矩阵。

对于病态矩阵，使用 Moore-Penrose 伪逆。
"""
function safe_inverse(
    A::AbstractMatrix{T};
    eps::T = T(1e-10)
) where T<:AbstractFloat
    cond_num = cond(A)
    
    if cond_num > 1/eps
        # 矩阵病态，使用伪逆
        return pinv(A)
    else
        try
            return inv(A)
        catch e
            return pinv(A)
        end
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Softmax 和归一化 (Softmax and Normalization)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    stable_softmax(x::AbstractVector{T}) where T -> Vector{T}

数值稳定的 softmax 函数。

# 数学定义
softmax(x)ᵢ = exp(xᵢ - max(x)) / Σⱼ exp(xⱼ - max(x))
"""
function stable_softmax(x::AbstractVector{T}) where T<:AbstractFloat
    x_shifted = x .- maximum(x)
    exp_x = exp.(x_shifted)
    return exp_x ./ sum(exp_x)
end

"""
    stable_log_softmax(x::AbstractVector{T}) where T -> Vector{T}

数值稳定的 log-softmax 函数。

# 数学定义
log_softmax(x)ᵢ = xᵢ - log_sum_exp(x)
"""
function stable_log_softmax(x::AbstractVector{T}) where T<:AbstractFloat
    return x .- log_sum_exp(x)
end
