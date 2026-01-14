# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          HyperbolicTypes.jl                                   ║
# ║                        双曲几何类型定义                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
双曲几何类型模块

定义庞加莱球模型和双曲空间相关的数据结构，包括：
- 庞加莱球点 (PoincarePoint)
- 洛伦兹模型点 (LorentzPoint)
- 切向量 (TangentVector)
- 测地线路径 (GeodesicPath)
- 双曲嵌入结果 (HyperbolicEmbedding)

数学背景：
双曲空间是具有常负曲率的黎曼流形。庞加莱球模型将 n 维双曲空间
嵌入到欧氏空间的 n 维开球中：B^n = {x ∈ R^n : ||x|| < 1}
"""

using LinearAlgebra

# ═══════════════════════════════════════════════════════════════════════════════
# 抽象类型层次
# ═══════════════════════════════════════════════════════════════════════════════

"""
    AbstractHyperbolicPoint

双曲空间点的抽象基类型。
"""
abstract type AbstractHyperbolicPoint end

"""
    AbstractHyperbolicManifold

双曲流形的抽象基类型。
"""
abstract type AbstractHyperbolicManifold end

# ═══════════════════════════════════════════════════════════════════════════════
# 庞加莱球模型类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    PoincarePoint{T<:AbstractFloat}

庞加莱球模型中的点。

# 类型参数
- `T`: 浮点数类型（Float32 或 Float64）

# 字段
- `x::Vector{T}`: 欧氏坐标向量，满足 ||x|| < 1
- `curvature::T`: 双曲空间曲率（负值），默认 -1.0

# 数学性质
在庞加莱球模型中，双曲距离为：
d(x, y) = arcosh(1 + 2||x-y||² / ((1-||x||²)(1-||y||²)))

# 示例
```julia
# 创建庞加莱球中的点
p = PoincarePoint([0.3, 0.4, 0.0])

# 检查有效性
is_valid_point(p)  # true

# 获取范数
point_norm(p)  # ≈ 0.5
```
"""
struct PoincarePoint{T<:AbstractFloat} <: AbstractHyperbolicPoint
    x::Vector{T}
    curvature::T
    
    function PoincarePoint(x::Vector{T}; curvature::T = T(-1.0)) where T<:AbstractFloat
        norm_x = norm(x)
        # 数值安全：确保点在球内
        if norm_x >= one(T)
            # 投影回球内
            x = x .* (one(T) - T(1e-5)) ./ norm_x
        end
        @assert curvature < zero(T) "曲率必须为负值"
        new{T}(x, curvature)
    end
    
    # 从普通向量创建
    function PoincarePoint(x::Vector{<:Real}; curvature::Float64 = -1.0)
        x_f64 = convert(Vector{Float64}, x)
        PoincarePoint(x_f64; curvature=curvature)
    end
end

"""
    point_norm(p::PoincarePoint) -> Float64

计算庞加莱球点的欧氏范数。
"""
point_norm(p::PoincarePoint) = norm(p.x)

"""
    get_curvature(p::PoincarePoint) -> Float64

获取点所在空间的曲率。
"""
get_curvature(p::PoincarePoint) = p.curvature

"""
    get_dimension(p::PoincarePoint) -> Int

获取点的维度。
"""
get_dimension(p::PoincarePoint) = length(p.x)

"""
    is_valid_point(p::PoincarePoint) -> Bool

检查点是否在庞加莱球内（||x|| < 1）。
"""
is_valid_point(p::PoincarePoint) = point_norm(p) < one(eltype(p.x))

# 点的算术运算（需要特殊的 Möbius 运算）
Base.getindex(p::PoincarePoint, i) = p.x[i]
Base.length(p::PoincarePoint) = length(p.x)
Base.eltype(p::PoincarePoint) = eltype(p.x)

"""
    PoincareBall{T<:AbstractFloat}

庞加莱球流形，提供双曲空间的几何运算。

# 字段
- `dim::Int`: 维度
- `curvature::T`: 曲率（负值）
- `eps::T`: 数值稳定性常数

# 几何运算
- 距离计算
- 指数映射（切空间 → 流形）
- 对数映射（流形 → 切空间）
- Möbius 加法
- 并行传输

# 示例
```julia
# 创建 32 维庞加莱球
ball = PoincareBall(32)

# 在球中创建随机点
p1 = random_point(ball)
p2 = random_point(ball)

# 计算双曲距离
d = distance(ball, p1, p2)
```
"""
struct PoincareBall{T<:AbstractFloat} <: AbstractHyperbolicManifold
    dim::Int
    curvature::T
    eps::T
    
    function PoincareBall(dim::Int; curvature::T = -1.0, eps::T = 1e-10) where T<:AbstractFloat
        @assert dim > 0 "维度必须为正整数"
        @assert curvature < zero(T) "曲率必须为负值"
        new{T}(dim, curvature, eps)
    end
    
    PoincareBall(dim::Int) = PoincareBall(dim; curvature=-1.0, eps=1e-10)
end

get_dimension(ball::PoincareBall) = ball.dim
get_curvature(ball::PoincareBall) = ball.curvature

# ═══════════════════════════════════════════════════════════════════════════════
# 洛伦兹模型类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    LorentzPoint{T<:AbstractFloat}

洛伦兹（双曲面）模型中的点。

洛伦兹模型将 n 维双曲空间嵌入到 (n+1) 维 Minkowski 空间中：
H^n = {x ∈ R^{n+1} : -x₀² + x₁² + ... + xₙ² = -1, x₀ > 0}

# 字段
- `x::Vector{T}`: Minkowski 坐标，x[1] 是时间分量
- `curvature::T`: 曲率

# 与庞加莱球的关系
两种模型通过等距变换相互转换，可根据数值稳定性需求选择。
"""
struct LorentzPoint{T<:AbstractFloat} <: AbstractHyperbolicPoint
    x::Vector{T}
    curvature::T
    
    function LorentzPoint(x::Vector{T}; curvature::T = T(-1.0)) where T<:AbstractFloat
        @assert length(x) >= 2 "洛伦兹点至少需要 2 维"
        @assert curvature < zero(T) "曲率必须为负值"
        # 验证点在双曲面上
        # -x[1]^2 + sum(x[2:end].^2) ≈ -1/|c|
        new{T}(x, curvature)
    end
end

"""
    minkowski_inner(x::Vector, y::Vector) -> Float64

计算 Minkowski 内积：⟨x, y⟩_L = -x₁y₁ + Σᵢ₌₂ⁿ xᵢyᵢ
"""
function minkowski_inner(x::Vector{T}, y::Vector{T}) where T
    return -x[1]*y[1] + dot(@view(x[2:end]), @view(y[2:end]))
end

point_norm(p::LorentzPoint) = sqrt(abs(minkowski_inner(p.x, p.x)))

# ═══════════════════════════════════════════════════════════════════════════════
# 切向量类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    TangentVector{T<:AbstractFloat}

双曲空间中某点处的切向量。

# 字段
- `v::Vector{T}`: 切向量坐标（在欧氏空间中表示）
- `base_point::AbstractHyperbolicPoint`: 切点

# 数学背景
切空间 TₓM 是流形 M 在点 x 处的局部线性近似。
在庞加莱球模型中，切向量用于定义梯度下降方向。
"""
struct TangentVector{T<:AbstractFloat, P<:AbstractHyperbolicPoint}
    v::Vector{T}
    base_point::P
    
    function TangentVector(v::Vector{T}, base_point::P) where {T<:AbstractFloat, P<:AbstractHyperbolicPoint}
        @assert length(v) == get_dimension(base_point) "切向量维度必须与基点维度匹配"
        new{T, P}(v, base_point)
    end
end

Base.length(tv::TangentVector) = length(tv.v)
Base.getindex(tv::TangentVector, i) = tv.v[i]

"""
    tangent_norm(tv::TangentVector{T, PoincarePoint{T}}) -> T

计算庞加莱球中切向量的黎曼范数。

黎曼度量：g_x(v, v) = λ_x² ||v||²
其中 λ_x = 2/(1 - ||x||²) 是共形因子
"""
function tangent_norm(tv::TangentVector{T, PoincarePoint{T}}) where T
    x = tv.base_point.x
    lambda_x = 2 / (1 - dot(x, x))
    return lambda_x * norm(tv.v)
end

# ═══════════════════════════════════════════════════════════════════════════════
# 测地线路径类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    GeodesicPath{T<:AbstractFloat}

双曲空间中的测地线路径（两点间的最短路径）。

# 字段
- `start_point::PoincarePoint{T}`: 起点
- `end_point::PoincarePoint{T}`: 终点
- `arc_length::T`: 弧长（双曲距离）
- `n_samples::Int`: 采样点数

# 测地线方程
在庞加莱球中，测地线是与边界正交的圆弧（或通过原点的直线）。
参数化：γ(t) = exp_x(t · log_x(y))，t ∈ [0, 1]
"""
struct GeodesicPath{T<:AbstractFloat}
    start_point::PoincarePoint{T}
    end_point::PoincarePoint{T}
    arc_length::T
    n_samples::Int
    
    function GeodesicPath(
        start_point::PoincarePoint{T},
        end_point::PoincarePoint{T};
        n_samples::Int = 100
    ) where T
        # 弧长将在构建时计算（延迟计算）
        new{T}(start_point, end_point, T(0), n_samples)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 双曲嵌入结果类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    HyperbolicEmbedding{T<:AbstractFloat}

双曲空间嵌入的完整结果。

# 字段
- `embeddings::Matrix{T}`: 嵌入矩阵 (n_items × dim)
- `item_ids::Vector{String}`: 项目ID列表
- `dim::Int`: 嵌入维度
- `curvature::T`: 曲率
- `loss_history::Vector{T}`: 训练损失历史
- `distortion::T`: 嵌入失真度（距离保持程度）
- `metadata::Dict{Symbol, Any}`: 元数据

# 嵌入质量评估
- 失真度 (distortion): 衡量原始距离与嵌入距离的差异
- MAP@k: 最近邻保持程度

# 示例
```julia
# 获取特定项目的嵌入
point = get_embedding(result, "gene_123")

# 计算两个项目间的双曲距离
d = hyperbolic_distance(result, "gene_1", "gene_2")
```
"""
struct HyperbolicEmbedding{T<:AbstractFloat}
    embeddings::Matrix{T}
    item_ids::Vector{String}
    dim::Int
    curvature::T
    loss_history::Vector{T}
    distortion::T
    metadata::Dict{Symbol, Any}
    
    function HyperbolicEmbedding(
        embeddings::Matrix{T},
        item_ids::Vector{String};
        curvature::T = T(-1.0),
        loss_history::Vector{T} = T[],
        distortion::T = T(0.0),
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}()
    ) where T<:AbstractFloat
        n, dim = size(embeddings)
        @assert n == length(item_ids) "嵌入数量必须等于ID数量"
        
        # 验证所有点在球内
        for i in 1:n
            @assert norm(@view(embeddings[i, :])) < one(T) "嵌入点 $i 超出庞加莱球边界"
        end
        
        new{T}(embeddings, item_ids, dim, curvature, loss_history, distortion, metadata)
    end
end

"""
    get_embedding(he::HyperbolicEmbedding, id::String) -> PoincarePoint

获取指定项目的嵌入点。
"""
function get_embedding(he::HyperbolicEmbedding{T}, id::String) where T
    idx = findfirst(==(id), he.item_ids)
    if idx === nothing
        error("未找到项目: $id")
    end
    return PoincarePoint(Vector{T}(he.embeddings[idx, :]), curvature=he.curvature)
end

"""
    get_all_embeddings(he::HyperbolicEmbedding) -> Vector{PoincarePoint}

获取所有项目的嵌入点列表。
"""
function get_all_embeddings(he::HyperbolicEmbedding{T}) where T
    n = size(he.embeddings, 1)
    return [PoincarePoint(Vector{T}(he.embeddings[i, :]), curvature=he.curvature) for i in 1:n]
end

n_items(he::HyperbolicEmbedding) = size(he.embeddings, 1)
get_dimension(he::HyperbolicEmbedding) = he.dim
