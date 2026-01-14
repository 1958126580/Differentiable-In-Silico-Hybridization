# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           Validation.jl                                       ║
# ║                          数据验证工具                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
数据验证模块

提供输入数据的完整性和有效性验证：
- 基因型矩阵验证
- 概率值验证
- 庞加莱球点验证
- 群体数据验证
- 模型输入验证

所有验证函数在发现问题时抛出 ValidationError。
"""

using LinearAlgebra

# ═══════════════════════════════════════════════════════════════════════════════
# 自定义异常类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    ValidationError <: Exception

数据验证错误异常类型。

# 字段
- `message::String`: 错误描述
- `field::String`: 出错字段名
- `value::Any`: 无效的值
"""
struct ValidationError <: Exception
    message::String
    field::String
    value::Any
    
    function ValidationError(message::String; field::String = "", value::Any = nothing)
        new(message, field, value)
    end
end

Base.showerror(io::IO, e::ValidationError) = print(io, "ValidationError: $(e.message)")

# ═══════════════════════════════════════════════════════════════════════════════
# 基因型数据验证
# ═══════════════════════════════════════════════════════════════════════════════

"""
    validate_genotype_matrix(G::AbstractMatrix; 
        coding::Symbol=:dosage, 
        allow_missing::Bool=true) -> Bool

验证基因型矩阵的有效性。

# 参数
- `G`: 基因型矩阵 (n_individuals × n_markers)
- `coding`: 编码类型
  - `:dosage`: 剂量编码 (0, 1, 2)，缺失为 -1
  - `:genotype`: 基因型编码 (0, 1, 2, 3, ...)
  - `:probability`: 概率编码 [0, 1]
- `allow_missing`: 是否允许缺失值

# 验证内容
1. 非空矩阵
2. 值在有效范围内
3. 无 NaN 或 Inf
4. 缺失值处理

# 返回
`true` 如果验证通过

# 示例
```julia
G = rand(0:2, 100, 10000)
validate_genotype_matrix(G)  # true

G_bad = [0 1 3; 1 2 -2]  # -2 无效
validate_genotype_matrix(G_bad)  # 抛出 ValidationError
```
"""
function validate_genotype_matrix(
    G::AbstractMatrix;
    coding::Symbol = :dosage,
    allow_missing::Bool = true
)
    # 检查非空
    if isempty(G)
        throw(ValidationError("基因型矩阵不能为空", field="genotype_matrix"))
    end
    
    # 检查 NaN 和 Inf（对于浮点类型）
    if eltype(G) <: AbstractFloat
        if any(isnan, G)
            throw(ValidationError("基因型矩阵包含 NaN 值", field="genotype_matrix"))
        end
        if any(isinf, G)
            throw(ValidationError("基因型矩阵包含 Inf 值", field="genotype_matrix"))
        end
    end
    
    # 根据编码类型验证值范围
    if coding == :dosage
        valid_values = allow_missing ? (-1, 0, 1, 2) : (0, 1, 2)
        for (i, g) in enumerate(G)
            if g ∉ valid_values
                throw(ValidationError(
                    "剂量编码无效: 值 $g 不在 $valid_values 中",
                    field="genotype_matrix",
                    value=(index=i, value=g)
                ))
            end
        end
    elseif coding == :probability
        if minimum(G) < 0.0 || maximum(G) > 1.0
            throw(ValidationError(
                "概率编码值必须在 [0, 1] 范围内",
                field="genotype_matrix",
                value=(min=minimum(G), max=maximum(G))
            ))
        end
    end
    
    return true
end

"""
    validate_genotype_matrix(G::AbstractMatrix{Int8}; kwargs...) -> Bool

Int8 基因型矩阵的快速验证。
"""
function validate_genotype_matrix(
    G::AbstractMatrix{Int8};
    allow_missing::Bool = true
)
    if isempty(G)
        throw(ValidationError("基因型矩阵不能为空", field="genotype_matrix"))
    end
    
    min_val = minimum(G)
    max_val = maximum(G)
    
    valid_min = allow_missing ? Int8(-1) : Int8(0)
    valid_max = Int8(2)
    
    if min_val < valid_min || max_val > valid_max
        throw(ValidationError(
            "基因型值超出有效范围 [$valid_min, $valid_max]",
            field="genotype_matrix",
            value=(min=min_val, max=max_val)
        ))
    end
    
    return true
end

# ═══════════════════════════════════════════════════════════════════════════════
# 概率值验证
# ═══════════════════════════════════════════════════════════════════════════════

"""
    validate_probability(p; name::String="probability") -> Bool

验证概率值在有效范围 [0, 1] 内。

# 参数
- `p`: 概率值（标量或数组）
- `name`: 参数名称（用于错误信息）
"""
function validate_probability(p::Real; name::String = "probability")
    if isnan(p)
        throw(ValidationError("$name 值为 NaN", field=name, value=p))
    end
    if p < 0.0 || p > 1.0
        throw(ValidationError(
            "$name 必须在 [0, 1] 范围内，但得到 $p",
            field=name,
            value=p
        ))
    end
    return true
end

function validate_probability(p::AbstractArray; name::String = "probability")
    if any(isnan, p)
        throw(ValidationError("$name 数组包含 NaN 值", field=name))
    end
    min_p, max_p = extrema(p)
    if min_p < 0.0 || max_p > 1.0
        throw(ValidationError(
            "$name 值必须在 [0, 1] 范围内，但范围为 [$min_p, $max_p]",
            field=name,
            value=(min=min_p, max=max_p)
        ))
    end
    return true
end

"""
    validate_probability_simplex(p::AbstractVector; tol::Float64=1e-6) -> Bool

验证概率向量是否为有效的概率单纯形（元素非负且和为1）。
"""
function validate_probability_simplex(p::AbstractVector; tol::Float64 = 1e-6)
    validate_probability(p, name="probability_simplex")
    
    total = sum(p)
    if abs(total - 1.0) > tol
        throw(ValidationError(
            "概率向量之和必须为 1，但得到 $total",
            field="probability_simplex",
            value=total
        ))
    end
    return true
end

# ═══════════════════════════════════════════════════════════════════════════════
# 双曲空间验证
# ═══════════════════════════════════════════════════════════════════════════════

"""
    validate_poincare_point(x::AbstractVector; max_norm::Float64=1.0-1e-5) -> Bool

验证点是否在庞加莱球内。

# 参数
- `x`: 待验证的点坐标
- `max_norm`: 最大允许范数

# 验证内容
1. 非空向量
2. 无 NaN 或 Inf
3. 范数 < 1（在球内）
"""
function validate_poincare_point(x::AbstractVector; max_norm::Float64 = 1.0 - 1e-5)
    if isempty(x)
        throw(ValidationError("庞加莱球点不能为空向量", field="poincare_point"))
    end
    
    if any(isnan, x)
        throw(ValidationError("庞加莱球点包含 NaN", field="poincare_point"))
    end
    
    if any(isinf, x)
        throw(ValidationError("庞加莱球点包含 Inf", field="poincare_point"))
    end
    
    norm_x = norm(x)
    if norm_x >= 1.0
        throw(ValidationError(
            "点超出庞加莱球边界: ||x|| = $norm_x >= 1",
            field="poincare_point",
            value=norm_x
        ))
    end
    
    if norm_x > max_norm
        @warn "点接近庞加莱球边界: ||x|| = $norm_x > $max_norm"
    end
    
    return true
end

"""
    validate_poincare_embedding(E::AbstractMatrix; max_norm::Float64=1.0-1e-5) -> Bool

验证嵌入矩阵中所有点都在庞加莱球内。
"""
function validate_poincare_embedding(E::AbstractMatrix; max_norm::Float64 = 1.0 - 1e-5)
    n = size(E, 1)
    for i in 1:n
        point = @view E[i, :]
        try
            validate_poincare_point(point; max_norm=max_norm)
        catch e
            if isa(e, ValidationError)
                throw(ValidationError(
                    "第 $i 个嵌入点无效: $(e.message)",
                    field="poincare_embedding",
                    value=i
                ))
            else
                rethrow(e)
            end
        end
    end
    return true
end

# ═══════════════════════════════════════════════════════════════════════════════
# 群体数据验证
# ═══════════════════════════════════════════════════════════════════════════════

"""
    validate_population(pop::SheepPopulation) -> Bool

验证肉羊群体数据的完整性和一致性。

# 验证内容
1. 个体ID唯一性
2. 基因型矩阵维度与个体数匹配
3. 表型数据长度一致
4. 标记信息完整性
"""
function validate_population(pop)
    # 检查个体ID唯一性
    ids = pop.individual_ids
    if length(ids) != length(unique(ids))
        duplicates = filter(id -> count(==(id), ids) > 1, unique(ids))
        throw(ValidationError(
            "存在重复的个体ID: $duplicates",
            field="individual_ids"
        ))
    end
    
    n_ind = length(ids)
    
    # 检查基因型矩阵维度
    if !isempty(pop.genotype_matrix)
        n_geno, n_markers = size(pop.genotype_matrix)
        if n_geno != n_ind
            throw(ValidationError(
                "基因型矩阵行数 ($n_geno) 与个体数 ($n_ind) 不匹配",
                field="genotype_matrix"
            ))
        end
        
        # 验证基因型值
        validate_genotype_matrix(pop.genotype_matrix)
    end
    
    # 检查表型数据长度
    for (trait_name, values) in pop.phenotypes
        if length(values) != n_ind
            throw(ValidationError(
                "表型 '$trait_name' 长度 ($(length(values))) 与个体数 ($n_ind) 不匹配",
                field="phenotypes.$trait_name"
            ))
        end
    end
    
    # 检查标记名称
    if !isempty(pop.marker_names) && !isempty(pop.genotype_matrix)
        if length(pop.marker_names) != size(pop.genotype_matrix, 2)
            throw(ValidationError(
                "标记名称数量 ($(length(pop.marker_names))) 与基因型矩阵列数 ($(size(pop.genotype_matrix, 2))) 不匹配",
                field="marker_names"
            ))
        end
    end
    
    return true
end

# ═══════════════════════════════════════════════════════════════════════════════
# 模型输入验证
# ═══════════════════════════════════════════════════════════════════════════════

"""
    validate_model_input(sire_geno::AbstractMatrix, dam_geno::AbstractMatrix, 
        mito_features::AbstractMatrix) -> Bool

验证模型输入数据的有效性。

# 参数
- `sire_geno`: 父本基因型矩阵 (n_sires × n_markers)
- `dam_geno`: 母本基因型矩阵 (n_dams × n_markers)
- `mito_features`: 线粒体特征矩阵 (n_dams × n_mito_features)

# 验证内容
1. 所有矩阵非空
2. 父本和母本标记数一致
3. 母本数与线粒体特征数一致
4. 数值有效性
"""
function validate_model_input(
    sire_geno::AbstractMatrix,
    dam_geno::AbstractMatrix,
    mito_features::AbstractMatrix
)
    # 检查非空
    if isempty(sire_geno)
        throw(ValidationError("父本基因型矩阵不能为空", field="sire_geno"))
    end
    if isempty(dam_geno)
        throw(ValidationError("母本基因型矩阵不能为空", field="dam_geno"))
    end
    if isempty(mito_features)
        throw(ValidationError("线粒体特征矩阵不能为空", field="mito_features"))
    end
    
    n_sires, n_markers_sire = size(sire_geno)
    n_dams, n_markers_dam = size(dam_geno)
    n_mito, n_mito_features = size(mito_features)
    
    # 检查标记数一致
    if n_markers_sire != n_markers_dam
        throw(ValidationError(
            "父本标记数 ($n_markers_sire) 与母本标记数 ($n_markers_dam) 不匹配",
            field="genotype_matrices"
        ))
    end
    
    # 检查母本数与线粒体数一致
    if n_dams != n_mito
        throw(ValidationError(
            "母本数 ($n_dams) 与线粒体样本数 ($n_mito) 不匹配",
            field="mito_features"
        ))
    end
    
    # 检查数值有效性
    for (name, mat) in [("sire_geno", sire_geno), ("dam_geno", dam_geno), ("mito_features", mito_features)]
        if any(isnan, mat)
            throw(ValidationError("$name 包含 NaN 值", field=name))
        end
        if any(isinf, mat)
            throw(ValidationError("$name 包含 Inf 值", field=name))
        end
    end
    
    return true
end

"""
    validate_training_data(X::AbstractMatrix, y::AbstractVector) -> Bool

验证训练数据的有效性。
"""
function validate_training_data(X::AbstractMatrix, y::AbstractVector)
    n_samples, n_features = size(X)
    
    if n_samples != length(y)
        throw(ValidationError(
            "特征矩阵样本数 ($n_samples) 与标签数 ($(length(y))) 不匹配",
            field="training_data"
        ))
    end
    
    if n_samples < n_features
        @warn "样本数 ($n_samples) 小于特征数 ($n_features)，可能导致过拟合"
    end
    
    if any(isnan, X) || any(isnan, y)
        throw(ValidationError("训练数据包含 NaN 值", field="training_data"))
    end
    
    return true
end
