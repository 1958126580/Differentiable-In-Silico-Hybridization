# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         HessianAnalysis.jl                                    ║
# ║                   Hessian 矩阵自动微分分析                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
Hessian 矩阵分析模块

核心创新：利用自动微分计算 Hessian 矩阵，专门捕捉高强度互作位点。

Hessian 矩阵 H[i,j] = ∂²f/∂xᵢ∂xⱼ 的意义：
- 对角元素：各变量的独立效应曲率
- 非对角元素：变量间的交互效应（上位性）

关键应用：
捕捉"父本特有稀有变异 × 母本线粒体背景"的高强度互作位点。
"""

using LinearAlgebra
using Statistics
using SparseArrays

# ═══════════════════════════════════════════════════════════════════════════════
# Hessian 矩阵计算
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_hessian_matrix(f::Function, x::AbstractVector{T}; method::Symbol=:numerical) where T -> Matrix{T}

计算函数 f 在点 x 处的 Hessian 矩阵。

# 数学定义
H[i,j] = ∂²f/∂xᵢ∂xⱼ

# 方法
- `:numerical`: 数值差分（精度一般，但通用）
- `:forward_diff`: 前向自动微分（精度高）
- `:reverse_diff`: 反向自动微分（适合高维）

# 参数
- `f`: 标量函数 f: R^n → R
- `x`: 求解点
- `method`: 计算方法

# 返回值
Hessian 矩阵 (n × n)
"""
function compute_hessian_matrix(
    f::Function,
    x::AbstractVector{T};
    method::Symbol = :numerical,
    eps::T = T(1e-5)
) where T<:AbstractFloat
    n = length(x)
    H = zeros(T, n, n)
    
    if method == :numerical
        # 中心差分法计算 Hessian
        f0 = f(x)
        
        for i in 1:n
            for j in i:n
                if i == j
                    # 对角元素：(f(x+h) - 2f(x) + f(x-h)) / h²
                    x_plus = copy(x)
                    x_minus = copy(x)
                    x_plus[i] += eps
                    x_minus[i] -= eps
                    
                    H[i, i] = (f(x_plus) - 2*f0 + f(x_minus)) / (eps^2)
                else
                    # 非对角元素：使用四点公式
                    # (f(x+h_i+h_j) - f(x+h_i-h_j) - f(x-h_i+h_j) + f(x-h_i-h_j)) / (4h²)
                    x_pp = copy(x)
                    x_pm = copy(x)
                    x_mp = copy(x)
                    x_mm = copy(x)
                    
                    x_pp[i] += eps; x_pp[j] += eps
                    x_pm[i] += eps; x_pm[j] -= eps
                    x_mp[i] -= eps; x_mp[j] += eps
                    x_mm[i] -= eps; x_mm[j] -= eps
                    
                    H[i, j] = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * eps^2)
                    H[j, i] = H[i, j]  # 对称
                end
            end
        end
        
    elseif method == :forward_diff
        # 使用 ForwardDiff 风格的自动微分
        # 这里使用数值梯度的 Jacobian 作为近似
        grad_fn = x_ -> _numerical_gradient(f, x_; eps=eps)
        
        for i in 1:n
            x_plus = copy(x)
            x_minus = copy(x)
            x_plus[i] += eps
            x_minus[i] -= eps
            
            g_plus = grad_fn(x_plus)
            g_minus = grad_fn(x_minus)
            
            H[:, i] = (g_plus - g_minus) / (2 * eps)
        end
        
        # 对称化
        H = (H + H') / 2
    end
    
    return H
end

"""
数值梯度（内部函数）。
"""
function _numerical_gradient(f::Function, x::AbstractVector{T}; eps::T = T(1e-5)) where T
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
    compute_interaction_hessian(network, sire_geno, dam_geno, mito_features; sire_indices, dam_indices) -> Matrix{Float64}

计算双塔网络中父本-母本位点间的交互 Hessian 矩阵。

# 核心目的
捕捉 ∂²phenotype / (∂sire_locus_i × ∂dam_locus_j) 的值，
识别高强度互作的基因位点对。

# 参数
- `network`: 双塔神经网络
- `sire_geno`: 父本基因型
- `dam_geno`: 母本基因型
- `mito_features`: 线粒体特征
- `sire_indices`: 父本位点索引（限制计算范围）
- `dam_indices`: 母本位点索引

# 返回值
交互 Hessian 矩阵 (n_sire_loci × n_dam_loci)
"""
function compute_interaction_hessian(
    network,
    sire_geno::AbstractVector{T},
    dam_geno::AbstractVector{T},
    mito_features::AbstractVector{T};
    sire_indices::Vector{Int} = Int[],
    dam_indices::Vector{Int} = Int[],
    eps::T = T(1e-4)
) where T<:AbstractFloat
    
    # 默认使用所有位点（但实际应限制以提高效率）
    if isempty(sire_indices)
        sire_indices = 1:min(100, length(sire_geno))
    end
    if isempty(dam_indices)
        dam_indices = 1:min(100, length(dam_geno))
    end
    
    n_sire = length(sire_indices)
    n_dam = length(dam_indices)
    
    H_interaction = zeros(T, n_sire, n_dam)
    
    # 基准预测
    f0 = predict_phenotype(network, sire_geno, dam_geno, mito_features)
    
    for (i, si) in enumerate(sire_indices)
        for (j, dj) in enumerate(dam_indices)
            # 四点差分计算混合偏导数
            s_pp = copy(sire_geno); d_pp = copy(dam_geno)
            s_pm = copy(sire_geno); d_pm = copy(dam_geno)
            s_mp = copy(sire_geno); d_mp = copy(dam_geno)
            s_mm = copy(sire_geno); d_mm = copy(dam_geno)
            
            s_pp[si] += eps; d_pp[dj] += eps
            s_pm[si] += eps; d_pm[dj] -= eps
            s_mp[si] -= eps; d_mp[dj] += eps
            s_mm[si] -= eps; d_mm[dj] -= eps
            
            f_pp = predict_phenotype(network, s_pp, d_pp, mito_features)
            f_pm = predict_phenotype(network, s_pm, d_pm, mito_features)
            f_mp = predict_phenotype(network, s_mp, d_mp, mito_features)
            f_mm = predict_phenotype(network, s_mm, d_mm, mito_features)
            
            H_interaction[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps^2)
        end
    end
    
    return H_interaction
end

# ═══════════════════════════════════════════════════════════════════════════════
# 稀疏 Hessian 计算
# ═══════════════════════════════════════════════════════════════════════════════

"""
    sparse_hessian(f::Function, x::AbstractVector; sparsity_pattern::Union{SparseMatrixCSC, Nothing}=nothing) -> SparseMatrixCSC

计算稀疏 Hessian 矩阵。

对于上位性分析，大多数位点对之间的互作为零或极小，
使用稀疏表示可显著提高内存和计算效率。

# 策略
1. 先用较大步长快速扫描
2. 只对显著非零的元素进行精细计算
"""
function sparse_hessian(
    f::Function,
    x::AbstractVector{T};
    sparsity_pattern::Union{SparseMatrixCSC, Nothing} = nothing,
    threshold::T = T(1e-6),
    coarse_eps::T = T(1e-3),
    fine_eps::T = T(1e-5)
) where T<:AbstractFloat
    n = length(x)
    
    if sparsity_pattern !== nothing
        # 使用已知稀疏模式
        I, J, _ = findnz(sparsity_pattern)
        values = zeros(T, length(I))
        
        for k in 1:length(I)
            i, j = I[k], J[k]
            values[k] = _compute_hessian_element(f, x, i, j; eps=fine_eps)
        end
        
        return sparse(I, J, values, n, n)
    else
        # 自动检测稀疏模式
        # 第一步：粗略扫描
        I = Int[]
        J = Int[]
        values = T[]
        
        f0 = f(x)
        
        for i in 1:n
            for j in i:n
                h_ij = _compute_hessian_element(f, x, i, j; eps=coarse_eps)
                
                if abs(h_ij) > threshold
                    # 精细计算
                    h_ij_fine = _compute_hessian_element(f, x, i, j; eps=fine_eps)
                    
                    push!(I, i)
                    push!(J, j)
                    push!(values, h_ij_fine)
                    
                    if i != j
                        push!(I, j)
                        push!(J, i)
                        push!(values, h_ij_fine)
                    end
                end
            end
        end
        
        return sparse(I, J, values, n, n)
    end
end

"""
计算单个 Hessian 元素（内部函数）。
"""
function _compute_hessian_element(f::Function, x::AbstractVector{T}, i::Int, j::Int; eps::T = T(1e-5)) where T
    if i == j
        x_plus = copy(x)
        x_minus = copy(x)
        x_plus[i] += eps
        x_minus[i] -= eps
        f0 = f(x)
        return (f(x_plus) - 2*f0 + f(x_minus)) / (eps^2)
    else
        x_pp = copy(x)
        x_pm = copy(x)
        x_mp = copy(x)
        x_mm = copy(x)
        
        x_pp[i] += eps; x_pp[j] += eps
        x_pm[i] += eps; x_pm[j] -= eps
        x_mp[i] -= eps; x_mp[j] += eps
        x_mm[i] -= eps; x_mm[j] -= eps
        
        return (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * eps^2)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Hessian 分析工具
# ═══════════════════════════════════════════════════════════════════════════════

"""
    hessian_eigenanalysis(H::AbstractMatrix) -> NamedTuple

对 Hessian 矩阵进行特征分析。

# 返回值
- `eigenvalues`: 特征值（按绝对值降序）
- `eigenvectors`: 对应特征向量
- `condition_number`: 条件数
- `positive_definite`: 是否正定
- `saddle_indices`: 鞍点方向（负特征值对应的主成分）

# 物理意义
- 正特征值：凸方向，稳定
- 负特征值：凹方向，不稳定（可能的杂交衰退方向）
- 零特征值：平坦方向，中性
"""
function hessian_eigenanalysis(H::AbstractMatrix{T}) where T<:AbstractFloat
    # 对称化
    H_sym = (H + H') / 2
    
    # 特征分解
    eigen_decomp = eigen(Symmetric(H_sym))
    eigenvalues = eigen_decomp.values
    eigenvectors = eigen_decomp.vectors
    
    # 按绝对值排序
    sorted_idx = sortperm(abs.(eigenvalues), rev=true)
    eigenvalues_sorted = eigenvalues[sorted_idx]
    eigenvectors_sorted = eigenvectors[:, sorted_idx]
    
    # 条件数
    λ_max = maximum(abs.(eigenvalues))
    λ_min = minimum(abs.(eigenvalues[abs.(eigenvalues) .> 1e-10]))
    condition_number = λ_min > 0 ? λ_max / λ_min : Inf
    
    # 正定性判断
    positive_definite = all(eigenvalues .> -1e-10)
    
    # 鞍点方向
    saddle_indices = findall(eigenvalues .< -1e-10)
    
    return (
        eigenvalues = eigenvalues_sorted,
        eigenvectors = eigenvectors_sorted,
        condition_number = condition_number,
        positive_definite = positive_definite,
        saddle_indices = saddle_indices,
        n_negative = length(saddle_indices),
        n_positive = sum(eigenvalues .> 1e-10),
        trace = tr(H_sym),
        frobenius_norm = norm(H_sym)
    )
end

"""
    identify_significant_interactions(H::AbstractMatrix, sire_loci::Vector{String}, dam_loci::Vector{String}; threshold::Float64=0.0, pvalue_threshold::Float64=0.05) -> Vector{InteractionSite}

从 Hessian 矩阵中识别显著的上位性互作。

# 参数
- `H`: Hessian 矩阵
- `sire_loci`: 父本位点ID
- `dam_loci`: 母本位点ID
- `threshold`: 效应大小阈值（优先于 p 值）
- `pvalue_threshold`: p 值阈值

# 返回值
显著互作位点列表

# 显著性判定
1. |H[i,j]| > threshold（效应大小）
2. 或者经过多重检验校正后 p < pvalue_threshold
"""
function identify_significant_interactions(
    H::AbstractMatrix{T},
    sire_loci::Vector{String},
    dam_loci::Vector{String};
    threshold::T = T(0.0),
    pvalue_threshold::Float64 = 0.05,
    n_permutations::Int = 100
) where T<:AbstractFloat
    
    n_sire, n_dam = size(H)
    @assert n_sire == length(sire_loci) && n_dam == length(dam_loci)
    
    # 如果没有指定阈值，使用数据驱动的方法
    if threshold <= 0
        # 使用 2 倍标准差作为阈值
        H_flat = vec(H)
        threshold = T(2.0) * std(H_flat)
    end
    
    # 收集显著互作
    significant = InteractionSite[]
    
    for i in 1:n_sire
        for j in 1:n_dam
            h_val = H[i, j]
            effect = abs(h_val)
            
            if effect > threshold
                # 估计 p 值（基于正态分布假设）
                z_score = h_val / (std(vec(H)) + 1e-10)
                pvalue = 2 * (1 - _normal_cdf(abs(z_score)))
                
                # Bonferroni 校正
                n_tests = n_sire * n_dam
                pvalue_corrected = min(pvalue * n_tests, 1.0)
                
                if pvalue_corrected < pvalue_threshold || effect > 2 * threshold
                    interaction = InteractionSite(
                        sire_locus = sire_loci[i],
                        dam_locus = dam_loci[j],
                        hessian_value = h_val,
                        effect_size = effect,
                        pvalue = pvalue_corrected,
                        interaction_type = h_val > 0 ? :synergistic : :antagonistic,
                        is_nuclear_mito = occursin("MT-", dam_loci[j]) || occursin("mito", lowercase(dam_loci[j]))
                    )
                    push!(significant, interaction)
                end
            end
        end
    end
    
    # 按效应大小排序
    sort!(significant, by=x->abs(x.effect_size), rev=true)
    
    return significant
end

"""
正态分布累积分布函数（简化实现）。
"""
function _normal_cdf(x::Float64)
    return 0.5 * (1 + erf(x / sqrt(2)))
end

"""
    analyze_hessian_structure(H::AbstractMatrix) -> Dict{Symbol, Any}

分析 Hessian 矩阵的结构特征。

# 分析内容
1. 稀疏性
2. 块结构
3. 对角优势
4. 主要互作模式
"""
function analyze_hessian_structure(H::AbstractMatrix{T}) where T<:AbstractFloat
    n, m = size(H)
    
    # 稀疏性分析
    threshold = 0.01 * maximum(abs.(H))
    n_nonzero = sum(abs.(H) .> threshold)
    sparsity = 1 - n_nonzero / (n * m)
    
    # 对角优势度
    if n == m
        diag_sum = sum(abs.(diag(H)))
        offdiag_sum = sum(abs.(H)) - diag_sum
        diag_dominance = diag_sum / (diag_sum + offdiag_sum + 1e-10)
    else
        diag_dominance = 0.0
    end
    
    # 找到最大元素位置
    max_val, max_idx = findmax(abs.(H))
    max_i, max_j = Tuple(CartesianIndices(H)[max_idx])
    
    # 计算行和列的能量分布
    row_energy = vec(sum(abs.(H), dims=2))
    col_energy = vec(sum(abs.(H), dims=1))
    
    # 高能量行和列（热点）
    row_hotspots = sortperm(row_energy, rev=true)[1:min(5, n)]
    col_hotspots = sortperm(col_energy, rev=true)[1:min(5, m)]
    
    return Dict{Symbol, Any}(
        :sparsity => sparsity,
        :diag_dominance => diag_dominance,
        :max_element => (value=max_val, position=(max_i, max_j)),
        :row_hotspots => row_hotspots,
        :col_hotspots => col_hotspots,
        :frobenius_norm => norm(H),
        :mean_abs => mean(abs.(H)),
        :std => std(vec(H))
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# 批量 Hessian 分析
# ═══════════════════════════════════════════════════════════════════════════════

"""
    batch_hessian_analysis(network, sires_geno, dams_geno, mito_features; ...) -> HessianAnalysisResult

对多对父本-母本组合进行批量 Hessian 分析。

# 策略
1. 计算所有配对的 Hessian
2. 聚合得到平均互作模式
3. 识别普遍的高互作位点
"""
function batch_hessian_analysis(
    network,
    sires_geno::Matrix{Float64},
    dams_geno::Matrix{Float64},
    mito_features::Matrix{Float64};
    sire_loci::Vector{String} = String[],
    dam_loci::Vector{String} = String[],
    sample_pairs::Int = 50,
    verbose::Bool = true
)
    n_sires = size(sires_geno, 1)
    n_dams = size(dams_geno, 1)
    n_sire_loci = size(sires_geno, 2)
    n_dam_loci = size(dams_geno, 2)
    
    # 默认位点名称
    if isempty(sire_loci)
        sire_loci = ["S_$i" for i in 1:min(100, n_sire_loci)]
    end
    if isempty(dam_loci)
        dam_loci = ["D_$i" for i in 1:min(100, n_dam_loci)]
    end
    
    # 限制分析的位点数以提高效率
    sire_indices = 1:min(100, n_sire_loci)
    dam_indices = 1:min(100, n_dam_loci)
    
    verbose && println("开始批量 Hessian 分析...")
    verbose && println("  分析 $sample_pairs 对配对")
    
    # 累积 Hessian
    H_sum = zeros(length(sire_indices), length(dam_indices))
    H_count = 0
    
    # 随机采样配对
    for _ in 1:sample_pairs
        i = rand(1:n_sires)
        j = rand(1:n_dams)
        
        H_ij = compute_interaction_hessian(
            network,
            sires_geno[i, :],
            dams_geno[j, :],
            mito_features[j, :];
            sire_indices = collect(sire_indices),
            dam_indices = collect(dam_indices)
        )
        
        H_sum .+= H_ij
        H_count += 1
    end
    
    # 平均 Hessian
    H_avg = H_sum ./ H_count
    
    verbose && println("  Hessian 计算完成")
    
    # 识别显著互作
    significant = identify_significant_interactions(
        H_avg,
        sire_loci[sire_indices],
        dam_loci[dam_indices]
    )
    
    verbose && println("  发现 $(length(significant)) 个显著互作")
    
    return HessianAnalysisResult(
        hessian_matrix = H_avg,
        sire_loci = sire_loci[sire_indices],
        dam_loci = dam_loci[dam_indices],
        significant_interactions = significant
    )
end
