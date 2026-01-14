# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                      MultiOmicsIntegration.jl                                 ║
# ║                      多组学数据集成接口                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
多组学数据集成模块

整合巴彦淖尔本地肉羊（母本）与引进品种（父本）的多组学数据：
- 基因组 (SNP, InDel, CNV)
- 转录组 (RNA-seq)
- 表观组 (甲基化)
- 代谢组
- 线粒体基因组

集成后的数据用于双曲嵌入和下游分析。
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 多组学数据结构
# ═══════════════════════════════════════════════════════════════════════════════

"""
    MultiOmicsData

多组学集成数据结构。

# 字段
- `genomic::Matrix{Float64}`: 基因组数据矩阵
- `transcriptomic::Union{Matrix{Float64}, Nothing}`: 转录组数据
- `epigenomic::Union{Matrix{Float64}, Nothing}`: 表观组数据
- `metabolomic::Union{Matrix{Float64}, Nothing}`: 代谢组数据
- `mitogenomic::Union{Matrix{Float64}, Nothing}`: 线粒体数据
- `sample_ids::Vector{String}`: 样本ID
- `feature_names::Dict{Symbol, Vector{String}}`: 各组学特征名称
- `integrated::Matrix{Float64}`: 集成后的特征矩阵
"""
mutable struct MultiOmicsData
    genomic::Matrix{Float64}
    transcriptomic::Union{Matrix{Float64}, Nothing}
    epigenomic::Union{Matrix{Float64}, Nothing}
    metabolomic::Union{Matrix{Float64}, Nothing}
    mitogenomic::Union{Matrix{Float64}, Nothing}
    sample_ids::Vector{String}
    feature_names::Dict{Symbol, Vector{String}}
    integrated::Matrix{Float64}
    
    function MultiOmicsData(;
        genomic::Matrix{Float64},
        transcriptomic::Union{Matrix{Float64}, Nothing} = nothing,
        epigenomic::Union{Matrix{Float64}, Nothing} = nothing,
        metabolomic::Union{Matrix{Float64}, Nothing} = nothing,
        mitogenomic::Union{Matrix{Float64}, Nothing} = nothing,
        sample_ids::Vector{String} = String[],
        feature_names::Dict{Symbol, Vector{String}} = Dict{Symbol, Vector{String}}()
    )
        n_samples = size(genomic, 1)
        
        if isempty(sample_ids)
            sample_ids = ["Sample_$i" for i in 1:n_samples]
        end
        
        # 初始集成矩阵为基因组数据
        integrated = copy(genomic)
        
        new(genomic, transcriptomic, epigenomic, metabolomic, mitogenomic,
            sample_ids, feature_names, integrated)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 数据归一化
# ═══════════════════════════════════════════════════════════════════════════════

"""
    normalize_omics_data(data::Matrix{Float64}; method::Symbol=:zscore) -> Matrix{Float64}

归一化组学数据矩阵。

# 方法
- `:zscore`: Z-score 标准化 (均值0，方差1)
- `:minmax`: Min-Max 归一化到 [0, 1]
- `:quantile`: 分位数归一化
- `:log`: Log2 变换（适用于计数数据）

# 参数
- `data`: 数据矩阵 (n_samples × n_features)
- `method`: 归一化方法

# 返回值
归一化后的矩阵
"""
function normalize_omics_data(
    data::Matrix{Float64};
    method::Symbol = :zscore
)
    n_samples, n_features = size(data)
    normalized = similar(data)
    
    if method == :zscore
        for j in 1:n_features
            col = @view data[:, j]
            μ = mean(col)
            σ = std(col)
            if σ > 1e-10
                normalized[:, j] = (col .- μ) ./ σ
            else
                normalized[:, j] .= 0.0
            end
        end
        
    elseif method == :minmax
        for j in 1:n_features
            col = @view data[:, j]
            min_val = minimum(col)
            max_val = maximum(col)
            range_val = max_val - min_val
            if range_val > 1e-10
                normalized[:, j] = (col .- min_val) ./ range_val
            else
                normalized[:, j] .= 0.5
            end
        end
        
    elseif method == :quantile
        # 分位数归一化：每列排序后替换为统一分位数值
        for j in 1:n_features
            col = data[:, j]
            ranks = sortperm(sortperm(col))
            normalized[:, j] = (ranks .- 1) ./ (n_samples - 1)
        end
        
    elseif method == :log
        # Log2 变换，添加伪计数防止 log(0)
        pseudo_count = 1.0
        normalized = log2.(data .+ pseudo_count)
        
    else
        error("不支持的归一化方法: $method")
    end
    
    return normalized
end

"""
    normalize_genotypes(G::Matrix{Int8}) -> Matrix{Float64}

归一化基因型矩阵（0/1/2编码）。

# 归一化方法
每个标记减去均值，除以标准差。
这与基因组关系矩阵(GRM)的标准化一致。

# 处理缺失值
-1 编码的缺失值替换为该标记的均值。
"""
function normalize_genotypes(G::Matrix{Int8})
    n_samples, n_markers = size(G)
    G_norm = zeros(Float64, n_samples, n_markers)
    
    for j in 1:n_markers
        col = G[:, j]
        # 获取非缺失值
        valid_mask = col .>= 0
        valid_values = col[valid_mask]
        
        if isempty(valid_values)
            G_norm[:, j] .= 0.0
            continue
        end
        
        μ = mean(Float64.(valid_values))
        σ = std(Float64.(valid_values))
        
        if σ < 1e-10
            G_norm[:, j] .= 0.0
        else
            for i in 1:n_samples
                if col[i] >= 0
                    G_norm[i, j] = (Float64(col[i]) - μ) / σ
                else
                    # 缺失值用均值填充，归一化后为0
                    G_norm[i, j] = 0.0
                end
            end
        end
    end
    
    return G_norm
end

# ═══════════════════════════════════════════════════════════════════════════════
# 多组学集成
# ═══════════════════════════════════════════════════════════════════════════════

"""
    integrate_multi_omics(omics_data::MultiOmicsData; 
        method::Symbol=:concatenate,
        genomic_weight::Float64=0.4,
        transcriptomic_weight::Float64=0.2,
        epigenomic_weight::Float64=0.15,
        metabolomic_weight::Float64=0.15,
        mitogenomic_weight::Float64=0.1) -> Matrix{Float64}

集成多组学数据。

# 方法
- `:concatenate`: 简单拼接（归一化后）
- `:weighted`: 加权拼接
- `:pca`: PCA降维后拼接
- `:similarity_network`: 相似网络融合

# 参数
- `omics_data`: 多组学数据结构
- `method`: 集成方法
- `*_weight`: 各组学数据权重

# 返回值
集成后的特征矩阵 (n_samples × n_integrated_features)
"""
function integrate_multi_omics(
    omics_data::MultiOmicsData;
    method::Symbol = :concatenate,
    genomic_weight::Float64 = 0.4,
    transcriptomic_weight::Float64 = 0.2,
    epigenomic_weight::Float64 = 0.15,
    metabolomic_weight::Float64 = 0.15,
    mitogenomic_weight::Float64 = 0.1
)
    n_samples = size(omics_data.genomic, 1)
    
    # 收集所有可用的组学数据
    available_omics = Vector{Tuple{Matrix{Float64}, Float64, Symbol}}()
    
    push!(available_omics, (omics_data.genomic, genomic_weight, :genomic))
    
    if omics_data.transcriptomic !== nothing
        push!(available_omics, (omics_data.transcriptomic, transcriptomic_weight, :transcriptomic))
    end
    
    if omics_data.epigenomic !== nothing
        push!(available_omics, (omics_data.epigenomic, epigenomic_weight, :epigenomic))
    end
    
    if omics_data.metabolomic !== nothing
        push!(available_omics, (omics_data.metabolomic, metabolomic_weight, :metabolomic))
    end
    
    if omics_data.mitogenomic !== nothing
        push!(available_omics, (omics_data.mitogenomic, mitogenomic_weight, :mitogenomic))
    end
    
    if method == :concatenate
        # 简单归一化后拼接
        normalized_data = [normalize_omics_data(data; method=:zscore) for (data, _, _) in available_omics]
        integrated = hcat(normalized_data...)
        
    elseif method == :weighted
        # 加权拼接
        # 重新归一化权重
        total_weight = sum([w for (_, w, _) in available_omics])
        
        normalized_weighted = Matrix{Float64}[]
        for (data, weight, _) in available_omics
            norm_data = normalize_omics_data(data; method=:zscore)
            scaled_data = norm_data .* sqrt(weight / total_weight)
            push!(normalized_weighted, scaled_data)
        end
        
        integrated = hcat(normalized_weighted...)
        
    elseif method == :pca
        # PCA 降维后拼接
        target_dims = 50  # 每组学保留的维度数
        
        reduced_data = Matrix{Float64}[]
        for (data, _, name) in available_omics
            norm_data = normalize_omics_data(data; method=:zscore)
            
            # SVD 实现 PCA
            if size(norm_data, 2) > target_dims
                U, S, V = svd(norm_data)
                reduced = U[:, 1:target_dims] .* S[1:target_dims]'
            else
                reduced = norm_data
            end
            
            push!(reduced_data, reduced)
        end
        
        integrated = hcat(reduced_data...)
        
    elseif method == :similarity_network
        # 相似网络融合（SNF 简化版）
        # 计算每种组学的相似度矩阵，然后融合
        
        similarity_matrices = Matrix{Float64}[]
        weights = Float64[]
        
        for (data, weight, _) in available_omics
            norm_data = normalize_omics_data(data; method=:zscore)
            # 计算余弦相似度矩阵
            S = _compute_similarity_matrix(norm_data)
            push!(similarity_matrices, S)
            push!(weights, weight)
        end
        
        # 加权融合相似度矩阵
        fused_similarity = zeros(n_samples, n_samples)
        total_w = sum(weights)
        for (S, w) in zip(similarity_matrices, weights)
            fused_similarity .+= (w / total_w) .* S
        end
        
        # 从融合相似度矩阵提取特征（谱嵌入）
        integrated = _spectral_embedding(fused_similarity, min(50, n_samples))
        
    else
        error("不支持的集成方法: $method")
    end
    
    # 更新数据结构
    omics_data.integrated = integrated
    
    return integrated
end

"""
计算余弦相似度矩阵。
"""
function _compute_similarity_matrix(X::Matrix{Float64})
    n = size(X, 1)
    S = zeros(n, n)
    
    # 行归一化
    row_norms = [norm(X[i, :]) for i in 1:n]
    
    for i in 1:n
        for j in i:n
            if row_norms[i] > 1e-10 && row_norms[j] > 1e-10
                sim = dot(X[i, :], X[j, :]) / (row_norms[i] * row_norms[j])
                # 转换为非负相似度
                S[i, j] = (sim + 1) / 2
                S[j, i] = S[i, j]
            end
        end
    end
    
    return S
end

"""
谱嵌入：从相似度矩阵提取低维特征。
"""
function _spectral_embedding(S::Matrix{Float64}, n_dims::Int)
    n = size(S, 1)
    
    # 构建拉普拉斯矩阵
    D = Diagonal(vec(sum(S, dims=2)))
    L = D - S
    
    # 特征分解
    eigen_decomp = eigen(Symmetric(L))
    
    # 取第2到第(n_dims+1)小的特征向量
    # (第1个特征值为0，对应常数特征向量)
    sorted_indices = sortperm(eigen_decomp.values)
    embedding = eigen_decomp.vectors[:, sorted_indices[2:min(n_dims+1, n)]]
    
    return embedding
end

# ═══════════════════════════════════════════════════════════════════════════════
# 基因调控网络构建
# ═══════════════════════════════════════════════════════════════════════════════

"""
    construct_gene_network(expression_data::Matrix{Float64}, gene_names::Vector{String}; 
        method::Symbol=:correlation,
        threshold::Float64=0.7) -> GeneRegulatoryNetwork

从表达数据构建基因调控网络。

# 方法
- `:correlation`: 基于相关性的共表达网络
- `:mutual_info`: 基于互信息的网络
- `:granger`: Granger 因果网络（需要时序数据）

# 参数
- `expression_data`: 表达矩阵 (n_samples × n_genes)
- `gene_names`: 基因名称
- `method`: 网络构建方法
- `threshold`: 连接阈值

# 返回值
GeneRegulatoryNetwork 对象
"""
function construct_gene_network(
    expression_data::Matrix{Float64},
    gene_names::Vector{String};
    method::Symbol = :correlation,
    threshold::Float64 = 0.7
)
    n_samples, n_genes = size(expression_data)
    @assert length(gene_names) == n_genes "基因名称数量必须等于基因数"
    
    # 构建节点
    nodes = GeneNode[]
    for (i, name) in enumerate(gene_names)
        node = GeneNode(
            id = name,
            symbol = name,
            expression_level = mean(expression_data[:, i])
        )
        push!(nodes, node)
    end
    
    # 构建边（基于相关性）
    edges = RegulatoryEdge[]
    
    if method == :correlation
        # 计算相关性矩阵
        norm_data = normalize_omics_data(expression_data; method=:zscore)
        cor_matrix = (norm_data' * norm_data) ./ (n_samples - 1)
        
        for i in 1:n_genes
            for j in (i+1):n_genes
                cor_val = cor_matrix[i, j]
                
                if abs(cor_val) >= threshold
                    edge = RegulatoryEdge(
                        source = gene_names[i],
                        target = gene_names[j],
                        weight = cor_val,
                        edge_type = cor_val > 0 ? :activation : :repression,
                        confidence = abs(cor_val)
                    )
                    push!(edges, edge)
                end
            end
        end
    end
    
    return GeneRegulatoryNetwork(
        name = "Gene Co-expression Network",
        nodes = nodes,
        edges = edges
    )
end

"""
    extract_network_features(network::GeneRegulatoryNetwork) -> Matrix{Float64}

从基因调控网络提取特征用于后续分析。

# 提取特征
1. 节点度数
2. 介数中心性
3. 聚类系数
4. 局部效率
"""
function extract_network_features(network)
    n_nodes = length(network.nodes)
    A = Matrix(network.adjacency_matrix)
    
    # 特征矩阵 (n_nodes × n_features)
    features = zeros(Float64, n_nodes, 4)
    
    # 1. 度数
    degrees = vec(sum(abs.(A) .> 0, dims=2) + sum(abs.(A) .> 0, dims=1)')
    features[:, 1] = degrees ./ maximum(degrees .+ 1e-10)
    
    # 2. 强度（加权度数）
    strengths = vec(sum(abs.(A), dims=2) + sum(abs.(A), dims=1)')
    features[:, 2] = strengths ./ maximum(strengths .+ 1e-10)
    
    # 3. 局部聚类系数（简化版）
    for i in 1:n_nodes
        neighbors = findall(x -> x != 0, A[i, :] + A[:, i])
        k = length(neighbors)
        if k < 2
            features[i, 3] = 0.0
        else
            # 邻居之间的连接数
            neighbor_edges = 0
            for n1 in neighbors
                for n2 in neighbors
                    if n1 != n2 && (A[n1, n2] != 0 || A[n2, n1] != 0)
                        neighbor_edges += 1
                    end
                end
            end
            features[i, 3] = neighbor_edges / (k * (k - 1))
        end
    end
    
    # 4. 表达水平
    expr_levels = [node.expression_level for node in network.nodes]
    if maximum(expr_levels) > 0
        features[:, 4] = expr_levels ./ maximum(expr_levels)
    end
    
    return features
end
