# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           NetworkTypes.jl                                     ║
# ║                        网络结构类型定义                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
网络结构类型模块

定义用于表示基因调控网络和上位性互作网络的数据结构，包括：
- 基因节点 (GeneNode)
- 调控边 (RegulatoryEdge)
- 基因调控网络 (GeneRegulatoryNetwork)
- 上位性互作网络 (EpistasisNetwork)

这些网络结构是双曲嵌入的输入数据。
"""

using LinearAlgebra
using SparseArrays

# ═══════════════════════════════════════════════════════════════════════════════
# 抽象类型层次
# ═══════════════════════════════════════════════════════════════════════════════

"""
    AbstractNetwork

网络抽象基类型。
"""
abstract type AbstractNetwork end

"""
    AbstractNode

网络节点抽象基类型。
"""
abstract type AbstractNode end

"""
    AbstractEdge

网络边抽象基类型。
"""
abstract type AbstractEdge end

# ═══════════════════════════════════════════════════════════════════════════════
# 基因调控网络类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    GeneNode

基因调控网络中的基因节点。

# 字段
- `id::String`: 基因唯一标识符（如 ENSG00000000001）
- `symbol::String`: 基因符号（如 TP53）
- `chromosome::String`: 所在染色体
- `position::Int`: 基因起始位置
- `expression_level::Float64`: 平均表达水平（TPM/FPKM）
- `node_type::Symbol`: 节点类型 (:tf 转录因子, :target 靶基因, :hub 枢纽基因)
- `attributes::Dict{String, Any}`: 其他属性

# 示例
```julia
tp53 = GeneNode(
    id = "ENSG00000141510",
    symbol = "TP53",
    chromosome = "17",
    position = 7668402,
    expression_level = 15.5,
    node_type = :tf
)
```
"""
struct GeneNode <: AbstractNode
    id::String
    symbol::String
    chromosome::String
    position::Int
    expression_level::Float64
    node_type::Symbol
    attributes::Dict{String, Any}
    
    function GeneNode(;
        id::String,
        symbol::String = "",
        chromosome::String = "",
        position::Int = 0,
        expression_level::Float64 = 0.0,
        node_type::Symbol = :target,
        attributes::Dict{String, Any} = Dict{String, Any}()
    )
        @assert node_type ∈ (:tf, :target, :hub, :unknown) "节点类型必须为 :tf, :target, :hub 或 :unknown"
        new(id, symbol, chromosome, position, expression_level, node_type, attributes)
    end
end

Base.:(==)(n1::GeneNode, n2::GeneNode) = n1.id == n2.id
Base.hash(n::GeneNode, h::UInt) = hash(n.id, h)

"""
    RegulatoryEdge

基因调控网络中的调控边，表示基因间的调控关系。

# 字段
- `source::String`: 源基因ID（调控因子）
- `target::String`: 靶基因ID
- `weight::Float64`: 调控强度（正为激活，负为抑制）
- `edge_type::Symbol`: 边类型 (:activation, :repression, :unknown)
- `confidence::Float64`: 置信度分数 [0, 1]
- `evidence::Vector{String}`: 证据来源

# 数学表示
如果边权重 w > 0，表示基因 A 激活基因 B
如果边权重 w < 0，表示基因 A 抑制基因 B
|w| 表示调控强度
"""
struct RegulatoryEdge <: AbstractEdge
    source::String
    target::String
    weight::Float64
    edge_type::Symbol
    confidence::Float64
    evidence::Vector{String}
    
    function RegulatoryEdge(;
        source::String,
        target::String,
        weight::Float64 = 1.0,
        edge_type::Symbol = :unknown,
        confidence::Float64 = 1.0,
        evidence::Vector{String} = String[]
    )
        @assert edge_type ∈ (:activation, :repression, :unknown) "边类型必须为 :activation, :repression 或 :unknown"
        @assert 0.0 <= confidence <= 1.0 "置信度必须在 [0, 1] 范围内"
        new(source, target, weight, edge_type, confidence, evidence)
    end
end

"""
    GeneRegulatoryNetwork

基因调控网络（GRN）。

# 字段
- `name::String`: 网络名称
- `nodes::Vector{GeneNode}`: 基因节点列表
- `edges::Vector{RegulatoryEdge}`: 调控边列表
- `node_index::Dict{String, Int}`: 节点ID到索引的映射
- `adjacency_matrix::SparseMatrixCSC{Float64, Int}`: 稀疏邻接矩阵
- `metadata::Dict{Symbol, Any}`: 元数据

# 网络构建
网络从基因表达数据和调控关系数据库（如 TRRUST、RegNetwork）构建。

# 示例
```julia
grn = GeneRegulatoryNetwork(
    name = "肉羊肌肉发育调控网络",
    nodes = gene_nodes,
    edges = regulatory_edges
)

# 获取邻接矩阵
A = network_adjacency_matrix(grn)

# 获取枢纽基因
hubs = get_hub_genes(grn, top_k=10)
```
"""
struct GeneRegulatoryNetwork <: AbstractNetwork
    name::String
    nodes::Vector{GeneNode}
    edges::Vector{RegulatoryEdge}
    node_index::Dict{String, Int}
    adjacency_matrix::SparseMatrixCSC{Float64, Int}
    metadata::Dict{Symbol, Any}
    
    function GeneRegulatoryNetwork(;
        name::String,
        nodes::Vector{GeneNode},
        edges::Vector{RegulatoryEdge},
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}()
    )
        # 构建节点索引
        node_index = Dict{String, Int}()
        for (i, node) in enumerate(nodes)
            node_index[node.id] = i
        end
        
        # 构建稀疏邻接矩阵
        n = length(nodes)
        I = Int[]
        J = Int[]
        V = Float64[]
        
        for edge in edges
            if haskey(node_index, edge.source) && haskey(node_index, edge.target)
                push!(I, node_index[edge.source])
                push!(J, node_index[edge.target])
                push!(V, edge.weight)
            end
        end
        
        adjacency_matrix = sparse(I, J, V, n, n)
        
        new(name, nodes, edges, node_index, adjacency_matrix, metadata)
    end
end

"""
    network_adjacency_matrix(network::GeneRegulatoryNetwork) -> SparseMatrixCSC

获取网络的稀疏邻接矩阵。

# 返回值
邻接矩阵 A，其中 A[i,j] 表示节点 i 到节点 j 的边权重。
"""
network_adjacency_matrix(network::GeneRegulatoryNetwork) = network.adjacency_matrix

"""
    get_node_degrees(network::GeneRegulatoryNetwork; direction::Symbol=:both) -> Vector{Int}

计算网络中所有节点的度数。

# 参数
- `network`: 基因调控网络
- `direction`: 度数方向
  - `:in`: 入度（被多少基因调控）
  - `:out`: 出度（调控多少基因）
  - `:both`: 总度数

# 返回值
每个节点度数的向量
"""
function get_node_degrees(network::GeneRegulatoryNetwork; direction::Symbol = :both)
    A = network.adjacency_matrix
    n = size(A, 1)
    
    if direction == :in
        return vec(sum(A .!= 0, dims=1))
    elseif direction == :out
        return vec(sum(A .!= 0, dims=2))
    else  # :both
        in_deg = vec(sum(A .!= 0, dims=1))
        out_deg = vec(sum(A .!= 0, dims=2))
        return in_deg .+ out_deg
    end
end

"""
    get_hub_genes(network::GeneRegulatoryNetwork; top_k::Int=10) -> Vector{GeneNode}

获取网络中的枢纽基因（度数最高的基因）。

枢纽基因在调控网络中具有重要的生物学意义，通常是关键的调控因子。

# 参数
- `network`: 基因调控网络
- `top_k`: 返回前 k 个枢纽基因

# 返回值
按度数降序排列的枢纽基因列表
"""
function get_hub_genes(network::GeneRegulatoryNetwork; top_k::Int = 10)
    degrees = get_node_degrees(network, direction=:both)
    sorted_indices = sortperm(degrees, rev=true)
    k = min(top_k, length(sorted_indices))
    return network.nodes[sorted_indices[1:k]]
end

n_nodes(network::GeneRegulatoryNetwork) = length(network.nodes)
n_edges(network::GeneRegulatoryNetwork) = length(network.edges)

# ═══════════════════════════════════════════════════════════════════════════════
# 上位性互作网络类型
# ═══════════════════════════════════════════════════════════════════════════════

"""
    InteractionNode

上位性互作网络中的位点节点。

# 字段
- `id::String`: 位点标识符（如 SNP ID）
- `chromosome::String`: 所在染色体
- `position::Int`: 物理位置
- `gene::String`: 所在或最近的基因
- `maf::Float64`: 次等位基因频率
- `effect_size::Float64`: 主效应大小
- `attributes::Dict{String, Any}`: 其他属性
"""
struct InteractionNode <: AbstractNode
    id::String
    chromosome::String
    position::Int
    gene::String
    maf::Float64
    effect_size::Float64
    attributes::Dict{String, Any}
    
    function InteractionNode(;
        id::String,
        chromosome::String = "",
        position::Int = 0,
        gene::String = "",
        maf::Float64 = 0.0,
        effect_size::Float64 = 0.0,
        attributes::Dict{String, Any} = Dict{String, Any}()
    )
        @assert 0.0 <= maf <= 0.5 "MAF 必须在 [0, 0.5] 范围内"
        new(id, chromosome, position, gene, maf, effect_size, attributes)
    end
end

"""
    EpistaticEdge

上位性互作边，表示两个位点间的互作效应。

# 字段
- `locus1::String`: 第一个位点ID
- `locus2::String`: 第二个位点ID
- `interaction_type::Symbol`: 互作类型
- `effect_size::Float64`: 互作效应大小
- `pvalue::Float64`: 统计显著性 p 值
- `hessian_value::Float64`: Hessian 矩阵对应元素值
- `source_individual::Symbol`: 来源（:sire 父本, :dam 母本, :cross 跨亲本）

# 互作类型
- `:additive_additive`: 加性×加性互作
- `:additive_dominance`: 加性×显性互作
- `:dominance_dominance`: 显性×显性互作
- `:nuclear_mito`: 核-质互作
"""
struct EpistaticEdge <: AbstractEdge
    locus1::String
    locus2::String
    interaction_type::Symbol
    effect_size::Float64
    pvalue::Float64
    hessian_value::Float64
    source_individual::Symbol
    
    function EpistaticEdge(;
        locus1::String,
        locus2::String,
        interaction_type::Symbol = :additive_additive,
        effect_size::Float64 = 0.0,
        pvalue::Float64 = 1.0,
        hessian_value::Float64 = 0.0,
        source_individual::Symbol = :cross
    )
        @assert interaction_type ∈ (:additive_additive, :additive_dominance, 
            :dominance_dominance, :nuclear_mito, :unknown) "无效的互作类型"
        @assert source_individual ∈ (:sire, :dam, :cross) "来源必须为 :sire, :dam 或 :cross"
        new(locus1, locus2, interaction_type, effect_size, pvalue, hessian_value, source_individual)
    end
end

"""
    EpistasisNetwork

上位性互作网络，存储检测到的位点间互作关系。

# 字段
- `name::String`: 网络名称
- `nodes::Vector{InteractionNode}`: 互作位点节点
- `edges::Vector{EpistaticEdge}`: 互作边
- `node_index::Dict{String, Int}`: 节点索引
- `hessian_matrix::Matrix{Float64}`: 完整的 Hessian 交互矩阵
- `metadata::Dict{Symbol, Any}`: 元数据

# 核心功能
该网络结构存储通过 Hessian 矩阵分析检测到的上位性互作，
特别关注父本核基因组与母本线粒体基因组之间的互作。
"""
struct EpistasisNetwork <: AbstractNetwork
    name::String
    nodes::Vector{InteractionNode}
    edges::Vector{EpistaticEdge}
    node_index::Dict{String, Int}
    hessian_matrix::Matrix{Float64}
    metadata::Dict{Symbol, Any}
    
    function EpistasisNetwork(;
        name::String,
        nodes::Vector{InteractionNode},
        edges::Vector{EpistaticEdge},
        hessian_matrix::Matrix{Float64} = Matrix{Float64}(undef, 0, 0),
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}()
    )
        node_index = Dict{String, Int}()
        for (i, node) in enumerate(nodes)
            node_index[node.id] = i
        end
        
        new(name, nodes, edges, node_index, hessian_matrix, metadata)
    end
end

"""
    get_significant_interactions(network::EpistasisNetwork; 
        pvalue_threshold::Float64=0.05, 
        fdr_correction::Bool=true) -> Vector{EpistaticEdge}

获取统计显著的上位性互作。

# 参数
- `network`: 上位性网络
- `pvalue_threshold`: p 值阈值
- `fdr_correction`: 是否进行 FDR 校正

# 返回值
显著互作边的列表
"""
function get_significant_interactions(
    network::EpistasisNetwork;
    pvalue_threshold::Float64 = 0.05,
    fdr_correction::Bool = true
)
    edges = network.edges
    
    if fdr_correction && !isempty(edges)
        # Benjamini-Hochberg FDR 校正
        pvalues = [e.pvalue for e in edges]
        n = length(pvalues)
        sorted_indices = sortperm(pvalues)
        adjusted_threshold = pvalue_threshold .* collect(1:n) ./ n
        
        # 找到 FDR 阈值
        significant_mask = falses(n)
        for i in 1:n
            if pvalues[sorted_indices[i]] <= adjusted_threshold[i]
                significant_mask[sorted_indices[1:i]] .= true
            else
                break
            end
        end
        
        return edges[significant_mask]
    else
        return filter(e -> e.pvalue <= pvalue_threshold, edges)
    end
end

n_nodes(network::EpistasisNetwork) = length(network.nodes)
n_edges(network::EpistasisNetwork) = length(network.edges)
