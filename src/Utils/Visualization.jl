# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          Visualization.jl                                     ║
# ║                           可视化工具模块                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
可视化模块

提供系统各模块结果的可视化功能：
- 庞加莱球嵌入可视化
- 兼容性热图
- 上位性互作网络图
- 生长曲线预测图
- 选配推荐报告
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 庞加莱球可视化
# ═══════════════════════════════════════════════════════════════════════════════

"""
    plot_poincare_embedding(embeddings::Matrix{Float64}, labels::Vector{String};
        dim1::Int=1, dim2::Int=2,
        color_by::Union{Vector, Nothing}=nothing,
        title::String="Poincaré Ball Embedding",
        filepath::Union{String, Nothing}=nothing)

绘制庞加莱球嵌入的2D投影。

# 参数
- `embeddings`: 嵌入矩阵 (n_points × dim)
- `labels`: 点标签
- `dim1, dim2`: 投影维度
- `color_by`: 着色依据（可选）
- `title`: 图表标题
- `filepath`: 保存路径（可选）

# 可视化元素
- 单位圆边界（庞加莱球边界）
- 数据点散点图
- 按类别或数值着色

# 示例
```julia
plot_poincare_embedding(emb, ids; color_by=breeds, title="品种嵌入")
```
"""
function plot_poincare_embedding(
    embeddings::Matrix{Float64},
    labels::Vector{String};
    dim1::Int = 1,
    dim2::Int = 2,
    color_by::Union{Vector, Nothing} = nothing,
    title::String = "Poincaré Ball Embedding",
    filepath::Union{String, Nothing} = nothing,
    show_labels::Bool = false
)
    n_points = size(embeddings, 1)
    
    @assert dim1 <= size(embeddings, 2) && dim2 <= size(embeddings, 2) "维度索引超出范围"
    
    x = embeddings[:, dim1]
    y = embeddings[:, dim2]
    
    # 创建绘图数据结构（返回字典供外部绘图库使用）
    plot_data = Dict{Symbol, Any}(
        :x => x,
        :y => y,
        :labels => labels,
        :title => title,
        :xlabel => "Dimension $dim1",
        :ylabel => "Dimension $dim2",
        :boundary => _generate_circle_points(1.0, 100)
    )
    
    if color_by !== nothing
        @assert length(color_by) == n_points "着色向量长度必须等于点数"
        plot_data[:color] = color_by
    end
    
    if filepath !== nothing
        _save_plot_data(plot_data, filepath)
    end
    
    return plot_data
end

"""
生成单位圆的点坐标。
"""
function _generate_circle_points(radius::Float64, n_points::Int)
    θ = range(0, 2π, length=n_points+1)
    return (radius .* cos.(θ), radius .* sin.(θ))
end

"""
    plot_poincare_geodesic(start_point::Vector{Float64}, end_point::Vector{Float64};
        n_samples::Int=100)

绘制庞加莱球中两点间的测地线。

测地线在庞加莱球中是与边界正交的圆弧。
"""
function plot_poincare_geodesic(
    start_point::Vector{Float64},
    end_point::Vector{Float64};
    n_samples::Int = 100
)
    # 计算测地线上的点
    t_values = range(0, 1, length=n_samples)
    geodesic_points = Matrix{Float64}(undef, n_samples, 2)
    
    for (i, t) in enumerate(t_values)
        geodesic_points[i, :] = _geodesic_interpolation(start_point, end_point, t)
    end
    
    return geodesic_points
end

"""
测地线插值（简化版，实际需要完整的指数/对数映射）。
"""
function _geodesic_interpolation(p1::Vector{Float64}, p2::Vector{Float64}, t::Float64)
    # 简化：使用欧氏插值（实际应使用双曲测地线）
    return (1 - t) .* p1 .+ t .* p2
end

# ═══════════════════════════════════════════════════════════════════════════════
# 兼容性热图
# ═══════════════════════════════════════════════════════════════════════════════

"""
    plot_compatibility_heatmap(compatibility_matrix::Matrix{Float64},
        sire_ids::Vector{String}, dam_ids::Vector{String};
        title::String="Hyperbolic Compatibility Matrix",
        cmap::Symbol=:viridis,
        filepath::Union{String, Nothing}=nothing)

绘制父本-母本兼容性热图。

# 参数
- `compatibility_matrix`: 兼容性矩阵 (n_sires × n_dams)
- `sire_ids`: 父本ID（行标签）
- `dam_ids`: 母本ID（列标签）
- `title`: 图表标题
- `cmap`: 颜色映射
- `filepath`: 保存路径

# 可视化元素
- 热图主体
- 颜色条
- 行列标签
- 最优配对高亮
"""
function plot_compatibility_heatmap(
    compatibility_matrix::Matrix{Float64},
    sire_ids::Vector{String},
    dam_ids::Vector{String};
    title::String = "Hyperbolic Compatibility Matrix",
    cmap::Symbol = :viridis,
    filepath::Union{String, Nothing} = nothing,
    highlight_top::Int = 5
)
    n_sires, n_dams = size(compatibility_matrix)
    
    @assert n_sires == length(sire_ids) "行数必须等于父本ID数量"
    @assert n_dams == length(dam_ids) "列数必须等于母本ID数量"
    
    # 找到最优配对
    flat_indices = sortperm(vec(compatibility_matrix))
    top_pairs = []
    for idx in flat_indices[1:min(highlight_top, length(flat_indices))]
        i, j = divrem(idx - 1, n_dams) .+ (1, 1)
        push!(top_pairs, (i, j, compatibility_matrix[i, j]))
    end
    
    plot_data = Dict{Symbol, Any}(
        :matrix => compatibility_matrix,
        :row_labels => sire_ids,
        :col_labels => dam_ids,
        :title => title,
        :colormap => cmap,
        :top_pairs => top_pairs,
        :statistics => Dict(
            :mean => mean(compatibility_matrix),
            :std => std(compatibility_matrix),
            :min => minimum(compatibility_matrix),
            :max => maximum(compatibility_matrix)
        )
    )
    
    if filepath !== nothing
        _save_plot_data(plot_data, filepath)
    end
    
    return plot_data
end

# ═══════════════════════════════════════════════════════════════════════════════
# 上位性互作网络
# ═══════════════════════════════════════════════════════════════════════════════

"""
    plot_epistasis_network(hessian_matrix::Matrix{Float64},
        sire_loci::Vector{String}, dam_loci::Vector{String};
        threshold::Float64=0.0,
        title::String="Epistasis Interaction Network",
        filepath::Union{String, Nothing}=nothing)

绘制上位性互作网络图。

# 参数
- `hessian_matrix`: Hessian 矩阵
- `sire_loci`: 父本位点ID
- `dam_loci`: 母本位点ID
- `threshold`: 显示阈值
- `title`: 图表标题

# 可视化元素
- 节点：位点
- 边：互作关系
- 边宽度：互作强度
- 边颜色：正/负互作
- 节点大小：度数
"""
function plot_epistasis_network(
    hessian_matrix::Matrix{Float64},
    sire_loci::Vector{String},
    dam_loci::Vector{String};
    threshold::Float64 = 0.0,
    title::String = "Epistasis Interaction Network",
    filepath::Union{String, Nothing} = nothing,
    max_edges::Int = 100
)
    n_sire = length(sire_loci)
    n_dam = length(dam_loci)
    
    # 构建边列表
    edges = []
    for i in 1:n_sire
        for j in 1:n_dam
            weight = hessian_matrix[i, j]
            if abs(weight) > threshold
                push!(edges, (
                    source = sire_loci[i],
                    target = dam_loci[j],
                    weight = weight,
                    type = weight > 0 ? :positive : :negative
                ))
            end
        end
    end
    
    # 按绝对值排序，保留最强的边
    sort!(edges, by=e -> abs(e.weight), rev=true)
    edges = edges[1:min(max_edges, length(edges))]
    
    # 计算节点度数
    node_degrees = Dict{String, Int}()
    for e in edges
        node_degrees[e.source] = get(node_degrees, e.source, 0) + 1
        node_degrees[e.target] = get(node_degrees, e.target, 0) + 1
    end
    
    # 构建节点列表
    sire_nodes = [(id=l, type=:sire, degree=get(node_degrees, l, 0)) for l in sire_loci if haskey(node_degrees, l)]
    dam_nodes = [(id=l, type=:dam, degree=get(node_degrees, l, 0)) for l in dam_loci if haskey(node_degrees, l)]
    
    plot_data = Dict{Symbol, Any}(
        :nodes => vcat(sire_nodes, dam_nodes),
        :edges => edges,
        :title => title,
        :n_edges => length(edges),
        :n_nodes => length(sire_nodes) + length(dam_nodes)
    )
    
    if filepath !== nothing
        _save_plot_data(plot_data, filepath)
    end
    
    return plot_data
end

# ═══════════════════════════════════════════════════════════════════════════════
# 生长曲线可视化
# ═══════════════════════════════════════════════════════════════════════════════

"""
    plot_growth_curves(predictions::Vector{GrowthPrediction};
        show_ci::Bool=true,
        title::String="Growth Curve Predictions",
        filepath::Union{String, Nothing}=nothing)

绘制多个后代的生长曲线预测。

# 参数
- `predictions`: 生长预测结果列表
- `show_ci`: 是否显示置信区间
- `title`: 图表标题

# 可视化元素
- 体重-时间曲线
- 置信区间带
- 生长拐点标记
- 日增重副图
"""
function plot_growth_curves(
    predictions::Vector;
    show_ci::Bool = true,
    title::String = "Growth Curve Predictions",
    filepath::Union{String, Nothing} = nothing
)
    curves_data = []
    
    for pred in predictions
        curve = pred.growth_curve
        curve_data = Dict{Symbol, Any}(
            :offspring_id => pred.offspring_id,
            :sire_id => pred.sire_id,
            :dam_id => pred.dam_id,
            :time_points => curve.time_points,
            :weights => curve.weights,
            :daily_gains => curve.daily_gains,
            :inflection_point => curve.inflection_point,
            :inflection_weight => curve.inflection_weight,
            :mature_weight => curve.mature_weight
        )
        
        if show_ci && !isempty(curve.confidence_interval)
            curve_data[:ci_lower] = curve.confidence_interval[:, 1]
            curve_data[:ci_upper] = curve.confidence_interval[:, 2]
        end
        
        push!(curves_data, curve_data)
    end
    
    plot_data = Dict{Symbol, Any}(
        :curves => curves_data,
        :title => title,
        :xlabel => "日龄 (days)",
        :ylabel => "体重 (kg)",
        :n_curves => length(curves_data)
    )
    
    if filepath !== nothing
        _save_plot_data(plot_data, filepath)
    end
    
    return plot_data
end

"""
    plot_single_growth_curve(curve::GrowthCurve;
        title::String="Growth Curve",
        filepath::Union{String, Nothing}=nothing)

绘制单个生长曲线详细视图。
"""
function plot_single_growth_curve(
    curve;
    title::String = "Growth Curve",
    filepath::Union{String, Nothing} = nothing
)
    plot_data = Dict{Symbol, Any}(
        :time_points => curve.time_points,
        :weights => curve.weights,
        :daily_gains => curve.daily_gains,
        :inflection => (
            time = curve.inflection_point,
            weight = curve.inflection_weight
        ),
        :mature_weight => curve.mature_weight,
        :title => title
    )
    
    if !isempty(curve.confidence_interval)
        plot_data[:ci_lower] = curve.confidence_interval[:, 1]
        plot_data[:ci_upper] = curve.confidence_interval[:, 2]
    end
    
    if filepath !== nothing
        _save_plot_data(plot_data, filepath)
    end
    
    return plot_data
end

# ═══════════════════════════════════════════════════════════════════════════════
# 选配推荐可视化
# ═══════════════════════════════════════════════════════════════════════════════

"""
    plot_mating_recommendations(recommendations::Vector{MatingRecommendation};
        filepath::Union{String, Nothing}=nothing)

可视化选配推荐结果。

# 参数
- `recommendations`: 推荐列表

# 可视化元素
- 每只母羊的前3个推荐公羊
- 综合评分柱状图
- 各分量贡献堆叠图
- 风险警告标记
"""
function plot_mating_recommendations(
    recommendations::Vector;
    top_k::Int = 3,
    filepath::Union{String, Nothing} = nothing
)
    rec_data = []
    
    for rec in recommendations
        sires_data = []
        for (rank, sire) in enumerate(rec.recommended_sires[1:min(top_k, length(rec.recommended_sires))])
            push!(sires_data, Dict(
                :rank => rank,
                :sire_id => sire.sire_id,
                :composite_score => sire.composite_score,
                :sca_value => sire.sca_value,
                :compatibility_score => sire.compatibility_score,
                :epistasis_score => sire.epistasis_score,
                :nuclear_mito_score => sire.nuclear_mito_score,
                :inbreeding_coefficient => sire.inbreeding_coefficient
            ))
        end
        
        push!(rec_data, Dict(
            :dam_id => rec.dam_id,
            :dam_breed => rec.dam_breed,
            :recommended_sires => sires_data,
            :top_sire_id => rec.top_sire.sire_id,
            :explanation => rec.explanation,
            :warnings => rec.warnings
        ))
    end
    
    plot_data = Dict{Symbol, Any}(
        :recommendations => rec_data,
        :n_dams => length(rec_data),
        :top_k => top_k
    )
    
    if filepath !== nothing
        _save_plot_data(plot_data, filepath)
    end
    
    return plot_data
end

# ═══════════════════════════════════════════════════════════════════════════════
# 报告生成
# ═══════════════════════════════════════════════════════════════════════════════

"""
    create_report(pipeline_result::PipelineResult;
        output_dir::String="./report",
        format::Symbol=:html)

生成完整的分析报告。

# 参数
- `pipeline_result`: 完整流程结果
- `output_dir`: 输出目录
- `format`: 报告格式 (:html, :pdf, :md)

# 报告内容
1. 执行摘要
2. 双曲嵌入分析
3. 上位性互作分析
4. 生长预测结果
5. 选配推荐清单
6. 技术指标
"""
function create_report(
    pipeline_result;
    output_dir::String = "./report",
    format::Symbol = :html
)
    # 创建输出目录
    mkpath(output_dir)
    
    report_data = Dict{Symbol, Any}(
        :summary => pipeline_result.summary,
        :runtime => pipeline_result.runtime,
        :sections => Dict{Symbol, Any}()
    )
    
    # 1. 嵌入分析
    report_data[:sections][:embedding] = Dict(
        :n_sires => size(pipeline_result.sire_embeddings, 1),
        :n_dams => size(pipeline_result.dam_embeddings, 1),
        :embedding_dim => size(pipeline_result.sire_embeddings, 2)
    )
    
    # 2. 兼容性分析
    report_data[:sections][:compatibility] = Dict(
        :mean => mean(pipeline_result.compatibility_matrix),
        :std => std(pipeline_result.compatibility_matrix),
        :min => minimum(pipeline_result.compatibility_matrix),
        :max => maximum(pipeline_result.compatibility_matrix)
    )
    
    # 3. 上位性分析
    if pipeline_result.epistasis_result !== nothing
        report_data[:sections][:epistasis] = Dict(
            :n_significant => pipeline_result.epistasis_result.hessian_analysis.n_significant,
            :n_nuclear_mito => length(pipeline_result.epistasis_result.nuclear_mito_interactions)
        )
    end
    
    # 4. 推荐摘要
    report_data[:sections][:recommendations] = Dict(
        :n_dams => length(pipeline_result.recommendations),
        :avg_top_score => isempty(pipeline_result.recommendations) ? 0.0 : 
            mean([r.top_sire.composite_score for r in pipeline_result.recommendations])
    )
    
    # 保存报告数据
    report_file = joinpath(output_dir, "report.json")
    open(report_file, "w") do io
        # JSON3.pretty(io, report_data)
        println(io, report_data)
    end
    
    @info "报告已生成至 $output_dir"
    
    return report_data
end

# ═══════════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

"""
保存绘图数据到文件。
"""
function _save_plot_data(data::Dict, filepath::String)
    # 保存为 JSON 格式，可供 Python/R 等工具读取绘图
    open(filepath, "w") do io
        # 简化输出
        println(io, data)
    end
    @info "绘图数据已保存至 $filepath"
end
