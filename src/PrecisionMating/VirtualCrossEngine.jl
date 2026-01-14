# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       VirtualCrossEngine.jl                                   ║
# ║                        虚拟杂交引擎                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
虚拟杂交引擎模块

模拟所有可能的交配组合，生成虚拟后代基因型：
- 孟德尔分离
- 重组模拟
- 线粒体遗传（母系传递）

用于大规模筛选最优配对，无需实际繁殖即可评估杂交效果。
"""

using LinearAlgebra
using Statistics
using Random

# ═══════════════════════════════════════════════════════════════════════════════
# 遗传图谱与重组
# ═══════════════════════════════════════════════════════════════════════════════

"""
    GeneticMap

遗传图谱结构。

# 字段
- `markers::Vector{String}`: 标记名称
- `chromosomes::Vector{Int}`: 染色体编号
- `positions_cM::Vector{Float64}`: cM 位置
- `positions_bp::Vector{Int}`: 物理位置 (bp)
"""
struct GeneticMap
    markers::Vector{String}
    chromosomes::Vector{Int}
    positions_cM::Vector{Float64}
    positions_bp::Vector{Int}
    
    function GeneticMap(;
        markers::Vector{String},
        chromosomes::Vector{Int},
        positions_cM::Vector{Float64},
        positions_bp::Vector{Int} = Int[]
    )
        n = length(markers)
        @assert length(chromosomes) == n "染色体数量必须等于标记数"
        @assert length(positions_cM) == n "位置数量必须等于标记数"
        
        if isempty(positions_bp)
            positions_bp = zeros(Int, n)
        end
        
        new(markers, chromosomes, positions_cM, positions_bp)
    end
end

"""
    recombination_rate(d_cM::Float64) -> Float64

根据遗传距离计算重组率（Haldane 函数）。

r = (1 - exp(-2d)) / 2

其中 d 是遗传距离（cM / 100）。
"""
function recombination_rate(d_cM::Float64)
    d = d_cM / 100.0
    return (1 - exp(-2 * d)) / 2
end

# ═══════════════════════════════════════════════════════════════════════════════
# 孟德尔分离
# ═══════════════════════════════════════════════════════════════════════════════

"""
    mendel_segregation(parent1_geno::Int8, parent2_geno::Int8; rng::AbstractRNG=Random.GLOBAL_RNG) -> Int8

模拟单个位点的孟德尔分离。

# 基因型编码
- 0: AA (纯合参考)
- 1: Aa (杂合)
- 2: aa (纯合替代)

# 分离规则
- 从每个亲本随机选择一条染色体
- 结果为后代的等位基因组合
"""
function mendel_segregation(
    parent1_geno::Int8,
    parent2_geno::Int8;
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    # 提取等位基因
    # 0 -> (0, 0), 1 -> (0, 1), 2 -> (1, 1)
    alleles1 = parent1_geno == 0 ? (0, 0) : (parent1_geno == 1 ? (0, 1) : (1, 1))
    alleles2 = parent2_geno == 0 ? (0, 0) : (parent2_geno == 1 ? (0, 1) : (1, 1))
    
    # 随机选择
    a1 = rand(rng) < 0.5 ? alleles1[1] : alleles1[2]
    a2 = rand(rng) < 0.5 ? alleles2[1] : alleles2[2]
    
    return Int8(a1 + a2)
end

"""
    mendel_segregation_batch(parent1_geno::AbstractVector{Int8}, parent2_geno::AbstractVector{Int8}; rng) -> Vector{Int8}

批量模拟孟德尔分离（无连锁）。
"""
function mendel_segregation_batch(
    parent1_geno::AbstractVector{Int8},
    parent2_geno::AbstractVector{Int8};
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    n_markers = length(parent1_geno)
    @assert length(parent2_geno) == n_markers
    
    offspring_geno = Vector{Int8}(undef, n_markers)
    
    for i in 1:n_markers
        if parent1_geno[i] < 0 || parent2_geno[i] < 0
            offspring_geno[i] = Int8(-1)  # 缺失
        else
            offspring_geno[i] = mendel_segregation(parent1_geno[i], parent2_geno[i]; rng=rng)
        end
    end
    
    return offspring_geno
end

# ═══════════════════════════════════════════════════════════════════════════════
# 重组模拟
# ═══════════════════════════════════════════════════════════════════════════════

"""
    recombination_simulation(parent_geno::AbstractVector{Int8}, genetic_map::GeneticMap; rng) -> Vector{Int8}

模拟减数分裂中的重组，返回一条配子的单倍型。

# 算法
1. 随机选择初始染色体（父源/母源）
2. 沿着遗传图谱遍历
3. 根据相邻标记间的重组率决定是否发生交换
"""
function recombination_simulation(
    parent_geno::AbstractVector{Int8},
    genetic_map::GeneticMap;
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    n_markers = length(parent_geno)
    haplotype = Vector{Int8}(undef, n_markers)
    
    # 按染色体分组处理
    chromosomes_unique = unique(genetic_map.chromosomes)
    
    for chr in chromosomes_unique
        chr_mask = genetic_map.chromosomes .== chr
        chr_indices = findall(chr_mask)
        
        # 随机选择初始染色体
        current_strand = rand(rng, 0:1)  # 0 或 1
        
        for (idx, marker_idx) in enumerate(chr_indices)
            geno = parent_geno[marker_idx]
            
            if geno < 0
                haplotype[marker_idx] = Int8(-1)
            elseif geno == 0
                haplotype[marker_idx] = Int8(0)
            elseif geno == 2
                haplotype[marker_idx] = Int8(1)
            else  # 杂合
                haplotype[marker_idx] = Int8(current_strand)
            end
            
            # 检查是否发生重组
            if idx < length(chr_indices)
                next_marker_idx = chr_indices[idx + 1]
                d_cM = genetic_map.positions_cM[next_marker_idx] - genetic_map.positions_cM[marker_idx]
                r = recombination_rate(abs(d_cM))
                
                if rand(rng) < r
                    current_strand = 1 - current_strand  # 交换
                end
            end
        end
    end
    
    return haplotype
end

# ═══════════════════════════════════════════════════════════════════════════════
# 虚拟后代生成
# ═══════════════════════════════════════════════════════════════════════════════

"""
    create_virtual_offspring(sire_geno::AbstractVector{Int8}, dam_geno::AbstractVector{Int8}, dam_mito::AbstractVector; genetic_map::Union{GeneticMap, Nothing}=nothing, rng) -> NamedTuple

创建单个虚拟后代。

# 参数
- `sire_geno`: 父本核基因型
- `dam_geno`: 母本核基因型
- `dam_mito`: 母本线粒体基因组/特征（母系遗传）
- `genetic_map`: 遗传图谱（可选，用于重组模拟）
- `rng`: 随机数生成器

# 返回值
- `nuclear_geno`: 后代核基因型
- `mito_geno`: 后代线粒体（等于母本）
- `expected_geno`: 期望基因型（均值，用于预测）
"""
function create_virtual_offspring(
    sire_geno::AbstractVector{Int8},
    dam_geno::AbstractVector{Int8},
    dam_mito::AbstractVector;
    genetic_map::Union{GeneticMap, Nothing} = nothing,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    n_markers = length(sire_geno)
    
    if genetic_map !== nothing
        # 使用重组模拟
        sire_gamete = recombination_simulation(sire_geno, genetic_map; rng=rng)
        dam_gamete = recombination_simulation(dam_geno, genetic_map; rng=rng)
        nuclear_geno = sire_gamete .+ dam_gamete
    else
        # 简单孟德尔分离（无连锁）
        nuclear_geno = mendel_segregation_batch(sire_geno, dam_geno; rng=rng)
    end
    
    # 线粒体：母系遗传
    mito_geno = copy(dam_mito)
    
    # 计算期望基因型（用于确定性预测）
    expected_geno = Vector{Float64}(undef, n_markers)
    for i in 1:n_markers
        if sire_geno[i] < 0 || dam_geno[i] < 0
            expected_geno[i] = NaN
        else
            expected_geno[i] = (Float64(sire_geno[i]) + Float64(dam_geno[i])) / 2.0
        end
    end
    
    return (
        nuclear_geno = nuclear_geno,
        mito_geno = mito_geno,
        expected_geno = expected_geno
    )
end

"""
    simulate_mating(sire_geno, dam_geno, dam_mito; n_offspring::Int=1, ...) -> Vector{NamedTuple}

模拟一对亲本的配对，生成多个虚拟后代。
"""
function simulate_mating(
    sire_geno::AbstractVector{Int8},
    dam_geno::AbstractVector{Int8},
    dam_mito::AbstractVector;
    n_offspring::Int = 1,
    genetic_map::Union{GeneticMap, Nothing} = nothing,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    offspring_list = []
    
    for _ in 1:n_offspring
        offspring = create_virtual_offspring(
            sire_geno, dam_geno, dam_mito;
            genetic_map=genetic_map, rng=rng
        )
        push!(offspring_list, offspring)
    end
    
    return offspring_list
end

# ═══════════════════════════════════════════════════════════════════════════════
# 大规模杂交模拟
# ═══════════════════════════════════════════════════════════════════════════════

"""
    exhaustive_cross_simulation(sires_geno::Matrix{Int8}, dams_geno::Matrix{Int8}, dams_mito::Matrix; ...) -> Matrix{NamedTuple}

穷尽所有可能的父-母配对，生成虚拟后代矩阵。

# 参数
- `sires_geno`: 父本基因型矩阵 (n_sires × n_markers)
- `dams_geno`: 母本基因型矩阵 (n_dams × n_markers)
- `dams_mito`: 母本线粒体特征矩阵
- `n_offspring_per_pair`: 每对生成的后代数

# 返回值
后代矩阵 (n_sires × n_dams)
"""
function exhaustive_cross_simulation(
    sires_geno::Matrix{Int8},
    dams_geno::Matrix{Int8},
    dams_mito::AbstractMatrix;
    n_offspring_per_pair::Int = 1,
    genetic_map::Union{GeneticMap, Nothing} = nothing,
    verbose::Bool = true,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    n_sires = size(sires_geno, 1)
    n_dams = size(dams_geno, 1)
    
    verbose && println("穷尽杂交模拟: $n_sires 父本 × $n_dams 母本")
    
    # 结果矩阵（存储期望基因型）
    offspring_matrix = Matrix{Vector{Float64}}(undef, n_sires, n_dams)
    
    for i in 1:n_sires
        for j in 1:n_dams
            # 生成一个代表性后代
            offspring = create_virtual_offspring(
                sires_geno[i, :],
                dams_geno[j, :],
                dams_mito[j, :];
                genetic_map=genetic_map,
                rng=rng
            )
            
            offspring_matrix[i, j] = offspring.expected_geno
        end
        
        if verbose && i % 10 == 0
            println("  完成 $i / $n_sires 父本")
        end
    end
    
    return offspring_matrix
end

"""
    sample_cross_simulation(sires_geno, dams_geno, dams_mito; n_samples::Int=100, ...) -> Vector{Tuple}

随机采样杂交配对进行模拟（适用于大规模数据）。

# 参数
- `n_samples`: 采样配对数
"""
function sample_cross_simulation(
    sires_geno::Matrix{Int8},
    dams_geno::Matrix{Int8},
    dams_mito::AbstractMatrix;
    n_samples::Int = 100,
    genetic_map::Union{GeneticMap, Nothing} = nothing,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    n_sires = size(sires_geno, 1)
    n_dams = size(dams_geno, 1)
    
    samples = []
    
    for _ in 1:n_samples
        i = rand(rng, 1:n_sires)
        j = rand(rng, 1:n_dams)
        
        offspring = create_virtual_offspring(
            sires_geno[i, :],
            dams_geno[j, :],
            dams_mito[j, :];
            genetic_map=genetic_map,
            rng=rng
        )
        
        push!(samples, (sire_idx=i, dam_idx=j, offspring=offspring))
    end
    
    return samples
end

# ═══════════════════════════════════════════════════════════════════════════════
# 遗传协方差预测
# ═══════════════════════════════════════════════════════════════════════════════

"""
    predict_offspring_breeding_value(sire_ebv::Float64, dam_ebv::Float64; mendelian_sampling_var::Float64=0.0) -> Float64

预测后代育种值。

# 公式
EBV_offspring = 0.5 * EBV_sire + 0.5 * EBV_dam + ε

其中 ε ~ N(0, σ²_ms) 是孟德尔采样方差。
"""
function predict_offspring_breeding_value(
    sire_ebv::Float64,
    dam_ebv::Float64;
    mendelian_sampling_var::Float64 = 0.0,
    rng::AbstractRNG = Random.GLOBAL_RNG
)
    expected_ebv = 0.5 * sire_ebv + 0.5 * dam_ebv
    
    if mendelian_sampling_var > 0
        ms_deviation = sqrt(mendelian_sampling_var) * randn(rng)
        return expected_ebv + ms_deviation
    else
        return expected_ebv
    end
end

"""
    estimate_mendelian_sampling_variance(additive_variance::Float64, inbreeding_sire::Float64=0.0, inbreeding_dam::Float64=0.0) -> Float64

估计孟德尔采样方差。

# 公式
σ²_ms = 0.5 * (1 - (F_s + F_d)/2) * σ²_A
"""
function estimate_mendelian_sampling_variance(
    additive_variance::Float64,
    inbreeding_sire::Float64 = 0.0,
    inbreeding_dam::Float64 = 0.0
)
    avg_F = (inbreeding_sire + inbreeding_dam) / 2
    return 0.5 * (1 - avg_F) * additive_variance
end
