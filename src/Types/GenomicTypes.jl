# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           GenomicTypes.jl                                     ║
# ║                        基因组数据类型定义                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
基因组数据类型模块

定义用于表示遗传信息的核心数据结构，包括：
- 等位基因 (Allele)
- 基因型 (Genotype)
- 单倍型 (Haplotype)
- 基因组 (Genome)
- 个体 (Individual)
- 群体 (Population)

所有类型设计遵循量化遗传学标准术语。
"""

using LinearAlgebra
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 抽象类型层次 (Abstract Type Hierarchy)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    AbstractAllele

等位基因抽象基类型。
等位基因是基因的不同变体形式。
"""
abstract type AbstractAllele end

"""
    AbstractGenotype

基因型抽象基类型。
基因型表示特定位点上的等位基因组合。
"""
abstract type AbstractGenotype end

"""
    AbstractHaplotype

单倍型抽象基类型。
单倍型是一组位于同一染色体上的等位基因。
"""
abstract type AbstractHaplotype end

"""
    AbstractGenome

基因组抽象基类型。
完整的遗传物质集合。
"""
abstract type AbstractGenome end

"""
    AbstractIndividual

个体抽象基类型。
代表一个生物个体及其遗传和表型信息。
"""
abstract type AbstractIndividual end

"""
    AbstractPopulation

群体抽象基类型。
代表一组个体的集合。
"""
abstract type AbstractPopulation end

# ═══════════════════════════════════════════════════════════════════════════════
# 等位基因类型 (Allele Types)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    Allele{T}

通用等位基因类型。

# 类型参数
- `T`: 等位基因标识符类型（通常为 `Int`、`Char` 或 `String`）

# 字段
- `id::T`: 等位基因唯一标识符

# 示例
```julia
# 数值编码的等位基因
a1 = Allele(0)  # 参考等位基因
a2 = Allele(1)  # 替代等位基因

# 碱基编码的等位基因
ref = Allele('A')
alt = Allele('G')
```
"""
struct Allele{T} <: AbstractAllele
    id::T
    
    function Allele(id::T) where T
        new{T}(id)
    end
end

# 等位基因比较
Base.:(==)(a1::Allele{T}, a2::Allele{T}) where T = a1.id == a2.id
Base.hash(a::Allele, h::UInt) = hash(a.id, h)
Base.show(io::IO, a::Allele) = print(io, "Allele($(a.id))")

# ═══════════════════════════════════════════════════════════════════════════════
# 基因型类型 (Genotype Types)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    BiAllelicGenotype{T}

双等位基因位点的基因型。

# 类型参数
- `T`: 等位基因标识符类型

# 字段
- `allele1::Allele{T}`: 第一个等位基因（通常来自母本）
- `allele2::Allele{T}`: 第二个等位基因（通常来自父本）

# 示例
```julia
# 纯合子
homo_ref = BiAllelicGenotype(Allele(0), Allele(0))  # 0/0
homo_alt = BiAllelicGenotype(Allele(1), Allele(1))  # 1/1

# 杂合子
het = BiAllelicGenotype(Allele(0), Allele(1))  # 0/1
```
"""
struct BiAllelicGenotype{T} <: AbstractGenotype
    allele1::Allele{T}
    allele2::Allele{T}
    
    function BiAllelicGenotype(a1::Allele{T}, a2::Allele{T}) where T
        new{T}(a1, a2)
    end
    
    # 便捷构造函数
    function BiAllelicGenotype(id1::T, id2::T) where T
        new{T}(Allele(id1), Allele(id2))
    end
end

"""
    is_homozygous(g::BiAllelicGenotype) -> Bool

判断基因型是否为纯合子。

# 参数
- `g::BiAllelicGenotype`: 待检测的基因型

# 返回值
- `Bool`: 如果两个等位基因相同返回 `true`

# 数学定义
纯合子：A₁A₁ 或 A₂A₂
"""
is_homozygous(g::BiAllelicGenotype) = g.allele1 == g.allele2

"""
    is_heterozygous(g::BiAllelicGenotype) -> Bool

判断基因型是否为杂合子。

# 参数
- `g::BiAllelicGenotype`: 待检测的基因型

# 返回值
- `Bool`: 如果两个等位基因不同返回 `true`

# 数学定义
杂合子：A₁A₂
"""
is_heterozygous(g::BiAllelicGenotype) = !is_homozygous(g)

"""
    genotype_to_dosage(g::BiAllelicGenotype{T}, ref::T) -> Int

将基因型转换为等位基因剂量（0、1、2）。

# 参数
- `g::BiAllelicGenotype{T}`: 基因型
- `ref::T`: 参考等位基因的标识符

# 返回值
- `Int`: 替代等位基因的数量（0-2）

# 数学定义
剂量 = (A₁ ≠ ref) + (A₂ ≠ ref)

# 示例
```julia
g = BiAllelicGenotype(0, 1)
dosage = genotype_to_dosage(g, 0)  # 返回 1
```
"""
function genotype_to_dosage(g::BiAllelicGenotype{T}, ref::T) where T
    count = 0
    g.allele1.id != ref && (count += 1)
    g.allele2.id != ref && (count += 1)
    return count
end

# 整数基因型的快速剂量计算
function genotype_to_dosage(g::BiAllelicGenotype{Int})
    return g.allele1.id + g.allele2.id
end

"""
    SNPGenotype

单核苷酸多态性（SNP）专用基因型，使用整数编码。
这是性能优化版本，适用于大规模基因组数据处理。

# 字段
- `dosage::Int8`: 替代等位基因剂量（0、1、2），-1 表示缺失

# 示例
```julia
snp = SNPGenotype(1)  # 杂合子
```
"""
struct SNPGenotype <: AbstractGenotype
    dosage::Int8
    
    function SNPGenotype(dosage::Integer)
        @assert dosage ∈ (-1, 0, 1, 2) "剂量必须为 -1（缺失）、0、1 或 2"
        new(Int8(dosage))
    end
end

is_missing(g::SNPGenotype) = g.dosage == -1
is_homozygous(g::SNPGenotype) = g.dosage ∈ (0, 2)
is_heterozygous(g::SNPGenotype) = g.dosage == 1
genotype_to_dosage(g::SNPGenotype) = Int(g.dosage)

"""
    MultiAllelicGenotype{T}

多等位基因位点的基因型。

# 类型参数
- `T`: 等位基因标识符类型

# 字段
- `alleles::Tuple{Allele{T}, Allele{T}}`: 两个等位基因的元组
"""
struct MultiAllelicGenotype{T} <: AbstractGenotype
    alleles::Tuple{Allele{T}, Allele{T}}
    
    function MultiAllelicGenotype(a1::Allele{T}, a2::Allele{T}) where T
        new{T}((a1, a2))
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 单倍型类型 (Haplotype Types)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    Haplotype{T}

单倍型：位于同一染色体上的等位基因序列。

# 类型参数
- `T`: 等位基因标识符类型

# 字段
- `alleles::Vector{Allele{T}}`: 等位基因序列
- `marker_names::Vector{String}`: 标记名称（可选）
- `chromosome::String`: 染色体标识

# 示例
```julia
hap = Haplotype(
    [Allele(0), Allele(1), Allele(0), Allele(1)],
    ["rs123", "rs456", "rs789", "rs012"],
    "Chr1"
)
```
"""
struct Haplotype{T} <: AbstractHaplotype
    alleles::Vector{Allele{T}}
    marker_names::Vector{String}
    chromosome::String
    
    function Haplotype(
        alleles::Vector{Allele{T}},
        marker_names::Vector{String} = String[],
        chromosome::String = ""
    ) where T
        if !isempty(marker_names)
            @assert length(alleles) == length(marker_names) "等位基因数量必须等于标记名称数量"
        end
        new{T}(alleles, marker_names, chromosome)
    end
end

Base.length(h::Haplotype) = length(h.alleles)
Base.getindex(h::Haplotype, i::Int) = h.alleles[i]

# ═══════════════════════════════════════════════════════════════════════════════
# 基因组类型 (Genome Types)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DiploidGenome{T}

二倍体基因组：包含来自父母双方的完整染色体组。

# 类型参数
- `T`: 等位基因标识符类型

# 字段
- `maternal::Vector{Haplotype{T}}`: 母源单倍型（每条染色体一个）
- `paternal::Vector{Haplotype{T}}`: 父源单倍型（每条染色体一个）
- `chromosomes::Vector{String}`: 染色体名称列表
"""
struct DiploidGenome{T} <: AbstractGenome
    maternal::Vector{Haplotype{T}}
    paternal::Vector{Haplotype{T}}
    chromosomes::Vector{String}
    
    function DiploidGenome(
        maternal::Vector{Haplotype{T}},
        paternal::Vector{Haplotype{T}},
        chromosomes::Vector{String} = String[]
    ) where T
        @assert length(maternal) == length(paternal) "母源和父源染色体数量必须相等"
        new{T}(maternal, paternal, chromosomes)
    end
end

n_chromosomes(g::DiploidGenome) = length(g.maternal)

"""
    MitochondrialGenome

线粒体基因组：母系遗传的环状基因组。

# 字段
- `sequence::Vector{Char}`: 序列（A、T、G、C）
- `haplogroup::String`: 线粒体单倍群分类
- `variant_positions::Vector{Int}`: 变异位点位置
- `variant_alleles::Vector{Char}`: 变异等位基因
- `features::Dict{String, Any}`: 额外特征（编码线粒体功能信息）

# 线粒体在本研究中的重要性
线粒体基因组编码氧化磷酸化（OXPHOS）复合体的关键亚基，
与核基因组存在协同互作，影响能量代谢效率。

# 示例
```julia
mito = MitochondrialGenome(
    haplogroup = "B1",
    variant_positions = [73, 263, 315],
    variant_alleles = ['G', 'G', 'C']
)
```
"""
struct MitochondrialGenome <: AbstractGenome
    sequence::Vector{Char}
    haplogroup::String
    variant_positions::Vector{Int}
    variant_alleles::Vector{Char}
    features::Dict{String, Any}
    
    function MitochondrialGenome(;
        sequence::Vector{Char} = Char[],
        haplogroup::String = "",
        variant_positions::Vector{Int} = Int[],
        variant_alleles::Vector{Char} = Char[],
        features::Dict{String, Any} = Dict{String, Any}()
    )
        if !isempty(variant_positions)
            @assert length(variant_positions) == length(variant_alleles) "变异位点数量必须等于变异等位基因数量"
        end
        new(sequence, haplogroup, variant_positions, variant_alleles, features)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 个体类型 (Individual Types)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    Individual{G<:AbstractGenome}

通用个体类型。

# 类型参数
- `G`: 基因组类型

# 字段
- `id::String`: 个体唯一标识符
- `sire::Union{String, Nothing}`: 父本ID（如已知）
- `dam::Union{String, Nothing}`: 母本ID（如已知）
- `sex::Symbol`: 性别（:male, :female, :unknown）
- `genome::G`: 基因组数据
- `phenotypes::Dict{String, Float64}`: 表型值字典
- `metadata::Dict{Symbol, Any}`: 其他元数据
"""
struct Individual{G<:AbstractGenome} <: AbstractIndividual
    id::String
    sire::Union{String, Nothing}
    dam::Union{String, Nothing}
    sex::Symbol
    genome::G
    phenotypes::Dict{String, Float64}
    metadata::Dict{Symbol, Any}
    
    function Individual(
        id::String,
        genome::G;
        sire::Union{String, Nothing} = nothing,
        dam::Union{String, Nothing} = nothing,
        sex::Symbol = :unknown,
        phenotypes::Dict{String, Float64} = Dict{String, Float64}(),
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}()
    ) where G<:AbstractGenome
        @assert sex ∈ (:male, :female, :unknown) "性别必须为 :male, :female 或 :unknown"
        new{G}(id, sire, dam, sex, genome, phenotypes, metadata)
    end
end

"""
    SheepIndividual

肉羊个体专用类型，包含肉羊育种所需的特定信息。

# 字段
- `id::String`: 个体唯一标识符
- `breed::String`: 品种名称
- `genotype_matrix::Matrix{Int8}`: 基因型矩阵（0/1/2编码）
- `mitogenome::MitochondrialGenome`: 线粒体基因组
- `marker_names::Vector{String}`: 标记名称
- `sire::Union{String, Nothing}`: 父本ID
- `dam::Union{String, Nothing}`: 母本ID
- `sex::Symbol`: 性别
- `birth_date::Union{String, Nothing}`: 出生日期
- `phenotypes::Dict{String, Float64}`: 表型值（体重、日增重等）
- `ebv::Dict{String, Float64}`: 估计育种值

# 示例
```julia
sheep = SheepIndividual(
    id = "S001",
    breed = "巴彦淖尔肉羊",
    genotype_matrix = rand(0:2, 1, 50000),
    sex = :female,
    phenotypes = Dict("体重" => 45.5, "日增重" => 0.28)
)
```
"""
mutable struct SheepIndividual <: AbstractIndividual
    id::String
    breed::String
    genotype_matrix::Matrix{Int8}
    mitogenome::MitochondrialGenome
    marker_names::Vector{String}
    sire::Union{String, Nothing}
    dam::Union{String, Nothing}
    sex::Symbol
    birth_date::Union{String, Nothing}
    phenotypes::Dict{String, Float64}
    ebv::Dict{String, Float64}  # 估计育种值
    
    function SheepIndividual(;
        id::String,
        breed::String = "",
        genotype_matrix::Matrix{Int8} = Matrix{Int8}(undef, 0, 0),
        mitogenome::MitochondrialGenome = MitochondrialGenome(),
        marker_names::Vector{String} = String[],
        sire::Union{String, Nothing} = nothing,
        dam::Union{String, Nothing} = nothing,
        sex::Symbol = :unknown,
        birth_date::Union{String, Nothing} = nothing,
        phenotypes::Dict{String, Float64} = Dict{String, Float64}(),
        ebv::Dict{String, Float64} = Dict{String, Float64}()
    )
        @assert sex ∈ (:male, :female, :unknown) "性别必须为 :male, :female 或 :unknown"
        new(id, breed, genotype_matrix, mitogenome, marker_names,
            sire, dam, sex, birth_date, phenotypes, ebv)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 群体类型 (Population Types)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    Population{I<:AbstractIndividual}

通用群体类型。

# 类型参数
- `I`: 个体类型

# 字段
- `name::String`: 群体名称
- `individuals::Vector{I}`: 个体列表
- `metadata::Dict{Symbol, Any}`: 群体元数据
"""
struct Population{I<:AbstractIndividual} <: AbstractPopulation
    name::String
    individuals::Vector{I}
    metadata::Dict{Symbol, Any}
    
    function Population(
        name::String,
        individuals::Vector{I};
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}()
    ) where I<:AbstractIndividual
        new{I}(name, individuals, metadata)
    end
end

n_individuals(pop::Population) = length(pop.individuals)
Base.getindex(pop::Population, i::Int) = pop.individuals[i]
Base.iterate(pop::Population) = iterate(pop.individuals)
Base.iterate(pop::Population, state) = iterate(pop.individuals, state)
Base.length(pop::Population) = length(pop.individuals)

"""
    SheepPopulation

肉羊群体专用类型，优化用于大规模基因组数据处理。

# 字段
- `name::String`: 群体名称（如"巴彦淖尔本地肉羊"、"杜泊羊"）
- `individual_ids::Vector{String}`: 个体ID列表
- `breeds::Vector{String}`: 品种列表
- `genotype_matrix::Matrix{Int8}`: 基因型矩阵 (n_individuals × n_markers)
- `mitogenome_features::Matrix{Float64}`: 线粒体基因组特征矩阵
- `marker_names::Vector{String}`: 标记名称
- `marker_chromosomes::Vector{String}`: 标记所在染色体
- `marker_positions::Vector{Int}`: 标记物理位置
- `phenotypes::Dict{String, Vector{Float64}}`: 表型数据字典
- `role::Symbol`: 群体角色（:sire 父本群, :dam 母本群, :mixed 混合群）
- `metadata::Dict{Symbol, Any}`: 其他元数据

# 示例
```julia
# 创建母本群体
dam_population = SheepPopulation(
    name = "巴彦淖尔本地肉羊母本群",
    individual_ids = ["D001", "D002", ...],
    genotype_matrix = genotypes,
    role = :dam
)
```
"""
mutable struct SheepPopulation <: AbstractPopulation
    name::String
    individual_ids::Vector{String}
    breeds::Vector{String}
    genotype_matrix::Matrix{Int8}
    mitogenome_features::Matrix{Float64}
    marker_names::Vector{String}
    marker_chromosomes::Vector{String}
    marker_positions::Vector{Int}
    phenotypes::Dict{String, Vector{Float64}}
    role::Symbol
    metadata::Dict{Symbol, Any}
    
    function SheepPopulation(;
        name::String,
        individual_ids::Vector{String},
        breeds::Vector{String} = String[],
        genotype_matrix::Matrix{Int8} = Matrix{Int8}(undef, 0, 0),
        mitogenome_features::Matrix{Float64} = Matrix{Float64}(undef, 0, 0),
        marker_names::Vector{String} = String[],
        marker_chromosomes::Vector{String} = String[],
        marker_positions::Vector{Int} = Int[],
        phenotypes::Dict{String, Vector{Float64}} = Dict{String, Vector{Float64}}(),
        role::Symbol = :mixed,
        metadata::Dict{Symbol, Any} = Dict{Symbol, Any}()
    )
        @assert role ∈ (:sire, :dam, :mixed) "角色必须为 :sire, :dam 或 :mixed"
        n_ind = length(individual_ids)
        if !isempty(genotype_matrix)
            @assert size(genotype_matrix, 1) == n_ind "基因型矩阵行数必须等于个体数量"
        end
        new(name, individual_ids, breeds, genotype_matrix, mitogenome_features,
            marker_names, marker_chromosomes, marker_positions, phenotypes, role, metadata)
    end
end

# SheepPopulation 便捷方法
n_individuals(pop::SheepPopulation) = length(pop.individual_ids)
n_markers(pop::SheepPopulation) = size(pop.genotype_matrix, 2)
get_genotype_matrix(pop::SheepPopulation) = pop.genotype_matrix

"""
    minor_allele_frequency(pop::SheepPopulation, marker_idx::Int) -> Float64

计算指定标记的次等位基因频率（MAF）。

# 参数
- `pop::SheepPopulation`: 群体
- `marker_idx::Int`: 标记索引

# 返回值
- `Float64`: MAF值，范围 [0, 0.5]

# 数学定义
MAF = min(p, 1-p)
其中 p = (2×n₂₂ + n₁₂) / (2×n_total)
n₂₂: 替代等位基因纯合子数量
n₁₂: 杂合子数量
"""
function minor_allele_frequency(pop::SheepPopulation, marker_idx::Int)
    geno = @view pop.genotype_matrix[:, marker_idx]
    # 过滤缺失值
    valid_geno = filter(x -> x >= 0, geno)
    if isempty(valid_geno)
        return 0.0
    end
    # 计算替代等位基因频率
    p_alt = sum(valid_geno) / (2 * length(valid_geno))
    # 返回次等位基因频率
    return min(p_alt, 1.0 - p_alt)
end

"""
    minor_allele_frequency(pop::SheepPopulation) -> Vector{Float64}

计算所有标记的次等位基因频率。
"""
function minor_allele_frequency(pop::SheepPopulation)
    n_m = n_markers(pop)
    mafs = zeros(Float64, n_m)
    @inbounds for j in 1:n_m
        mafs[j] = minor_allele_frequency(pop, j)
    end
    return mafs
end
