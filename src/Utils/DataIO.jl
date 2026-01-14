# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              DataIO.jl                                        ║
# ║                          数据输入输出工具                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
数据输入输出模块

提供多种基因组数据格式的读写功能：
- VCF/BCF 变异数据
- PLINK (BED/BIM/FAM) 格式
- CSV/TSV 表型数据
- FASTA 序列数据
- JSON 结果导出

所有函数设计考虑大规模数据的内存效率。
"""

using CSV
using DataFrames
using JSON3

# ═══════════════════════════════════════════════════════════════════════════════
# VCF 文件处理
# ═══════════════════════════════════════════════════════════════════════════════

"""
    load_vcf(filepath::String; 
        samples::Union{Vector{String}, Nothing}=nothing,
        region::Union{String, Nothing}=nothing,
        maf_filter::Float64=0.0) -> Tuple{Matrix{Int8}, Vector{String}, Vector{String}}

加载 VCF 文件并解析为基因型矩阵。

# 参数
- `filepath`: VCF 文件路径
- `samples`: 要加载的样本ID列表（默认全部）
- `region`: 基因组区域过滤（如 "chr1:1000000-2000000"）
- `maf_filter`: MAF 过滤阈值

# 返回值
- `genotypes::Matrix{Int8}`: 基因型矩阵 (n_samples × n_variants)
- `sample_ids::Vector{String}`: 样本ID
- `variant_ids::Vector{String}`: 变异ID

# 基因型编码
- 0: 纯合参考 (0/0)
- 1: 杂合 (0/1, 1/0)
- 2: 纯合替代 (1/1)
- -1: 缺失 (./.)

# 示例
```julia
geno, samples, variants = load_vcf("sheep_genotypes.vcf.gz"; maf_filter=0.01)
```
"""
function load_vcf(
    filepath::String;
    samples::Union{Vector{String}, Nothing} = nothing,
    region::Union{String, Nothing} = nothing,
    maf_filter::Float64 = 0.0
)
    # 检查文件存在
    if !isfile(filepath)
        error("VCF 文件不存在: $filepath")
    end
    
    # 打开文件（支持 gzip）
    io = endswith(filepath, ".gz") ? 
        open(`gzip -dc $filepath`) : 
        open(filepath, "r")
    
    sample_ids = String[]
    variant_ids = String[]
    genotypes_list = Vector{Int8}[]
    
    try
        for line in eachline(io)
            if startswith(line, "##")
                continue  # 跳过元信息行
            elseif startswith(line, "#CHROM")
                # 解析样本ID
                fields = split(line, '\t')
                sample_ids = String.(fields[10:end])
                
                # 应用样本过滤
                if samples !== nothing
                    sample_indices = findall(s -> s ∈ samples, sample_ids)
                    sample_ids = sample_ids[sample_indices]
                end
            else
                # 解析数据行
                fields = split(line, '\t')
                chrom = fields[1]
                pos = fields[2]
                id = fields[3] == "." ? "$(chrom):$(pos)" : fields[3]
                
                # 区域过滤
                if region !== nothing
                    if !_in_region(chrom, parse(Int, pos), region)
                        continue
                    end
                end
                
                # 解析基因型
                geno_fields = fields[10:end]
                geno_vec = Int8[]
                
                for gf in geno_fields
                    gt = split(gf, ':')[1]  # 只取 GT 字段
                    push!(geno_vec, _parse_genotype(gt))
                end
                
                # MAF 过滤
                valid_geno = filter(x -> x >= 0, geno_vec)
                if !isempty(valid_geno)
                    af = sum(valid_geno) / (2 * length(valid_geno))
                    maf = min(af, 1.0 - af)
                    if maf < maf_filter
                        continue
                    end
                end
                
                push!(variant_ids, id)
                push!(genotypes_list, geno_vec)
            end
        end
    finally
        close(io)
    end
    
    # 转换为矩阵
    n_samples = length(sample_ids)
    n_variants = length(variant_ids)
    
    if n_variants == 0
        @warn "未加载任何变异位点"
        return Matrix{Int8}(undef, n_samples, 0), sample_ids, String[]
    end
    
    genotypes = Matrix{Int8}(undef, n_samples, n_variants)
    for (j, geno_vec) in enumerate(genotypes_list)
        genotypes[:, j] = geno_vec[1:n_samples]
    end
    
    return genotypes, sample_ids, variant_ids
end

"""
解析单个基因型字段为整数编码。
"""
function _parse_genotype(gt::AbstractString)::Int8
    if gt == "./." || gt == ".|." || gt == "."
        return Int8(-1)  # 缺失
    end
    
    alleles = split(replace(gt, "|" => "/"), '/')
    if length(alleles) != 2
        return Int8(-1)
    end
    
    try
        a1 = parse(Int, alleles[1])
        a2 = parse(Int, alleles[2])
        # 对于双等位基因位点，0+0=0, 0+1=1, 1+1=2
        return Int8(min(a1, 1) + min(a2, 1))
    catch
        return Int8(-1)
    end
end

"""
检查位置是否在指定区域内。
"""
function _in_region(chrom::AbstractString, pos::Int, region::String)::Bool
    # 解析区域字符串 "chr1:1000000-2000000"
    m = match(r"^(.+):(\d+)-(\d+)$", region)
    if m === nothing
        return true
    end
    
    r_chrom = m.captures[1]
    r_start = parse(Int, m.captures[2])
    r_end = parse(Int, m.captures[3])
    
    return chrom == r_chrom && r_start <= pos <= r_end
end

# ═══════════════════════════════════════════════════════════════════════════════
# PLINK 格式处理
# ═══════════════════════════════════════════════════════════════════════════════

"""
    load_plink(prefix::String) -> Tuple{Matrix{Int8}, Vector{String}, DataFrame}

加载 PLINK 格式文件 (.bed, .bim, .fam)。

# 参数
- `prefix`: 文件前缀（如 "data" 对应 data.bed, data.bim, data.fam）

# 返回值
- `genotypes::Matrix{Int8}`: 基因型矩阵
- `sample_ids::Vector{String}`: 样本ID（从 .fam 文件）
- `variants_df::DataFrame`: 变异信息（从 .bim 文件）
"""
function load_plink(prefix::String)
    bed_file = "$(prefix).bed"
    bim_file = "$(prefix).bim"
    fam_file = "$(prefix).fam"
    
    for f in [bed_file, bim_file, fam_file]
        if !isfile(f)
            error("PLINK 文件不存在: $f")
        end
    end
    
    # 读取 FAM 文件
    fam_df = CSV.read(fam_file, DataFrame; 
        header=["FID", "IID", "PID", "MID", "Sex", "Pheno"],
        delim=' ',
        ignorerepeated=true
    )
    sample_ids = string.(fam_df.IID)
    n_samples = length(sample_ids)
    
    # 读取 BIM 文件
    bim_df = CSV.read(bim_file, DataFrame;
        header=["CHR", "SNP", "CM", "BP", "A1", "A2"],
        delim='\t'
    )
    n_variants = nrow(bim_df)
    
    # 读取 BED 文件
    genotypes = _read_bed(bed_file, n_samples, n_variants)
    
    return genotypes, sample_ids, bim_df
end

"""
读取 PLINK BED 文件的二进制基因型数据。
"""
function _read_bed(bed_file::String, n_samples::Int, n_variants::Int)::Matrix{Int8}
    genotypes = Matrix{Int8}(undef, n_samples, n_variants)
    
    open(bed_file, "r") do io
        # 检查魔术数字
        magic = read(io, 3)
        if magic != UInt8[0x6C, 0x1B, 0x01]
            error("无效的 BED 文件格式")
        end
        
        # 每个 SNP 的字节数（每个样本 2 bits，向上取整到字节）
        bytes_per_snp = div(n_samples + 3, 4)
        
        # PLINK 编码映射：00 -> hom_ref, 01 -> missing, 10 -> het, 11 -> hom_alt
        decode = Int8[0, -1, 1, 2]  # 索引从1开始
        
        for j in 1:n_variants
            bytes = read(io, bytes_per_snp)
            idx = 1
            for byte in bytes
                for k in 0:3
                    if idx > n_samples
                        break
                    end
                    geno_code = (byte >> (2 * k)) & 0x03
                    genotypes[idx, j] = decode[geno_code + 1]
                    idx += 1
                end
            end
        end
    end
    
    return genotypes
end

# ═══════════════════════════════════════════════════════════════════════════════
# 通用基因型加载
# ═══════════════════════════════════════════════════════════════════════════════

"""
    load_genotypes(filepath::String; format::Symbol=:auto, kwargs...) 
        -> Tuple{Matrix{Int8}, Vector{String}, Any}

自动检测格式并加载基因型数据。

# 参数
- `filepath`: 文件路径
- `format`: 格式 (:auto, :vcf, :plink, :csv)

# 返回值
根据格式返回相应的数据结构。
"""
function load_genotypes(filepath::String; format::Symbol = :auto, kwargs...)
    if format == :auto
        if endswith(filepath, ".vcf") || endswith(filepath, ".vcf.gz")
            format = :vcf
        elseif endswith(filepath, ".bed")
            format = :plink
        elseif endswith(filepath, ".csv") || endswith(filepath, ".tsv")
            format = :csv
        else
            error("无法自动检测文件格式: $filepath")
        end
    end
    
    if format == :vcf
        return load_vcf(filepath; kwargs...)
    elseif format == :plink
        prefix = replace(filepath, r"\.(bed|bim|fam)$" => "")
        return load_plink(prefix)
    elseif format == :csv
        return load_genotypes_csv(filepath; kwargs...)
    else
        error("不支持的格式: $format")
    end
end

"""
    load_genotypes_csv(filepath::String; 
        id_col::Union{String, Int}=1,
        delim::Char=',') -> Tuple{Matrix{Int8}, Vector{String}}

从 CSV 文件加载基因型数据。
"""
function load_genotypes_csv(filepath::String;
    id_col::Union{String, Int} = 1,
    delim::Char = ','
)
    df = CSV.read(filepath, DataFrame; delim=delim)
    
    if id_col isa String
        sample_ids = string.(df[!, id_col])
        data_cols = setdiff(names(df), [id_col])
    else
        sample_ids = string.(df[!, id_col])
        data_cols = names(df)[setdiff(1:ncol(df), [id_col])]
    end
    
    genotypes = Int8.(Matrix(df[!, data_cols]))
    
    return genotypes, sample_ids, data_cols
end

"""
    save_genotypes(filepath::String, genotypes::Matrix{Int8}, 
        sample_ids::Vector{String}, marker_ids::Vector{String}; 
        format::Symbol=:csv)

保存基因型数据到文件。
"""
function save_genotypes(
    filepath::String,
    genotypes::Matrix{Int8},
    sample_ids::Vector{String},
    marker_ids::Vector{String};
    format::Symbol = :csv
)
    if format == :csv
        df = DataFrame(genotypes, Symbol.(marker_ids))
        insertcols!(df, 1, :SampleID => sample_ids)
        CSV.write(filepath, df)
    else
        error("不支持的保存格式: $format")
    end
    
    @info "基因型数据已保存至 $filepath"
end

# ═══════════════════════════════════════════════════════════════════════════════
# 表型数据处理
# ═══════════════════════════════════════════════════════════════════════════════

"""
    load_phenotypes(filepath::String; 
        id_col::Union{String, Int}=1,
        trait_cols::Union{Vector{String}, Vector{Int}, Nothing}=nothing,
        missing_values::Vector{String}=["NA", ".", ""]) 
        -> Dict{String, Vector{Union{Float64, Missing}}}

加载表型数据文件。

# 参数
- `filepath`: CSV/TSV 文件路径
- `id_col`: ID列索引或名称
- `trait_cols`: 表型列（默认除ID外的所有列）
- `missing_values`: 缺失值表示

# 返回值
表型字典 trait_name => values
"""
function load_phenotypes(
    filepath::String;
    id_col::Union{String, Int} = 1,
    trait_cols::Union{Vector{String}, Vector{Int}, Nothing} = nothing,
    missing_values::Vector{String} = ["NA", ".", ""]
)
    df = CSV.read(filepath, DataFrame; missingstring=missing_values)
    
    # 确定ID列
    id_name = id_col isa Int ? names(df)[id_col] : id_col
    sample_ids = string.(df[!, id_name])
    
    # 确定表型列
    if trait_cols === nothing
        trait_names = setdiff(names(df), [id_name])
    elseif trait_cols isa Vector{Int}
        trait_names = names(df)[trait_cols]
    else
        trait_names = trait_cols
    end
    
    # 构建表型字典
    phenotypes = Dict{String, Vector{Union{Float64, Missing}}}()
    
    for trait in trait_names
        values = df[!, trait]
        # 转换为 Float64
        converted = Union{Float64, Missing}[]
        for v in values
            if ismissing(v)
                push!(converted, missing)
            else
                push!(converted, Float64(v))
            end
        end
        phenotypes[string(trait)] = converted
    end
    
    return phenotypes, sample_ids
end

# ═══════════════════════════════════════════════════════════════════════════════
# 结果导出
# ═══════════════════════════════════════════════════════════════════════════════

"""
    save_results(filepath::String, result::AbstractResult; format::Symbol=:json)

保存分析结果到文件。

# 参数
- `filepath`: 输出文件路径
- `result`: 结果对象
- `format`: 格式 (:json, :csv)
"""
function save_results(filepath::String, result; format::Symbol = :json)
    if format == :json
        open(filepath, "w") do io
            JSON3.pretty(io, _result_to_dict(result))
        end
    elseif format == :csv
        df = _result_to_dataframe(result)
        CSV.write(filepath, df)
    else
        error("不支持的格式: $format")
    end
    
    @info "结果已保存至 $filepath"
end

"""
将结果对象转换为可序列化的字典。
"""
function _result_to_dict(result)
    dict = Dict{String, Any}()
    
    for field in fieldnames(typeof(result))
        value = getfield(result, field)
        if value isa Matrix
            dict[string(field)] = collect(eachrow(value))
        elseif value isa AbstractArray
            dict[string(field)] = value
        elseif value isa Dict
            dict[string(field)] = value
        else
            dict[string(field)] = value
        end
    end
    
    return dict
end

"""
将结果对象转换为 DataFrame。
"""
function _result_to_dataframe(result)
    # 根据结果类型进行特定转换
    return DataFrame()  # 占位，实际实现根据具体结果类型
end

"""
    export_recommendations(filepath::String, recommendations::Vector{MatingRecommendation};
        format::Symbol=:csv)

导出选配推荐结果。

# 参数
- `filepath`: 输出文件路径
- `recommendations`: 推荐结果列表
- `format`: 输出格式
"""
function export_recommendations(
    filepath::String,
    recommendations::Vector;
    format::Symbol = :csv
)
    rows = []
    
    for rec in recommendations
        for (rank, sire) in enumerate(rec.recommended_sires[1:min(3, length(rec.recommended_sires))])
            push!(rows, (
                dam_id = rec.dam_id,
                dam_breed = rec.dam_breed,
                rank = rank,
                sire_id = sire.sire_id,
                composite_score = round(sire.composite_score, digits=4),
                sca_value = round(sire.sca_value, digits=4),
                compatibility_score = round(sire.compatibility_score, digits=4),
                nuclear_mito_score = round(sire.nuclear_mito_score, digits=4),
                inbreeding_coefficient = round(sire.inbreeding_coefficient, digits=6),
                warnings = join(rec.warnings, "; ")
            ))
        end
    end
    
    df = DataFrame(rows)
    
    if format == :csv
        CSV.write(filepath, df)
    else
        error("不支持的格式: $format")
    end
    
    @info "选配推荐已导出至 $filepath（共 $(length(recommendations)) 只母羊）"
end
