# API 参考

完整的 API 文档。

## Constants

```@docs
EPSILON
DEFAULT_CURVATURE
DEFAULT_EMBEDDING_DIM
RARE_VARIANT_MAF_THRESHOLD
```

## Types

### 基因组类型

```@docs
SNPGenotype
Genotype
Genome
SheepIndividual
SheepPopulation
MitochondrialGenome
```

### 双曲几何类型

```@docs
PoincarePoint
PoincareBall
TangentVector
GeodesicPath
HyperbolicEmbedding
```

### 模型类型

```@docs
DualTowerConfig
NeuralODEConfig
TrainingConfig
```

### 结果类型

```@docs
EmbeddingResult
CompatibilityResult
HessianAnalysisResult
EpistasisResult
GrowthCurve
ResilienceScore
SCAScore
MatingRecommendation
PipelineResult
```

## HyperbolicEmbedding

```@docs
mobius_add
mobius_scalar_mult
exp_map
log_map
parallel_transport
poincare_distance
poincare_distance_matrix
hyperbolic_centroid
geodesic_interpolation
embed_to_poincare_ball
embed_network_to_poincare_ball
compute_compatibility_matrix
find_optimal_pairs
```

## EpistasisAnalysis

```@docs
build_dual_tower_network
forward_pass
predict_phenotype
train_model!
compute_hessian_matrix
compute_interaction_hessian
sparse_hessian
hessian_eigenanalysis
identify_significant_interactions
analyze_nuclear_mito_epistasis
predict_atp_efficiency
detect_rare_variants
classify_breed_specific_variants
assess_trojan_horse_effect
detect_epistasis_genome_wide
screen_pairwise_interactions
```

## PrecisionMating

```@docs
create_virtual_offspring
simulate_mating
exhaustive_cross_simulation
mendel_segregation
predict_growth_curve
build_growth_ode
gompertz_growth
logistic_growth
predict_resilience
estimate_reaction_norm
simulate_environmental_stress
calculate_sca
calculate_gca
diallel_analysis
predict_hybrid_performance
recommend_sire
generate_recommendations
optimize_population_mating
generate_mating_report
```

## Utils

```@docs
log_sum_exp
safe_log
safe_exp
safe_divide
clamp_to_ball!
validate_genotype_vector
load_vcf
load_plink
save_results
```
