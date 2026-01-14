# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          DifferentiableHybridization Tests                    ║
# ║                            完整测试套件                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

using Test
using DifferentiableHybridization
using LinearAlgebra
using Statistics
using Random

# 设置随机种子以保证可重复性
Random.seed!(42)

@testset "DifferentiableHybridization.jl" begin
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Constants Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "Constants" begin
        @test EPSILON > 0
        @test DEFAULT_CURVATURE == 1.0
        @test DEFAULT_EMBEDDING_DIM == 32
        @test 0 < RARE_VARIANT_MAF_THRESHOLD < 1
        @test 0 < SCA_WEIGHT_COMPATIBILITY <= 1
    end
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Types Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "Types" begin
        @testset "Genomic Types" begin
            # SNPGenotype
            snp = SNPGenotype(Int8(1))
            @test snp.dosage == 1
            
            # SheepIndividual
            geno = zeros(Int8, 10, 100)
            mito = MitochondrialGenome(haplogroup="A", sequence="ATCG")
            individual = SheepIndividual(
                id="SHEEP001",
                breed="Bayannur",
                sex=:female,
                genotype_matrix=geno,
                mitogenome=mito
            )
            @test individual.id == "SHEEP001"
            @test individual.breed == "Bayannur"
        end
        
        @testset "Hyperbolic Types" begin
            x = [0.3, 0.4]
            point = PoincarePoint(x, 1.0)
            @test length(point.x) == 2
            @test point.curvature == 1.0
            
            ball = PoincareBall(32, 1.0)
            @test ball.dim == 32
        end
        
        @testset "Model Types" begin
            config = DualTowerConfig(
                sire_input_dim=1000,
                dam_input_dim=1000,
                mito_input_dim=50
            )
            @test config.sire_input_dim == 1000
            @test config.embedding_dim > 0
        end
    end
    
    # ═══════════════════════════════════════════════════════════════════════════
    # HyperbolicEmbedding Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "HyperbolicEmbedding" begin
        @testset "Poincare Ball Operations" begin
            x = [0.3, 0.0]
            y = [0.0, 0.3]
            c = 1.0
            
            # Mobius addition
            z = mobius_add(x, y; c=c)
            @test norm(z) < 1.0  # Should stay in ball
            
            # Mobius scalar multiplication
            scaled = mobius_scalar_mult(0.5, x; c=c)
            @test norm(scaled) < norm(x)
            
            # Exponential and logarithmic maps
            v = [0.1, 0.1]
            exp_result = exp_map(x, v; c=c)
            @test norm(exp_result) < 1.0
            
            log_result = log_map(x, exp_result; c=c)
            @test isapprox(norm(log_result), norm(v), atol=0.1)
        end
        
        @testset "Hyperbolic Metrics" begin
            x = [0.3, 0.0]
            y = [0.0, 0.3]
            
            # Distance should be positive and symmetric
            d1 = poincare_distance(x, y)
            d2 = poincare_distance(y, x)
            @test d1 > 0
            @test isapprox(d1, d2)
            
            # Distance matrix
            X = rand(10, 2) .* 0.5
            D = poincare_distance_matrix(X)
            @test size(D) == (10, 10)
            @test all(diag(D) .≈ 0)  # Diagonal should be zero
            @test issymmetric(D)
        end
        
        @testset "Network Embedding" begin
            data = rand(20, 50)
            embeddings = embed_to_poincare_ball(data; dim=8, n_epochs=10, verbose=false)
            @test size(embeddings) == (20, 8)
            @test all(norm.(eachrow(embeddings)) .< 1.0)  # All points in ball
        end
        
        @testset "Compatibility Distance" begin
            weights = CompatibilityWeights(α=0.3, β=0.4, γ=0.3)
            @test weights.α + weights.β + weights.γ ≈ 1.0
            
            sire_geno = rand(Int8.(0:2), 100)
            dam_geno = rand(Int8.(0:2), 100)
            d = genetic_distance(sire_geno, dam_geno)
            @test 0 <= d <= 1
        end
    end
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EpistasisAnalysis Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "EpistasisAnalysis" begin
        @testset "Dual Tower Network" begin
            config = DualTowerConfig(
                sire_input_dim=100,
                dam_input_dim=100,
                mito_input_dim=20
            )
            network = build_dual_tower_network(config)
            @test network !== nothing
            
            sire = rand(100)
            dam = rand(100)
            mito = rand(20)
            output = forward_pass(network, sire, dam, mito; training=false)
            @test length(output) == config.output_dim
        end
        
        @testset "Hessian Analysis" begin
            f(x) = sum(x.^2) + x[1] * x[2]
            x = [1.0, 2.0]
            H = compute_hessian_matrix(f, x)
            @test size(H) == (2, 2)
            @test H[1, 2] ≈ H[2, 1]  # Symmetric
            @test H[1, 1] ≈ 2.0 atol=0.1
            @test H[1, 2] ≈ 1.0 atol=0.1
        end
        
        @testset "Rare Variant Detection" begin
            geno = zeros(Int8, 100, 50)
            # Add some rare variants
            geno[1:3, 1] .= 2
            geno[1:2, 2] .= 1
            
            markers = ["M$i" for i in 1:50]
            rare = detect_rare_variants(geno, markers; maf_threshold=0.05)
            @test length(rare) >= 0
        end
    end
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PrecisionMating Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "PrecisionMating" begin
        @testset "Virtual Cross Engine" begin
            sire = Int8.([0, 1, 2, 0, 1])
            dam = Int8.([2, 1, 0, 1, 2])
            mito = rand(10)
            
            offspring = create_virtual_offspring(sire, dam, mito)
            @test length(offspring.nuclear_geno) == 5
            @test all(offspring.nuclear_geno .>= 0)
            @test all(offspring.nuclear_geno .<= 2)
            @test offspring.mito_geno == mito
        end
        
        @testset "Growth Prediction" begin
            # Classical growth curve
            t = 100.0
            w = gompertz_growth(t, 80.0, 2.5, 0.01)
            @test w > 0
            @test w < 80.0  # Less than asymptote at t=100
            
            # Neural ODE model
            config = NeuralODEConfig(genotype_dim=50, state_dim=8)
            model = build_growth_ode(config)
            geno = rand(50)
            curve = predict_growth_curve(model, geno; n_points=10)
            @test length(curve.weights) == 10
            @test all(curve.weights .>= 0)
        end
        
        @testset "Resilience Predictor" begin
            env_optimal = EnvironmentProfile(type=ENV_OPTIMAL)
            env_cold = EnvironmentProfile(type=ENV_COLD_STRESS, intensity=0.5)
            
            @test env_optimal.intensity == 0.0
            @test env_cold.intensity == 0.5
            
            rn = ReactionNorm(intercept=50.0, slope=-5.0)
            pred, _ = predict_phenotype_in_environment(rn, 0.5)
            @test pred == 50.0 - 5.0 * 0.5
        end
        
        @testset "Specific Combining Ability" begin
            phenotypes = rand(5, 10) .* 50 .+ 30
            ca = diallel_analysis(phenotypes)
            
            @test length(ca.gca_sires) == 5
            @test length(ca.gca_dams) == 10
            @test size(ca.sca_matrix) == (5, 10)
            @test ca.grand_mean > 0
        end
        
        @testset "Mating Recommendation" begin
            optimizer = MatingOptimizer()
            @test optimizer.max_inbreeding == 0.0625
            @test sum(optimizer.weights) ≈ 1.0
        end
    end
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Utils Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "Utils" begin
        @testset "Numerical Stability" begin
            # Log sum exp
            a, b = 100.0, 101.0
            result = log_sum_exp(a, b)
            @test isfinite(result)
            @test result > max(a, b)
            
            # Safe operations
            @test safe_log(0.0) == log(EPSILON)
            @test isfinite(safe_exp(1000.0))
            @test safe_divide(1.0, 0.0) == 1.0 / EPSILON
            
            # Clamp to ball
            x = [0.8, 0.8]
            clamp_to_ball!(x)
            @test norm(x) < 1.0
        end
        
        @testset "Validation" begin
            G_valid = Int8.([0, 1, 2, 0, 1])
            @test validate_genotype_vector(G_valid)
            
            G_invalid = Int8.([0, 3, 2])
            @test_throws ValidationError validate_genotype_vector(G_invalid)
        end
    end
    
    # ═══════════════════════════════════════════════════════════════════════════
    # Integration Tests
    # ═══════════════════════════════════════════════════════════════════════════
    @testset "Integration" begin
        @testset "Mini Pipeline" begin
            n_sires, n_dams = 5, 10
            n_markers, n_mito_features = 100, 20
            
            sires_geno = rand(n_sires, n_markers)
            dams_geno = rand(n_dams, n_markers)
            dams_mito = rand(n_dams, n_mito_features)
            
            # Embedding
            sire_emb = embed_to_poincare_ball(sires_geno; dim=8, n_epochs=5, verbose=false)
            dam_emb = embed_to_poincare_ball(dams_geno; dim=8, n_epochs=5, verbose=false)
            
            @test size(sire_emb) == (n_sires, 8)
            @test size(dam_emb) == (n_dams, 8)
            
            # Distance matrix
            D = poincare_distance_matrix(sire_emb, dam_emb)
            @test size(D) == (n_sires, n_dams)
            @test all(D .>= 0)
        end
    end
    
end

println("\n✅ All tests passed!")
