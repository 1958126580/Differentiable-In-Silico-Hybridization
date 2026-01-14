# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                            Constants.jl                                       ║
# ║                    全局常量与配置参数定义                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

"""
    Constants

全局常量模块，定义系统范围内使用的数学常量、默认参数和配置值。

所有常量按功能分类组织：
- 数值精度常量
- 双曲几何常量
- 神经网络默认参数
- 遗传学常量
- 优化算法参数
"""
module Constants

using LinearAlgebra

export 
    # 数值精度
    EPSILON, TOLERANCE, LOG_EPSILON, MAX_ITERATIONS, CONVERGENCE_THRESHOLD,
    # 双曲几何
    DEFAULT_CURVATURE, POINCARE_BALL_RADIUS, MIN_NORM, MAX_NORM,
    HYPERBOLIC_EPSILON, CLAMP_MIN, CLAMP_MAX,
    # 神经网络
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM, DEFAULT_LEARNING_RATE,
    DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DROPOUT_RATE, WEIGHT_DECAY,
    # 遗传学
    RARE_VARIANT_MAF_THRESHOLD, INBREEDING_COEFFICIENT_THRESHOLD,
    DEFAULT_HERITABILITY, MIN_ALLELE_FREQUENCY,
    # Neural ODE
    DEFAULT_ODE_SOLVER, DEFAULT_ABSTOL, DEFAULT_RELTOL,
    # SCA计算
    SCA_WEIGHT_COMPATIBILITY, SCA_WEIGHT_EPISTASIS, SCA_WEIGHT_RESILIENCE

# ═══════════════════════════════════════════════════════════════════════════════
# 数值精度常量 (Numerical Precision Constants)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EPSILON::Float64

机器精度的安全倍数，用于数值比较和防止除零错误。
数学定义：ε = 10 × eps(Float64) ≈ 2.22 × 10⁻¹⁵
"""
const EPSILON = 10.0 * eps(Float64)

"""
    TOLERANCE::Float64

迭代算法的默认收敛容差。
用于EM算法、优化器和数值积分的终止条件判断。
"""
const TOLERANCE = 1e-8

"""
    LOG_EPSILON::Float64

对数空间计算中的最小值下界，防止log(0)错误。
数学定义：log_ε = log(10⁻³⁰⁰) ≈ -690.78
"""
const LOG_EPSILON = log(1e-300)

"""
    MAX_ITERATIONS::Int

迭代算法的最大迭代次数上限。
"""
const MAX_ITERATIONS = 10000

"""
    CONVERGENCE_THRESHOLD::Float64

收敛判定阈值，当参数变化小于此值时认为已收敛。
"""
const CONVERGENCE_THRESHOLD = 1e-10

# ═══════════════════════════════════════════════════════════════════════════════
# 双曲几何常量 (Hyperbolic Geometry Constants)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DEFAULT_CURVATURE::Float64

庞加莱球模型的默认曲率参数。
负曲率表示双曲空间，绝对值越大空间越"弯曲"。

数学背景：
- 曲率 K = -1 对应标准双曲空间 H^n
- 曲率 K < 0 的一般双曲空间可通过缩放变换到 K = -1
"""
const DEFAULT_CURVATURE = -1.0

"""
    POINCARE_BALL_RADIUS::Float64

庞加莱球的边界半径。所有嵌入点必须满足 ||x|| < r。
边界 ||x|| = r 对应双曲空间的无穷远点（理想边界）。
"""
const POINCARE_BALL_RADIUS = 1.0

"""
    MIN_NORM::Float64

庞加莱球中点的最小范数，防止数值退化。
当点过于接近原点时，距离计算可能不稳定。
"""
const MIN_NORM = 1e-15

"""
    MAX_NORM::Float64

庞加莱球中点的最大范数，防止接近边界时的数值爆炸。
必须严格小于 POINCARE_BALL_RADIUS。
"""
const MAX_NORM = 1.0 - 1e-5

"""
    HYPERBOLIC_EPSILON::Float64

双曲空间专用的数值稳定性常数。
用于Möbius运算和指数/对数映射中的分母保护。
"""
const HYPERBOLIC_EPSILON = 1e-10

"""
    CLAMP_MIN::Float64

数值裁剪的下界，用于防止极端值。
"""
const CLAMP_MIN = 1e-15

"""
    CLAMP_MAX::Float64

数值裁剪的上界，用于限制双曲距离的最大值。
"""
const CLAMP_MAX = 1e15

# ═══════════════════════════════════════════════════════════════════════════════
# 神经网络默认参数 (Neural Network Defaults)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DEFAULT_EMBEDDING_DIM::Int

基因组嵌入的默认维度。
较高维度可以捕获更复杂的结构，但计算成本更高。
推荐范围：16-128
"""
const DEFAULT_EMBEDDING_DIM = 32

"""
    DEFAULT_HIDDEN_DIM::Int

神经网络隐藏层的默认维度。
"""
const DEFAULT_HIDDEN_DIM = 128

"""
    DEFAULT_LEARNING_RATE::Float64

优化器的默认学习率。
对于Riemannian SGD，可能需要更小的值以保证稳定性。
"""
const DEFAULT_LEARNING_RATE = 1e-3

"""
    DEFAULT_BATCH_SIZE::Int

小批量训练的默认批次大小。
"""
const DEFAULT_BATCH_SIZE = 64

"""
    DEFAULT_EPOCHS::Int

训练的默认轮数。
"""
const DEFAULT_EPOCHS = 100

"""
    DROPOUT_RATE::Float64

神经网络的默认Dropout比率，用于防止过拟合。
"""
const DROPOUT_RATE = 0.2

"""
    WEIGHT_DECAY::Float64

权重衰减系数（L2正则化强度）。
"""
const WEIGHT_DECAY = 1e-4

# ═══════════════════════════════════════════════════════════════════════════════
# 遗传学常量 (Genetics Constants)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    RARE_VARIANT_MAF_THRESHOLD::Float64

稀有变异的次等位基因频率(MAF)阈值。
MAF < 此值的变异被认为是稀有变异。
"""
const RARE_VARIANT_MAF_THRESHOLD = 0.01

"""
    INBREEDING_COEFFICIENT_THRESHOLD::Float64

近交系数的警告阈值。
当预测的后代近交系数超过此值时发出警告。
"""
const INBREEDING_COEFFICIENT_THRESHOLD = 0.0625  # 等同于表亲交配

"""
    DEFAULT_HERITABILITY::Float64

表型遗传力的默认值，用于缺少遗传力估计时的先验假设。
"""
const DEFAULT_HERITABILITY = 0.3

"""
    MIN_ALLELE_FREQUENCY::Float64

等位基因频率的最小值，低于此值的标记将被过滤。
"""
const MIN_ALLELE_FREQUENCY = 0.01

# ═══════════════════════════════════════════════════════════════════════════════
# Neural ODE 参数 (Neural ODE Parameters)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DEFAULT_ODE_SOLVER::Symbol

Neural ODE 的默认求解器。
:Tsit5 是一个高效的5阶显式Runge-Kutta方法。
"""
const DEFAULT_ODE_SOLVER = :Tsit5

"""
    DEFAULT_ABSTOL::Float64

ODE求解器的默认绝对容差。
"""
const DEFAULT_ABSTOL = 1e-6

"""
    DEFAULT_RELTOL::Float64

ODE求解器的默认相对容差。
"""
const DEFAULT_RELTOL = 1e-3

# ═══════════════════════════════════════════════════════════════════════════════
# SCA计算权重 (SCA Calculation Weights)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    SCA_WEIGHT_COMPATIBILITY::Float64

SCA计算中双曲兼容距离的权重。
"""
const SCA_WEIGHT_COMPATIBILITY = 0.4

"""
    SCA_WEIGHT_EPISTASIS::Float64

SCA计算中上位性互作强度的权重。
"""
const SCA_WEIGHT_EPISTASIS = 0.4

"""
    SCA_WEIGHT_RESILIENCE::Float64

SCA计算中抗逆性评分的权重。
"""
const SCA_WEIGHT_RESILIENCE = 0.2

end # module Constants
