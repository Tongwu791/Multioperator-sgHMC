#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 SGLD demo —— Multioperator-sgHMC 方案下 student_PI_1 的随机梯度朗之万动力学采样
================================================================================

【这个 demo 展示什么】
  对主流水线 student_model_PI_1 的学生网络（45,500 个可训练参数）做贝叶斯后验采样：
  把"KD 蒸馏损失 + 物理残差损失"解释成负对数似然，用 SGLD
  (Stochastic Gradient Langevin Dynamics) 在参数空间中采样后验，
  最终得到解的预测均值与**不确定性区间**（UQ），并以 PICP 覆盖率检验其校准。

【与仓库其它代码的关系】
  - 模型/数据/KMeans 压缩：逐字对应 student_model_PI_1.ipynb（基准修订版）；
  - 能量函数（似然形式、σ_k/σ_r 噪声底）与实验 phase2_pi1.py 的 post_energy 同族；
  - SGLD 是仓库最初的研究意图（sgHMC 家族中最简单的成员，无动量项），
    仓库实证表明全参数空间深采样难以混合（README），本 demo 用小规模 + 收缩先验
    演示方法原理与输出形态，生产规模请参考 experiments/uq/。

【方法一行版】
  θ_{t+1} = θ_t − ε_t·∇U(θ_t) + √(2ε_t)·N(0, I)
  当 ε_t→0 时，{θ_t} 的分布收敛到 exp(−U(θ))（后验）。前半段 ε 大 → 优化（探索），
  后半段 ε 小 → 采样（涨落）。小批量梯度的随机性被当作朗之万噪声的一部分。

【运行】服务器仓库根目录（含 teacher_model_params.pkl、data_Ex.mat）：
  python experiments/demo/sgld_demo_pi1.py --gpu 0        （约 3–5 分钟）
================================================================================
"""
import argparse
import os
import pickle
import sys
import time

# ------------------------------------------------------------------ 第 0 部分 --
# 命令行与 GPU 选择：必须在 import jax 之前设置 CUDA_VISIBLE_DEVICES，
# 否则 JAX 在 import 时就完成了后端初始化，环境变量不再生效。
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')                       # 无显示器环境（服务器）下的绘图后端
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree   # 把参数树展平成一维向量（采样在向量上进行）
from sklearn.cluster import KMeans

T0 = time.time()
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT_DIR, exist_ok=True)

# ================================================================== 第 1 部分 =
#                       常量：方程族-1 的全部物理/数值设定
# ============================================================================
# 族-1 PDE：u_t = u_xx + u + e^x，即 u_t − u_xx − s = e^x（残差目标 g(x)=e^x）
# 反应项 f(u) = −u（feature 网的输入）；域 x∈[0,2]，t∈[0,0.02]；
# 硬约束 ansatz 已精确满足初值 u(x,0)=Σw_k sin(kπx)+1 与边界 u(0,t)=u(2,t)=1。
TAU      = 0.01     # T_teacher：教师数据/KD 监督的时间上限（ansatz 中的 τ）
T_STUD   = 0.02     # T_stud  ：物理配点与评估的时间上限（2 倍外推）
L_DOMAIN = 2.0
M_SENS   = 41       # 空间传感器数（u0 与 f 的采样点）
K_GRID   = 18       # KD 网格的时间层数（与 notebook 一致：18×41）

# --- 采样设定（demo 规模；生产版见 experiments/uq/，参数更大、多链+R-hat） ---
NKD_SEEDS = 60      # KD 集：60 个随机 w（生产 120）
N_RES     = 8000    # 物理配点数（生产 30000）
SIGK2     = 1e-2    # σ_k²：KD 项噪声底（RMSE≈0.1 的平方，来自仓库实测）
SIGR2     = 1e2     # σ_r²：残差项噪声底（残差目标 e^x 量级 ~10 的平方）
W_RES     = 0.1     # 物理项权重（对齐仓库 aligned 口径 w_res=0.1）
LAMC      = 500.0   # 收缩先验强度：0.5·λ_c·‖θ−θ_MAP‖²（全参数空间采样的稳定器）
WARM_STEPS  = 1200  # MAP 预热步数（Adam）
SG_LD_STEPS = 2400  # SGLD 总步数（前 800 步 burn-in，之后每 10 步收 1 个样本）
EPS0, GAMMA  = 2e-6, 0.35   # 朗之万步长调度 ε_t = EPS0/(1+t/1000)^γ
BATCH_KD, BATCH_RES = 2048, 1024   # 小批量大小（随机梯度 = 朗之万噪声的来源）
GCAP = 300.0        # 梯度范数裁剪上限：小批量物理残差梯度偶发尖峰（>1e3，仓库实测），
                    # 裁剪防止单步飞出——对应 phase2_pi1.py 的 GCAP=300
ALPHA_V = 0.99      # pSGLD 预条件器衰减率：v ← α·v+(1−α)g²，M = 1/(√v+ε)（RMSProp 式）

# ================================================================== 第 2 部分 =
#            模型定义：与 student_model_PI_1.ipynb 逐字一致的算子网络
# ============================================================================

def MLP(layers, activation=jnp.tanh):
    """ Vanilla MLP（无尾激活，基准修订口径）。
    layers: 如 [41,50,...,100]；返回 (init, apply) 两个纯函数。"""
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            glorot = 1.0 / np.sqrt((d_in + d_out) / 2.0)   # Glorot 初始化
            W = glorot * random.normal(key, (d_in, d_out))
            b = jnp.zeros(d_out)
            return W, b
        key, *keys = random.split(rng_key, len(layers))
        # 每层的 (W,b) 组成一个列表 = 该网络的参数树
        return list(map(init_layer, keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:                # 隐层：线性 + tanh
            inputs = activation(jnp.dot(inputs, W) + b)
        W, b = params[-1]                       # 输出层：线性（无激活）
        return jnp.dot(inputs, W) + b
    return init, apply

FA_init, FA = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])  # 教师 feature 网（冻结）
BA_init, BA = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])  # 教师 branch（压缩源）
TA_init, TA = MLP([2, 100, 100, 100, 100, 100, 100, 100])       # 教师 trunk（压缩源）

def u_init(x, w):
    """ 参数化初值（硬约束 ansatz 的一部分）：u(x,0)=Σw_k sin(kπx)+1, k∈{1,2,4,6}。"""
    return (w[0]*jnp.sin(np.pi*x) + w[1]*jnp.sin(2*np.pi*x)
            + w[2]*jnp.sin(4*np.pi*x) + w[3]*jnp.sin(6*np.pi*x) + 1.0)

def teacher_op(tp, f, u, t, x, w):
    """ 教师算子网络：feature 门控 B·I，硬约束 ansatz。仅用于生成 KD 标签。"""
    fp, bp, tk = tp
    I = FA(fp, f)
    B = BA(bp, u) * I
    T = TA(tk, jnp.stack([t, x]))
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*jnp.sum(B*T)

FEAT = None   # 全局：冻结的教师 feature 参数（build_data 时填入）

def student_op(p, f, u, t, x, w):
    """ 学生算子网络：结构同教师，但 branch/trunk 已被 KMeans 压缩到 50 宽。
    p = (branch_params, trunk_params)；feature 网用冻结的 FEAT。"""
    bp, tk = p
    I = FA(FEAT, f)
    B = BA(bp, u)
    T = TA(tk, jnp.stack([t, x]))
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*jnp.sum(I*B*T)

def res_row(p, f, u, t, x, w):
    """ 族-1 PDE 残差 r = s_t − s_xx − s（自动微分求导；目标值 = e^x）。"""
    s   = student_op(p, f, u, t, x, w)
    s_t = grad(lambda tt: student_op(p, f, u, tt, x, w))(t)          # ∂/∂t
    s_xx = grad(grad(lambda xx: student_op(p, f, u, t, xx, w)))(x)    # ∂²/∂x²
    return s_t - s_xx - s

# ================================================================== 第 3 部分 =
#      KMeans(100→50) 压缩：把教师 branch/trunk 变成学生初始化（仓库核心步骤）
# ============================================================================

def compress(params, layer_idx, n_clusters):
    """ 对某一隐层的神经元（权重列）做 KMeans 聚类合并：
    同簇神经元的入边权重取均值、出边权重求和 —— 函数近似保持的启发式压缩。
    这正是 notebook cell3 的 compress_layer，逐字对应。"""
    w, b = params[layer_idx]
    w_np, b_np = np.asarray(w), np.asarray(b)
    lab = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit_predict(w_np.T)
    new_w = np.zeros((w_np.shape[0], n_clusters)); new_b = np.zeros(n_clusters)
    for c in range(n_clusters):
        m = lab == c
        new_w[:, c] = w_np[:, m].mean(axis=1)   # 入边：簇内平均
        new_b[c]    = b_np[m].mean()
    out = list(params)
    out[layer_idx] = (jnp.asarray(new_w), jnp.asarray(new_b))
    wn, bn = params[layer_idx + 1]
    nw = np.zeros((n_clusters, np.asarray(wn).shape[1]))
    for c in range(n_clusters):
        nw[c, :] = np.asarray(wn)[lab == c].sum(axis=0)   # 出边：簇内求和
    out[layer_idx + 1] = (jnp.asarray(nw), bn)
    return out

def prune(bp, tp, n=50):
    """ branch 隐层 0–4、trunk 隐层 0–5 各压缩到 50 → 45,500 参数的学生。"""
    for i in range(5):
        bp = compress(bp, i, n)
    for i in range(6):
        tp = compress(tp, i, n)
    return bp, tp

# ================================================================== 第 4 部分 =
#                         构建两组训练数据（KD 与物理配点）
# ============================================================================

def build_data(rng_seed=42):
    """ KD 集：随机 w → 教师在 [0,0.01] 的 18×41 网格上的预测作为标签
    （这就是"蒸馏标签"，与 notebook cell5 同构，只是这里一次性构造为批数组）；
    RES 集：t~U[0,0.02]、x~U[0,2] 配点 + 逐点随机 w，标签为解析源项 e^x。
    返回展平后的 (f,u,y,s,w) 五元组字典，供小批量索引。"""
    global FEAT
    with open('teacher_model_params.pkl', 'rb') as fh:
        tpp = pickle.load(fh)
    FEAT = tpp[0]                                   # 冻结教师 feature
    x = np.linspace(0, L_DOMAIN, M_SENS)
    t = np.linspace(0, TAU, K_GRID)
    TT, XX = np.meshgrid(t, x)                      # (41,18)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)   # 738 网格点
    rng = np.random.default_rng(rng_seed)
    fs, us, ys, ss, ws = [], [], [], [], []
    for _ in range(NKD_SEEDS):
        wv = rng.uniform(-1, 1, 4).astype(np.float32)
        u0 = np.asarray(u_init(jnp.asarray(x), jnp.asarray(wv)))
        f0 = -1.0 * u0                              # 族-1：f = −u0
        # 教师标签：对该 w 在整张 738 点网格上做 vmap 前向
        s = vmap(lambda tt, xx: teacher_op(tpp, jnp.asarray(f0), jnp.asarray(u0),
                                           tt, xx, jnp.asarray(wv)))(y0[:, 0], y0[:, 1])
        fs.append(np.tile(f0, (len(y0), 1))); us.append(np.tile(u0, (len(y0), 1)))
        ys.append(y0); ss.append(np.asarray(s, np.float32))
        ws.append(np.tile(wv, (len(y0), 1)))
    KD = dict(f=np.concatenate(fs), u=np.concatenate(us), y=np.concatenate(ys),
              s=np.concatenate(ss).ravel(), w=np.concatenate(ws))
    # 物理配点：与仓库约定 rng(0) 给坐标、rng(1) 给 w
    tr = np.random.default_rng(0).uniform(size=(N_RES, 2)).astype(np.float32)
    tr[:, 0] *= T_STUD                              # t ~ U[0,0.02]（外推段也在内！）
    tr[:, 1] *= L_DOMAIN                            # x ~ U[0,2]
    wv = (2*np.random.default_rng(1).uniform(size=(N_RES, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, L_DOMAIN, M_SENS)
    u0r = (1.0 + wv[:, 0:1]*np.sin(np.pi*xs)[None, :]
           + wv[:, 1:2]*np.sin(2*np.pi*xs)[None, :]
           + wv[:, 2:3]*np.sin(4*np.pi*xs)[None, :]
           + wv[:, 3:4]*np.sin(6*np.pi*xs)[None, :]).astype(np.float32)
    RES = dict(f=(-u0r).astype(np.float32), u=u0r, y=tr,
               s=np.exp(tr[:, 1]).astype(np.float32), w=wv)   # 标签 = e^x
    return KD, RES

# ================================================================== 第 5 部分 =
#     能量函数（负对数后验）与小批量随机梯度——SGLD 的核心对象
# ============================================================================
# U(θ) = 0.5·MSE_kd/σ_k² + 0.1·0.5·MSE_res/σ_r² + 0.5·λ_c·‖θ−θ_MAP‖²
#   · 前两项：把 KD/物理的 MSE 换算成高斯负对数似然（σ 为仓库实测噪声底）；
#   · 第三项：收缩先验（以 MAP 为中心的 L2 正则），全参数空间采样的稳定器；
#     （子空间版 sub_hmc 没有这一项，因为它用白化坐标下的 z~N(0,I) 先验替代。）

@jit
def kd_mse(p, kidx):
    """ KD 项的小批量 MSE：kidx 索引 KD 集的行。"""
    f = jnp.asarray(KD_G['f'])[kidx]; u = jnp.asarray(KD_G['u'])[kidx]
    y = jnp.asarray(KD_G['y'])[kidx]; s = jnp.asarray(KD_G['s'])[kidx]
    w = jnp.asarray(KD_G['w'])[kidx]
    pred = vmap(student_op, in_axes=(None, 0, 0, 0, 0, 0))(p, f, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pred - s) ** 2)

@jit
def res_mse(p, ridx):
    """ 物理项的小批量 MSE：ridx 索引 RES 集；vmap res_row 逐点算残差。"""
    f = jnp.asarray(RES_G['f'])[ridx]; u = jnp.asarray(RES_G['u'])[ridx]
    y = jnp.asarray(RES_G['y'])[ridx]; s = jnp.asarray(RES_G['s'])[ridx]
    w = jnp.asarray(RES_G['w'])[ridx]
    r = vmap(res_row, in_axes=(None, 0, 0, 0, 0, 0))(p, f, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)

# 展平接口：x（一维向量）<-> p（参数树）。ravel_pytree 返回的 unf 是可逆映射。
UNF = None
CENTER = None   # θ_MAP（先验中心，MAP 预热后填入）

def make_energy():
    """ 构造 U(x; kidx, ridx) 及其梯度。注意 grad 是对 x（展平向量）取的。"""
    def U(x, kidx, ridx):
        p = UNF(x)
        return (0.5*kd_mse(p, kidx)/SIGK2 + W_RES*0.5*res_mse(p, ridx)/SIGR2
                + 0.5*LAMC*jnp.sum((x - CENTER)**2))
    return U

# ================================================================== 第 6 部分 =
#    MAP 预热（Adam）：先找到后验的众数，作为 SGLD 的起点与先验中心
# ============================================================================

def adam_warmup(x0, steps=WARM_STEPS, lr=1e-4, seed=7):
    """ 常规小批量 Adam 训练（对齐仓库 aligned 口径的损失 10·√kd+√res）。
    这里直接优化采样能量 U 的（未加先验的）训练版即可达到 demo 目的——
    为简洁我们直接对 U 本身做梯度下降（先验中心先置 x0 自身，即先不做收缩）。"""
    global CENTER
    CENTER = x0     # 预热阶段先验中心跟随起点（等效于只优化似然）
    U = make_energy()
    gU = jit(grad(U))
    opt_init, opt_update, get = optimizers.adam(
        optimizers.exponential_decay(lr, 2000, 0.9))
    st = opt_init(x0)
    key = random.PRNGKey(seed)
    nkd, nres = KD_G['f'].shape[0], RES_G['f'].shape[0]
    for it in range(steps):
        key, k1, k2 = random.split(key, 3)
        kidx = random.choice(k1, nkd, (BATCH_KD,), replace=False)     # 随机小批量
        ridx = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gU(get(st), kidx, ridx)
        st = opt_update(it, g, st)
        if it % 400 == 0:
            print('  warmup it=%4d  U=%.4f' % (it, float(U(get(st), kidx, ridx))), flush=True)
    return np.asarray(get(st), np.float32)

# ================================================================== 第 7 部分 =
#                        SGLD 主循环：优化 → 朗之万采样
# ============================================================================

def sgld_chain(x_map, seed=11):
    """ 从 MAP 出发跑一条【预条件】SGLD（pSGLD, Li et al. 2016）链。

    朴素 SGLD 在 45,500 维、曲率悬殊的能量面上几乎不动（注入噪声 √(2ε) 相对
    陡峭方向的恢复力太小）——仓库 phase2 的做法是给每个坐标一个质量/步长
    （从 E[g²] 估计）。本 demo 采用同一思想的 RMSProp 形式：

        v_t ← α·v_{t−1} + (1−α)·g_t²            （梯度二阶矩的滑动平均）
        M   = 1/(√v + 1e−8)                      （对角预条件器）
        x   ← x − ε_t·(M⊙g) + √(2ε_t·M)·η        （每坐标独立的漂移-扩散尺度）

    另外对小批量梯度做范数裁剪（GCAP=300），对应 phase2_pi1 的稳健化。
    ε_t 多项式衰减：前段大步长近似优化，后段小步长进入采样区间。"""
    U = make_energy()
    gU = jit(grad(U))
    x = jnp.asarray(x_map)
    v = jnp.zeros_like(x)                       # 预条件器状态 E[g²]
    samples, log_eps, log_grad = [], [], []
    key = random.PRNGKey(seed)
    nkd, nres = KD_G['f'].shape[0], RES_G['f'].shape[0]
    for t in range(SG_LD_STEPS):
        eps = EPS0 / (1.0 + t/1000.0)**GAMMA          # 步长调度
        key, k1, k2, k3 = random.split(key, 4)
        kidx = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ridx = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gU(x, kidx, ridx)                          # 小批量随机梯度
        g = g * jnp.minimum(1.0, GCAP / jnp.linalg.norm(g))   # 范数裁剪
        v = ALPHA_V*v + (1-ALPHA_V)*g*g                # 更新预条件统计
        Minv_sqrt = 1.0/(jnp.sqrt(v) + 1e-8)           # M = 1/√v（对角）
        eta = random.normal(k3, x.shape)               # 标准高斯 η ~ N(0, I_d)
        x = x - eps*(Minv_sqrt*g) + jnp.sqrt(2.0*eps*Minv_sqrt)*eta  # pSGLD 更新
        if t % 100 == 0:
            log_eps.append(eps); log_grad.append(float(jnp.linalg.norm(g)))
        if t >= 800 and (t - 800) % 10 == 0:           # burn-in=800，thin=10
            samples.append(np.asarray(x, np.float32))
        if t % 400 == 0:
            print('  sgld t=%4d eps=%.2e |g|=%.1f' % (t, eps, log_grad[-1]), flush=True)
    return np.stack(samples), log_eps, log_grad

# ================================================================== 第 8 部分 =
#       后验预测评估：均值/标准差 → PICP 覆盖率 → σ(t) 剖面图
# ============================================================================

def build_eval_rows(n_show=8):
    """ 评估集：data_Ex.mat 族-1 前 8 个测试样本 × 33×33 的时间-空间粗网格。
    传感器 u0 = u[i,0,::4]（161→41），f = −u0，w 取样本真实 w。
    返回 (输入字典, 真值数组, 时间坐标, x=1.0 的行掩码)。"""
    data = scipy.io.loadmat('data_Ex.mat')
    arr = np.asarray(data['u_1_test'], np.float32)     # (300,273,161)
    wall = np.asarray(data['w'], np.float32)
    tsel = np.linspace(0, T_STUD, 33); xsel = np.linspace(0, L_DOMAIN, 33)
    it = np.round(tsel/T_STUD*272).astype(int); ix = np.round(xsel/L_DOMAIN*160).astype(int)
    rows, truth = [], []
    for s in range(n_show):
        for a in range(33):
            for b in range(33):
                rows.append((s, tsel[a], xsel[b]))
                truth.append(arr[s, it[a], ix[b]])
    rows = np.array(rows, np.float32); truth = np.array(truth, np.float32)
    u0s = np.stack([arr[int(r[0])][0, ::4] for r in rows]).astype(np.float32)
    ws = wall[[int(r[0]) for r in rows]]
    ev = dict(f=-u0s, u=u0s, t=rows[:, 1], x=rows[:, 2], w=ws)
    m_x1 = np.abs(rows[:, 2] - 1.0) < 1e-4            # x=1.0 纵剖面的行
    return ev, truth, tsel, m_x1

def posterior_predict(samples, ev):
    """ 逐样本前向 → 后验预测均值与标准差（UQ 的最终产物）。"""
    fA, uA = jnp.asarray(ev['f']), jnp.asarray(ev['u'])
    tA, xA, wA = jnp.asarray(ev['t']), jnp.asarray(ev['x']), jnp.asarray(ev['w'])
    row_pred = jit(lambda xv: vmap(
        lambda f, u, t, x, w: student_op(UNF(xv), f, u, t, x, w),
        in_axes=(0, 0, 0, 0, 0))(fA, uA, tA, xA, wA))
    mu = np.zeros(len(truth_glob)); sq = np.zeros(len(truth_glob))
    for xv in samples:
        p = np.asarray(row_pred(jnp.asarray(xv)), np.float32)
        mu += p; sq += p*p
    k = len(samples)
    return mu/k, np.sqrt(np.maximum(sq/k - mu**2, 0.0))

def picp_report(mu, sd, truth, t_of_rows):
    """ 分带 PICP90/95：覆盖率是否接近名义水平 = UQ 校准的直接检验。
    带划分沿用仓库口径：in[0,.009] / bound[.009,.011] / extrap(.011,.02]。"""
    from scipy.stats import norm
    bands = {'in[0,.009]': t_of_rows <= 0.009,
             'bound[.009,.011]': (t_of_rows > 0.009) & (t_of_rows <= 0.011),
             'extrap(.011,.02]': t_of_rows > 0.011}
    for name, m in bands.items():
        y, m_, s_ = truth[m], mu[m], sd[m]
        p90 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.95)*s_))
        p95 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.975)*s_))
        print('  %-18s n=%5d PICP90=%.3f PICP95=%.3f mean_sd=%.4f'
              % (name, m.sum(), p90, p95, float(s_.mean())))

# ================================================================== 第 9 部分 =
#                                  主流程
# ============================================================================

KD_G = None; RES_G = None; truth_glob = None

def main():
    global KD_G, RES_G, UNF, truth_glob
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    print('devices: %s' % jax.devices(), flush=True)

    # -- 9.1 数据与模型准备：教师 pkl → KMeans 压缩 → 展平向量 x0 (d=45,500) --
    KD_G_, RES_G_ = build_data()
    global KD_G, RES_G
    KD_G, RES_G = KD_G_, RES_G_
    with open('teacher_model_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = prune(bp0, tp0, 50)                       # KMeans 100→50 学生初始化
    xr, unf = ravel_pytree(p0)
    UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)
    print('student d=%d | KD rows=%d | RES rows=%d' %
          (x0.shape[0], KD_G_['f'].shape[0], RES_G_['f'].shape[0]), flush=True)

    # -- 9.2 MAP 预热：Adam 找到后验众数（也作为收缩先验中心）--
    x_map = adam_warmup(x0)
    global CENTER
    CENTER = jnp.asarray(x_map)                    # 之后 U 中的先验真正生效
    print('MAP done (%.0fs)' % (time.time()-T0), flush=True)

    # -- 9.3 SGLD 采样：一条链，burn-in 后收集后验样本 --
    samples, eps_log, grad_log = sgld_chain(x_map)
    print('SGLD samples=%d |eps: %.2e→%.2e |g|: %.0f→%.0f (%.0fs)'
          % (len(samples), eps_log[0], eps_log[-1], grad_log[0], grad_log[-1],
             time.time()-T0), flush=True)

    # -- 9.4 后验预测与校准检验 --
    ev, truth, tsel, m_x1 = build_eval_rows()
    truth_glob = truth
    mu, sd = posterior_predict(samples, ev)
    print('== SGLD posterior predictive ==', flush=True)
    picp_report(mu, sd, truth, ev['t'])

    # -- 9.5 σ(t) 剖面图：不确定性随时间（尤其外推段 t>0.01）的增长 --
    plt.figure(figsize=(6, 4))
    tvals = ev['t'][m_x1]
    order = np.argsort(tvals)
    plt.plot(tvals[order], sd[m_x1][order], 'o-', ms=3, label='SGLD sd(t) @ x=1')
    plt.axvline(TAU, color='gray', ls='--', label=r'$T^{teacher}=0.01$')
    plt.xlabel('t'); plt.ylabel('posterior sd'); plt.legend(); plt.tight_layout()
    out = os.path.join(OUT_DIR, 'sgld_pi1_sigma_t.png')
    plt.savefig(out, dpi=110); plt.close()
    np.savez(os.path.join(OUT_DIR, 'sgld_pi1_result.npz'),
             samples=samples, mu=mu, sd=sd, truth=truth, t=ev['t'], x=ev['x'])
    print('saved -> %s | SGLD-DEMO-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
