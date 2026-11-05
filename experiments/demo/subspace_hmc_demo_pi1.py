#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 子空间 HMC demo —— Multioperator-sgHMC 方案下 student_PI_1 的子空间贝叶斯推断
================================================================================

【这个 demo 展示什么】
  全参数空间(45,500 维)直接跑 HMC 无法混合（仓库 README 实证：sgHMC R-hat>3）。
  子空间推断的思路（Izmailov et al. 2020，仓库 experiments/uq/ 的工程化实现）：
    Step A  沿一条 SGD 轨迹收集参数快照；
    Step B  对快照做 PCA（以 MAP 为中心），取前 k 维白化基 P_w = V_k·√λ_k；
    Step C  在 k 维子空间里跑【精确、全批、确定性梯度】的 HMC——
            θ = θ_MAP + P_w·z，z∈R^k，势能 U(z) = 似然 + ½‖z‖²；
    Step D  把 z 样本映射回参数空间，做后验预测 UQ（均值/区间/PICP）。
  关键收益：维度 45500→k（本 demo k=10），且子空间梯度 = P_w^T·∇θ + z，
  每次提议只需 L+1 次全批梯度，接受率可自适应，链可诊断。

【与仓库实现的一一对应】
  Step A ↔ uq/sub_snap.py（快照 + PCA，白化基）
  Step C ↔ uq/sub_hmc.py（Uz、leapfrog、dual-averaging、异常防护）
  本 demo 是其最小可读版本：固定 dt、单链、小规模；注释解释每一段的功能。

【能量函数（与 sub_hmc.py 完全一致）】
  U(z) = E_kd(θ)/(2σ_k²) + 0.1·E_res(θ)/(2σ_r²) + ½‖z‖²
  σ_k²=1e-2、σ_r²=1e2（噪声底）；末项 = 白化坐标下的标准正态先验
  （等价于 θ−θ_MAP ~ N(0, P Λ P^T) 限制在快照子空间内）。

【运行】服务器仓库根目录：
  python experiments/demo/subspace_hmc_demo_pi1.py --gpu 0      （约 5–8 分钟）
================================================================================
"""
import argparse
import os
import pickle
import sys
import time

for _i, _a in enumerate(sys.argv):                 # GPU 选择必须在 import jax 前
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.flatten_util import ravel_pytree
from sklearn.cluster import KMeans

T0 = time.time()
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT_DIR, exist_ok=True)

# ================================================================== 第 1 部分 =
#                 物理设定 / 数据规模 / 采样超参（全部与 SGLD demo 同源）
# ============================================================================
TAU, T_STUD, L_DOMAIN, M_SENS, K_GRID = 0.01, 0.02, 2.0, 41, 18
NKD_SEEDS, N_RES = 60, 8000            # KD 集与物理配点规模（生产 120/30000）
SIGK2, SIGR2, W_RES = 1e-2, 1e2, 0.1   # 噪声底与物理权重（= sub_hmc 常数）

WARM_STEPS  = 1200                      # MAP 预热（Adam）
SNAP_STEPS, SNAP_EVERY = 1500, 30       # Step A：轨迹长度与快照间隔 → 50 个快照
SNAP_LR, SNAP_SEED = 1e-4, 99
K_SUB = 10                              # 子空间维数 k（生产 scan 过 5/10/25）
NPROP, BURN, THIN = 100, 20, 2          # HMC 提议数 / 预热 / 稀化 → 40 个后验样本
L_LEAP, DT0 = 12, 0.1                   # leapfrog 步数与初始步长（生产 L=50+自适应）
BATCH_KD, BATCH_RES = 2048, 1024        # Step A 的小批量（Step C 是全批精确梯度）

# ================================================================== 第 2 部分 =
#    模型与 KMeans 压缩（与 sgld_demo_pi1.py / student_model_PI_1 完全一致，
#    为使本文件自包含而复制；正式复用请 import experiments/demo/sgld_demo_pi1）
# ============================================================================

def MLP(layers, activation=jnp.tanh):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            glorot = 1.0 / np.sqrt((d_in + d_out) / 2.0)
            return glorot * random.normal(key, (d_in, d_out)), jnp.zeros(d_out)
        key, *keys = random.split(rng_key, len(layers))
        return list(map(init_layer, keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:
            inputs = activation(jnp.dot(inputs, W) + b)
        W, b = params[-1]
        return jnp.dot(inputs, W) + b
    return init, apply

FA_init, FA = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])
BA_init, BA = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])
TA_init, TA = MLP([2, 100, 100, 100, 100, 100, 100, 100])

def u_init(x, w):
    return (w[0]*jnp.sin(np.pi*x) + w[1]*jnp.sin(2*np.pi*x)
            + w[2]*jnp.sin(4*np.pi*x) + w[3]*jnp.sin(6*np.pi*x) + 1.0)

def teacher_op(tp, f, u, t, x, w):
    fp, bp, tk = tp
    I = FA(fp, f); B = BA(bp, u) * I; T = TA(tk, jnp.stack([t, x]))
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*jnp.sum(B*T)

FEAT = None

def student_op(p, f, u, t, x, w):
    bp, tk = p
    I = FA(FEAT, f); B = BA(bp, u); T = TA(tk, jnp.stack([t, x]))
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*jnp.sum(I*B*T)

def res_row(p, f, u, t, x, w):
    s = student_op(p, f, u, t, x, w)
    s_t = grad(lambda tt: student_op(p, f, u, tt, x, w))(t)
    s_xx = grad(grad(lambda xx: student_op(p, f, u, t, xx, w)))(x)
    return s_t - s_xx - s

def compress(params, layer_idx, n_clusters):
    """ KMeans 神经元合并（notebook cell3 同款）：入边均值 + 出边求和。"""
    w, b = params[layer_idx]
    w_np, b_np = np.asarray(w), np.asarray(b)
    lab = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit_predict(w_np.T)
    new_w = np.zeros((w_np.shape[0], n_clusters)); new_b = np.zeros(n_clusters)
    for c in range(n_clusters):
        m = lab == c
        new_w[:, c] = w_np[:, m].mean(axis=1); new_b[c] = b_np[m].mean()
    out = list(params)
    out[layer_idx] = (jnp.asarray(new_w), jnp.asarray(new_b))
    wn, bn = params[layer_idx + 1]
    nw = np.zeros((n_clusters, np.asarray(wn).shape[1]))
    for c in range(n_clusters):
        nw[c, :] = np.asarray(wn)[lab == c].sum(axis=0)
    out[layer_idx + 1] = (jnp.asarray(nw), bn)
    return out

def prune(bp, tp, n=50):
    for i in range(5):
        bp = compress(bp, i, n)
    for i in range(6):
        tp = compress(tp, i, n)
    return bp, tp

# ================================================================== 第 3 部分 =
#                         数据构建（与 SGLD demo 相同的函数）
# ============================================================================

def build_data(rng_seed=42):
    """ KD：教师标签（[0,0.01] 网格，随机 w）；RES：[0,0.02] 配点，目标 e^x。"""
    global FEAT
    with open('teacher_model_params.pkl', 'rb') as fh:
        tpp = pickle.load(fh)
    FEAT = tpp[0]
    x = np.linspace(0, L_DOMAIN, M_SENS); t = np.linspace(0, TAU, K_GRID)
    TT, XX = np.meshgrid(t, x)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)
    rng = np.random.default_rng(rng_seed)
    fs, us, ys, ss, ws = [], [], [], [], []
    for _ in range(NKD_SEEDS):
        wv = rng.uniform(-1, 1, 4).astype(np.float32)
        u0 = np.asarray(u_init(jnp.asarray(x), jnp.asarray(wv)))
        f0 = -1.0 * u0
        s = vmap(lambda tt, xx: teacher_op(tpp, jnp.asarray(f0), jnp.asarray(u0),
                                           tt, xx, jnp.asarray(wv)))(y0[:, 0], y0[:, 1])
        fs.append(np.tile(f0, (len(y0), 1))); us.append(np.tile(u0, (len(y0), 1)))
        ys.append(y0); ss.append(np.asarray(s, np.float32))
        ws.append(np.tile(wv, (len(y0), 1)))
    KD = dict(f=np.concatenate(fs), u=np.concatenate(us), y=np.concatenate(ys),
              s=np.concatenate(ss).ravel(), w=np.concatenate(ws))
    tr = np.random.default_rng(0).uniform(size=(N_RES, 2)).astype(np.float32)
    tr[:, 0] *= T_STUD; tr[:, 1] *= L_DOMAIN
    wv = (2*np.random.default_rng(1).uniform(size=(N_RES, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, L_DOMAIN, M_SENS)
    u0r = (1.0 + wv[:, 0:1]*np.sin(np.pi*xs)[None, :] + wv[:, 1:2]*np.sin(2*np.pi*xs)[None, :]
           + wv[:, 2:3]*np.sin(4*np.pi*xs)[None, :] + wv[:, 3:4]*np.sin(6*np.pi*xs)[None, :]
           ).astype(np.float32)
    RES = dict(f=(-u0r).astype(np.float32), u=u0r, y=tr,
               s=np.exp(tr[:, 1]).astype(np.float32), w=wv)
    return KD, RES

# ================================================================== 第 4 部分 =
#        全批能量与梯度（Step C 用；分块求和避免一次性物化 8 万行激活）
# ============================================================================
UNF = None
CHUNK = 4000   # 全批 KD/RES 按 4000 行一块累加平方误差（sub_hmc 用 2000，demo 放宽）

def kd_sse_chunk(p):
    """ KD 全批平方误差和（Sum of Squared Errors），按块 vmap 累加。"""
    KDF = jnp.asarray(KD_G['f']); KDU = jnp.asarray(KD_G['u'])
    KDY = jnp.asarray(KD_G['y']); KDS = jnp.asarray(KD_G['s']); KDW = jnp.asarray(KD_G['w'])
    tot = 0.0
    for i in range(0, KDF.shape[0], CHUNK):
        j = min(i + CHUNK, KDF.shape[0])
        pr = vmap(student_op, in_axes=(None, 0, 0, 0, 0, 0))(
            p, KDF[i:j], KDU[i:j], KDY[i:j, 0], KDY[i:j, 1], KDW[i:j])
        tot = tot + jnp.sum((pr - KDS[i:j]) ** 2)
    return tot / KDF.shape[0]          # 返回 MSE（除以总数）

def res_sse_chunk(p):
    """ 物理残差全批 MSE：同上，但每行要过二阶自动微分，故块更小些由 jit 融合。"""
    RF = jnp.asarray(RES_G['f']); RU = jnp.asarray(RES_G['u'])
    RY = jnp.asarray(RES_G['y']); RS = jnp.asarray(RES_G['s']); RW = jnp.asarray(RES_G['w'])
    tot = 0.0
    for i in range(0, RF.shape[0], CHUNK):
        j = min(i + CHUNK, RF.shape[0])
        r = vmap(res_row, in_axes=(None, 0, 0, 0, 0, 0))(
            p, RF[i:j], RU[i:j], RY[i:j, 0], RY[i:j, 1], RW[i:j])
        tot = tot + jnp.sum((r - RS[i:j]) ** 2)
    return tot / RF.shape[0]

def Uz(z, XMAP, PW):
    """ 子空间势能 U(z)（sub_hmc.py 同式）：
    θ = θ_MAP + P_w·z；三项 = KD 似然 + 0.1×物理似然 + 白化先验 ½‖z‖²。"""
    p = UNF(XMAP + PW @ z)
    return (0.5*kd_sse_chunk(p)/SIGK2 + W_RES*0.5*res_sse_chunk(p)/SIGR2
            + 0.5*jnp.sum(z*z))

# ================================================================== 第 5 部分 =
#     Step 0：MAP 预热（Adam 小批量，损失直接用能量里的似然部分）
# ============================================================================

def kd_mse_mb(p, kidx):
    f = jnp.asarray(KD_G['f'])[kidx]; u = jnp.asarray(KD_G['u'])[kidx]
    y = jnp.asarray(KD_G['y'])[kidx]; s = jnp.asarray(KD_G['s'])[kidx]
    w = jnp.asarray(KD_G['w'])[kidx]
    pr = vmap(student_op, in_axes=(None, 0, 0, 0, 0, 0))(p, f, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pr - s) ** 2)

def res_mse_mb(p, ridx):
    f = jnp.asarray(RES_G['f'])[ridx]; u = jnp.asarray(RES_G['u'])[ridx]
    y = jnp.asarray(RES_G['y'])[ridx]; s = jnp.asarray(RES_G['s'])[ridx]
    w = jnp.asarray(RES_G['w'])[ridx]
    r = vmap(res_row, in_axes=(None, 0, 0, 0, 0, 0))(p, f, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)

def adam_map(x0, steps=WARM_STEPS, lr=1e-4, seed=7):
    """ MAP 预热：最小化似然部分（KD/2σ_k² + 0.1·res/2σ_r²），Adam 小批量。"""
    loss = jit(lambda x, ki, ri: 0.5*kd_mse_mb(UNF(x), ki)/SIGK2
               + W_RES*0.5*res_mse_mb(UNF(x), ri)/SIGR2)
    gl = jit(grad(loss))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(seed)
    x = x0
    nkd, nres = KD_G['f'].shape[0], RES_G['f'].shape[0]
    for it in range(1, steps + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g          # Adam（偏差校正内联）
        x = x - lr*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 400 == 0:
            print('  map it=%4d loss=%.4f' % (it, float(loss(x, ki, ri))), flush=True)
    return np.asarray(x, np.float32)

# ================================================================== 第 6 部分 =
#  Step A+B：SGD 轨迹快照 + PCA 白化子空间（对应 uq/sub_snap.py）
# ============================================================================

def collect_snapshots(x_map):
    """ 从 MAP 出发跑一条小批量 Adam 轨迹（lr=1e-4，对齐 ens5 配置），
    每 SNAP_EVERY 步存一次展平参数 → SNAP_STEPS/SNAP_EVERY 个快照。
    轨迹在众数附近游走，其主方向就是后验"最软"（方差最大）的方向。"""
    loss = jit(lambda x, ki, ri: 10.0*jnp.sqrt(kd_mse_mb(UNF(x), ki))
               + jnp.sqrt(res_mse_mb(UNF(x), ri)))       # ens5 的训练形式
    gl = jit(grad(loss))
    m = jnp.zeros_like(x_map); v = jnp.zeros_like(x_map)
    x = jnp.asarray(x_map)
    key = random.PRNGKey(SNAP_SEED)
    nkd, nres = KD_G['f'].shape[0], RES_G['f'].shape[0]
    snaps = []
    for it in range(1, SNAP_STEPS + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - SNAP_LR*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % SNAP_EVERY == 0:
            snaps.append(np.asarray(x, np.float32))
    return np.stack(snaps)                                # (n_snap, d)

def pca_subspace(x_map, snaps, k):
    """ PCA（以 MAP 为中心）：
    X_c = snaps − MAP → SVD → 右奇异向量 V（主方向）与特征值 λ=sv²/(n−1)。
    白化基 P_w = V_k·diag(√λ_k)（d×k）：z~N(0,I_k) 恰好对应子空间里的
    后验高斯 N(0, P Λ P^T)。这正是 sub_snap.py 保存的 pi1_sub_pca.npz。"""
    Xc = (snaps.astype(np.float64) - x_map[None, :].astype(np.float64))
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = sv ** 2 / (Xc.shape[0] - 1)
    ratio = lam / lam.sum(); cum = np.cumsum(ratio)
    print('  PCA: top-k 累计方差贡献 = %s' %
          ' '.join('k=%d:%.3f' % (kk, cum[kk-1]) for kk in (1, 2, 5, 10, min(25, len(cum)))), flush=True)
    print('  sqrt(lambda_1..%d) = %s' % (k, np.round(np.sqrt(lam[:k]), 3).tolist()), flush=True)
    Pw = (Vt[:k].T * np.sqrt(lam[:k])[None, :]).astype(np.float32)   # (d, k)
    return Pw, lam[:k]

# ================================================================== 第 7 部分 =
#  Step C：子空间精确 HMC（leapfrog + MH 接受；对应 uq/sub_hmc.py 的 chain 模式）
# ============================================================================

def stability_scan(XMAP, PW, k):
    """ 固定步长稳定性扫描（对应 sub_hmc.py 的 scan 模式）——为什么需要它：
    leapfrog 的稳定性上界由势能最陡方向的曲率决定；PCA 白化后 λ_1 可能比
    其余方向大一个量级（见打印的 sqrt(lambda)），盲目取大 dt 会数值发散
    （生产版 RUN-1 就这样丢过一条链）。这里对候选 dt 各做少量试探提议，
    取“max|dH|<5 且接受率≥0.5”的最大者作为 DT_MAX，链阶段永不越界。"""
    gU = jit(lambda z: grad(lambda zz: Uz(zz, XMAP, PW))(z))
    jU = jit(lambda z: Uz(z, XMAP, PW))
    rngp = np.random.default_rng(777); rnga = np.random.default_rng(888)
    good = []
    for dtv in (0.05, 0.1, 0.2, 0.3, 0.5):
        z = np.zeros(k); nacc = 0; mx = 0.0; bad = None
        for it in range(20):
            p0 = rngp.normal(size=k)
            H0 = float(jU(jnp.asarray(z, jnp.float32))) + 0.5*np.dot(p0, p0)
            zz, pp = z.copy(), p0.copy()
            g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dtv*g
            for _ in range(L_LEAP - 1):
                zz += dtv*pp
                g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= dtv*g
            zz += dtv*pp
            g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dtv*g
            if not np.isfinite(zz).all():
                bad = 'non-finite'; break
            dH = float(jU(jnp.asarray(zz, jnp.float32))) + 0.5*np.dot(pp, pp) - H0
            mx = max(mx, abs(dH))
            if np.log(rnga.random()) < -dH:
                z = zz; nacc += 1
        rate = nacc/20
        print('  scan dt=%.3f acc=%.2f max|dH|=%.2f %s'
              % (dtv, rate, mx, bad or 'ok'), flush=True)
        if bad is None and mx < 5.0 and rate >= 0.5:
            good.append(dtv)
        if bad is not None or mx > 20.0:
            print('  -> 稳定性边界已到，停止扫描', flush=True)
            break
    return max(good) if good else 0.05

def subspace_hmc(XMAP, PW, k):
    """ 在 k 维白化坐标里跑 HMC：
    哈密顿 H(z,p) = U(z) + ½‖p‖²（单位质量）；
    每次提议做 L 步 leapfrog（辛积分器，可逆+保体积 → MH 正确性），
    以 min(1, e^{−ΔH}) 接受。dt 固定取 min(DT0, 稳定性扫描的 DT_MAX)——
    生产版在此之上再用 dual-averaging 自适应（目标接受 0.75）+ 异常防护，
    demo 用固定 dt 保持主线清晰。nan 的 ΔH 视为发散提议：拒绝并计数。"""
    gU = jit(lambda z: grad(lambda zz: Uz(zz, XMAP, PW))(z))
    jU = jit(lambda z: Uz(z, XMAP, PW))
    _ = gU(jnp.zeros(k)); jax.block_until_ready(_)      # 触发编译
    print('  U(z) compiled (%.0fs)' % (time.time()-T0), flush=True)

    print('== Step C0: 固定步长稳定性扫描 ==', flush=True)
    DT_MAX = stability_scan(XMAP, PW, k)
    dt = min(DT0, DT_MAX)
    print('  采用 dt = min(%.2f, DT_MAX=%.3f) = %.3f' % (DT0, DT_MAX, dt), flush=True)

    rngp = np.random.default_rng(1000)                  # 动量噪声
    rnga = np.random.default_rng(2000)                  # 接受/拒绝均匀数
    z = np.zeros(k, np.float64)                         # 从 MAP（z=0）出发
    zs, accs, dHs, ndiv = [], [], [], 0
    for it in range(NPROP):
        # ---- 7.1 采样动量 p ~ N(0, I)，记 H0 ----
        p0 = rngp.normal(size=k)
        H0 = float(jU(jnp.asarray(z, jnp.float32))) + 0.5*np.dot(p0, p0)
        # ---- 7.2 leapfrog：L 步辛积分（半步动量 / 全步位置 交替）----
        zz, pp = z.copy(), p0.copy()
        g = np.asarray(gU(jnp.asarray(zz, jnp.float32)))
        pp = pp - 0.5*dt*g
        for _ in range(L_LEAP - 1):
            zz = zz + dt*pp
            g = np.asarray(gU(jnp.asarray(zz, jnp.float32)))
            pp = pp - dt*g
        zz = zz + dt*pp
        g = np.asarray(gU(jnp.asarray(zz, jnp.float32)))
        pp = pp - 0.5*dt*g
        # ---- 7.3 Metropolis 接受判定：α = min(1, exp(−(H1−H0))) ----
        H1 = float(jU(jnp.asarray(zz, jnp.float32))) + 0.5*np.dot(pp, pp)
        dH = H1 - H0
        if not np.isfinite(dH):
            ndiv += 1                                   # 发散提议：拒绝并计数
            dH = np.inf
            ok = False
        else:
            ok = bool(np.log(rnga.random()) < -dH)
            if ok:
                z = zz
        accs.append(ok); dHs.append(dH if np.isfinite(dH) else 50.0)
        # ---- 7.4 收集样本（burn-in 后每 THIN 个提议存一个 z）----
        if it >= BURN and (it - BURN) % THIN == 0:
            zs.append(z.astype(np.float32))
        if it % 20 == 0:
            print('  prop %3d acc=%.2f dH=%+.2f dt=%.3f |z|=%.2f'
                  % (it, np.mean(accs), dHs[-1], dt, np.linalg.norm(z)), flush=True)
    print('  chain: nprop=%d rate=%.3f divergent=%d samples=%d'
          % (NPROP, np.mean(accs), ndiv, len(zs)), flush=True)
    return np.stack(zs), np.array(accs), np.array(dHs)

# ================================================================== 第 8 部分 =
#        Step D：后验预测（与 SGLD demo 相同的评估/作图流程）
# ============================================================================

def build_eval_rows(n_show=8):
    data = scipy.io.loadmat('data_Ex.mat')
    arr = np.asarray(data['u_1_test'], np.float32)
    wall = np.asarray(data['w'], np.float32)
    tsel = np.linspace(0, T_STUD, 33); xsel = np.linspace(0, L_DOMAIN, 33)
    it = np.round(tsel/T_STUD*272).astype(int); ix = np.round(xsel/L_DOMAIN*160).astype(int)
    rows, truth = [], []
    for s in range(n_show):
        for a in range(33):
            for b in range(33):
                rows.append((s, tsel[a], xsel[b])); truth.append(arr[s, it[a], ix[b]])
    rows = np.array(rows, np.float32); truth = np.array(truth, np.float32)
    u0s = np.stack([arr[int(r[0])][0, ::4] for r in rows]).astype(np.float32)
    ws = wall[[int(r[0]) for r in rows]]
    ev = dict(f=-u0s, u=u0s, t=rows[:, 1], x=rows[:, 2], w=ws)
    m_x1 = np.abs(rows[:, 2] - 1.0) < 1e-4
    return ev, truth, m_x1

def posterior_predict(theta_samples, ev):
    """ θ 样本（已映射回全参数空间）→ 每条评估行的后验均值/标准差。"""
    fA, uA = jnp.asarray(ev['f']), jnp.asarray(ev['u'])
    tA, xA, wA = jnp.asarray(ev['t']), jnp.asarray(ev['x']), jnp.asarray(ev['w'])
    row_pred = jit(lambda xv: vmap(
        lambda f, u, t, x, w: student_op(UNF(xv), f, u, t, x, w),
        in_axes=(0, 0, 0, 0, 0))(fA, uA, tA, xA, wA))
    mu = None; sq = None; k = 0
    for xv in theta_samples:
        p = np.asarray(row_pred(jnp.asarray(xv, jnp.float32)), np.float32)
        mu = p if mu is None else mu + p
        sq = p*p if sq is None else sq + p*p
        k += 1
    return mu/k, np.sqrt(np.maximum(sq/k - (mu/k)**2, 0.0))

def picp_report(mu, sd, truth, t_rows):
    from scipy.stats import norm
    bands = {'in[0,.009]': t_rows <= 0.009,
             'bound[.009,.011]': (t_rows > 0.009) & (t_rows <= 0.011),
             'extrap(.011,.02]': t_rows > 0.011}
    relL2 = float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))
    print('  后验均值 relL2 (all bands) = %.4f' % relL2, flush=True)
    for name, m in bands.items():
        y, m_, s_ = truth[m], mu[m], sd[m]
        p90 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.95)*s_))
        p95 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.975)*s_))
        print('  %-18s n=%5d PICP90=%.3f PICP95=%.3f mean_sd=%.4f'
              % (name, m.sum(), p90, p95, float(s_.mean())), flush=True)

# ================================================================== 第 9 部分 =
#                                  主流程
# ============================================================================

KD_G = None; RES_G = None

def main():
    global KD_G, RES_G, UNF
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    print('devices: %s' % jax.devices(), flush=True)

    # ---- 9.1 准备：数据 + KMeans 压缩初始化（与 student_PI_1 相同入口）----
    KD, RES = build_data()
    KD_G, RES_G = KD, RES
    with open('teacher_model_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = prune(bp0, tp0, 50)
    xr, unf = ravel_pytree(p0)
    UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)
    print('student d=%d | KD rows=%d | RES rows=%d' %
          (x0.shape[0], KD['f'].shape[0], RES['f'].shape[0]), flush=True)

    # ---- 9.2 Step 0：MAP 预热 ----
    x_map = adam_map(x0)
    print('MAP done (%.0fs)' % (time.time()-T0), flush=True)

    # ---- 9.3 Step A：SGD 轨迹快照 ----
    snaps = collect_snapshots(x_map)
    print('snapshots: %s (%.0fs)' % (snaps.shape, time.time()-T0), flush=True)

    # ---- 9.4 Step B：PCA 白化子空间 ----
    Pw, lam = pca_subspace(x_map, snaps, K_SUB)

    # ---- 9.5 Step C：子空间精确 HMC ----
    zs, accs, dHs = subspace_hmc(jnp.asarray(x_map), jnp.asarray(Pw), K_SUB)

    # ---- 9.6 Step D：z→θ 映射、后验预测与校准 ----
    theta_samples = [np.asarray(x_map + Pw @ z, np.float32) for z in zs]
    ev, truth, m_x1 = build_eval_rows()
    mu, sd = posterior_predict(theta_samples, ev)
    print('== subspace-HMC posterior predictive ==', flush=True)
    picp_report(mu, sd, truth, ev['t'])

    # ---- 9.7 σ(t) 剖面图 + 样本轨迹诊断 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tvals = ev['t'][m_x1]; order = np.argsort(tvals)
    axes[0].plot(tvals[order], sd[m_x1][order], 'o-', ms=3)
    axes[0].axvline(TAU, color='gray', ls='--', label=r'$T^{teacher}$')
    axes[0].set_xlabel('t'); axes[0].set_ylabel('posterior sd'); axes[0].legend()
    axes[0].set_title('subspace-HMC: sd(t) @ x=1')
    axes[1].plot(np.linalg.norm(zs - zs.mean(0), axis=1), lw=1)
    axes[1].set_xlabel('sample'); axes[1].set_title(r'|z - mean(z)| (chain mixing)')
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'subhmc_pi1_result.png')
    plt.savefig(out, dpi=110); plt.close()
    np.savez(os.path.join(OUT_DIR, 'subhmc_pi1_result.npz'),
             zs=zs, acc=accs, dH=dHs, lam=lam, Pw=Pw, xmap=x_map,
             mu=mu, sd=sd, truth=truth, t=ev['t'], x=ev['x'])
    print('saved -> %s | SUBHMC-DEMO-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
