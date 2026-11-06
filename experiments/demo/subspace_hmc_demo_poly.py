#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 子空间 HMC demo（poly 版）—— 多项式反应算子族新口径下的子空间贝叶斯推断
================================================================================

【与旧版 subspace_hmc_demo_pi1.py 的差异（依据 experiments/poly_operator/RESULTS_5K_LR4.md）】
  1. Feature 网输入 41 维函数采样 → (α,β)∈R²；PDE 残差 −s 换成 +αs²+βs，
     残差目标 e^x → sin(x)；教师换 teacher_poly_params.pkl（9 参数网格训练）。
  2. 本 demo 固定 seen 参数 (α,β)=(−1,−1)（网格块 0）：KD 标签 = teacher_poly 在
     该参数下 [0,0.01] 的预测；评估 = data_test_poly part1 块 0（50 个新初值）。
  3. MAP 预热与快照轨迹 lr 统一 1e-4（RESULTS_5K_LR4 §3：聚类初始化臂的最优学习率；
     旧版 1e-4/1e-3 的选择依据是新文档给出的 lr×初始化乘性交互）。
  4. σ_k²/σ_r² 改为 MAP 处运行时标定（phase2_pi1 做法），适配新数据尺度。

【流程（不变的四步，能量换新）】
  Step A  SGD 轨迹快照 → Step B PCA 白化基 P_w=V_k√λ_k →
  Step C0 固定步长稳定性扫描 → Step C 子空间精确 HMC（leapfrog+MH）→
  Step D  z→θ 映射，后验预测 UQ（PICP/σ(t)）。

【运行】服务器目录（需 teacher_poly_params.pkl 与 data_test_poly.mat）：
  python experiments/demo/subspace_hmc_demo_poly.py --gpu 0   （约 3–4 分钟）
================================================================================
"""
import argparse
import os
import pickle
import sys
import time

for _i, _a in enumerate(sys.argv):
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
#                          常量（poly 新口径 + demo 规模）
# ============================================================================
ALPHA_C, BETA_C = -1.0, -1.0             # 固定的 seen 参数（训练网格块 0）
TAU, T_STUD, L_DOMAIN, M_SENS, K_GRID = 0.01, 0.02, 2.0, 41, 18
NKD_SEEDS, N_RES = 60, 8000
W_RES = 0.1
LR_MAP = 1e-4                            # RESULTS_5K_LR4：聚类臂最优 lr
WARM_STEPS = 1200
SNAP_STEPS, SNAP_EVERY, SNAP_LR = 1500, 30, 1e-4   # 快照轨迹（同 lr=1e-4）
SNAP_SEED = 99
K_SUB = 10                                # 子空间维数
NPROP, BURN, THIN = 100, 20, 2
L_LEAP, DT0 = 12, 0.1
BATCH_KD, BATCH_RES = 2048, 1024
SIGK2 = SIGR2 = None                      # MAP 处运行时标定

# ================================================================== 第 2 部分 =
#        模型：teacher_poly（feature 输入 (α,β)）与 KMeans 压缩学生
#        （与 sgld_demo_poly.py 第 2–3 部分逐字一致；详细注释见该文件）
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

FE_init, FE = MLP([2, 100, 100, 100, 100, 100, 100, 100])        # ← feature 输入 2 维
BR_init, BR = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])
TR_init, TR = MLP([2, 100, 100, 100, 100, 100, 100, 100])

def u_init(x, w):
    return (w[0]*jnp.sin(np.pi*x) + w[1]*jnp.sin(2*np.pi*x)
            + w[2]*jnp.sin(4*np.pi*x) + w[3]*jnp.sin(6*np.pi*x) + 1.0)

def ansatz(G, t, x, w):
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*G

FEATP = None

def teacher_op(tp, ab, u, t, x, w):
    fp, bp, tk = tp
    I = FE(fp, ab); B = BR(bp, u) * I; T = TR(tk, jnp.stack([t, x]))
    return ansatz(jnp.sum(B*T), t, x, w)

def student_op(p, ab, u, t, x, w):
    bp, tk = p
    I = FE(FEATP, ab)
    G = jnp.sum(I * BR(bp, u) * TR(tk, jnp.stack([t, x])))
    return ansatz(G, t, x, w)

def res_row(p, ab, u, t, x, w):
    """ poly 残差：r = s_t − s_xx + αs² + βs（目标 sin x）。"""
    s    = student_op(p, ab, u, t, x, w)
    s_t  = grad(lambda tt: student_op(p, ab, u, tt, x, w))(t)
    s_xx = grad(grad(lambda xx: student_op(p, ab, u, t, xx, w)))(x)
    return s_t - s_xx + ALPHA_C*s**2 + BETA_C*s

def compress(params, layer_idx, n_clusters):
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
#     数据生成（poly 版：teacher_poly 标签 + sin(x) 残差目标；详解见 sgld_demo_poly）
# ============================================================================

def build_data(rng_seed=42):
    global FEATP
    with open('teacher_poly_params.pkl', 'rb') as fh:
        tpp = pickle.load(fh)
    FEATP = tpp[0]
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    x = np.linspace(0, L_DOMAIN, M_SENS); t = np.linspace(0, TAU, K_GRID)
    TT, XX = np.meshgrid(t, x)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)
    rng = np.random.default_rng(rng_seed)
    us, ys, ss, ws = [], [], [], []
    for _ in range(NKD_SEEDS):
        wv = rng.uniform(-1, 1, 4).astype(np.float32)
        u0 = np.asarray(u_init(jnp.asarray(x), jnp.asarray(wv)))
        s = vmap(lambda tt, xx: teacher_op(tpp, ab, jnp.asarray(u0),
                                           tt, xx, jnp.asarray(wv)))(y0[:, 0], y0[:, 1])
        us.append(np.tile(u0, (len(y0), 1))); ys.append(y0)
        ss.append(np.asarray(s, np.float32)); ws.append(np.tile(wv, (len(y0), 1)))
    KD = dict(u=np.concatenate(us), y=np.concatenate(ys), s=np.concatenate(ss).ravel(),
              w=np.concatenate(ws))
    tr = np.random.default_rng(0).uniform(size=(N_RES, 2)).astype(np.float32)
    tr[:, 0] *= T_STUD; tr[:, 1] *= L_DOMAIN
    wv = (2*np.random.default_rng(1).uniform(size=(N_RES, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, L_DOMAIN, M_SENS)
    u0r = (1.0 + wv[:, 0:1]*np.sin(np.pi*xs)[None, :] + wv[:, 1:2]*np.sin(2*np.pi*xs)[None, :]
           + wv[:, 2:3]*np.sin(4*np.pi*xs)[None, :] + wv[:, 3:4]*np.sin(6*np.pi*xs)[None, :]
           ).astype(np.float32)
    RES = dict(u=u0r, y=tr, s=np.sin(tr[:, 1]).astype(np.float32), w=wv)
    return KD, RES

# ================================================================== 第 4 部分 =
#   全批能量（子空间 HMC 用精确梯度）：σ 在 MAP 处标定后经全局变量生效
# ============================================================================
UNF = None
KD_G = None; RES_G = None
CHUNK = 4000

def kd_sse_chunk(p):
    U_ = jnp.asarray(KD_G['u']); Y_ = jnp.asarray(KD_G['y'])
    S_ = jnp.asarray(KD_G['s']); W_ = jnp.asarray(KD_G['w'])
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    tot = 0.0
    for i in range(0, U_.shape[0], CHUNK):
        j = min(i + CHUNK, U_.shape[0])
        pr = vmap(student_op, in_axes=(None, None, 0, 0, 0, 0))(
            p, ab, U_[i:j], Y_[i:j, 0], Y_[i:j, 1], W_[i:j])
        tot = tot + jnp.sum((pr - S_[i:j]) ** 2)
    return tot / U_.shape[0]

def res_sse_chunk(p):
    U_ = jnp.asarray(RES_G['u']); Y_ = jnp.asarray(RES_G['y'])
    S_ = jnp.asarray(RES_G['s']); W_ = jnp.asarray(RES_G['w'])
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    tot = 0.0
    for i in range(0, U_.shape[0], CHUNK):
        j = min(i + CHUNK, U_.shape[0])
        r = vmap(res_row, in_axes=(None, None, 0, 0, 0, 0))(
            p, ab, U_[i:j], Y_[i:j, 0], Y_[i:j, 1], W_[i:j])
        tot = tot + jnp.sum((r - S_[i:j]) ** 2)
    return tot / U_.shape[0]

def Uz(z, XMAP, PW):
    """ 子空间势能（sub_hmc.py 同式，σ 换成 poly 标定值）：
    θ = θ_MAP + P_w·z；U = E_kd/2σ_k² + 0.1·E_res/2σ_r² + ½‖z‖²。"""
    p = UNF(XMAP + PW @ z)
    return (0.5*kd_sse_chunk(p)/globals()['SIGK2']
            + W_RES*0.5*res_sse_chunk(p)/globals()['SIGR2']
            + 0.5*jnp.sum(z*z))

# ================================================================== 第 5 部分 =
#        MAP 预热 + σ 标定 + 小批量损失（快照轨迹用）
# ============================================================================

def kd_mse_mb(p, kidx):
    u = jnp.asarray(KD_G['u'])[kidx]; y = jnp.asarray(KD_G['y'])[kidx]
    s = jnp.asarray(KD_G['s'])[kidx]; w = jnp.asarray(KD_G['w'])[kidx]
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    pr = vmap(student_op, in_axes=(None, None, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pr - s) ** 2)

def res_mse_mb(p, ridx):
    u = jnp.asarray(RES_G['u'])[ridx]; y = jnp.asarray(RES_G['y'])[ridx]
    s = jnp.asarray(RES_G['s'])[ridx]; w = jnp.asarray(RES_G['w'])[ridx]
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    r = vmap(res_row, in_axes=(None, None, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)

def adam_map(x0, steps=WARM_STEPS, lr=LR_MAP, seed=7):
    """ MAP 预热（lr=1e-4，聚类臂最优）；结束后在 MAP 处标定 σ_k²/σ_r²。"""
    loss = jit(lambda x, ki, ri: 0.5*kd_mse_mb(UNF(x), ki) + W_RES*0.5*res_mse_mb(UNF(x), ri))
    gl = jit(grad(loss))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(seed); x = x0
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    for it in range(1, steps + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - lr*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 400 == 0:
            print('  map it=%4d loss=%.4f' % (it, float(loss(x, ki, ri))), flush=True)
    ek = float(kd_mse_mb(UNF(x), jnp.arange(nkd)))
    er = float(res_mse_mb(UNF(x), jnp.arange(nres)))
    globals()['SIGK2'] = max(ek, 1e-4)
    globals()['SIGR2'] = max(er, 1.0)
    print('  sigma @MAP: E_kd=%.2e E_res=%.2e -> sig_k2=%.2e sig_r2=%.2e'
          % (ek, er, SIGK2, SIGR2), flush=True)
    return np.asarray(x, np.float32)

# ================================================================== 第 6 部分 =
#     Step A：SGD 轨迹快照（lr=1e-4，对齐 RESULTS_5K_LR4 聚类臂口径）
# ============================================================================

def collect_snapshots(x_map):
    """ 一条小批量 Adam 轨迹（ens5 训练形式 10√kd+√res），每 30 步存快照 → 50 个。
    轨迹围绕众数游走，其主方向 = 后验方差最大的方向（子空间的来源）。"""
    loss = jit(lambda x, ki, ri: 10.0*jnp.sqrt(kd_mse_mb(UNF(x), ki))
               + jnp.sqrt(res_mse_mb(UNF(x), ri)))
    gl = jit(grad(loss))
    m = jnp.zeros_like(x_map); v = jnp.zeros_like(x_map)
    x = jnp.asarray(x_map)
    key = random.PRNGKey(SNAP_SEED)
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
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
    return np.stack(snaps)

def pca_subspace(x_map, snaps, k):
    """ PCA（以 MAP 为中心）→ 白化基 P_w = V_k·√λ_k（z~N(0,I) ⟺ 子空间高斯先验）。"""
    Xc = snaps.astype(np.float64) - x_map[None, :].astype(np.float64)
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = sv**2 / (Xc.shape[0] - 1)
    cum = np.cumsum(lam/lam.sum())
    print('  PCA: top-k cum var = %s' %
          ' '.join('k=%d:%.3f' % (kk, cum[kk-1]) for kk in (1, 2, 5, 10, min(25, len(cum)))), flush=True)
    print('  sqrt(lambda_1..%d) = %s' % (k, np.round(np.sqrt(lam[:k]), 3).tolist()), flush=True)
    Pw = (Vt[:k].T * np.sqrt(lam[:k])[None, :]).astype(np.float32)
    return Pw, lam[:k]

# ================================================================== 第 7 部分 =
#  Step C0 稳定性扫描 + Step C 子空间 HMC（算法与旧版一致；注释详解见旧版）
# ============================================================================

def stability_scan(XMAP, PW, k):
    """ 候选 dt 逐一试探：取 max|dH|<5 且接受率≥0.5 的最大者。
    存在原因（生产 RUN-1 教训）：白化后 λ_1 可能比其余方向大一个量级，
    盲目取大 dt 会让 leapfrog 数值发散。"""
    gU = jit(lambda z: grad(lambda zz: Uz(zz, XMAP, PW))(z))
    jU = jit(lambda z: Uz(z, XMAP, PW))
    rngp = np.random.default_rng(777); rnga = np.random.default_rng(888)
    good = []
    for dtv in (0.05, 0.1, 0.2, 0.3, 0.5):
        z = np.zeros(k); nacc = 0; mx = 0.0; bad = None
        for _ in range(20):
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
        print('  scan dt=%.3f acc=%.2f max|dH|=%.2f %s' % (dtv, rate, mx, bad or 'ok'), flush=True)
        if bad is None and mx < 5.0 and rate >= 0.5:
            good.append(dtv)
        if bad is not None or mx > 20.0:
            print('  -> 稳定性边界已到，停止扫描', flush=True)
            break
    return max(good) if good else 0.05

def subspace_hmc(XMAP, PW, k):
    """ k 维白化坐标里的精确 HMC：leapfrog + Metropolis；nan ΔH 判发散（拒绝并计数）。"""
    gU = jit(lambda z: grad(lambda zz: Uz(zz, XMAP, PW))(z))
    jU = jit(lambda z: Uz(z, XMAP, PW))
    _ = gU(jnp.zeros(k)); jax.block_until_ready(_)
    print('  U(z) compiled (%.0fs)' % (time.time()-T0), flush=True)

    DT_MAX = stability_scan(XMAP, PW, k)
    dt = min(DT0, DT_MAX)
    print('  采用 dt = min(%.2f, DT_MAX=%.3f) = %.3f' % (DT0, DT_MAX, dt), flush=True)

    rngp = np.random.default_rng(1000); rnga = np.random.default_rng(2000)
    z = np.zeros(k, np.float64)
    zs, accs, dHs, ndiv = [], [], [], 0
    for it in range(NPROP):
        p0 = rngp.normal(size=k)
        H0 = float(jU(jnp.asarray(z, jnp.float32))) + 0.5*np.dot(p0, p0)
        zz, pp = z.copy(), p0.copy()
        g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dt*g
        for _ in range(L_LEAP - 1):
            zz += dt*pp
            g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= dt*g
        zz += dt*pp
        g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dt*g
        H1 = float(jU(jnp.asarray(zz, jnp.float32))) + 0.5*np.dot(pp, pp)
        dH = H1 - H0
        if not np.isfinite(dH):
            ndiv += 1; dH = np.inf; ok = False
        else:
            ok = bool(np.log(rnga.random()) < -dH)
            if ok:
                z = zz
        accs.append(ok); dHs.append(dH if np.isfinite(dH) else 50.0)
        if it >= BURN and (it - BURN) % THIN == 0:
            zs.append(z.astype(np.float32))
        if it % 20 == 0:
            print('  prop %3d acc=%.2f dH=%+.2f |z|=%.2f'
                  % (it, np.mean(accs), dHs[-1], np.linalg.norm(z)), flush=True)
    print('  chain: nprop=%d rate=%.3f divergent=%d samples=%d'
          % (NPROP, np.mean(accs), ndiv, len(zs)), flush=True)
    return np.stack(zs), np.array(accs), np.array(dHs)

# ================================================================== 第 8 部分 =
#        Step D：后验预测（data_test_poly part1 块 0，前 8 个新初值）
# ============================================================================

def build_eval_rows(n_show=8):
    data = scipy.io.loadmat('data_test_poly.mat')
    arr = np.asarray(data['u'], np.float32)[0:50]     # (α,β)=(−1,−1) 的 50 个新初值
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
    ev = dict(u=u0s, t=rows[:, 1], x=rows[:, 2], w=ws)
    return ev, truth, (np.abs(rows[:, 2] - 1.0) < 1e-4)

def posterior_predict(theta_samples, ev):
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    uA, tA, xA, wA = (jnp.asarray(ev[k]) for k in ('u', 't', 'x', 'w'))
    row_pred = jit(lambda xv: vmap(
        lambda u, t, x, w: student_op(UNF(xv), ab, u, t, x, w),
        in_axes=(0, 0, 0, 0))(uA, tA, xA, wA))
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
    print('  后验均值 relL2 = %.4f' % relL2, flush=True)
    for name, m in bands.items():
        y, m_, s_ = truth[m], mu[m], sd[m]
        p90 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.95)*s_))
        p95 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.975)*s_))
        print('  %-18s n=%5d PICP90=%.3f PICP95=%.3f mean_sd=%.4f'
              % (name, m.sum(), p90, p95, float(s_.mean())), flush=True)

# ================================================================== 第 9 部分 =
#                                  主流程
# ============================================================================

def main():
    global KD_G, RES_G, UNF
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    print('devices: %s | (alpha,beta)=(%g,%g)' % (jax.devices(), ALPHA_C, BETA_C), flush=True)

    # 9.1 数据 + KMeans 压缩初始化
    KD, RES = build_data()
    KD_G, RES_G = KD, RES
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = prune(bp0, tp0, 50)
    xr, unf = ravel_pytree(p0)
    UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)
    print('student d=%d | KD rows=%d | RES rows=%d' %
          (x0.shape[0], KD['u'].shape[0], RES['u'].shape[0]), flush=True)

    # 9.2 MAP（lr=1e-4）+ σ 标定
    x_map = adam_map(x0)
    print('MAP done (%.0fs)' % (time.time()-T0), flush=True)

    # 9.3 Step A 快照 → Step B PCA
    snaps = collect_snapshots(x_map)
    print('snapshots: %s (%.0fs)' % (snaps.shape, time.time()-T0), flush=True)
    Pw, lam = pca_subspace(x_map, snaps, K_SUB)

    # 9.4 Step C0 扫描 + Step C HMC
    zs, accs, dHs = subspace_hmc(jnp.asarray(x_map), jnp.asarray(Pw), K_SUB)

    # 9.5 Step D 后验预测
    theta_samples = [np.asarray(x_map + Pw @ z, np.float32) for z in zs]
    ev, truth, m_x1 = build_eval_rows()
    mu, sd = posterior_predict(theta_samples, ev)
    print('== subspace-HMC(poly) posterior predictive ==', flush=True)
    picp_report(mu, sd, truth, ev['t'])

    # 9.6 诊断图
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tv = ev['t'][m_x1]; o = np.argsort(tv)
    axes[0].plot(tv[o], sd[m_x1][o], 'o-', ms=3)
    axes[0].axvline(TAU, color='gray', ls='--', label=r'$T^{teacher}$')
    axes[0].set_xlabel('t'); axes[0].set_ylabel('posterior sd'); axes[0].legend()
    axes[0].set_title('subspace-HMC(poly): sd(t) @ x=1')
    axes[1].plot(np.linalg.norm(zs - zs.mean(0), axis=1), lw=1)
    axes[1].set_xlabel('sample'); axes[1].set_title(r'|z - mean(z)| (mixing)')
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'subhmc_poly_result.png')
    plt.savefig(out, dpi=110); plt.close()
    np.savez(os.path.join(OUT_DIR, 'subhmc_poly_result.npz'),
             zs=zs, acc=accs, dH=dHs, lam=lam, mu=mu, sd=sd, truth=truth,
             t=ev['t'], x=ev['x'])
    print('saved -> %s | SUBHMC-POLY-DEMO-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
