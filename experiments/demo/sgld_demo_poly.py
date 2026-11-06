#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 pSGLD demo（poly 版）—— 基于多项式反应算子族新口径的随机梯度朗之万采样
================================================================================

【与旧版 sgld_demo_pi1.py 的差异（依据 experiments/poly_operator/RESULTS_5K_LR4.md）】
  1. Feature 网输入：41 维函数采样 → **(α,β)∈R² 多项式参数**（teacher_poly 的设计）；
     PDE：u_t − u_xx + αu² + βu = sin(x)，残差目标由 e^x 改为 **sin(x)**。
  2. 教师：teacher_model_params.pkl → **teacher_poly_params.pkl**
     （仅 9 个 seen 参数 (α,β)∈{−1,0,1}²、[0,0.01] 数据训练）。
  3. 数据集：diffusion/data_Ex → **data_train_poly / data_test_poly**；
     本 demo 固定在 seen 参数 (α,β)=(−1,−1)（网格块 0），KD 标签由 teacher_poly 生成，
     评估用 data_test_poly part1 块 0 的 50 个新初值。
  4. 学习率：MAP 预热与快照统一 **lr=1e-4**——RESULTS_5K_LR4 §3/§4 的结论：
     聚类初始化臂在 1e-4 下最优（v3 −66%/v5 −67%/E2 −58%），从零臂才需要 1e-3，
     而本 demo 的学生正是 KMeans 聚类初始化。
  5. 噪声底 σ_k²/σ_r²：不再写死旧族常数，改为**在 MAP 处运行时标定**
     （phase2_pi1.py 的做法：σ² = max(E(MAP), floor)），自动适配新数据尺度。

【运行】服务器目录（需 teacher_poly_params.pkl 与 data_test_poly.mat）：
  python experiments/demo/sgld_demo_poly.py --gpu 0        （约 2–3 分钟）
================================================================================
"""
import argparse
import os
import pickle
import sys
import time

for _i, _a in enumerate(sys.argv):          # GPU 选择必须在 import jax 之前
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
#        常量：多项式反应族的物理设定（对照 RESULTS_5K_LR4 §1 的问题设定）
# ============================================================================
# PDE: u_t = u_xx − (αu² + βu) + sin(x)，x∈[0,2]，t∈[0,0.02]；
#      初值 u(x,0)=Σw_k sin(ν_k πx)+1（ν_k∈{1,2,4,6}），边界 u(0,t)=u(2,t)=1。
# 本 demo 固定的 seen 参数（训练网格 {−1,0,1}² 的块 0）：
ALPHA_C, BETA_C = -1.0, -1.0
TAU, T_STUD, L_DOMAIN = 0.01, 0.02, 2.0    # T_teacher / T_stud（不变的时间域约定）
M_SENS, K_GRID = 41, 18                     # 传感器数 / KD 网格时间层数

# --- 采样设定（demo 规模；对齐旧 demo 便于 A/B 比较） ---
NKD_SEEDS, N_RES = 60, 8000
W_RES = 0.1          # 物理项似然权重（对齐 sub_hmc/phase2 的 w_res=0.1）
LAMC  = 500.0        # 收缩先验强度（全参数空间采样的稳定器，角色同子空间版 z~N(0,I)）
LR_MAP = 1e-4        # MAP 预热学习率 —— 新结论：聚类初始化臂 @1e-4 最优
WARM_STEPS, SG_LD_STEPS = 1200, 2400
EPS0, GAMMA = 2e-6, 0.35
BATCH_KD, BATCH_RES = 2048, 1024
GCAP, ALPHA_V = 300.0, 0.99   # 梯度范数裁剪 / pSGLD 预条件器衰减（同旧 demo）
SIGK2 = SIGR2 = None          # 噪声底：MAP 处运行时标定（见第 5 部分）

# ================================================================== 第 2 部分 =
#       模型定义：teacher_poly（feature 输入 = (α,β)）与 KMeans 压缩学生
# ============================================================================

def MLP(layers, activation=jnp.tanh):
    """ Vanilla MLP（无尾激活）。注意 feature 网首层是 2→100（输入维度变了！）。"""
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

# 三网宽度 100×6：feature 输入 2 维（α,β）——这是与旧版最大的结构差异
FE_init, FE = MLP([2, 100, 100, 100, 100, 100, 100, 100])
BR_init, BR = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])
TR_init, TR = MLP([2, 100, 100, 100, 100, 100, 100, 100])

def u_init(x, w):
    """ 参数化初值（ansatz 硬约束部分，不变）。"""
    return (w[0]*jnp.sin(np.pi*x) + w[1]*jnp.sin(2*np.pi*x)
            + w[2]*jnp.sin(4*np.pi*x) + w[3]*jnp.sin(6*np.pi*x) + 1.0)

def ansatz(G, t, x, w):
    """ 硬约束 ansatz（不变）：初边值逐点精确，G 是可学习的修正项。"""
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*G

FEATP = None   # 冻结的 teacher_poly feature 参数（build_data 时载入）

def teacher_op(tp, ab, u, t, x, w):
    """ teacher_poly：门控 I(α,β)·B(u)·T(t,x)。ab = (α,β) 二元组。"""
    fp, bp, tk = tp
    I = FE(fp, ab); B = BR(bp, u) * I; T = TR(tk, jnp.stack([t, x]))
    return ansatz(jnp.sum(B*T), t, x, w)

def student_op(p, ab, u, t, x, w):
    """ poly 版学生：KMeans 压缩的 branch/trunk + 冻结教师 (α,β) feature 门控。
    与 student_poly.py 的 StudentPoly.operator_net 逐字一致。"""
    bp, tk = p
    I = FE(FEATP, ab)
    G = jnp.sum(I * BR(bp, u) * TR(tk, jnp.stack([t, x])))
    return ansatz(G, t, x, w)

def res_row(p, ab, u, t, x, w):
    """ 新残差形式：r = s_t − s_xx + α·s² + β·s（目标 sin(x)）。
    对比旧版 r = s_t − s_xx − s（目标 e^x）——反应项参数化是本质变化。"""
    s    = student_op(p, ab, u, t, x, w)
    s_t  = grad(lambda tt: student_op(p, ab, u, tt, x, w))(t)
    s_xx = grad(grad(lambda xx: student_op(p, ab, u, t, xx, w)))(x)
    return s_t - s_xx + ALPHA_C*s**2 + BETA_C*s

# ================================================================== 第 3 部分 =
#        KMeans(100→50) 压缩（与 notebook/poly 流水线完全一致，未变）
# ============================================================================

def compress(params, layer_idx, n_clusters):
    """ 神经元列聚类合并：入边均值 + 出边求和。"""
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
    """ branch 隐层 0–4、trunk 隐层 0–5 → 45,500 参数学生（feature 网冻结不动）。"""
    for i in range(5):
        bp = compress(bp, i, n)
    for i in range(6):
        tp = compress(tp, i, n)
    return bp, tp

# ================================================================== 第 4 部分 =
#     数据生成（全部变化点）：KD 用 teacher_poly 在 (α,β)=(−1,−1) 出标签；
#     物理配点残差目标 = sin(x)
# ============================================================================

def build_data(rng_seed=42):
    """ KD 集：随机 w → teacher_poly 在 18×41 网格 [0,0.01] 的预测
    （蒸馏标签的"教师想象"来自 9 参数教师，本 demo 固定 α=β=−1）；
    RES 集：t~U[0,0.02]、x~U[0,2] 配点 + 逐点随机 w，标签 = sin(x)（解析源项）。"""
    global FEATP
    with open('teacher_poly_params.pkl', 'rb') as fh:
        tpp = pickle.load(fh)
    FEATP = tpp[0]                                  # 冻结教师 feature 网
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)  # 特征输入：二元组（非函数采样！）
    x = np.linspace(0, L_DOMAIN, M_SENS); t = np.linspace(0, TAU, K_GRID)
    TT, XX = np.meshgrid(t, x)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)
    rng = np.random.default_rng(rng_seed)
    us, ys, ss, ws, abs_ = [], [], [], [], []
    for _ in range(NKD_SEEDS):
        wv = rng.uniform(-1, 1, 4).astype(np.float32)
        u0 = np.asarray(u_init(jnp.asarray(x), jnp.asarray(wv)))
        s = vmap(lambda tt, xx: teacher_op(tpp, ab, jnp.asarray(u0),
                                           tt, xx, jnp.asarray(wv)))(y0[:, 0], y0[:, 1])
        us.append(np.tile(u0, (len(y0), 1))); ys.append(y0)
        ss.append(np.asarray(s, np.float32)); ws.append(np.tile(wv, (len(y0), 1)))
        abs_.append(np.tile(np.array([ALPHA_C, BETA_C], np.float32), (len(y0), 1)))
    KD = dict(u=np.concatenate(us), y=np.concatenate(ys), s=np.concatenate(ss).ravel(),
              w=np.concatenate(ws), ab=np.concatenate(abs_))
    tr = np.random.default_rng(0).uniform(size=(N_RES, 2)).astype(np.float32)
    tr[:, 0] *= T_STUD; tr[:, 1] *= L_DOMAIN
    wv = (2*np.random.default_rng(1).uniform(size=(N_RES, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, L_DOMAIN, M_SENS)
    u0r = (1.0 + wv[:, 0:1]*np.sin(np.pi*xs)[None, :] + wv[:, 1:2]*np.sin(2*np.pi*xs)[None, :]
           + wv[:, 2:3]*np.sin(4*np.pi*xs)[None, :] + wv[:, 3:4]*np.sin(6*np.pi*xs)[None, :]
           ).astype(np.float32)
    RES = dict(u=u0r, y=tr, s=np.sin(tr[:, 1]).astype(np.float32), w=wv,     # 标签 sin(x)!
               ab=np.tile(np.array([ALPHA_C, BETA_C], np.float32), (N_RES, 1)))
    return KD, RES

# ================================================================== 第 5 部分 =
#        能量与小批量梯度；σ_k²/σ_r² 在 MAP 处运行时标定（phase2 做法）
# ============================================================================
# U(x) = 0.5·MSE_kd/σ_k² + 0.1·0.5·MSE_res/σ_r² + 0.5·λ_c·‖x−x_MAP‖²
# σ_k² = max(E_kd(x_MAP), 1e-4)、σ_r² = max(E_res(x_MAP), 1.0)：
# 用 MAP 处的残差水平当噪声底——自动适配新数据（旧版写死 1e-2/1e2 对应旧族尺度）。

UNF = None; CENTER = None
KD_G = None; RES_G = None

def kd_mse(p, kidx):
    u = jnp.asarray(KD_G['u'])[kidx]; y = jnp.asarray(KD_G['y'])[kidx]
    s = jnp.asarray(KD_G['s'])[kidx]; w = jnp.asarray(KD_G['w'])[kidx]
    ab = jnp.asarray(KD_G['ab'])[kidx]
    pr = vmap(student_op, in_axes=(None, 0, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pr - s) ** 2)

def res_mse(p, ridx):
    u = jnp.asarray(RES_G['u'])[ridx]; y = jnp.asarray(RES_G['y'])[ridx]
    s = jnp.asarray(RES_G['s'])[ridx]; w = jnp.asarray(RES_G['w'])[ridx]
    ab = jnp.asarray(RES_G['ab'])[ridx]
    r = vmap(res_row, in_axes=(None, 0, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)

def make_energy():
    def U(x, kidx, ridx):
        p = UNF(x)
        return (0.5*kd_mse(p, kidx)/SIGK2 + W_RES*0.5*res_mse(p, ridx)/SIGR2
                + 0.5*LAMC*jnp.sum((x - CENTER)**2))
    return U

# ================================================================== 第 6 部分 =
#     MAP 预热（Adam，lr=1e-4 —— RESULTS_5K_LR4：聚类臂最优学习率）
# ============================================================================

def adam_warmup(x0, steps=WARM_STEPS, seed=7):
    """ 小批量 Adam 下降能量。注意 lr=1e-4：聚类初始化的微调偏好温和步长
    （RESULTS_5K_LR4 §3：1e-3 下聚类臂误差翻倍；从零臂才需要 1e-3）。"""
    global CENTER, SIGK2, SIGR2
    CENTER = x0                       # 预热阶段先验中心跟随起点（等效只优化似然）
    U = make_energy()
    # 临时用占位 σ 让 U 可编译（预热后重新标定）
    globals()['SIGK2'] = 1.0; globals()['SIGR2'] = 1.0
    gU = jit(grad(U))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(seed)
    x = x0
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    for it in range(1, steps + 1):
        key, k1, k2 = random.split(key, 3)
        kidx = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ridx = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gU(x, kidx, ridx)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - LR_MAP*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 400 == 0:
            print('  warmup it=%4d U=%.4f' % (it, float(U(x, kidx, ridx))), flush=True)
    # --- 在 MAP 处标定噪声底（phase2_pi1 的 SIGK/SIGR 逻辑） ---
    kidx = jnp.arange(nkd); ridx = jnp.arange(nres)
    ek = float(kd_mse(UNF(x), kidx)); er = float(res_mse(UNF(x), ridx))
    globals()['SIGK2'] = max(ek, 1e-4)
    globals()['SIGR2'] = max(er, 1.0)
    print('  sigma calibration @MAP: E_kd=%.2e E_res=%.2e -> sig_k2=%.2e sig_r2=%.2e'
          % (ek, er, SIGK2, SIGR2), flush=True)
    return np.asarray(x, np.float32)

# ================================================================== 第 7 部分 =
#                     pSGLD 主循环（与旧版相同的算法，新能量上）
# ============================================================================

def sgld_chain(x_map, seed=11):
    """ 预条件 SGLD：v←αv+(1−α)g²，M=1/(√v+ε)，x←x−ε(M⊙g)+√(2εM)·η；
    梯度范数裁剪 GCAP=300；ε 多项式衰减。逐行注释见旧版 sgld_demo_pi1.py
    （算法未变，变的是能量定义与数据）。"""
    U = make_energy()
    gU = jit(grad(U))
    x = jnp.asarray(x_map)
    v = jnp.zeros_like(x)
    samples, log_g = [], []
    key = random.PRNGKey(seed)
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    for t in range(SG_LD_STEPS):
        eps = EPS0 / (1.0 + t/1000.0)**GAMMA
        key, k1, k2, k3 = random.split(key, 4)
        kidx = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ridx = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gU(x, kidx, ridx)
        g = g * jnp.minimum(1.0, GCAP / jnp.linalg.norm(g))
        v = ALPHA_V*v + (1-ALPHA_V)*g*g
        Ms = 1.0/(jnp.sqrt(v) + 1e-8)
        x = x - eps*(Ms*g) + jnp.sqrt(2.0*eps*Ms)*random.normal(k3, x.shape)
        if t % 100 == 0:
            log_g.append(float(jnp.linalg.norm(g)))
        if t >= 800 and (t - 800) % 10 == 0:
            samples.append(np.asarray(x, np.float32))
        if t % 400 == 0:
            print('  sgld t=%4d eps=%.2e |g|=%.1f' % (t, eps, log_g[-1]), flush=True)
    return np.stack(samples)

# ================================================================== 第 8 部分 =
#      评估与作图：data_test_poly part1 块 0（(α,β)=(−1,−1) 的 50 个新初值）
# ============================================================================

def build_eval_rows(n_show=8):
    """ 与旧版同构的 33×33 评估网格；数据源换成 data_test_poly（273×161）。
    坦率说明：UQ 评估的带划分沿用旧口径 in/bound/extrap（以 0.009/0.011 分带）。"""
    data = scipy.io.loadmat('data_test_poly.mat')
    arr = np.asarray(data['u'], np.float32)[0:50]        # part1 块 0 = seen (−1,−1)
    wall = np.asarray(data['w'], np.float32)
    tsel = np.linspace(0, T_STUD, 33); xsel = np.linspace(0, L_DOMAIN, 33)
    it = np.round(tsel/T_STUD*272).astype(int); ix = np.round(xsel/L_DOMAIN*160).astype(int)
    rows, truth = [], []
    for s in range(n_show):
        for a in range(33):
            for b in range(33):
                rows.append((s, tsel[a], xsel[b])); truth.append(arr[s, it[a], ix[b]])
    rows = np.array(rows, np.float32); truth = np.array(truth, np.float32)
    u0s = np.stack([arr[int(r[0])][0, ::4] for r in rows]).astype(np.float32)  # 161→41 传感器
    ws = wall[[int(r[0]) for r in rows]]
    ev = dict(u=u0s, t=rows[:, 1], x=rows[:, 2], w=ws)
    m_x1 = np.abs(rows[:, 2] - 1.0) < 1e-4
    return ev, truth, m_x1

def posterior_predict(samples, ev):
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    uA, tA, xA, wA = (jnp.asarray(ev[k]) for k in ('u', 't', 'x', 'w'))
    row_pred = jit(lambda xv: vmap(
        lambda u, t, x, w: student_op(UNF(xv), ab, u, t, x, w),
        in_axes=(0, 0, 0, 0))(uA, tA, xA, wA))
    mu = None; sq = None; k = 0
    for xv in samples:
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
    global KD_G, RES_G, UNF, CENTER
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    print('devices: %s | (alpha,beta)=(%g,%g)' % (jax.devices(), ALPHA_C, BETA_C), flush=True)

    # 9.1 数据 + KMeans 压缩初始化（teacher_poly → 45,500 参数学生）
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

    # 9.2 MAP 预热（lr=1e-4）+ σ 标定
    x_map = adam_warmup(x0)
    CENTER = jnp.asarray(x_map)
    print('MAP done (%.0fs)' % (time.time()-T0), flush=True)

    # 9.3 pSGLD 采样
    samples = sgld_chain(x_map)
    print('SGLD samples=%d (%.0fs)' % (len(samples), time.time()-T0), flush=True)

    # 9.4 后验预测与校准
    ev, truth, m_x1 = build_eval_rows()
    mu, sd = posterior_predict(samples, ev)
    print('== pSGLD(poly) posterior predictive ==', flush=True)
    picp_report(mu, sd, truth, ev['t'])

    # 9.5 σ(t) 剖面图
    plt.figure(figsize=(6, 4))
    tv = ev['t'][m_x1]; o = np.argsort(tv)
    plt.plot(tv[o], sd[m_x1][o], 'o-', ms=3, label='pSGLD sd(t) @ x=1')
    plt.axvline(TAU, color='gray', ls='--', label=r'$T^{teacher}=0.01$')
    plt.xlabel('t'); plt.ylabel('posterior sd'); plt.legend(); plt.tight_layout()
    out = os.path.join(OUT_DIR, 'sgld_poly_sigma_t.png')
    plt.savefig(out, dpi=110); plt.close()
    print('saved -> %s | SGLD-POLY-DEMO-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
