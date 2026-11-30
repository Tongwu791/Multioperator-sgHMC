#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 全空间 sgHMC demo（poly，weight-decay 先验版）
 —— Fine-tuning(KD-only) 初始化 + 零中心 weight decay 先验，无 MAP、无收缩先验
================================================================================

【方案（对照 reSGMCMC 的设定）】
  Step 1  Fine-tuning：学生（KMeans 压缩初始化）只用【KD 蒸馏标签】训练
          （10·MSE_kd，Adam lr=1e-4×5000 步）→ 得到贴近教师的学生参数 θ_ft；
  Step 2  采样能量（SSE 求和形式，与 SSE 版一致）：
          U(θ) = SSE_N·(10·MSE_kd + 1·MSE_res) + 0.5·λ_wd·‖θ‖²
          —— 先验是【零中心 weight decay】（reSGMCMC 的 wdecay 角色），
             不再有 θ_MAP 与收缩先验；λ_wd = 1/mean(θ_ft²)（与训练后参数
             尺度匹配：先验每坐标 sd ≈ 参数本身的典型幅度）；
  Step 3  sgHMC：与 SSE 最优配置完全相同（m=0.9、η=2e-6、T=0.01、V=0.1、
          GCAP=300 绝对裁剪似然梯度；先验梯度 λ_wd·θ 精确不裁剪）。
          物理项保留在采样能量中（外推段的唯一信息源）。

【与 shrinkage 版的区别】
  shrinkage 版：先验 N(θ_MAP, 1/λ_c)——需要 MAP；本版：先验 N(0, 1/λ_wd)——
  只需要参数本身的尺度，reSGMCMC 在 CIFAR 上正是这种设定（wdecay=25）。

【运行】服务器仓库根目录：
  python experiments/demo/full_sghmc_wd_demo_poly.py --gpu 0   （约 2–3 分钟）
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
#           固定参数（与 SSE 最优版一致，仅先验/初始化不同）
# ============================================================================
ALPHA_C, BETA_C = -1.0, -1.0
TAU, T_STUD, L_DOMAIN, M_SENS, K_GRID = 0.01, 0.02, 2.0, 41, 18
W_RES = 0.1

NKD_SEEDS, N_RES = 250, 100000
FT_STEPS = 5000                      # Fine-tuning 步数（KD-only）
LR_FT = 1e-4
BATCH_KD, BATCH_RES = 20000, 20000

SIGK2 = SIGR2 = 0.05                 # 似然 = 10·kd + 1·res（对齐训练权重）
SSE_N = 184500                       # 似然求和缩放（reSGMCMC loss*total）

MOMENTUM, ETA, TEMP = 0.9, 2e-6, 0.01
VFIX = 0.1                           # V 人工固定（仓库做法）
GCAP = 300.0                         # 似然梯度绝对裁剪
SG_STEPS, SG_BURN, SG_THIN = 2400, 800, 10

LAMWD = None                         # weight-decay 先验精度：Fine-tune 后按参数尺度定

# ================================================================== 第 2 部分 =
#       模型 / 压缩 / 数据（与 full_sghmc_demo_poly.py 逐字一致）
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

FE_init, FE = MLP([2, 100, 100, 100, 100, 100, 100, 100])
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
    s = student_op(p, ab, u, t, x, w)
    s_t = grad(lambda tt: student_op(p, ab, u, tt, x, w))(t)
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

KD_G = None; RES_G = None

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
    RES = dict(u=u0r, y=tr, s=np.sin(tr[:, 1]).astype(np.float32), w=wv,
               ab=np.tile(np.array([ALPHA_C, BETA_C], np.float32), (N_RES, 1)))
    return KD, RES

# ================================================================== 第 3 部分 =
#     小批量 MSE / 似然梯度 / 评估接口
# ============================================================================

UNF = None

def kd_mse_mb(p, kidx):
    u = jnp.asarray(KD_G['u'])[kidx]; y = jnp.asarray(KD_G['y'])[kidx]
    s = jnp.asarray(KD_G['s'])[kidx]; w = jnp.asarray(KD_G['w'])[kidx]
    ab = jnp.asarray(KD_G['ab'])[kidx]
    pr = vmap(student_op, in_axes=(None, 0, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pr - s) ** 2)

def res_mse_mb(p, ridx):
    u = jnp.asarray(RES_G['u'])[ridx]; y = jnp.asarray(RES_G['y'])[ridx]
    s = jnp.asarray(RES_G['s'])[ridx]; w = jnp.asarray(RES_G['w'])[ridx]
    ab = jnp.asarray(RES_G['ab'])[ridx]
    r = vmap(res_row, in_axes=(None, 0, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)

# 似然 = 10·kd + 1·res（σ²=0.05 固定）；SSE_N 在采样循环里乘
U_lik = jit(lambda x, ki, ri: 0.5*kd_mse_mb(UNF(x), ki)/SIGK2
             + W_RES*0.5*res_mse_mb(UNF(x), ri)/SIGR2)
gU = jit(grad(U_lik))

def build_eval_rows(n_show=8):
    data = scipy.io.loadmat('data_test_poly.mat')
    arr = np.asarray(data['u'], np.float32)[0:50]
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
    m_x1 = np.abs(rows[:, 2] - 1.0) < 1e-4
    return ev, truth, m_x1

def posterior_predict(theta_samples, ev):
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    uA, tA, xA, wA = (jnp.asarray(ev[k]) for k in ('u', 't', 'x', 'w'))
    row_pred = jit(lambda xv: vmap(
        lambda u, t, x, w: student_op(UNF(xv), ab, u, t, x, w),
        in_axes=(0, 0, 0, 0))(uA, tA, xA, wA))
    mu = None; sq = None; kk = 0
    for xv in theta_samples:
        p = np.asarray(row_pred(jnp.asarray(xv, jnp.float32)), np.float32)
        mu = p if mu is None else mu + p
        sq = p*p if sq is None else sq + p*p
        kk += 1
    return mu/kk, np.sqrt(np.maximum(sq/kk - (mu/kk)**2, 0.0))

def picp_report(mu, sd, truth, t_rows):
    from scipy.stats import norm
    bands = {'in[0,.009]': t_rows <= 0.009,
             'bound[.009,.011]': (t_rows > 0.009) & (t_rows <= 0.011),
             'extrap(.011,.02]': t_rows > 0.011}
    relL2 = float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))
    print('  relL2 = %.4f' % relL2, flush=True)
    for name, m in bands.items():
        y, m_, s_ = truth[m], mu[m], sd[m]
        p90 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.95)*s_))
        p95 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.975)*s_))
        print('  %-18s n=%5d PICP90=%.3f PICP95=%.3f mean_sd=%.4f'
              % (name, m.sum(), p90, p95, float(s_.mean())), flush=True)

# ================================================================== 第 4 部分 =
#     Step 1：Fine-tuning——只用 KD 标签把学生拉近教师
# ============================================================================

def finetune_kd_only(x0, steps=FT_STEPS, lr=LR_FT, seed=7):
    """ KD-only 微调：loss = 10·MSE_kd（不含物理残差、不含先验）。
    目标是"贴近教师"的函数拟合，物理约束完全交给采样阶段的能量。"""
    loss = jit(lambda x, ki: 10.0*kd_mse_mb(UNF(x), ki))
    gl = jit(grad(loss))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(seed)
    x = x0
    nkd = KD_G['u'].shape[0]
    for it in range(1, steps + 1):
        key, k1 = random.split(key)
        ki = random.choice(k1, nkd, (min(BATCH_KD, nkd),), replace=False)
        g = gl(x, ki)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - lr*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 1000 == 0:
            print('  ft it=%4d kd_loss=%.4f' % (it, float(loss(x, ki))), flush=True)
    return np.asarray(x, np.float32)

# ================================================================== 第 5 部分 =
#     Step 3：sgHMC（SSE + T=0.01 + 零中心 weight-decay 先验）
# ============================================================================

def sghmc_chain_wd(x_ft, lamwd, seed=11):
    """ 与 SSE 版相同的 sgHMC；唯一区别：先验梯度 = λ_wd·θ（零中心，
    精确不裁剪），链从 θ_ft 出发（不再有 θ_MAP 参照，改监控 ‖θ−θ_ft‖）。"""
    alpha_ = 1.0 - MOMENTUM
    beta_ = 0.5 * VFIX * ETA
    assert beta_ < alpha_ * 0.5, 'Momentum is too large'
    sigma_ = np.sqrt(2.0 * ETA * (alpha_ - beta_))
    scale_ = sigma_ * np.sqrt(TEMP)
    print('  sgHMC: eta=%.1e alpha=%.2f beta=%.1e scale=%.1e lamwd=%.1e'
          % (ETA, alpha_, beta_, scale_, lamwd), flush=True)

    x = jnp.asarray(x_ft, jnp.float32)
    v = np.zeros_like(x_ft, np.float32)
    rngxi = np.random.default_rng(1000)
    key = random.PRNGKey(seed)
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    samples, log_disp, log_norm = [], [], []
    for it in range(SG_STEPS):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g_lik = np.asarray(gU(x, ki, ri), np.float32) * SSE_N
        gn = np.linalg.norm(g_lik)
        if not np.isfinite(gn):
            raise RuntimeError('gradient non-finite at step %d' % it)
        if gn > GCAP:
            g_lik = g_lik * (GCAP / gn)
        g = g_lik + lamwd * np.asarray(x)          # weight-decay 先验梯度（精确）
        xi = rngxi.normal(size=x.shape[0]).astype(np.float32)
        v = MOMENTUM * v - ETA * g + scale_ * xi
        x = jnp.asarray(np.asarray(x) + v)
        if it % 100 == 0:
            log_disp.append(float(np.linalg.norm(np.asarray(x) - x_ft)))
            log_norm.append(float(np.linalg.norm(np.asarray(x))))
            print('  it=%4d |g_lik|=%.1e |theta|=%.2f |x-ft|=%.3f'
                  % (it, gn, log_norm[-1], log_disp[-1]), flush=True)
        if it >= SG_BURN and (it - SG_BURN) % SG_THIN == 0:
            samples.append(np.asarray(x, np.float32))
    print('  chain: samples=%d |x-ft|: %.3f→%.3f |theta|: %.2f→%.2f'
          % (len(samples), log_disp[0], log_disp[-1], log_norm[0], log_norm[-1]), flush=True)
    return np.stack(samples), log_disp, log_norm

# ================================================================== 第 6 部分 =
#                                  主流程
# ============================================================================

def main():
    global KD_G, RES_G, UNF, LAMWD
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--lamwd', type=float, default=0,
                    help='>0 覆盖 weight-decay 先验精度（默认 T/mean(θ_ft²)）')
    args = ap.parse_args()
    print('devices: %s | (alpha,beta)=(%g,%g)' % (jax.devices(), ALPHA_C, BETA_C), flush=True)

    # ---- 6.1 数据 + KMeans 压缩初始化 ----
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

    # ---- 6.2 Step 1：KD-only Fine-tuning ----
    x_ft = finetune_kd_only(x0)
    kidx = jnp.arange(KD_G['u'].shape[0]); ridx = jnp.arange(RES_G['u'].shape[0])
    print('  ft done: E_kd=%.2e E_res=%.2e (%.0fs)'
          % (float(kd_mse_mb(UNF(x_ft), kidx)), float(res_mse_mb(UNF(x_ft), ridx)),
             time.time()-T0), flush=True)

    # ---- 6.3 weight-decay 先验精度：按回火分布匹配参数尺度 ----
    # 注意目标是 e^{-U/T}（温度回火）：先验每坐标 sd = √(T/λ_wd) 应等于参数
    # 典型幅度 σ_θ=√mean(θ²) → λ_wd = T/mean(θ²)。首版用 1/mean(θ²)（大 100 倍）
    # 导致先验力 λ‖θ‖≈1276 ≫ 裁剪似然力 300，链被拖向 0、FT 成果被摧毁。
    LAMWD = TEMP / float(np.mean(np.asarray(x_ft)**2))
    if args.lamwd > 0:
        LAMWD = args.lamwd
    print('  lamwd = T/mean(theta_ft^2) = %.2e  (|theta_ft|=%.2f)'
          % (LAMWD, float(np.linalg.norm(x_ft))), flush=True)

    # ---- 6.4 Fine-tune-only 对照基准 ----
    ev0, truth0, _ = build_eval_rows()
    mu_ft, _ = posterior_predict([x_ft], ev0)
    print('FT-only relL2 = %.4f'
          % float(np.sqrt(np.mean((mu_ft - truth0)**2))/np.sqrt(np.mean(truth0**2))),
          flush=True)

    # ---- 6.5 Step 3：sgHMC（weight-decay 先验版）----
    samples, log_disp, log_norm = sghmc_chain_wd(x_ft, LAMWD)

    # ---- 6.6 后验预测与校准 ----
    ev, truth, m_x1 = build_eval_rows()
    mu, sd = posterior_predict(samples, ev)
    print('== full-space sgHMC(poly, weight-decay prior) posterior predictive ==', flush=True)
    picp_report(mu, sd, truth, ev['t'])

    # ---- 6.7 诊断图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tvals = ev['t'][m_x1]; order = np.argsort(tvals)
    axes[0].plot(tvals[order], sd[m_x1][order], 'o-', ms=3)
    axes[0].axvline(TAU, color='gray', ls='--', label=r'$T^{teacher}$')
    axes[0].set_xlabel('t'); axes[0].set_ylabel('posterior sd'); axes[0].legend()
    axes[0].set_title('sgHMC(wd prior): sd(t) @ x=1')
    axes[1].plot(log_disp, lw=1, label=r'$\|\theta-\theta_{ft}\|$')
    axes[1].plot(log_norm, lw=1, label=r'$\|\theta\|$')
    axes[1].legend(); axes[1].set_title('chain diagnostics')
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'fullsghmc_wd_poly_result.png')
    plt.savefig(out, dpi=110); plt.close()
    np.savez(os.path.join(OUT_DIR, 'fullsghmc_wd_poly_result.npz'),
             samples=samples, mu=mu, sd=sd, truth=truth,
             t=ev['t'], x=ev['x'], log_disp=log_disp, log_norm=log_norm,
             xft=x_ft, lamwd=LAMWD)
    print('saved -> %s | SGHMC-WD-DEMO-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
