#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""充分预算 + robust 重标定下的 pSGLD 复检（修复此前 σ_r²=9.85e3 的失配）。

三处升级（对照 sgld_demo_poly 的 demo 预算）：
  1. warmup：1200 步 → **5000 步**（= 流水线聚类臂的标准预算），且改用
     ens5 训练形式 10√kd + √res（对两项都稳健，不再用占位 σ 的能量）；
  2. σ 标定：全批均方差（被重尾爆点主导，minibatch 46 vs 全批 9850）
     → **逐行平方误差的中位数**（robust；对 <1% 的 s_xx 爆点不敏感），
     σ_k² 下界 1e-4、σ_r² 下界 1.0；
  3. 采样链：2400 步 → **12000 步**（burn-in 3000、thin 20 → 450 个后验样本），
     并记录 ‖θ−θ_MAP‖ 轨迹以检验链的平稳性（是否被约束在后验集中区）。

用法：python experiments/demo/verify_sgld_full.py --gpu 0 [--temp 1.0]
"""
import os, sys, time
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sgld_demo_poly as D

T0 = time.time()
WARM = 5000            # warmup 步数（= 流水线预算）
CHAIN = 12000          # 采样链步数
BURN, THIN = 3000, 20  # burn-in 与稀化 → (CHAIN-BURN)/THIN = 450 个样本
BATCH_KD, BATCH_RES = 2048, 1024

# ---------------------------------------------------------------- 工具 --
def relL2(mu, truth):
    return float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))

# ------------------------------------------------- 第 1 步：充分 warmup --
def warmup_ens5(x0, seed=7):
    """5000 步小批量 Adam，损失 = 10√E_kd + √E_res（ens5/快照轨迹的训练形式；
    该形式对两项按 RMSE 加权，物理项不会被重尾均方差淹没，是流水线验证过的配方）。"""
    loss = jit(lambda x, ki, ri: 10.0*jnp.sqrt(D.kd_mse(D.UNF(x), ki))
               + jnp.sqrt(D.res_mse(D.UNF(x), ri)))
    gl = jit(grad(loss))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(seed); x = x0
    nkd, nres = D.KD_G['u'].shape[0], D.RES_G['u'].shape[0]
    for it in range(1, WARM + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - D.LR_MAP*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 1000 == 0:
            print('  warm it=%4d loss=%.4f' % (it, float(loss(x, ki, ri))), flush=True)
    return np.asarray(x, np.float32)

# ------------------------------------- 第 2 步：robust σ 标定（中位数） --
def robust_sigma(x_map):
    """逐行平方误差的中位数（而非均值）作为噪声底：
    重尾下均值被 <1% 的爆点占据（此前 minibatch 46 vs 全批 9850 的元凶），
    中位数刻画"典型"误差水平，与似然的高斯假设更相容。"""
    def rows_res(p):
        U_ = jnp.asarray(D.RES_G['u']); Y_ = jnp.asarray(D.RES_G['y'])
        S_ = jnp.asarray(D.RES_G['s']); W_ = jnp.asarray(D.RES_G['w'])
        ab = jnp.asarray([D.ALPHA_C, D.BETA_C], jnp.float32)
        out = []
        for i in range(0, U_.shape[0], 2000):
            j = min(i + 2000, U_.shape[0])
            r = vmap(D.res_row, in_axes=(None, None, 0, 0, 0, 0))(
                p, ab, U_[i:j], Y_[i:j, 0], Y_[i:j, 1], W_[i:j])
            out.append(np.asarray((r - S_[i:j])**2, np.float64))
        return np.concatenate(out)
    def rows_kd(p):
        U_ = jnp.asarray(D.KD_G['u']); Y_ = jnp.asarray(D.KD_G['y'])
        S_ = jnp.asarray(D.KD_G['s']); W_ = jnp.asarray(D.KD_G['w'])
        ab = jnp.asarray([D.ALPHA_C, D.BETA_C], jnp.float32)
        out = []
        for i in range(0, U_.shape[0], 4000):
            j = min(i + 4000, U_.shape[0])
            pr = vmap(D.student_op, in_axes=(None, None, 0, 0, 0, 0))(
                p, ab, U_[i:j], Y_[i:j, 0], Y_[i:j, 1], W_[i:j])
            out.append(np.asarray((pr - S_[i:j])**2, np.float64))
        return np.concatenate(out)
    p = D.UNF(jnp.asarray(x_map))
    rk = rows_kd(p); rr = rows_res(p)
    med_k, med_r = float(np.median(rk)), float(np.median(rr))
    D.SIGK2 = max(med_k, 1e-4)
    D.SIGR2 = max(med_r, 1.0)
    print('  robust sigma: kd median=%.3e (mean=%.3e, p99=%.3e) -> sig_k2=%.3e'
          % (med_k, rk.mean(), np.percentile(rk, 99), D.SIGK2), flush=True)
    print('                res median=%.3e (mean=%.3e, p99=%.3e) -> sig_r2=%.3e'
          % (med_r, rr.mean(), np.percentile(rr, 99), D.SIGR2), flush=True)
    print('  physics weight now = 0.1/(2*%.1f) = %.2e (was 5.1e-6)'
          % (D.SIGR2, 0.1/(2*D.SIGR2)), flush=True)

# ------------------------------------------------- 第 3 步：长链 pSGLD --
def tempered_chain(x_map, TEMP, seed=11):
    """12k 步回火 pSGLD（噪声 √T 缩放；漂移项同已验证稳定的预条件形式）。
    记录 ‖θ−θ_MAP‖ 每 500 步的值用于平稳性检查。"""
    U = D.make_energy()
    gU = jit(grad(U))
    x = jnp.asarray(x_map)
    v = jnp.zeros_like(x)
    kept, drift = [], []
    key = random.PRNGKey(seed)
    nkd, nres = D.KD_G['u'].shape[0], D.RES_G['u'].shape[0]
    for t in range(CHAIN):
        eps = D.EPS0 / (1.0 + t/1000.0)**D.GAMMA
        key, k1, k2, k3 = random.split(key, 4)
        kidx = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ridx = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gU(x, kidx, ridx)
        g = g * jnp.minimum(1.0, D.GCAP / jnp.linalg.norm(g))
        v = D.ALPHA_V*v + (1-D.ALPHA_V)*g*g
        Ms = 1.0/(jnp.sqrt(v) + 1e-8)
        x = x - eps*(Ms*g) + jnp.sqrt(2.0*eps*TEMP*Ms)*random.normal(k3, x.shape)
        if t % 500 == 0:
            drift.append(float(jnp.linalg.norm(x - jnp.asarray(x_map))))
        if t >= BURN and (t - BURN) % THIN == 0:
            kept.append(np.asarray(x, np.float32))
        if t % 2000 == 0:
            print('  chain t=%5d |x-xMAP|=%.2f' % (t, drift[-1]), flush=True)
    return np.stack(kept), drift

# ------------------------------------------------------------- 主流程 --
def main():
    from scipy.stats import norm
    ap = argparse.ArgumentParser() if False else None
    TEMP = 1.0
    for _i, _a in enumerate(sys.argv):
        if _a == '--temp':
            TEMP = float(sys.argv[_i + 1])
    gpu = '0'
    for _i, _a in enumerate(sys.argv):
        if _a == '--gpu':
            gpu = sys.argv[_i + 1]
    print('devices: %s | temp=%g' % (jax.devices(), TEMP), flush=True)

    KD, RES = D.build_data()
    D.KD_G, D.RES_G = KD, RES
    import pickle
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = D.prune(bp0, tp0, 50)
    from jax.flatten_util import ravel_pytree
    xr, unf = ravel_pytree(p0)
    D.UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)
    print('student d=%d' % x0.shape[0], flush=True)

    # 1) 充分 warmup（5000 步 ens5 形式）
    x_map = warmup_ens5(x0)
    D.CENTER = jnp.asarray(x_map)
    # 2) robust σ 标定
    robust_sigma(x_map)

    # 3) MAP 基线
    ev, truth, m_x1 = D.build_eval_rows()
    truth_sd = float(truth.std())
    mu_map, _ = D.posterior_predict(np.asarray(x_map)[None, :], ev)
    print('MAP(5000 warm) relL2 = %.4f' % relL2(mu_map, truth), flush=True)

    # 4) 长链采样 + 评估
    samples, drift = tempered_chain(x_map, TEMP)
    print('samples=%d | drift |x-xMAP| every500: %s'
          % (len(samples), np.round(drift, 1).tolist()), flush=True)
    mu, sd = D.posterior_predict(samples, ev)
    z95 = norm.ppf(0.975)
    bands = {'in': ev['t'] <= 0.009, 'bound': (ev['t'] > 0.009) & (ev['t'] <= 0.011),
             'extrap': ev['t'] > 0.011}
    print('== pSGLD(full) T=%g posterior predictive ==' % TEMP, flush=True)
    print('  posterior mean relL2 = %.4f (MAP %.4f)' % (relL2(mu, truth), relL2(mu_map, truth)), flush=True)
    for b, m in bands.items():
        picp90 = float(np.mean(np.abs(truth[m] - mu[m]) <= norm.ppf(0.95)*sd[m]))
        mpiw = float(np.mean(2*z95*sd[m]))/truth_sd
        print('  %-7s PICP90=%.3f PICP95=%.3f mean_sd=%.4f MPIW95n=%.2f'
              % (b, picp90,
                 float(np.mean(np.abs(truth[m] - mu[m]) <= z95*sd[m])),
                 float(sd[m].mean()), mpiw), flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    tv = ev['t'][m_x1]; o = np.argsort(tv)
    plt.plot(tv[o], sd[m_x1][o], 'o-', ms=3, label='pSGLD(full) sd(t)')
    plt.axvline(D.TAU, color='gray', ls='--')
    plt.xlabel('t'); plt.ylabel('sd'); plt.legend(); plt.tight_layout()
    out = os.path.join(D.OUT_DIR, 'sgld_full_T%g.png' % TEMP)
    plt.savefig(out, dpi=110); plt.close()
    print('saved -> %s | FULL-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
