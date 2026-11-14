#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""同思路修复下的 sgHMC 复检：能否跑通？

sgHMC = 仓库最初方案（BAOAB 分裂的欠阻尼朗之万 + 动量 + 梯度噪声校正，
Chen-Fox-Guestrin 2014 / _phase1/sghmc.py 的 run_chain_mass），全参数空间
生产级实证 R-hat>3（README）。本脚本给它套上救活 pSGLD 的同一套三件套：
  1. 充分 warmup（5000 步 ens5，MAP relL2≈0.045）；
  2. 中位数 σ 标定（σ_k²≈2e-4 / σ_r²≈36）；
  3. 温度回火（动量 OU 噪声方差按 T 缩放：var = (1-cf²)·m·T + 2h²·Bhat）。
另加步长稳定性探测（BAOAB 的 kick 步长 h 与 pSGLD 的 ε 尺度不同，需独立选）。

对照基准：pSGLD 同配置 T=0.01 → 均值 relL2=0.067 / PICP 0.69/0.85/0.86。
用法：python experiments/demo/verify_sghmc_full.py --gpu 0 [--temps 1.0,0.01]
"""
import os, sys, time, pickle
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, random
from jax.flatten_util import ravel_pytree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sgld_demo_poly as D
import verify_sgld_full as F

T0 = time.time()
CHAIN, BURN, SAMPLE_EVERY = 12000, 3000, 20
GAMMA = 2.0          # 摩擦系数（phase2 生产值）
EPS_FLOOR = 1e-14


def relL2(mu, truth):
    return float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))


def estimate_mass(gU, x_map, key0, n=120, bk=D.BATCH_KD, br=D.BATCH_RES):
    """对角质量 m = 1/sqrt(E[g²])（phase2_pi1 的做法）：120 个小批量梯度平均。
    大梯度（陡）维 → 小质量 → 慢速移动；平坦维 → 大质量 → 加速混合。"""
    g2 = None
    key = key0
    nkd, nres = D.KD_G['u'].shape[0], D.RES_G['u'].shape[0]
    for _ in range(n):
        key, k1, k2 = random.split(key, 3)
        kidx = random.choice(k1, nkd, (bk,), replace=False)
        ridx = random.choice(k2, nres, (br,), replace=False)
        g = np.asarray(gU(jnp.asarray(x_map), kidx, ridx), np.float64)
        g2 = g*g if g2 is None else g2 + g*g
    nu = np.maximum(g2/n, 1e-10)
    m = np.clip(1.0/np.sqrt(nu), 1e-8, 1e8)
    print('  mass quantiles(1/25/50/75/99) = %s'
          % np.round(np.percentile(m, [1, 25, 50, 75, 99]), 4).tolist(), flush=True)
    return m


def sghmc_chain(gU, x_map, m, h, TEMP, seed=11):
    """回火预条件 BAOAB sgHMC（逐行镜像 _phase1/sghmc.py 的 run_chain_mass，
    唯一改动 = OU 噪声方差乘 T）：
        p ← p − (h/2)·g ; x ← x + (h/2)·(p/m)
        p ← cf·p + sqrt((1−cf²)·m·T + 2h²·Bhat)·η     (cf = e^{−γh})
        x ← x + (h/2)·(p/m) ; p ← p − (h/2)·g(new x)
    Bhat = 小批量梯度噪声的对角估计（RMSProp 式滑动平均），消失于全批极限。"""
    d = x_map.shape[0]
    x = np.asarray(x_map, np.float64).copy()
    p = np.zeros(d)
    rng = np.random.default_rng(seed)
    g_ema = np.zeros(d); Bhat = np.zeros(d)
    rho1, rho2 = 0.9, 0.99
    samples, drift = [], []
    nkd, nres = D.KD_G['u'].shape[0], D.RES_G['u'].shape[0]
    key = random.PRNGKey(77)
    cf_full = None
    def mb_grad(xv):
        nonlocal key
        key, k1, k2 = random.split(key, 3)
        kidx = random.choice(k1, nkd, (D.BATCH_KD,), replace=False)
        ridx = random.choice(k2, nres, (D.BATCH_RES,), replace=False)
        g = np.asarray(gU(jnp.asarray(xv, jnp.float32), kidx, ridx), np.float64)
        nrm = np.linalg.norm(g)
        return g * min(1.0, D.GCAP / nrm) if nrm > D.GCAP else g
    for k in range(CHAIN):
        g = mb_grad(x)
        g_ema = rho2*g_ema + (1-rho2)*g
        Bhat = rho1*Bhat + (1-rho1)*(g - g_ema)**2
        # ---- BAOAB ----
        p = p - 0.5*h*g
        x = x + 0.5*h*(p/m)
        cf = np.exp(-GAMMA*h)
        var_z = (1 - cf*cf)*m*TEMP + 2.0*h*h*Bhat
        p = cf*p + np.sqrt(np.maximum(var_z, EPS_FLOOR))*rng.normal(size=d)
        x = x + 0.5*h*(p/m)
        p = p - 0.5*h*mb_grad(x)
        if not (np.isfinite(x).all() and np.isfinite(p).all()):
            print('  DIVERGED at step %d' % k, flush=True)
            return None, drift, k
        if k % 500 == 0:
            drift.append(float(np.linalg.norm(x - x_map)))
        if k >= BURN and (k - BURN) % SAMPLE_EVERY == 0:
            samples.append(x.astype(np.float32))
    return np.stack(samples), drift, CHAIN


def main():
    temps = [1.0, 0.01]
    for _i, _a in enumerate(sys.argv):
        if _a == '--temps':
            temps = [float(v) for v in sys.argv[_i + 1].split(',')]
    print('devices: %s | temps=%s' % (jax.devices(), temps), flush=True)

    KD, RES = D.build_data()
    D.KD_G, D.RES_G = KD, RES
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = D.prune(bp0, tp0, 50)
    xr, unf = ravel_pytree(p0)
    D.UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)

    x_map = F.warmup_ens5(x0)
    D.CENTER = jnp.asarray(x_map)
    F.robust_sigma(x_map)
    U = D.make_energy()
    gU = jit(grad(U))

    # ---- 步长稳定性探测（短链 300 步，看是否发散/漂移过快） ----
    m = estimate_mass(gU, np.asarray(x_map), random.PRNGKey(123))
    h_sel = None
    for h in (1e-4, 3e-5, 1e-5):
        samp, drift, nk = sghmc_chain(gU, np.asarray(x_map), m, h, TEMP=0.01, seed=5) \
            if False else (None, None, None)
        # 用轻量探测：直接跑 300 步版（复用主函数不便，改为快速手写探针）
        x = np.asarray(x_map, np.float64).copy(); p = np.zeros_like(x)
        rng = np.random.default_rng(5)
        key = random.PRNGKey(77); ok = True
        nkd, nres = D.KD_G['u'].shape[0], D.RES_G['u'].shape[0]
        cf = np.exp(-GAMMA*h)
        for k in range(300):
            key, k1, k2 = random.split(key, 3)
            kidx = random.choice(k1, nkd, (D.BATCH_KD,), replace=False)
            ridx = random.choice(k2, nres, (D.BATCH_RES,), replace=False)
            g = np.asarray(gU(jnp.asarray(x, jnp.float32), kidx, ridx), np.float64)
            nrm = np.linalg.norm(g)
            if nrm > D.GCAP:
                g = g * (D.GCAP / nrm)
            p = p - 0.5*h*g; x = x + 0.5*h*(p/m)
            var_z = max(1 - cf*cf, 0.0)*m*0.01
            p = cf*p + np.sqrt(np.maximum(var_z, EPS_FLOOR))*rng.normal(size=x.shape[0])
            x = x + 0.5*h*(p/m)
            p = p - 0.5*h*g      # 近似：复用同一步梯度做闭合踢（探针足够）
            if not np.isfinite(x).all() or np.linalg.norm(x - x_map) > 300:
                ok = False; break
        print('  probe h=%.0e: ok=%s |x-xMAP|=%.1f' % (h, ok, float(np.linalg.norm(x - x_map))), flush=True)
        if ok and h_sel is None:
            h_sel = h
    if h_sel is None:
        h_sel = 1e-5
    print('  采用 h = %.0e' % h_sel, flush=True)

    # ---- 正式链（各温度） ----
    ev, truth, m_x1 = D.build_eval_rows()
    from scipy.stats import norm
    z95, z90 = norm.ppf(0.975), norm.ppf(0.95)
    bands = {'in': ev['t'] <= 0.009, 'bound': (ev['t'] > 0.009) & (ev['t'] <= 0.011),
             'extrap': ev['t'] > 0.011}
    mu_map, _ = D.posterior_predict(np.asarray(x_map)[None, :], ev)
    print('MAP relL2 = %.4f' % relL2(mu_map, truth), flush=True)
    for TEMP in temps:
        samples, drift, nk = sghmc_chain(gU, np.asarray(x_map), m, h_sel, TEMP)
        if samples is None:
            print('T=%g: DIVERGED at %d' % (TEMP, nk), flush=True)
            continue
        mu, sd = D.posterior_predict(samples, ev)
        print('== sgHMC T=%g: %d samples, drift |x-xMAP| every500: %s'
              % (TEMP, len(samples), np.round(drift, 1).tolist()), flush=True)
        print('  posterior mean relL2 = %.4f' % relL2(mu, truth), flush=True)
        for b, mm in bands.items():
            picp90 = float(np.mean(np.abs(truth[mm] - mu[mm]) <= z90*sd[mm]))
            mpiw = float(np.mean(2*z95*sd[mm]))/float(truth.std())
            print('  %-7s PICP90=%.3f mean_sd=%.4f MPIW95n=%.2f'
                  % (b, picp90, float(sd[mm].mean()), mpiw), flush=True)
    print('SGHMC-FULL-DONE %.0fs' % (time.time()-T0), flush=True)


if __name__ == '__main__':
    main()
