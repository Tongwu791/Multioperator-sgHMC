#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""温度扫描：回火 pSGLD（x ← x − εM⊙g + √(2εT·M)·η，目标 exp(−U/T)）。

T=1 即原 pSGLD（已知漂移，relL2=4.79）；T→0 退化为已验证稳定的纯预条件 SGD
（relL2≈0.26）。扫描 T ∈ {1, 0.3, 0.1, 0.03, 0.01}，寻找"均值不漂 + 区间有信息量"
的运行点（若存在），并与子空间 HMC 对比校准质量。"""
import os, sys, time
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sgld_demo_poly as D

T0 = time.time()

def tempered_chain(x_map, TEMP, seed=11):
    """回火 pSGLD：噪声按 √T 缩放，漂移项与去噪对照臂逐字一致（数值稳定已验证）。"""
    U = D.make_energy()
    gU = jit(grad(U))
    x = jnp.asarray(x_map)
    v = jnp.zeros_like(x)
    kept = []
    key = random.PRNGKey(seed)
    nkd, nres = D.KD_G['u'].shape[0], D.RES_G['u'].shape[0]
    for t in range(D.SG_LD_STEPS):
        eps = D.EPS0 / (1.0 + t/1000.0)**D.GAMMA
        key, k1, k2, k3 = random.split(key, 4)
        kidx = random.choice(k1, nkd, (D.BATCH_KD,), replace=False)
        ridx = random.choice(k2, nres, (D.BATCH_RES,), replace=False)
        g = gU(x, kidx, ridx)
        g = g * jnp.minimum(1.0, D.GCAP / jnp.linalg.norm(g))
        v = D.ALPHA_V*v + (1-D.ALPHA_V)*g*g
        Ms = 1.0/(jnp.sqrt(v) + 1e-8)
        x = x - eps*(Ms*g) + jnp.sqrt(2.0*eps*TEMP*Ms)*random.normal(k3, x.shape)
        if t >= 800 and (t - 800) % 10 == 0:
            kept.append(np.asarray(x, np.float32))
    return np.stack(kept)

def relL2(mu, truth):
    return float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))

def main():
    from scipy.stats import norm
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
    x_map = D.adam_warmup(x0)
    D.CENTER = jnp.asarray(x_map)
    ev, truth, _ = D.build_eval_rows()
    t_rows = ev['t']
    truth_sd = float(truth.std())
    z95 = norm.ppf(0.975)
    bands = {'in': t_rows <= 0.009, 'bound': (t_rows > 0.009) & (t_rows <= 0.011),
             'extrap': t_rows > 0.011}
    print('truth_sd=%.3f | MAP relL2 see above' % truth_sd, flush=True)
    print('%-6s %-8s %-8s | %-28s | %-28s' %
          ('T', 'relL2', 'drift?', 'PICP90 in/bound/ext', 'MPIW95n in/bound/ext'), flush=True)
    for TEMP in (1.0, 0.3, 0.1, 0.03, 0.01):
        kept = tempered_chain(x_map, TEMP)
        mu, sd = D.posterior_predict(kept, ev)
        r2 = relL2(mu, truth)
        picp = [float(np.mean(np.abs(truth[m] - mu[m]) <= norm.ppf(0.95)*sd[m])) for m in bands.values()]
        mpiw = [float(np.mean(2*z95*sd[m]))/truth_sd for m in bands.values()]
        print('%-6.2f %-8.4f %-8s | %.3f / %.3f / %.3f%12s| %.2f / %.2f / %.2f'
              % (TEMP, r2, 'OK' if r2 < 0.5 else 'DRIFT',
                 picp[0], picp[1], picp[2], '', mpiw[0], mpiw[1], mpiw[2]), flush=True)
    print('TEMP-SWEEP-DONE %.0fs' % (time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
