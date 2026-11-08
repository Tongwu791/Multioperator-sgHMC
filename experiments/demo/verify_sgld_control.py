#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对照实验：pSGLD 去掉朗之万噪声项（纯预条件 SGD），其余与 demo 完全一致。

目的：分离均值误差 relL2=4.79 的成因——
  (a) 若去噪后轨迹仍漂移（relL2 仍大）→ 成因是能量本身（σ 标定后似然权重变化），
      "朗之万漂移"的归因不成立，需修正结论；
  (b) 若去噪后保持在 MAP 水平（relL2≈0.26）→ 漂移确由噪声注入导致，且可量化
      （同一条小批量序列，唯一差异 = 噪声项）。
评估三个量：MAP 起点 / 去噪轨迹（末态 + burn-in 后迭代均值）/ 加噪轨迹（复跑）。"""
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

def run_chain(x_map, noise_on, seed=11):
    """与 D.sgld_chain 逐行相同，仅 noise_on 控制是否加 √(2εM)·η 项。
    小批量 key 流保持一致（同一 seed 的 split 序列），保证两臂同数据对比。"""
    U = D.make_energy()
    gU = jit(grad(U))
    x = jnp.asarray(x_map)
    v = jnp.zeros_like(x)
    kept = []                      # burn-in 后每 10 步收一个（对应后验样本口径）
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
        x = x - eps*(Ms*g)
        if noise_on:
            x = x + jnp.sqrt(2.0*eps*Ms)*random.normal(k3, x.shape)
        if t >= 800 and (t - 800) % 10 == 0:
            kept.append(np.asarray(x, np.float32))
    return np.stack(kept)

def relL2(mu, truth):
    return float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))

def main():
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
    x_map = D.adam_warmup(x0)                 # 与 demo 完全相同的 MAP + σ 标定
    D.CENTER = jnp.asarray(x_map)

    ev, truth, _ = D.build_eval_rows()

    mu_map, _ = D.posterior_predict(np.asarray(x_map)[None, :], ev)
    print('MAP(起点)                 relL2 = %.4f' % relL2(mu_map, truth), flush=True)

    for noise_on in (False, True):
        kept = run_chain(x_map, noise_on)
        mu_end, _ = D.posterior_predict(kept[-1:][None, :, 0] if False else kept[-1:], ev)
        mu_avg, sd_avg = D.posterior_predict(kept, ev)
        tag = '加噪(pSGLD)' if noise_on else '去噪(纯预条件SGD)'
        print('%-24s 末态 relL2 = %.4f | 160 个保留迭代的均值 relL2 = %.4f | 均值域内 sd = %.4f'
              % (tag, relL2(mu_end, truth), relL2(mu_avg, truth),
                 float(sd_avg[ev['t'] <= 0.009].mean())), flush=True)
    print('CONTROL-DONE %.0fs' % (time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
