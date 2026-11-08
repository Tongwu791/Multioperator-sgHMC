#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核验：pSGLD-poly 的判定依据（MAP 对照 / 信号尺度 / MPIW 信息量比值）。
复用 sgld_demo_poly 的模型与数据路径，只做评估，不采样。"""
import os, sys, pickle, time
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])
import numpy as np
import scipy.io
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.flatten_util import ravel_pytree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sgld_demo_poly as D   # 复用其全部定义（模型/压缩/数据/能量）

T0 = time.time()
KD, RES = D.build_data()
D.KD_G, D.RES_G = KD, RES
with open('teacher_poly_params.pkl', 'rb') as fh:
    _, bp0, tp0 = pickle.load(fh)
p0 = D.prune(bp0, tp0, 50)
xr, unf = ravel_pytree(p0)
D.UNF = unf
x0 = jnp.asarray(xr, jnp.float32)

# KMeans 零样本 与 MAP（与 demo 完全同配置的 1200 步 warmup）
x_map = D.adam_warmup(x0)
D.CENTER = jnp.asarray(x_map)

ev, truth, m_x1 = D.build_eval_rows()
truth_sd = float(truth.std())
print('truth sd (eval rows) = %.4f  |  truth range = [%.3f, %.3f]'
      % (truth_sd, truth.min(), truth.max()), flush=True)

for name, xs in [('KMeans-init', x0), ('MAP(warmup1200)', jnp.asarray(x_map))]:
    mu, sd = D.posterior_predict(np.asarray(xs)[None, :], ev)
    relL2 = float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))
    print('%-18s relL2 = %.4f' % (name, relL2), flush=True)

# 子空间 HMC 的区间信息量（从保存的 npz 读后验 mu/sd）
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'subhmc_poly_result.npz'))
mu_s, sd_s, t_s = z['mu'], z['sd'], z['t']
from scipy.stats import norm
z95 = norm.ppf(0.975)
bands = {'in': t_s <= 0.009, 'bound': (t_s > 0.009) & (t_s <= 0.011), 'extrap': t_s > 0.011}
print()
print('%-8s %-22s %-26s' % ('band', 'subHMC MPIW95/truth_sd', 'pSGLD MPIW95/truth_sd(由sd推算)'))
sgld_sd = {'in': 1.6666, 'bound': 3.7340, 'extrap': 5.4052}   # demo 日志中的 mean_sd
for b, m in bands.items():
    mpiw_sub = float(np.mean(2*z95*sd_s[m]))/truth_sd
    mpiw_sg = float(2*z95*sgld_sd[b])/truth_sd
    print('%-8s %-22.2f %-26.2f' % (b, mpiw_sub, mpiw_sg), flush=True)
print()
print('判据回顾: pSGLD 后验均值 relL2=4.79 (MAP≈%.2f); 域内 sd=1.67 vs truth_sd=%.2f'
      % (float(np.sqrt(np.mean((D.posterior_predict(np.asarray(x_map)[None,:], ev)[0]-truth)**2)/np.mean(truth**2))), truth_sd), flush=True)
print('VERIFY-DONE %.0fs' % (time.time()-T0), flush=True)
