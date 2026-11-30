#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 时间切片展示图 —— 全空间 sgHMC（poly 口径）后验预测区间 vs 真值
================================================================================
【做什么】
  取 data_test_poly part1 块 0 的第 1 个测试初值（固定 seen 参数 (α,β)=(−1,−1)），
  用 full_sghmc_demo_poly 保存的 160 个 sgHMC 后验样本 θ，在 6 个时间切片
  t ∈ {0, 0.004, 0.008, 0.012, 0.016, 0.02} 上预测 u(x) 的后验均值与
  95% 置信区间（mean ± 1.96·sd），与 data_test_poly 的真值解对比。
  阴影=95% CI；虚线竖线标记 t=T_teacher=0.01（教师数据时间上限，
  右侧两列属于外推段，观察区间是否随外推变宽）。

【运行】服务器仓库根目录：
  python experiments/demo/fig_fullsghmc_slices_poly.py --gpu 0   （约 1 分钟）
================================================================================
"""
import argparse
import os
import pickle
import sys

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
from jax import jit, vmap
from jax.flatten_util import ravel_pytree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full_sghmc_demo_poly as fm      # 复用模型定义/压缩/数据接口（模块级，无副作用）

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
T_SLICES = [0.0, 0.004, 0.008, 0.012, 0.016, 0.02]   # 6 个时间切片（后 3 个 > T_teacher）
SAMPLE_ID = 0                                        # 第 1 个测试初值

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--samples', type=str,
                    default=os.path.join(OUT_DIR, 'fullsghmc_poly_result.npz'))
    args = ap.parse_args()
    print('devices: %s' % jax.devices(), flush=True)

    # ---- 1. 模型准备：teacher_poly → KMeans 压缩（与 demo 完全同构）----
    fm.build_data()                                   # 载入教师 pkl 并冻结 FEATP
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = fm.prune(bp0, tp0, 50)
    _, unf = ravel_pytree(p0)                         # 展平逆映射（samples 是 θ 向量）

    # ---- 2. 载入 sgHMC 后验样本 ----
    d = np.load(args.samples)
    samples = d['samples']                            # (160, 45500)
    print('samples: %s' % (samples.shape,), flush=True)

    # ---- 3. 测试初值：data_test_poly part1 块 0 的第 1 个样本 ----
    data = scipy.io.loadmat('data_test_poly.mat')
    arr = np.asarray(data['u'], np.float32)[0:50]     # (50, 273, 161)
    wall = np.asarray(data['w'], np.float32)
    u0 = arr[SAMPLE_ID, 0, ::4].astype(np.float32)    # 161→41 传感器
    wv = wall[SAMPLE_ID]
    ab = jnp.asarray([fm.ALPHA_C, fm.BETA_C], jnp.float32)

    # ---- 4. 逐切片后验预测：u(x; t) = student_op(θ_i, ab, u0, t, x, w) ----
    xg = np.linspace(0.0, fm.L_DOMAIN, 101).astype(np.float32)
    row_pred = jit(lambda xv, tt: vmap(
        lambda x: fm.student_op(unf(xv), ab, u0, tt, x, wv))(jnp.asarray(xg)))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for ax, tval in zip(axes.ravel(), T_SLICES):
        P = np.stack([np.asarray(row_pred(jnp.asarray(s, jnp.float32),
                                          jnp.asarray(tval, jnp.float32)), np.float32)
                      for s in samples])              # (n_samples, n_x)
        mu = P.mean(0); sd = P.std(0)
        it = int(round(tval / fm.T_STUD * 272))       # 真值时间索引（273 层）
        xt = np.linspace(0.0, fm.L_DOMAIN, 161)
        extrap = tval > fm.TAU + 1e-9
        ax.fill_between(xg, mu - 1.96*sd, mu + 1.96*sd,
                        alpha=0.30, color='C0', label='95% CI (sgHMC)')
        ax.plot(xg, mu, 'C0-', lw=2, label='posterior mean')
        ax.plot(xt, arr[SAMPLE_ID, it], 'k--', lw=1.2, label='truth')
        ax.set_title('t = %.3f%s' % (tval, '  (extrap)' if extrap else ''),
                     color='C3' if extrap else 'k')
        ax.set_xlabel('x'); ax.set_ylabel('u(x, t)')
        if tval == T_SLICES[0]:
            ax.legend(fontsize=8)
    fig.suptitle('Full-space sgHMC (poly, %d posterior samples): solution & 95%% CI '
                 'at time slices — test initial condition #%d, (α,β)=(%.0f,%.0f)'
                 % (len(samples), SAMPLE_ID, fm.ALPHA_C, fm.BETA_C))
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(OUT_DIR, 'fullsghmc_poly_slices.png')
    plt.savefig(out, dpi=120); plt.close()
    print('saved -> %s | FIG-SLICES-DONE' % out, flush=True)

if __name__ == '__main__':
    main()
