#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""修复版：σ_k²=σ_r²=1（等权似然）+ 充分 MAP 预热 + 子空间 HMC。

修复目标：让 HMC 后验均值的 relL2 达到流水线水平（≈0.02）。

两项修复（对照 verify_sgld_full 的分析）：
  1. MAP：1200→5000 步，物理配点 8k→100k，KD 种子 60→250，批 2k→20k；
  2. 能量：σ_k²=σ_r²=1（等权），物理权重从 0.0014 恢复到 0.05（=0.1/2），
     KD 权重从 2500 降到 0.5（=1/2）——两项回到有效平衡。

用法：python experiments/demo/verify_fixed_energy.py --gpu 0
"""
import os, sys, time, pickle
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import scipy.io
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.flatten_util import ravel_pytree
from sklearn.cluster import KMeans

T0 = time.time()
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================ 设定 ==
TAU, T_STUD, L_DOMAIN, M_SENS, K_GRID = 0.01, 0.02, 2.0, 41, 18
ALPHA_C, BETA_C = -1.0, -1.0
NKD_SEEDS, N_RES = 250, 100000          # ← 匹配流水线
WARM = 5000                              # ← 匹配流水线
LR = 1e-4
SIGK2 = SIGR2 = 1.0                      # ← 等权似然
W_RES = 0.1
K_SUB = 10
NPROP, BURN, THIN = 100, 20, 2
L_LEAP, DT0 = 12, 0.1
CHUNK = 4000
BATCH = 20000                            # ← 匹配流水线

# ============================================================ 模型 ==
def MLP(layers, activation=jnp.tanh):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            g = 1.0 / np.sqrt((d_in + d_out) / 2.0)
            return g * random.normal(key, (d_in, d_out)), jnp.zeros(d_out)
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
KD_G, RES_G = {}, {}
UNF = None
CENTER = None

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

def compress(params, li, nc):
    w, b = params[li]
    w_np, b_np = np.asarray(w), np.asarray(b)
    lab = KMeans(n_clusters=nc, random_state=42, n_init='auto').fit_predict(w_np.T)
    nw = np.zeros((w_np.shape[0], nc)); nb = np.zeros(nc)
    for c in range(nc):
        m = lab == c
        nw[:, c] = w_np[:, m].mean(axis=1); nb[c] = b_np[m].mean()
    out = list(params)
    out[li] = (jnp.asarray(nw), jnp.asarray(nb))
    wn, bn = params[li+1]
    nn = np.zeros((nc, np.asarray(wn).shape[1]))
    for c in range(nc):
        nn[c, :] = np.asarray(wn)[lab == c].sum(axis=0)
    out[li+1] = (jnp.asarray(nn), bn)
    return out

def prune(bp, tp, n=50):
    for i in range(5): bp = compress(bp, i, n)
    for i in range(6): tp = compress(tp, i, n)
    return bp, tp

# ============================================================ 数据 ==
def build_data():
    global FEATP
    with open('teacher_poly_params.pkl', 'rb') as fh:
        tpp = pickle.load(fh)
    FEATP = tpp[0]
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    x = np.linspace(0, L_DOMAIN, M_SENS); t = np.linspace(0, TAU, K_GRID)
    TT, XX = np.meshgrid(t, x)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)
    rng = np.random.default_rng(42)
    us, ys, ss, ws = [], [], [], []
    for _ in range(NKD_SEEDS):
        wv = rng.uniform(-1, 1, 4).astype(np.float32)
        u0 = np.asarray(u_init(jnp.asarray(x), jnp.asarray(wv)))
        s = vmap(lambda tt, xx: teacher_op(tpp, ab, jnp.asarray(u0),
                                           tt, xx, jnp.asarray(wv)))(y0[:, 0], y0[:, 1])
        us.append(np.tile(u0, (len(y0), 1))); ys.append(y0)
        ss.append(np.asarray(s, np.float32)); ws.append(np.tile(wv, (len(y0), 1)))
    KD_G.update(u=np.concatenate(us), y=np.concatenate(ys),
                s=np.concatenate(ss).ravel(), w=np.concatenate(ws))
    tr = np.random.default_rng(0).uniform(size=(N_RES, 2)).astype(np.float32)
    tr[:, 0] *= T_STUD; tr[:, 1] *= L_DOMAIN
    wv = (2*np.random.default_rng(1).uniform(size=(N_RES, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, L_DOMAIN, M_SENS)
    u0r = (1.0 + wv[:, 0:1]*np.sin(np.pi*xs)[None, :] + wv[:, 1:2]*np.sin(2*np.pi*xs)[None, :]
           + wv[:, 2:3]*np.sin(4*np.pi*xs)[None, :] + wv[:, 3:4]*np.sin(6*np.pi*xs)[None, :]
           ).astype(np.float32)
    RES_G.update(u=u0r, y=tr, s=np.sin(tr[:, 1]).astype(np.float32), w=wv)

# ============================================================ 能量 ==
def kd_mse_full(p):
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

def res_mse_full(p):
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
    p = UNF(XMAP + PW @ z)
    return (0.5*kd_mse_full(p)/SIGK2 + W_RES*0.5*res_mse_full(p)/SIGR2
            + 0.5*jnp.sum(z*z))

# ============================================================ MAP ==
def adam_map(x0):
    """充分 MAP：5000 步，批 20000/20000，损失 = 管线 E2 配方
    10·MSE_kd + 1·MSE_res（与 pipeline student_poly 完全一致）。"""
    def train_loss(x, kidx, ridx):
        p = UNF(x)
        return 10.0 * kd_mse_mb(p, kidx) + 1.0 * res_mse_mb(p, ridx)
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
    gl = jit(grad(train_loss))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(7); x = x0
    nkd = KD_G['u'].shape[0]; nres = RES_G['u'].shape[0]
    bs_kd = min(BATCH, nkd); bs_res = min(BATCH, nres)
    for it in range(1, WARM + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (bs_kd,), replace=False)
        ri = random.choice(k2, nres, (bs_res,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - LR*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 1000 == 0:
            print('  map it=%4d' % it, flush=True)
    return np.asarray(x, np.float32)

# ============================================================ 快照 PCA ==
def collect_snapshots(x_map, steps=1500, every=30, lr=1e-4, seed=99):
    def train_loss(x, ki, ri):
        p = UNF(x)
        return 10.0 * _kd(p, ki) + 1.0 * _res(p, ri)
    def _kd(p, ki):
        u = jnp.asarray(KD_G['u'])[ki]; y = jnp.asarray(KD_G['y'])[ki]
        s = jnp.asarray(KD_G['s'])[ki]; w = jnp.asarray(KD_G['w'])[ki]
        ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
        pr = vmap(student_op, in_axes=(None, None, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
        return jnp.mean((pr - s) ** 2)
    def _res(p, ri):
        u = jnp.asarray(RES_G['u'])[ri]; y = jnp.asarray(RES_G['y'])[ri]
        s = jnp.asarray(RES_G['s'])[ri]; w = jnp.asarray(RES_G['w'])[ri]
        ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
        r = vmap(res_row, in_axes=(None, None, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
        return jnp.mean((r - s) ** 2)
    gl = jit(grad(train_loss))
    m = jnp.zeros_like(x_map); v = jnp.zeros_like(x_map)
    x = jnp.asarray(x_map); key = random.PRNGKey(seed)
    nkd = KD_G['u'].shape[0]; nres = RES_G['u'].shape[0]
    bs_kd = min(4096, nkd); bs_res = min(2048, nres)
    snaps = []
    for it in range(1, steps + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (bs_kd,), replace=False)
        ri = random.choice(k2, nres, (bs_res,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - lr*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % every == 0:
            snaps.append(np.asarray(x, np.float32))
    return np.stack(snaps)

def pca(x_map, snaps, k):
    Xc = snaps.astype(np.float64) - x_map[None, :].astype(np.float64)
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = sv**2 / (Xc.shape[0] - 1)
    print('  PCA cum var: %s' % ' '.join('k=%d:%.3f' % (kk, np.cumsum(lam/lam.sum())[kk-1])
          for kk in (1,2,5,10)), flush=True)
    Pw = (Vt[:k].T * np.sqrt(lam[:k])[None, :]).astype(np.float32)
    return Pw, lam[:k]

# ============================================================ HMC ==
def stability_scan(XMAP, PW, k):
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
                zz += dtv*pp; g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= dtv*g
            zz += dtv*pp; g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dtv*g
            if not np.isfinite(zz).all(): bad = 'non-finite'; break
            dH = float(jU(jnp.asarray(zz, jnp.float32))) + 0.5*np.dot(pp, pp) - H0
            mx = max(mx, abs(dH))
            if np.log(rnga.random()) < -dH: z = zz; nacc += 1
        if bad is None and mx < 5.0 and nacc/20 >= 0.5: good.append(dtv)
        if bad is not None or mx > 20.0: break
    return max(good) if good else 0.05

def hmc(XMAP, PW, k):
    gU = jit(lambda z: grad(lambda zz: Uz(zz, XMAP, PW))(z))
    jU = jit(lambda z: Uz(z, XMAP, PW))
    DT_MAX = stability_scan(XMAP, PW, k)
    dt = min(DT0, DT_MAX)
    print('  dt = %.3f' % dt, flush=True)
    rngp = np.random.default_rng(1000); rnga = np.random.default_rng(2000)
    z = np.zeros(k); zs = []; ndiv = 0
    for it in range(NPROP):
        p0 = rngp.normal(size=k)
        H0 = float(jU(jnp.asarray(z, jnp.float32))) + 0.5*np.dot(p0, p0)
        zz, pp = z.copy(), p0.copy()
        g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dt*g
        for _ in range(L_LEAP - 1):
            zz += dt*pp; g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= dt*g
        zz += dt*pp; g = np.asarray(gU(jnp.asarray(zz, jnp.float32))); pp -= 0.5*dt*g
        H1 = float(jU(jnp.asarray(zz, jnp.float32))) + 0.5*np.dot(pp, pp)
        dH = H1 - H0
        if not np.isfinite(dH): ndiv += 1; ok = False
        else:
            ok = bool(np.log(rnga.random()) < -dH)
            if ok: z = zz
        if it >= BURN and (it - BURN) % THIN == 0:
            zs.append(z.astype(np.float32))
        if it % 20 == 0:
            print('  prop %3d acc=%.2f |z|=%.2f' % (it, (it+1-ndiv)/(it+1), np.linalg.norm(z)), flush=True)
    print('  chain: %d samples, %d divergent' % (len(zs), ndiv), flush=True)
    return np.stack(zs)

# ============================================================ 评估 ==
def evaluate(theta_samples, tag):
    data = scipy.io.loadmat('data_test_poly.mat')
    arr = np.asarray(data['u'], np.float32)[0:50]
    wall = np.asarray(data['w'], np.float32)
    tsel = np.linspace(0, T_STUD, 33); xsel = np.linspace(0, L_DOMAIN, 33)
    it = np.round(tsel/T_STUD*272).astype(int); ix = np.round(xsel/L_DOMAIN*160).astype(int)
    rows, truth = [], []
    for s in range(8):
        for a in range(33):
            for b in range(33):
                rows.append((s, tsel[a], xsel[b])); truth.append(arr[s, it[a], ix[b]])
    rows = np.array(rows, np.float32); truth = np.array(truth, np.float32)
    u0s = np.stack([arr[int(r[0])][0, ::4] for r in rows]).astype(np.float32)
    ws = wall[[int(r[0]) for r in rows]]
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    fA, uA = jnp.asarray(u0s), jnp.asarray(u0s)
    tA, xA, wA = jnp.asarray(rows[:, 1]), jnp.asarray(rows[:, 2]), jnp.asarray(ws)
    row_pred = jit(lambda xv: vmap(
        lambda u, t, x, w: student_op(UNF(xv), ab, u, t, x, w),
        in_axes=(0, 0, 0, 0))(uA, tA, xA, wA))
    mu = None; sq = None; k = 0
    for xv in theta_samples:
        p = np.asarray(row_pred(jnp.asarray(xv, jnp.float32)), np.float32).copy()
        mu = p if mu is None else mu + p
        sq = p*p if sq is None else sq + p*p
        k += 1
    mu /= k; sd = np.sqrt(np.maximum(sq/k - mu**2, 0.0))
    relL2 = float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))
    from scipy.stats import norm
    z90 = norm.ppf(0.95)
    bands = {'in': rows[:, 1] <= 0.009, 'bound': (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011),
             'extrap': rows[:, 1] > 0.011}
    print('== %s ==' % tag, flush=True)
    print('  relL2 = %.4f' % relL2, flush=True)
    for b, m in bands.items():
        p90 = float(np.mean(np.abs(truth[m] - mu[m]) <= z90*sd[m]))
        print('  %-7s PICP90=%.3f mean_sd=%.4f' % (b, p90, float(sd[m].mean())), flush=True)
    return mu, sd, truth, rows[:, 1]

# ============================================================ 主流程 ==
def main():
    print('devices: %s' % jax.devices(), flush=True)
    build_data()
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = prune(bp0, tp0, 50)
    xr, unf = ravel_pytree(p0)
    globals()['UNF'] = unf
    x0 = jnp.asarray(xr, jnp.float32)
    print('d=%d | KD=%d | RES=%d | sig_k2=sig_r2=%.1f' %
          (x0.shape[0], KD_G['u'].shape[0], RES_G['u'].shape[0], SIGK2), flush=True)

    x_map = adam_map(x0)
    print('MAP done (%.0fs)' % (time.time()-T0), flush=True)
    mu_m, sd_m, truth, t = evaluate([x_map], 'MAP only')
    print()

    snaps = collect_snapshots(x_map)
    print('snapshots: %s (%.0fs)' % (snaps.shape, time.time()-T0), flush=True)
    Pw, lam = pca(x_map, snaps, K_SUB)
    zs = hmc(jnp.asarray(x_map), jnp.asarray(Pw), K_SUB)
    theta = [np.asarray(x_map + Pw @ z, np.float32) for z in zs]
    mu_h, sd_h, _, _ = evaluate(theta, 'subspace HMC (sig=1, full MAP)')
    print('FIXED-ENERGY-DONE %.0fs' % (time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
