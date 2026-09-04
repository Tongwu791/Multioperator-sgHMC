"""family_uq2.py — C-a per-family UQ (PI_1/2/3), aligned w_res=0.1:
MAP + ensemble5 + MC-dropout(dropout-KD + plain res).  Based on proven pi1_kd_only
patterns; gather via P._g.  Scratch only.
"""
import os, sys, time, pickle
import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.flatten_util import ravel_pytree
from scipy.stats import norm

import phase2_pi1 as P
DB = P.DBASE
WR = 0.1
T0 = time.time()


def teacher_fwd(tp, fA, uA, tA, xA, wA, batch=8192):
    out = []
    for i in range(0, fA.shape[0], batch):
        j = min(i + batch, fA.shape[0])
        s = vmap(lambda f, u, t, x, w: P.teacher_op(tp, f, u, t, x, w),
                 in_axes=(0, 0, 0, 0, 0))(fA[i:j], uA[i:j], tA[i:j], xA[i:j], wA[i:j])
        out.append(np.asarray(s, np.float32))
    return np.concatenate(out)


def build(fam):
    with open(os.path.join(DB, "teacher_model_params.pkl"), "rb") as fh:
        tp = pickle.load(fh)
    fp, bp0, tp0 = tp
    P.FEAT = fp
    p0 = P.prune((bp0, tp0), 50)
    _, unf = ravel_pytree(p0)
    P.UNF = unf
    x0 = jnp.asarray(ravel_pytree(p0)[0], jnp.float32)

    key = {1: "u_1_test", 2: "u_2_test", 3: "u_3_test"}[fam]
    if fam == 1:
        ffun = lambda u: -u
        gfun = lambda s: s
        labf = lambda x: jnp.exp(x)
    elif fam == 2:
        ffun = lambda u: -5.0 * u ** 2
        gfun = lambda s: 5.0 * s ** 2
        labf = lambda x: x ** 2
    else:
        ffun = lambda u: -u * (1.0 - u)
        gfun = lambda s: -s * (1.0 - s)
        labf = lambda x: jnp.sin(x)

    xsen = np.linspace(0, 2.0, 41).astype(np.float32)
    t = np.linspace(0, 0.01, 18)
    TT, XX = np.meshgrid(t, xsen)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)
    rng = np.random.default_rng(100 + fam)
    fkd, ukd, skd = [], [], []
    for n in range(120):
        wv = 2 * rng.uniform(size=4) - 1
        u0 = (1.0 + wv[0] * np.sin(np.pi * xsen) + wv[1] * np.sin(2 * np.pi * xsen)
              + wv[2] * np.sin(4 * np.pi * xsen) + wv[3] * np.sin(6 * np.pi * xsen)).astype(np.float32)
        f0 = np.asarray(ffun(u0), np.float32)
        fkd.append(np.tile(f0, (738, 1)))
        ukd.append(np.tile(u0, (738, 1)))
        wrow = np.tile(np.asarray(wv, np.float32), (738, 1))
        s = teacher_fwd(tp, jnp.asarray(np.tile(f0, (738, 1))), jnp.asarray(np.tile(u0, (738, 1))),
                        jnp.asarray(y0[:, 0]), jnp.asarray(y0[:, 1]), jnp.asarray(wrow))
        skd.append(s)
    KD = dict(f=np.concatenate(fkd).reshape(-1, 41), u=np.concatenate(ukd).reshape(-1, 41),
              y=np.tile(y0, (120, 1)), s=np.concatenate(skd), w=None)
    wcat = np.concatenate([np.tile((2 * np.random.default_rng(200 + n).uniform(size=4) - 1).astype(np.float32), (738, 1))
                           for n in range(120)])
    KD["w"] = wcat
    tr = np.random.default_rng(fam).uniform(size=(30000, 2)).astype(np.float32)
    tr[:, 0] *= 0.02
    tr[:, 1] *= 2.0
    wv = (2 * np.random.default_rng(fam + 50).uniform(size=(30000, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, 2.0, 41)
    u0r = (1.0 + wv[:, 0:1] * np.sin(np.pi * xs)[None, :] + wv[:, 1:2] * np.sin(2 * np.pi * xs)[None, :]
           + wv[:, 2:3] * np.sin(4 * np.pi * xs)[None, :] + wv[:, 3:4] * np.sin(6 * np.pi * xs)[None, :]).astype(np.float32)
    RES = dict(f=np.asarray(ffun(u0r), np.float32), u=u0r, y=tr,
               s=np.asarray(labf(jnp.asarray(tr[:, 1])), np.float32), w=wv)
    return dict(fam=fam, key=key, KD=KD, RES=RES, ffun=ffun, gfun=gfun, x0=x0, unf=unf)


def gather(d, idx):
    return jnp.asarray(d)[idx]


def losses(S, x, ki, ri):
    p = S["unf"](x)
    f = gather(S["KD"]["f"], ki); u = gather(S["KD"]["u"], ki)
    y = gather(S["KD"]["y"], ki); s = gather(S["KD"]["s"], ki); w = gather(S["KD"]["w"], ki)
    pr = vmap(lambda f2, u2, t2, x2, w2: P.student_op(p, f2, u2, t2, x2, w2),
              in_axes=(0, 0, 0, 0, 0))(f, u, y[:, 0], y[:, 1], w)
    kd = jnp.mean((pr - s) ** 2)

    f = gather(S["RES"]["f"], ri); u = gather(S["RES"]["u"], ri)
    y = gather(S["RES"]["y"], ri); s = gather(S["RES"]["s"], ri); w = gather(S["RES"]["w"], ri)

    def row(f2, u2, t2, x2, w2):
        def op_(tt, xx):
            return P.student_op(p, f2, u2, tt, xx, w2)
        sv = op_(t2, x2)
        st = grad(lambda tt: op_(tt, x2))(t2)
        sxx = grad(grad(lambda xx: op_(t2, xx)))(x2)
        return st - sxx - S["gfun"](sv)
    r = vmap(row, in_axes=(0, 0, 0, 0, 0))(f, u, y[:, 0], y[:, 1], w)
    return kd, jnp.mean((r - s) ** 2)


def obj(S, x, ki, ri):
    kd, res = losses(S, x, ki, ri)
    return 10.0 * jnp.sqrt(kd) + jnp.sqrt(WR) * jnp.sqrt(res)


def adam_map(S, x, seed, steps=5000):
    gm = jit(grad(lambda xx, ki, ri: obj(S, xx, ki, ri)))
    m = jnp.zeros_like(x); v = jnp.zeros_like(x)
    r = jax.random.PRNGKey(seed)
    for it in range(steps):
        r, k1, k2 = jax.random.split(r, 3)
        ki = jax.random.choice(k1, S["KD"]["f"].shape[0], (4096,), replace=False)
        ri = jax.random.choice(k2, 30000, (2048,), replace=False)
        g = gm(x, ki, ri)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        x = x - 1e-4 * (m / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-8)
        if it % 2500 == 0:
            print("  it=%d" % it, flush=True)
    return x


def mc_obj(S, x, ki, ri, key):
    p = S["unf"](x)
    f = gather(S["KD"]["f"], ki); u = gather(S["KD"]["u"], ki)
    y = gather(S["KD"]["y"], ki); s = gather(S["KD"]["s"], ki); w = gather(S["KD"]["w"], ki)
    keys = jax.random.split(key, f.shape[0])
    pr = vmap(lambda f2, u2, t2, x2, w2, kk: P.student_op_mc(p, f2, u2, t2, x2, w2, kk),
              in_axes=(0, 0, 0, 0, 0, 0))(f, u, y[:, 0], y[:, 1], w, keys)
    kd = jnp.mean((pr - s) ** 2)
    _, res = losses(S, x, ki, ri)
    return 10.0 * jnp.sqrt(kd) + jnp.sqrt(WR) * jnp.sqrt(res)


def adam_mc(S, x, seed, steps=5000):
    gm = jit(grad(lambda xx, ki, ri, key: mc_obj(S, xx, ki, ri, key)))
    m = jnp.zeros_like(x); v = jnp.zeros_like(x)
    r = jax.random.PRNGKey(seed)
    for it in range(steps):
        r, k1, k2, k3 = jax.random.split(r, 4)
        ki = jax.random.choice(k1, S["KD"]["f"].shape[0], (2048,), replace=False)
        ri = jax.random.choice(k2, 30000, (1024,), replace=False)
        g = gm(x, ki, ri, k3)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        x = x - 1e-4 * (m / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-8)
        if it % 2500 == 0:
            print("  mc it=%d" % it, flush=True)
    return x


def main():
    fam = int(sys.argv[1])
    S = build(fam)
    tag = "PI_%d" % fam
    fb = os.path.join(DB, "fam%d_wr01" % fam)
    if os.path.exists(fb + "_map.npz"):
        xmap = jnp.asarray(np.load(fb + "_map.npz")["xmap"])
        print(tag, "cached map", flush=True)
    else:
        xmap = adam_map(S, S["x0"], seed=10 + fam)
        np.savez(fb + "_map.npz", xmap=np.asarray(xmap, np.float32))
        print(tag, "map done", flush=True)
    if os.path.exists(fb + "_ens.npz"):
        z = np.load(fb + "_ens.npz")
        ens = [z["xmap"]] + [z["xens"][i] for i in range(5)]
        print(tag, "cached ens", flush=True)
    else:
        ens = [np.asarray(xmap, np.float32)]
        for s in range(5):
            xx = adam_map(S, jnp.asarray(xmap), seed=20 + fam * 10 + s)
            ens.append(np.asarray(xx, np.float32))
            print(tag, "ens seed %d done (%.0fs)" % (s, time.time() - T0), flush=True)
        np.savez(fb + "_ens.npz", xmap=ens[0], xens=np.stack(ens[1:]))
    if os.path.exists(fb + "_mc.npz"):
        xmc = np.asarray(np.load(fb + "_mc.npz")["xmc"])
        print(tag, "cached mc", flush=True)
    else:
        xmc = adam_mc(S, jnp.asarray(xmap), seed=50 + fam)
        np.savez(fb + "_mc.npz", xmc=np.asarray(xmc, np.float32))
        print(tag, "mc done", flush=True)

    data = scipy.io.loadmat(os.path.join(DB, "data_Ex.mat"))
    arr = np.asarray(data[S["key"]], np.float32)
    wall = np.asarray(data["w"], np.float32)
    ts = np.linspace(0, 0.02, 21); xs = np.linspace(0, 2.0, 21)
    rows, truth = [], []
    for s in range(8):
        raw = arr[s]
        for a in range(21):
            for b in range(21):
                rows.append((s, float(ts[a]), float(xs[b])))
                truth.append(raw[int(round(ts[a] / 0.02 * 272)), int(round(xs[b] / 2 * 160))])
    rows = np.array(rows, np.float32); truth = np.array(truth, np.float32)
    u0 = np.stack([arr[int(rows[r, 0])][0, ::4] for r in range(rows.shape[0])]).astype(np.float32)
    fA = jnp.asarray(np.asarray(S["ffun"](u0), np.float32)); uA = jnp.asarray(u0)
    wA = jnp.asarray(wall[[int(rows[r, 0]) for r in range(rows.shape[0])]].astype(np.float32))
    pf = jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(P.UNF(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))

    def stats(xlist):
        mu = np.zeros(rows.shape[0]); sq = np.zeros(rows.shape[0])
        for xv in xlist:
            p = np.asarray(pf(jnp.asarray(xv, np.float32)), np.float32)
            mu += p; sq += p * p
        n = max(1, len(xlist))
        return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))

    tsd = float(truth.std())
    out = {}
    for nm, xl in (("MAP", [np.asarray(xmap)]), ("ens5", ens), ("MC", [np.asarray(xmc)])):
        mu, sd = stats(xl)
        out[nm] = (mu, sd)
        for bn, bm in (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
                       ("ext", rows[:, 1] > 0.011)):
            y = truth[bm]; m = mu[bm]; s = sd[bm]
            cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s))
                   for lev in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
            print("%s %-4s %-5s relL2=%.4f PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn=%.4f"
                  % (tag, nm, bn, float(np.sqrt(np.mean((m - y) ** 2)) / np.sqrt(np.mean(y ** 2))),
                     cov[0.9], cov[0.95],
                     float(np.mean([abs(cov[l] - l) for l in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)])),
                     float(np.mean(2 * norm.ppf(0.975) * s)) / tsd), flush=True)
    cx = np.abs(rows[:, 2] - 1.0) < 1e-4
    tt_ens, tt_mc = [], []
    for a in np.linspace(0, 0.02, 21):
        tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
        if tm.sum():
            tt_ens.append((float(a), float(out["ens5"][1][tm].mean())))
            tt_mc.append((float(a), float(out["MC"][1][tm].mean())))
    tt_ens = np.array(tt_ens); tt_mc = np.array(tt_mc)
    print("%s sigma(t) ens@x1:" % tag, flush=True)
    for a, v in tt_ens:
        print("  t=%.3f sd=%.4f" % (a, v), flush=True)
    plt.figure(figsize=(6, 4))
    plt.plot(tt_ens[:, 0], tt_ens[:, 1], "-o", label="ens5")
    plt.plot(tt_mc[:, 0], tt_mc[:, 1], "-s", label="MC")
    plt.xlabel("t"); plt.ylabel("sigma(t) @ x=1"); plt.legend(); plt.tight_layout()
    png = os.path.join(DB, "fam%d_sigma.png" % fam)
    plt.savefig(png)
    print("PNG", png, flush=True)
    np.savez(fb + "_uq.npz", rows=rows, truth=truth,
             mu_map=out["MAP"][0], mu_en=out["ens5"][0], sd_en=out["ens5"][1],
             mu_mc=out["MC"][0], sd_mc=out["MC"][1], tt_ens=tt_ens, tt_mc=tt_mc)
    print("%s-DONE %.0fs" % (tag, time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
