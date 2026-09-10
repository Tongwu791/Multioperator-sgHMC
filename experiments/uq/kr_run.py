"""kr_run.py — falsification test: "KD warm-up + res-only correction" sampling hypothesis.
Target: U(x) = 0.1 * res_energy(x) + 0.5 * LAMC * ||x - x_KD||^2,
  res_energy = 0.5 * res_mse / SIGR2 (SIGR2 = 1e2), LAMC = 50 (preregistered, no tuning),
  x_KD = KD-only MAP (pi1_kd_map.npz).
Sampler config identical to prior rounds: diagonal mass (1/sqrt(E[g^2])), anneal
5e-5 -> 1.5e-4, gamma=2, burn-in 2k, thinning 20, 4 chains, 8k -> 30k if Rhat>1.1.
Preregistered criteria: (1) Rhat<1.1; (2) ESS>200/chain; (3) posterior-mean relL2 <=
KD-only MAP relL2 per band (also report vs w_res=0.1 MAP .013/.016/.025);
(4) MPIWn <= 5x uncalibrated ens5 (.04/.10/.16).  Scratch only.
"""
import os, time, pickle
import numpy as np
import scipy.io
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.flatten_util import ravel_pytree
from scipy.stats import norm

import phase2_pi1 as P
import sghmc

DB = P.DBASE
SIGR2 = 1e2
LAMC = 50.0
WRES_FACTOR = 0.1
T0 = time.time()
XKD = None


def setup():
    global XKD
    P.build_data()
    with open(DB + "/teacher_model_params.pkl", "rb") as f:
        tp = pickle.load(f)
    P.FEAT = tp[0]
    _, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
    P.UNF = unf
    XKD = jnp.asarray(np.load(DB + "/pi1_kd_map.npz")["xmap"], jnp.float32)
    return unf


def res_energy(x, ri):
    return 0.5 * P.res_mse(P.UNF(x), ri) / SIGR2


def U(x, ri):
    return WRES_FACTOR * res_energy(x, ri) + 0.5 * LAMC * jnp.sum((x - XKD) ** 2)


def grad_of(xj):
    rk = jax.random.PRNGKey(7)
    rk, k1 = jax.random.split(rk)
    ri = jax.random.choice(k1, P.Nres, (512,), replace=False)
    return gU(xj, ri)


def chains(gf, x, mass, n, burn, thin, nc, seed0):
    out = []
    for c in range(nc):
        o = sghmc.run_chain_mass(gf, x, mass=mass, n_steps=n, h0=5e-5, h1=1.5e-4, n_anneal=1000,
                                 gamma=2.0, sample_every=thin, burnin=burn, seed=seed0 + c,
                                 bhat=True, verbose=True)
        out.append(o["samples"])
    Nc = min(s.shape[0] for s in out)
    return np.stack([s[:Nc] for s in out], axis=0), Nc


def main():
    global gU
    unf = setup()
    gU = jit(grad(U))
    # mass from E[g^2] at XKD
    ge = jit(grad(lambda xx, ri: U(xx, ri)))
    rk = jax.random.PRNGKey(11)
    g2 = np.zeros(int(XKD.shape[0]))
    for _ in range(90):
        rk, k1 = jax.random.split(rk)
        ri = jax.random.choice(k1, P.Nres, (512,), replace=False)
        g = np.asarray(ge(XKD, ri), np.float64)
        g2 += g * g
    mass = np.clip(1.0 / np.sqrt(np.maximum(g2 / 90.0, 1e-10)), 1e-6, 1e6)
    print("MASS q01/50/99=%s (%.0fs)" % (np.round(np.percentile(mass, [1, 50, 99]), 3).tolist(), time.time() - T0), flush=True)

    cp = DB + "/kr_chains.npz"
    if os.path.exists(cp):
        ch = np.load(cp)["chains"]
        print("cached chains", ch.shape, flush=True)
    else:
        ch, Nc = chains(grad_of, XKD, mass, 8000, 2000, 20, 4, 900)
        np.savez(cp, chains=ch.astype(np.float32))
        print("chains 4x8000 done (%.0fs)" % (time.time() - T0), flush=True)
    sub = ch[:, :, ::max(1, ch.shape[2] // 400)]
    R = sghmc.rhat(sub)
    E = sghmc.ess(sub) / ch.shape[0]        # per chain
    xr = np.linalg.norm(ch, axis=-1)
    print("DIAG(8k): Rhat min/med/max=%.3f/%.3f/%.3f  ESS/chain min/med=%.1f/%.1f  xnorm med=%.2f max=%.2f (xKD norm=%.2f)"
          % (R.min(), np.median(R), R.max(), E.min(), np.median(E), np.median(xr), xr.max(),
             float(np.linalg.norm(np.asarray(XKD)))), flush=True)
    if R.max() > 1.1 and not os.path.exists(DB + "/kr_chains30.npz"):
        print("extend 30k", flush=True)
        ch, Nc = chains(grad_of, XKD, mass, 30000, 4000, 20, 4, 1100)
        np.savez(DB + "/kr_chains30.npz", chains=ch.astype(np.float32))
        sub = ch[:, :, ::max(1, ch.shape[2] // 400)]
        R = sghmc.rhat(sub)
        E = sghmc.ess(sub) / ch.shape[0]
        xr = np.linalg.norm(ch, axis=-1)
        print("DIAG2(30k): Rhat min/med/max=%.3f/%.3f/%.3f frac>1.1=%.3f ESS/chain min/med=%.1f/%.1f xnorm med/max=%.2f/%.2f"
              % (R.min(), np.median(R), R.max(), float((R > 1.1).mean()), E.min(), np.median(E),
                 np.median(xr), xr.max()), flush=True)
    post = ch.reshape(-1, ch.shape[2])
    if post.shape[0] > 600:
        post = post[::max(1, post.shape[0] // 600)]

    # evaluation (PI_1 口径)
    data = scipy.io.loadmat(DB + "/data_Ex.mat")
    arr = np.asarray(data["u_1_test"], np.float32)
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
    fA = jnp.asarray((-u0).astype(np.float32)); uA = jnp.asarray(u0)
    wA = jnp.asarray(wall[[int(rows[r, 0]) for r in range(rows.shape[0])]].astype(np.float32))
    pf = jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(P.UNF(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))

    def stats(xlist):
        mu = np.zeros(rows.shape[0]); sq = np.zeros(rows.shape[0])
        for xv in xlist:
            p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
            mu += p; sq += p * p
        n = max(1, len(xlist))
        return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))

    tsd = float(truth.std())
    res = {}
    for nm, xl in (("KD-MAP", [np.asarray(XKD)]), ("KR-post", post)):
        mu, sd = stats(xl)
        res[nm] = (mu, sd)
        for bn, bm in (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
                       ("ext", rows[:, 1] > 0.011)):
            y = truth[bm]; m = mu[bm]; s = sd[bm]
            cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s))
                   for lev in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
            print("%-7s %-5s relL2=%.4f PICP90=%.3f ECE=%.3f MPIWn=%.5f"
                  % (nm, bn, float(np.sqrt(np.mean((m - y) ** 2)) / np.sqrt(np.mean(y ** 2))),
                     cov[0.9], float(np.mean([abs(cov[l] - l) for l in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)])),
                     float(np.mean(2 * norm.ppf(0.975) * s)) / tsd), flush=True)
    # criteria
    c1 = bool(R.max() < 1.1)
    c2 = bool(E.min() > 200.0)
    mu_kd, _ = res["KD-MAP"]; mu_kr, sd_kr = res["KR-post"]
    ok3 = True
    ok4 = True
    for bn, bm in (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
                   ("ext", rows[:, 1] > 0.011)):
        y = truth[bm]
        r_kd = float(np.sqrt(np.mean((mu_kd[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
        r_kr = float(np.sqrt(np.mean((mu_kr[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
        mpiw = float(np.mean(2 * norm.ppf(0.975) * sd_kr[bm])) / tsd
        ok3 = ok3 and (r_kr <= r_kd)
        limit = {"in": 0.20, "bound": 0.50, "ext": 0.80}[bn]
        ok4 = ok4 and (mpiw <= limit)
        print("CRITERIA %-5s relL2(KR)=%.4f vs KD-MAP=%.4f -> %s ; MPIWn=%.4f limit=%.2f -> %s"
              % (bn, r_kr, r_kd, r_kr <= r_kd, mpiw, limit, mpiw <= limit), flush=True)
    print("PREREG 1 Rhat<1.1: %s (max=%.3f)" % (c1, R.max()), flush=True)
    print("PREREG 2 ESS>200/chain: %s (min=%.1f)" % (c2, E.min()), flush=True)
    print("PREREG 3 relL2<=KD-MAP per band: %s" % ok3, flush=True)
    print("PREREG 4 MPIWn<=5x ens5: %s" % ok4, flush=True)
    print("VERDICT: %s" % ("SURVIVES" if (c1 and c2 and ok3 and ok4) else "FALSIFIED"), flush=True)
    np.savez(DB + "/kr_uq.npz", rows=rows, truth=truth, mu_kd=res["KD-MAP"][0],
             mu_kr=mu_kr, sd_kr=sd_kr)
    print("KR-DONE %.0fs" % (time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
