"""vhf_eval.py — PI_1 joint-posterior (KD+res, no lambda_c) evaluation & prereg criteria."""
import os, sys
import numpy as np
import scipy.io
import jax, jax.numpy as jnp
from jax import vmap
from scipy.stats import norm
import phase2_pi1 as P
import sghmc
from jax.flatten_util import ravel_pytree

DB = P.DBASE
P.build_data()
with open(DB + "/teacher_model_params.pkl", "rb") as f:
    import pickle
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf

ch = []
for c in range(4):
    ch.append(np.load(DB + "/pi1_vhf_chain%d.npz" % c)["samples"])
Nc = min(s.shape[0] for s in ch)
chains = np.stack([s[:Nc] for s in ch], axis=0).astype(np.float32)
print("PI_1(joint) chains", chains.shape, flush=True)
print("acc per chain:", [round(float(np.load(DB + "/pi1_vhf_chain%d.npz" % c)["acc"]), 3) for c in range(4)], flush=True)
xn = [np.load(DB + "/pi1_vhf_chain%d.npz" % c)["xnorm"] for c in range(4)]
print("xnorm final:", [round(float(a[-1]), 2) for a in xn], flush=True)
sub = chains[:, :, ::max(1, chains.shape[2] // 400)]
R = sghmc.rhat(sub); E = sghmc.ess(sub) / chains.shape[0]
print("DIAG: Rhat min/med/max=%.3f/%.3f/%.3f frac>1.1=%.3f ESS/chain min/med=%.1f/%.1f"
      % (R.min(), np.median(R), R.max(), float((R > 1.1).mean()), E.min(), np.median(E)), flush=True)
post = chains.reshape(-1, chains.shape[2])
if post.shape[0] > 600:
    post = post[::max(1, post.shape[0] // 600)]

data = scipy.io.loadmat(DB + "/data_Ex.mat")
arr = np.asarray(data["u_1_test"], np.float32); wall = np.asarray(data["w"], np.float32)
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
pf = jax.jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(unf(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))


def stats(xl):
    mu = np.zeros(rows.shape[0]); sq = np.zeros(rows.shape[0])
    for xv in xl:
        p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
        mu += p; sq += p * p
    n = max(1, len(xl))
    return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))


xmap_wr = np.asarray(np.load(DB + "/pi1_wr01_map.npz")["xmap"], np.float32)
xmap_kd = np.asarray(np.load(DB + "/pi1_kd_map.npz")["xmap"], np.float32)
z = np.load(DB + "/fam1_wr01_ens.npz")
ens = [z["xmap"]] + [z["xens"][i] for i in range(5)]
mu_wr, _ = stats([xmap_wr]); mu_kd, _ = stats([xmap_kd]); mu_en, sd_en = stats(ens)
mu_p, sd_p = stats(post)
tsd = float(truth.std())
lim_fixed = {"in": 0.20, "bound": 0.51, "ext": 0.81}
ok3 = ok4 = True
for bn, bm in (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
               ("ext", rows[:, 1] > 0.011)):
    y = truth[bm]
    f = lambda m: float(np.sqrt(np.mean((m[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
    rp, rw, rk, re = f(mu_p), f(mu_wr), f(mu_kd), f(mu_en)
    s = sd_p[bm]; m = mu_p[bm]
    cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s))
           for lev in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
    ece = float(np.mean([abs(cov[l] - l) for l in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]))
    mpiw = float(np.mean(2 * norm.ppf(0.975) * s)) / tsd
    lim = lim_fixed[bn]
    ok3 = ok3 and (rp <= rw)
    ok4 = ok4 and (mpiw <= lim)
    print("%-5s post relL2=%.4f | MAP(wr.1)=%.4f | KD-MAP=%.4f | ens5=%.4f | PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn=%.4f (limit %.2f)"
          % (bn, rp, rw, rk, re, cov[0.9], cov[0.95], ece, mpiw, lim), flush=True)
c1 = bool(R.max() < 1.1); c2 = bool(E.min() > 200.0)
print("PREREG1 Rhat<1.1: %s (max %.3f)" % (c1, R.max()), flush=True)
print("PREREG2 ESS>200/chain: %s (min %.1f)" % (c2, E.min()), flush=True)
print("PREREG3 relL2<=MAP(wr.1): %s" % ok3, flush=True)
print("PREREG4 MPIWn<=limit: %s" % ok4, flush=True)
print("VERDICT: %s" % ("PASS" if (c1 and c2 and ok3 and ok4) else "FAIL"), flush=True)
cx = np.abs(rows[:, 2] - 1.0) < 1e-4
prof = []
print("sigma(t)@x=1 posterior:", flush=True)
for a in np.linspace(0, 0.02, 21):
    tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
    if tm.sum():
        v = float(sd_p[tm].mean()); prof.append((float(a), v)); print("  t=%.3f sd=%.4f" % (a, v), flush=True)
np.savez(DB + "/pi1_vhf_uq.npz", rows=rows, truth=truth, mu_post=mu_p, sd_post=sd_p,
         mu_wr=mu_wr, mu_kd=mu_kd, mu_en=mu_en, sd_en=sd_en,
         chains_sub=sub.astype(np.float32), rhat=R.astype(np.float32), ess_per_chain=E.astype(np.float32),
         tprof=np.array(prof, np.float32))
print("VHF-EVAL-DONE", flush=True)
