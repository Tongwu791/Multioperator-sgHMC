"""vh_full_eval.py FAM — combine 4 chains, diagnostics, prereg criteria, UQ metrics,
sigma(t)@x=1, subset-chain npz.  Prints table to stdout (redirected to vh_full_piFAM.log).
"""
import os, sys, time
import numpy as np
import scipy.io
import jax.numpy as jnp
from jax import vmap
from scipy.stats import norm

import phase2_pi1 as P
import sghmc
import family_uq2 as F

DB = P.DBASE
fam = int(sys.argv[1])
tag = "PI_%d" % fam
S = F.build(fam)
unf = S["unf"]

ch = []
for c in range(4):
    f = DB + "/fam%d_vh_chain%d.npz" % (fam, c)
    if not os.path.exists(f):
        print("MISSING chain", c, "-> abort", flush=True)
        sys.exit(2)
    ch.append(np.load(f)["samples"])
Nc = min(s.shape[0] for s in ch)
chains = np.stack([s[:Nc] for s in ch], axis=0).astype(np.float32)
print("%s chains shape %s" % (tag, chains.shape), flush=True)
accs = [float(np.load(DB + "/fam%d_vh_chain%d.npz" % (fam, c))["acc"]) for c in range(4)]
xn = [np.load(DB + "/fam%d_vh_chain%d.npz" % (fam, c))["xnorm"] for c in range(4)]
print("%s accept per chain: %s" % (tag, np.round(accs, 3).tolist()), flush=True)
print("%s xnorm final per chain: %s (median %.2f, max %.2f)"
      % (tag, [round(float(a[-1]), 2) for a in xn], float(np.median([a[-1] for a in xn])),
         float(max(a.max() for a in xn))), flush=True)

sub = chains[:, :, ::max(1, chains.shape[2] // 400)]
R = sghmc.rhat(sub)
E = sghmc.ess(sub) / chains.shape[0]
print("DIAG(%s): Rhat min/med/max=%.3f/%.3f/%.3f frac>1.1=%.3f  ESS/chain min/med=%.1f/%.1f"
      % (tag, R.min(), np.median(R), R.max(), float((R > 1.1).mean()), E.min(), np.median(E)), flush=True)

post = chains.reshape(-1, chains.shape[2])
if post.shape[0] > 600:
    post = post[::max(1, post.shape[0] // 600)]

# eval grid (family key)
data = scipy.io.loadmat(DB + "/data_Ex.mat")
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
pf = None
try:
    pf = __import__("jax").jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(unf(xv), f, u, t, x, w),
                                               in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))
except Exception as e:
    print("jit err", e, flush=True)


def stats(xlist):
    mu = np.zeros(rows.shape[0]); sq = np.zeros(rows.shape[0])
    for xv in xlist:
        p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
        mu += p; sq += p * p
    n = max(1, len(xlist))
    return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))


tsd = float(truth.std())
xkd = np.asarray(sg := np.load(DB + "/fam%d_kd_map.npz" % fam)["xmap"], np.float32)
mu_kd, _ = stats([xkd])
mu_p, sd_p = stats(post)
# ens5 reference widths from famN_wr01_uq.npz (sd_en) if present
ens_lim = {}
try:
    z = np.load(DB + "/fam%d_wr01_uq.npz" % fam)
    sd_en = z["sd_en"]
    for bn, bm in (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
                   ("ext", rows[:, 1] > 0.011)):
        ens_lim[bn] = float(np.mean(2 * norm.ppf(0.975) * sd_en[bm])) / tsd
except Exception as e:
    print("ens5 ref missing", e, flush=True)
    ens_lim = {"in": 0.2, "bound": 0.5, "ext": 0.8}

ok3 = ok4 = True
for bn, bm in (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
               ("ext", rows[:, 1] > 0.011)):
    y = truth[bm]
    r_kd = float(np.sqrt(np.mean((mu_kd[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
    r_p = float(np.sqrt(np.mean((mu_p[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
    s = sd_p[bm]; m = mu_p[bm]
    cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s))
           for lev in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
    ece = float(np.mean([abs(cov[l] - l) for l in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]))
    mpiw = float(np.mean(2 * norm.ppf(0.975) * s)) / tsd
    lim = 5 * ens_lim.get(bn, np.inf)
    ok3 = ok3 and (r_p <= r_kd)
    ok4 = ok4 and (mpiw <= lim)
    print("%s %-5s relL2(post)=%.4f vs KD-MAP=%.4f | PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn=%.4f (limit %.3f) -> c3=%s c4=%s"
          % (tag, bn, r_p, r_kd, cov[0.9], cov[0.95], ece, mpiw, lim, r_p <= r_kd, mpiw <= lim), flush=True)

c1 = bool(R.max() < 1.1)
c2 = bool(E.min() > 200.0)
print("%s PREREG1 Rhat<1.1: %s (max %.3f)" % (tag, c1, R.max()), flush=True)
print("%s PREREG2 ESS>200/chain: %s (min %.1f)" % (tag, c2, E.min()), flush=True)
print("%s PREREG3 relL2<=KD-MAP: %s" % (tag, ok3), flush=True)
print("%s PREREG4 MPIWn<=5xens5: %s" % (tag, ok4), flush=True)
print("%s VERDICT: %s" % (tag, "PASS" if (c1 and c2 and ok3 and ok4) else "FAIL"), flush=True)

cx = np.abs(rows[:, 2] - 1.0) < 1e-4
print("%s sigma(t)@x=1 (posterior):" % tag, flush=True)
prof = []
for a in np.linspace(0, 0.02, 21):
    tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
    if tm.sum():
        v = float(sd_p[tm].mean())
        prof.append((float(a), v))
        print("  t=%.3f sd=%.4f" % (a, v), flush=True)

np.savez(DB + "/fam%d_vh_uq.npz" % fam, rows=rows, truth=truth,
         mu_kd=mu_kd, mu_post=mu_p, sd_post=sd_p, tprof=np.array(prof, np.float32),
         chains_sub=sub.astype(np.float32), rhat=R.astype(np.float32), ess_per_chain=E.astype(np.float32))
print("%s EVAL-DONE" % tag, flush=True)
