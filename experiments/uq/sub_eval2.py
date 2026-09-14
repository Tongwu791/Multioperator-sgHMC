"""sub_eval2.py — tagged evaluation of subspace samplers (HMC / ESS), same pre-registered criteria.

usage: sub_eval2.py <tag> <k>

Reads pi1_sub_<tag>_c{0..3}.npz, applies the identical criteria as sub_eval.py:
  (1) Rhat < 1.1 in BOTH spaces: z space (k dims) and prediction space (non-degenerate eval rows)
  (2) ESS > 200 per chain: z space min over dims binding; prediction-space 200-row subset reported
  (3) posterior-mean relL2 <= 0.013 / 0.016 / 0.025 (MAP(w_res=0.1) limits; ens5 reference reported)
  (4) MPIWn <= 0.20 / 0.51 / 0.81 (5 x ens5)
  extra: PICP90/95, ECE, sigma(t)@x=1, |z| drift, xnorm drift, sampler bookkeeping (dt / evals)
Prediction-space diagnostics use float64 and drop rows with sd <= 1e-12 (t=0 rows and the x=0 / x=2
columns are parameter-independent by the hard-constraint ansatz).
"""
import os, sys
import numpy as np
import scipy.io
import jax, jax.numpy as jnp
from jax import vmap
from scipy.stats import norm
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P
import sghmc

DB = P.DBASE
TAG = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LIM3 = {"in": 0.013, "bound": 0.016, "ext": 0.025}
REF3 = {"in": 0.008, "bound": 0.011, "ext": 0.018}
LIM4 = {"in": 0.20, "bound": 0.51, "ext": 0.81}

P.build_data()
with open(os.path.join(DB, "teacher_model_params.pkl"), "rb") as f:
    import pickle
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf

pca = np.load(os.path.join(DB, "pi1_sub_pca.npz"))
xmap = np.asarray(pca["xmap"], np.float32)
V = np.asarray(pca["V"][:K], np.float64); lam = np.asarray(pca["lam"][:K], np.float64)
Pw = (V.T * np.sqrt(lam)[None, :]).astype(np.float32)

zs, xns, extra, stats_, nprops = [], [], [], [], []
sig = None
for c in range(4):
    d = np.load(os.path.join(DB, "pi1_sub_%s_c%d.npz" % (TAG, c)))
    zs.append(np.asarray(d["zs"], np.float32))
    xns.append(np.asarray(d["xnorm"], np.float32))
    nprops.append(int(d["nprop"]))
    stats_.append(str(d["status"]))
    if "sigma" in d:
        sig = float(d["sigma"])
    if "evals" in d:
        extra.append("evals_mean=%.2f" % float(np.asarray(d["evals"]).mean()))
    elif "acc" in d:
        acc = np.asarray(d["acc"], np.float32)
        extra.append("acc=%.3f dt=%.4f" % (float(acc.mean()), float(d["dt_final"])))
    else:
        extra.append("-")
N = min(z.shape[0] for z in zs)
Z = np.stack([z[:N] for z in zs], 0)
print("TAG=%s k=%d sigma=%s proposals/chain=%s samples/chain=%d per-chain=%s status=%s"
      % (TAG, K, sig, nprops, N, extra, stats_), flush=True)
print("|z| per chain (mean/max): %s" %
      [(round(float(np.linalg.norm(Z[c], axis=1).mean()), 2), round(float(np.linalg.norm(Z[c], axis=1).max()), 2))
       for c in range(4)], flush=True)
print("xnorm(theta) per chain (first/last): %s" %
      [(round(float(x[0]), 1), round(float(x[-1]), 1)) for x in xns], flush=True)

Rz = sghmc.rhat(Z); Ez = sghmc.ess(Z) / 4.0
print("DIAG z-space: Rhat max=%.3f (med %.3f)  ESS/chain min=%.1f med=%.1f"
      % (Rz.max(), np.median(Rz), Ez.min(), np.median(Ez)), flush=True)

data = scipy.io.loadmat(os.path.join(DB, "data_Ex.mat"))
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
nrow = rows.shape[0]
u0 = np.stack([arr[int(rows[r, 0])][0, ::4] for r in range(nrow)]).astype(np.float32)
fA = jnp.asarray((-u0).astype(np.float32)); uA = jnp.asarray(u0)
wA = jnp.asarray(wall[[int(rows[r, 0]) for r in range(nrow)]].astype(np.float32))
pf = jax.jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(unf(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))

PRED_MAX = 500          # per-chain cap for the prediction-space forwards (ESS chains store ~20k samples)
sel = np.linspace(0, N - 1, min(PRED_MAX, N)).astype(int)
NP = len(sel)
PRED = np.zeros((4, NP, nrow), np.float32)
for c in range(4):
    for i, si in enumerate(sel):
        PRED[c, i] = np.asarray(pf(jnp.asarray(xmap + Pw @ Z[c, si], jnp.float32)), np.float32)
print("pred-space forwards: %d samples/chain (of %d stored) on %d rows" % (NP, N, nrow), flush=True)
PRF = np.asarray(PRED, np.float64)
sdrow = PRF.reshape(-1, nrow).std(0)
valid = np.where(sdrow > 1e-12)[0]
print("pred-space rows: %d total, %d degenerate (parameter-independent) -> excluded" % (nrow, nrow - len(valid)), flush=True)
Rp = sghmc.rhat(PRF[:, :, valid])
print("DIAG pred-space: Rhat max=%.3f med=%.3f frac>1.1=%.4f (%d rows, float64)"
      % (Rp.max(), np.median(Rp), float((Rp > 1.1).mean()), len(valid)), flush=True)
sub = valid[np.linspace(0, len(valid) - 1, min(200, len(valid))).astype(int)]
Ep = sghmc.ess(PRF[:, :, sub]) / 4.0
print("DIAG pred-space (200-row subset): ESS/chain min=%.1f med=%.1f" % (Ep.min(), np.median(Ep)), flush=True)
mu_p = PRED.reshape(-1, nrow).mean(0); sd_p = PRED.reshape(-1, nrow).std(0)


def stats_of(xl):
    mu = np.zeros(nrow); sq = np.zeros(nrow)
    for xv in xl:
        p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
        mu += p; sq += p * p
    n = max(1, len(xl))
    return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))


ze = np.load(os.path.join(DB, "fam1_wr01_ens.npz"))
ens = [np.asarray(ze["xmap"], np.float32)] + [np.asarray(ze["xens"][i], np.float32) for i in range(5)]
mu_wr, _ = stats_of([xmap]); mu_en, sd_en = stats_of(ens)
tsd = float(truth.std())

print("== band metrics (posterior vs pre-registered limits) ==", flush=True)
ok3 = ok4 = True
band_out = {}
bands = (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
         ("ext", rows[:, 1] > 0.011))
for bn, bm in bands:
    y = truth[bm]
    f = lambda m: float(np.sqrt(np.mean((m[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
    rp, rw, re = f(mu_p), f(mu_wr), f(mu_en)
    s = sd_p[bm]; m = mu_p[bm]
    cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s))
           for lev in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
    ece = float(np.mean([abs(cov[l] - l) for l in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]))
    mpiw = float(np.mean(2 * norm.ppf(0.975) * s)) / tsd
    p3 = rp <= LIM3[bn]; p4 = mpiw <= LIM4[bn]
    ok3 = ok3 and p3; ok4 = ok4 and p4
    print("%-5s post relL2=%.4f (MAP=%.4f lim %.3f -> %s | ens5=%.4f ref %.3f)"
          % (bn, rp, rw, LIM3[bn], p3, re, REF3[bn]), flush=True)
    print("      PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn=%.4f (lim %.2f -> %s)"
          % (cov[0.9], cov[0.95], ece, mpiw, LIM4[bn], p4), flush=True)
    band_out[bn] = dict(relL2=rp, relL2_map=rw, relL2_ens=re, picp90=cov[0.9], picp95=cov[0.95],
                        ece=ece, mpiw=mpiw, ok3=p3, ok4=p4)
cx = np.abs(rows[:, 2] - 1.0) < 1e-4
prof = []
for a in np.linspace(0, 0.02, 21):
    tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
    if tm.sum():
        prof.append((float(a), float(sd_p[tm].mean()), float(sd_en[tm].mean())))
print("sigma(t)@x=1: t=0 %.4f / t=0.01 %.4f / t=0.02 %.4f (ens5 %.4f / %.4f / %.4f)"
      % (prof[0][1], prof[10][1], prof[-1][1], prof[0][2], prof[10][2], prof[-1][2]), flush=True)

c1 = bool(Rz.max() < 1.1 and Rp.max() < 1.1)
c2 = bool(Ez.min() > 200.0)
print("PREREG1 Rhat<1.1 both spaces: %s (z max %.3f, pred max %.3f, pred frac>1.1 %.4f)"
      % (c1, Rz.max(), Rp.max(), float((Rp > 1.1).mean())), flush=True)
print("PREREG2 ESS>200/chain: %s (z min %.1f med %.1f | pred-subset min %.1f med %.1f)"
      % (c2, Ez.min(), np.median(Ez), Ep.min(), np.median(Ep)), flush=True)
print("PREREG3 relL2<=MAP(wr.1) limits: %s" % ok3, flush=True)
print("PREREG4 MPIWn<=5x ens5 limits: %s" % ok4, flush=True)
verdict = "PASS" if (c1 and c2 and ok3 and ok4) else "FAIL"
print("VERDICT %s: %s" % (TAG, verdict), flush=True)

np.savez(os.path.join(DB, "pi1_sub_uq_%s.npz" % TAG), rows=rows, truth=truth,
         mu_post=mu_p, sd_post=sd_p, mu_map=mu_wr, mu_en=mu_en, sd_en=sd_en,
         rhat_z=Rz.astype(np.float32), ess_z=Ez.astype(np.float32),
         rhat_pred_sub=Rp[np.linspace(0, len(Rp) - 1, min(200, len(Rp))).astype(int)].astype(np.float32),
         ess_pred_sub=Ep.astype(np.float32), tprof=np.array(prof, np.float32),
         zs=np.asarray(Z, np.float32), pr1=np.array(c1), pr2=np.array(c2), pr3=np.array(ok3),
         pr4=np.array(ok4), verdict=np.asarray(verdict), k=np.array(K),
         sigma=np.array(sig if sig is not None else np.nan), band_json=np.asarray(str(band_out)),
         tag=np.asarray(TAG))
print("SUB-EVAL2-DONE %s" % TAG, flush=True)
