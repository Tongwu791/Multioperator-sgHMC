"""sub_eval.py — step 3 of subspace HMC (PI_1): diagnostics + pre-registered criteria.

usage: sub_eval.py <k>

Criteria (pre-registered in sub.log before the run):
  (1) Rhat < 1.1 in BOTH spaces: z space (max over k dims) and prediction space (max over 3528 rows)
  (2) ESS > 200 per chain: z space (min over dims) is binding; prediction space (200-row subset,
      min/median) is reported as extra
  (3) posterior-mean relL2 <= MAP(wr=0.1) per band, pre-registered limits in/bound/ext =
      0.013 / 0.016 / 0.025 (ens5 reference 0.008 / 0.011 / 0.018 is reported, not required)
  (4) MPIWn <= 5x ens5 per band: fixed limits 0.20 / 0.51 / 0.81
  extra: PICP90/95, ECE, sigma(t)@x=1 profile, |z| and xnorm drift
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
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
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

zs, rates, dts, xns, stats_, nprops = [], [], [], [], [], []
for c in range(4):
    d = np.load(os.path.join(DB, "pi1_sub_chain%d_k%d.npz" % (c, K)))
    zs.append(np.asarray(d["zs"], np.float32))
    rates.append(float(np.asarray(d["acc"], np.float32).mean()))   # overall rate over the whole chain
    dts.append(float(d["dt_final"]))
    xns.append(np.asarray(d["xnorm"], np.float32))
    stats_.append(str(d["status"]))
    nprops.append(int(d["nprop"]))
N = min(z.shape[0] for z in zs)
Z = np.stack([z[:N] for z in zs], 0)                      # (C, N, k)
print("PI_1 subspace k=%d: chains=4 proposals/chain=%s samples/chain=%d  accept=%s  dt=%s  status=%s"
      % (K, nprops, N, [round(r, 3) for r in rates], [round(d, 4) for d in dts], stats_), flush=True)
print("|z| per chain (mean/max): %s" % [(round(float(np.linalg.norm(Z[c], axis=1).mean()), 2),
                                         round(float(np.linalg.norm(Z[c], axis=1).max()), 2)) for c in range(4)], flush=True)
print("xnorm(theta) per chain (first/last): %s" % [(round(float(x[0]), 1), round(float(x[-1]), 1)) for x in xns], flush=True)

# ---- z-space diagnostics ----
Rz = sghmc.rhat(Z); Ez = sghmc.ess(Z) / 4.0
print("DIAG z-space: Rhat max=%.3f (med %.3f)  ESS/chain min=%.1f med=%.1f"
      % (Rz.max(), np.median(Rz), Ez.min(), np.median(Ez)), flush=True)

# ---- prediction-space diagnostics ----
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

PRED = np.zeros((4, N, nrow), np.float32)
for c in range(4):
    for i in range(N):
        PRED[c, i] = np.asarray(pf(jnp.asarray(xmap + Pw @ Z[c, i], jnp.float32)), np.float32)
# --- evaluator fix (RUN 2, documented in sub.log): t=0 rows and the x=0 / x=2 columns are
#     parameter-independent (hard-constraint ansatz u=(1-t/.01)u_init + t/.01 + (t/.01)(x(2-x)/4)*...),
#     so their variance across posterior samples is exactly 0. Two consequences had to be handled:
#     (i) Gelman-Rubin is 0/0 for those rows; (ii) in float32 the guard constant 1e-300 underflows to
#     0, which turns that 0/0 into nan even for rows that are *nearly* constant (sd ~ 1e-23).
#     Fix: run prediction-space diagnostics in float64 and exclude rows with sd <= 1e-12.
#     Criteria unchanged.
PRF = np.asarray(PRED, np.float64)
sdrow = PRF.reshape(-1, nrow).std(0)
scale = float(np.percentile(np.abs(PRF[np.isfinite(PRF)]), 99.9))
valid = np.where(sdrow > 1e-12)[0]
ndeg = int(nrow - len(valid))
print("pred-space rows: %d total, %d degenerate (sd <= 1e-12; t=0 %.3f of them, x=0 %.3f, x=2 %.3f) -> excluded"
      % (nrow, ndeg, float((rows[sdrow <= 1e-12, 1] == 0).mean()),
         float((rows[sdrow <= 1e-12, 2] == 0).mean()), float((rows[sdrow <= 1e-12, 2] == 2).mean())), flush=True)
Rp = sghmc.rhat(PRF[:, :, valid])
print("DIAG pred-space: Rhat max=%.3f med=%.3f frac>1.1=%.4f (on %d non-degenerate rows, float64)"
      % (Rp.max(), np.median(Rp), float((Rp > 1.1).mean()), len(valid)), flush=True)
sub = valid[np.linspace(0, len(valid) - 1, min(200, len(valid))).astype(int)]
Ep = sghmc.ess(PRF[:, :, sub]) / 4.0
print("DIAG pred-space (200-row subset of non-degenerate rows): ESS/chain min=%.1f med=%.1f"
      % (Ep.min(), np.median(Ep)), flush=True)
mu_p = PRED.reshape(-1, nrow).mean(0); sd_p = PRED.reshape(-1, nrow).std(0)


def stats_of(xl):
    mu = np.zeros(nrow); sq = np.zeros(nrow)
    for xv in xl:
        p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
        mu += p; sq += p * p
    n = max(1, len(xl))
    return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))


xmap_wr = xmap
ze = np.load(os.path.join(DB, "fam1_wr01_ens.npz"))
ens = [np.asarray(ze["xmap"], np.float32)] + [np.asarray(ze["xens"][i], np.float32) for i in range(5)]
mu_wr, _ = stats_of([xmap_wr]); mu_en, sd_en = stats_of(ens)
tsd = float(truth.std())

print("== band metrics (posterior vs pre-registered limits) ==", flush=True)
ok3 = ok4 = True
bands = (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
         ("ext", rows[:, 1] > 0.011))
band_out = {}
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
    print("%-5s post relL2=%.4f (MAP-wr.1=%.4f lim %.3f -> %s | ens5=%.4f ref %.3f)" % (bn, rp, rw, LIM3[bn], p3, re, REF3[bn]), flush=True)
    print("      PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn=%.4f (lim %.2f -> %s)"
          % (cov[0.9], cov[0.95], ece, mpiw, LIM4[bn], p4), flush=True)
    band_out[bn] = dict(relL2=rp, relL2_map=rw, relL2_ens=re, picp90=cov[0.9], picp95=cov[0.95],
                        ece=ece, mpiw=mpiw, ok3=p3, ok4=p4)
cx = np.abs(rows[:, 2] - 1.0) < 1e-4
prof = []
print("sigma(t)@x=1 (posterior, ens5, MAP):", flush=True)
for a in np.linspace(0, 0.02, 21):
    tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
    if tm.sum():
        v1 = float(sd_p[tm].mean()); v2 = float(sd_en[tm].mean())
        prof.append((float(a), v1, v2))
        print("  t=%.3f  post=%.4f  ens5=%.4f  ratio=%.2f" % (a, v1, v2, v1 / max(v2, 1e-9)), flush=True)

c1 = bool(Rz.max() < 1.1 and Rp.max() < 1.1)
c2 = bool(Ez.min() > 200.0)
print("PREREG1 Rhat<1.1 both spaces: %s (z max %.3f, pred max %.3f on %d non-degenerate rows, pred frac>1.1 %.4f)"
      % (c1, Rz.max(), Rp.max(), len(valid), float((Rp > 1.1).mean())), flush=True)
print("PREREG2 ESS>200/chain: %s (z min %.1f med %.1f | pred-subset min %.1f med %.1f)"
      % (c2, Ez.min(), np.median(Ez), Ep.min(), np.median(Ep)), flush=True)
print("PREREG3 relL2<=MAP(wr.1) limits: %s" % ok3, flush=True)
print("PREREG4 MPIWn<=5x ens5 limits: %s" % ok4, flush=True)
verdict = "PASS" if (c1 and c2 and ok3 and ok4) else "FAIL"
print("VERDICT k=%d: %s" % (K, verdict), flush=True)

np.savez(os.path.join(DB, "pi1_sub_uq_k%d.npz" % K), rows=rows, truth=truth,
         mu_post=mu_p, sd_post=sd_p, mu_map=mu_wr, mu_en=mu_en, sd_en=sd_en,
         rhat_z=Rz.astype(np.float32), ess_z=Ez.astype(np.float32),
         rhat_pred_sub=Rp[np.linspace(0, len(Rp) - 1, min(200, len(Rp))).astype(int)].astype(np.float32),
         ess_pred_sub=Ep.astype(np.float32),
         tprof=np.array(prof, np.float32), zs=np.asarray(Z, np.float32),
         rates=np.array(rates, np.float32), dts=np.array(dts, np.float32),
         pr1=np.array(c1), pr2=np.array(c2), pr3=np.array(ok3), pr4=np.array(ok4),
         verdict=np.asarray(verdict), k=np.array(K), band_json=np.asarray(str(band_out)))
print("SUB-EVAL-DONE k=%d" % K, flush=True)
