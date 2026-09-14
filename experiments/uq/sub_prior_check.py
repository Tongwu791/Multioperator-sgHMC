"""sub_prior_check.py — prior predictive calibration of the subspace prior scale sigma (PI_1).

Protocol (VI-HMC / drbayes style prior predictive check):
  z ~ N(0, sigma^2 I_k)  ->  theta = theta_MAP + V_k sqrt(lambda_k) z  ->  forward on the eval grid
  -> measure the prior-predictive MPIWn per band and compare with the ens5 in-domain level (0.04).
Choose sigma* such that the prior bandwidth is at the ens5 in-domain level or slightly wider
(target: in-band MPIWn ~ 0.04-0.06). Writes pi1_sub_prior_sigma.txt and prints the table.

usage: sub_prior_check.py [k] [nsample]
"""
import os, sys, time
import numpy as np
import scipy.io
import jax, jax.numpy as jnp
from jax import vmap
from scipy.stats import norm
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P

DB = P.DBASE
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SIGMAS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
TARGET_IN = 0.04          # ens5 in-domain MPIWn level
T0 = time.time()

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
print("prior predictive check: k=%d, %d draws per sigma, sqrt(lam)=%s"
      % (K, NS, np.round(np.sqrt(lam), 3).tolist()), flush=True)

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
tsd = float(truth.std())
BANDS = (("in", rows[:, 1] <= 0.009), ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
         ("ext", rows[:, 1] > 0.011))
rng = np.random.default_rng(2026)

# ens5 reference row and MAP row
ze = np.load(os.path.join(DB, "fam1_wr01_ens.npz"))
ens = [np.asarray(ze["xmap"], np.float32)] + [np.asarray(ze["xens"][i], np.float32) for i in range(5)]


def stats_of(xl):
    mu = np.zeros(nrow); sq = np.zeros(nrow)
    for xv in xl:
        p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
        mu += p; sq += p * p
    n = max(1, len(xl))
    return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))


mu_en, sd_en = stats_of(ens)
print("reference MPIWn: ens5 = %s" % {bn: round(float(np.mean(2 * norm.ppf(0.975) * sd_en[bm])) / tsd, 4)
                                      for bn, bm in BANDS}, flush=True)
print("%-8s %-10s %-10s %-10s %-10s %-10s %-10s" % ("sigma", "|dz|", "MPIWn_in", "MPIWn_bd", "MPIWn_ext", "PICP90_in", "PICP95_in"), flush=True)
tab = []
for sg in SIGMAS:
    Zs = rng.normal(size=(NS, K)) * sg
    TH = xmap[None, :] + Zs @ Pw.T
    mu = np.zeros(nrow); sq = np.zeros(nrow)
    for i in range(NS):
        p = np.asarray(pf(jnp.asarray(TH[i], jnp.float32)), np.float32)
        mu += p; sq += p * p
    mu /= NS
    sd = np.sqrt(np.maximum(sq / NS - mu ** 2, 0))
    row = {"sigma": sg, "dz": float(np.linalg.norm(TH - xmap[None, :], axis=1).mean())}
    for bn, bm in BANDS:
        y = truth[bm]; m = mu[bm]; s = sd[bm]
        row["mpiw_" + bn] = float(np.mean(2 * norm.ppf(0.975) * s)) / tsd
        row["picp90_" + bn] = float(np.mean(np.abs(y - m) <= norm.ppf(0.95) * s))
        row["picp95_" + bn] = float(np.mean(np.abs(y - m) <= norm.ppf(0.975) * s))
    tab.append(row)
    print("%-8.3f %-10.3f %-10.4f %-10.4f %-10.4f %-10.3f %-10.3f"
          % (sg, row["dz"], row["mpiw_in"], row["mpiw_bound"], row["mpiw_ext"],
             row["picp90_in"], row["picp95_in"]), flush=True)

# choose sigma*: smallest sigma whose in-band MPIWn reaches the ens5 level (0.04), else the closest
ok = [r["sigma"] for r in tab if r["mpiw_in"] >= TARGET_IN]
if ok:
    s_star = min(ok)
else:
    s_star = max(r["sigma"] for r in tab)
print("chosen sigma* = %.3f (in-band MPIWn target >= %.3f; ens5 level ~0.04, 'or slightly wider')" % (s_star, TARGET_IN), flush=True)
row_star = [r for r in tab if r["sigma"] == s_star][0]
print("sigma* check: |dz| mean=%.3f  MPIWn in/bound/ext = %.4f / %.4f / %.4f  PICP90 in/bound/ext = %.3f / %.3f / %.3f"
      % (row_star["dz"], row_star["mpiw_in"], row_star["mpiw_bound"], row_star["mpiw_ext"],
         row_star["picp90_in"], row_star["picp90_bound"], row_star["picp90_ext"]), flush=True)
open(os.path.join(DB, "pi1_sub_prior_sigma.txt"), "w").write("%.4f\n" % s_star)
np.savez(os.path.join(DB, "pi1_sub_prior_check.npz"),
         sigmas=np.array([r["sigma"] for r in tab]),
         mpiw_in=np.array([r["mpiw_in"] for r in tab]), mpiw_bound=np.array([r["mpiw_bound"] for r in tab]),
         mpiw_ext=np.array([r["mpiw_ext"] for r in tab]), dz=np.array([r["dz"] for r in tab]),
         picp90_in=np.array([r["picp90_in"] for r in tab]), picp95_in=np.array([r["picp95_in"] for r in tab]),
         sigma_star=np.array(s_star), k=np.array(K), ns=np.array(NS))
print("SUB-PRIOR-CHECK-DONE %.0fs" % (time.time() - T0), flush=True)
