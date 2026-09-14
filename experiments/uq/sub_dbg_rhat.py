"""sub_dbg_rhat.py — why is prediction-space Rhat nan? (PI_1 subspace k=10, diagnostic only)

Rebuilds the (4, N, nrow) prediction array exactly as sub_eval.py does, then reports per-row
diagnostics: pooled sd, within/between variance, Rhat, and the (t,x) coordinates of any nan/inf row.
Also checks finiteness of theta for every stored sample.
"""
import os
import numpy as np
import scipy.io
import jax, jax.numpy as jnp
from jax import vmap
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P

DB = P.DBASE
K = 10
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

zs = [np.load(os.path.join(DB, "pi1_sub_chain%d_k%d.npz" % (c, K)))["zs"].astype(np.float32) for c in range(4)]
N = min(z.shape[0] for z in zs)
Z = np.stack([z[:N] for z in zs], 0)
print("samples/chain=%d total=%d" % (N, 4 * N), flush=True)

TH = np.zeros((4, N, xmap.shape[0]), np.float32)
for c in range(4):
    TH[c] = xmap[None, :] + Z[c] @ Pw.T
print("theta finite: %s ; |theta| max=%.3e ; nan count=%d" %
      (bool(np.isfinite(TH).all()), float(np.abs(TH).max()), int((~np.isfinite(TH)).sum())), flush=True)
print("|theta-theta_MAP| max=%.3f" % float(np.linalg.norm(TH.reshape(-1, TH.shape[2]) - xmap[None, :], axis=1).max()), flush=True)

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
        PRED[c, i] = np.asarray(pf(jnp.asarray(TH[c, i], jnp.float32)), np.float32)
print("pred finite: %s ; |pred| max=%.3e ; nan=%d inf=%d" %
      (bool(np.isfinite(PRED).all()), float(np.abs(PRED[np.isfinite(PRED)]).max()),
       int(np.isnan(PRED).sum()), int(np.isinf(PRED).sum())), flush=True)

flat = PRED.reshape(-1, nrow)
sd = flat.std(0)
print("rows with sd==0: %d (t=0 rows %d, x=0 rows %d, x=2 rows %d)" %
      (int((sd == 0).sum()), int((rows[sd == 0, 1] == 0).sum()),
       int((rows[sd == 0, 2] == 0).sum()), int((rows[sd == 0, 2] == 2).sum())), flush=True)

C, NN, _ = PRED.shape
m = PRED.mean(axis=1); M = m.mean(axis=0)
W = PRED.var(axis=1, ddof=1).mean(axis=0)
B = NN / (C - 1.0) * ((m - M) ** 2).sum(axis=0)
var_est = (NN - 1.0) / NN * W + B / NN
with np.errstate(all="ignore"):
    R = np.sqrt(var_est / np.maximum(W, 1e-300))
bad = ~np.isfinite(R)
print("Rhat non-finite rows: %d" % int(bad.sum()), flush=True)
for i in np.where(bad)[0][:20]:
    print("  row %4d (sample %d, t=%.3f, x=%.2f): sd=%.3e W=%.3e B=%.3e var_est=%.3e R=%.3e predmax=%.3e"
          % (i, rows[i, 0], rows[i, 1], rows[i, 2], sd[i], W[i], B[i], var_est[i], R[i],
             float(np.abs(flat[:, i]).max())), flush=True)
good = np.isfinite(R)
print("Rhat on finite rows: max=%.4f med=%.4f frac>1.1=%.5f" %
      (R[good].max(), np.median(R[good]), float((R[good] > 1.1).mean())), flush=True)
print("Rhat by t (median):", [(round(float(t), 3), round(float(np.median(R[good & (rows[:, 1] == t)])), 4))
                              for t in np.unique(rows[:, 1])][:6], flush=True)
print("SUB-DBG-DONE", flush=True)
