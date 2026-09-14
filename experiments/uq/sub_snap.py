"""sub_snap.py — step 1 of subspace HMC (PI_1): snapshot collection + PCA basis.

Runs ONE aligned (w_res=0.1) Adam training pass, 5000 steps, snapshot every 50 steps
-> 100 snapshots; then merges MAP + the 5 cached ens5 finals -> 106 points total.
Center by MAP, PCA via SVD, report eigenvalue spectrum (top 50 + cumulative), and save
the whitened basis P_w = V_k * sqrt(lambda_k) for k = KMAX (25).

Objective form / batch / lr / steps are the ens5 config (10*sqrt(kd) + sqrt(WR)*sqrt(res),
batch 4096/2048, lr 1e-4, 5000 steps); the data are the same full-batch KD/RES sets that
vhf used as the HMC target, so the snapshot ensemble and the target live on the same data.

Scratch only; original files untouched.
"""
import os, time, pickle
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P

DB = P.DBASE
WR = 0.1
STEPS = 5000
EVERY = 50
LR = 1e-4
SEED = 99
KMAX = 25
T0 = time.time()


def main():
    P.build_data()
    with open(os.path.join(DB, "teacher_model_params.pkl"), "rb") as fh:
        fp, bp0, tp0 = pickle.load(fh)
    P.FEAT = fp
    p0 = P.prune((bp0, tp0), 50)
    xr, unf = ravel_pytree(p0)
    P.UNF = unf
    d = int(xr.shape[0])

    xmap = np.asarray(np.load(os.path.join(DB, "fam1_wr01_map.npz"))["xmap"], np.float32)
    ze = np.load(os.path.join(DB, "fam1_wr01_ens.npz"))
    ens = [np.asarray(ze["xmap"], np.float32)] + [np.asarray(ze["xens"][i], np.float32) for i in range(5)]
    print("PI_1 subspace snapshots: d=%d  MAP=%s  ens members=%d" % (d, xmap.shape, len(ens) - 1), flush=True)

    nkd = P.KD["f"].shape[0]

    def obj(xx, ki, ri):
        return (10.0 * jnp.sqrt(P.kd_mse(P.UNF(xx), ki))
                + jnp.sqrt(WR) * jnp.sqrt(P.res_mse(P.UNF(xx), ri)))

    gm = jit(grad(obj))
    x = jnp.asarray(xmap)
    m = jnp.zeros_like(x); v = jnp.zeros_like(x)
    r = jax.random.PRNGKey(SEED)
    _ = gm(x, jnp.arange(4096), jnp.arange(2048)); jax.block_until_ready(_)
    print("compiled (%.0fs), Adam from MAP seed=%d" % (time.time() - T0, SEED), flush=True)

    snaps = []
    for it in range(1, STEPS + 1):
        r, k1, k2 = jax.random.split(r, 3)
        ki = jax.random.choice(k1, nkd, (4096,), replace=False)
        ri = jax.random.choice(k2, P.Nres, (2048,), replace=False)
        g = gm(x, ki, ri)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        x = x - LR * (m / (1 - 0.9 ** it)) / (jnp.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
        if it % EVERY == 0:
            snaps.append(np.asarray(x, np.float32))
            if (it // EVERY) % 10 == 0:
                print("  snap %3d/%d  step=%d  (%.0fs)" % (len(snaps), STEPS // EVERY, it, time.time() - T0), flush=True)
    S = np.stack(snaps, 0)
    nsnap = S.shape[0]

    tags = ["MAP"] + ["ens%d" % i for i in range(1, 6)] + ["s%03d" % k for k in range(nsnap)]
    X = np.concatenate([xmap[None, :]] + [e[None, :] for e in ens[1:]] + [S], axis=0)
    print("snapshot set: %d points (%d trajectory + MAP + 5 ens finals)" % (X.shape[0], nsnap), flush=True)

    # ---- PCA (centered at MAP) ----
    Xc = (X.astype(np.float64) - xmap.astype(np.float64)[None, :])
    print("centering norms |theta-MAP|: min=%.2f med=%.2f max=%.2f" %
          (np.linalg.norm(Xc, axis=1).min(), np.median(np.linalg.norm(Xc, axis=1)),
           np.linalg.norm(Xc, axis=1).max()), flush=True)
    U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = sv ** 2 / (X.shape[0] - 1)
    ratio = lam / lam.sum()
    cum = np.cumsum(ratio)
    print("== PCA eigenvalue spectrum (lambda_i, ratio, cumulative) ==", flush=True)
    for i in range(min(50, len(lam))):
        print("  i=%2d  lambda=%.4e  ratio=%.4e  cum=%.4f" % (i + 1, lam[i], ratio[i], cum[i]), flush=True)
    print("truncation at k: " + "  ".join("k=%d cum=%.4f" % (k, cum[k - 1]) for k in (1, 2, 5, 10, 25, 50)), flush=True)
    print("perturbation scale sqrt(lambda_i) for i<=10: %s"
          % np.round(np.sqrt(lam[:10]), 3).tolist(), flush=True)

    np.savez(os.path.join(DB, "pi1_sub_snap_full.npz"), X=X.astype(np.float32), tags=np.array(tags),
             xmap=xmap, lam=lam.astype(np.float64))
    K = min(KMAX, len(lam))
    np.savez(os.path.join(DB, "pi1_sub_pca.npz"),
             V=Vt[:K].astype(np.float32), lam=lam[:K].astype(np.float64), xmap=xmap,
             spectrum=np.stack([lam[:50], ratio[:50], cum[:50]]),
             n_snap=np.array(X.shape[0]), k_traj=np.array(nsnap))
    print("saved pi1_sub_snap_full.npz (%.1f MB) and pi1_sub_pca.npz (%.1f MB)"
          % (os.path.getsize(os.path.join(DB, "pi1_sub_snap_full.npz")) / 1e6,
             os.path.getsize(os.path.join(DB, "pi1_sub_pca.npz")) / 1e6), flush=True)
    print("SUB-SNAP-DONE %.0fs" % (time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
