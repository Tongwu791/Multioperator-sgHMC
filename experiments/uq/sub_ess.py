"""sub_ess.py — elliptical slice sampling (ESS) in the whitened PCA subspace (PI_1).

Sampler: elliptical slice sampling (Murray, Adams & MacKay 2010, arXiv:1001.0175) — the step-size
free sampler used as the main sampler by the subspace-inference line of work (drbayes, arXiv:1907.07504).
Target:  p(z) ∝ N(z; 0, sigma^2 I_k) * exp(-U_data(z)),
         U_data(z) = E_kd(theta)/(2 sigma_k^2) + 0.1*E_res(theta)/(2 sigma_r^2),  theta = theta_MAP + P_w z
         (the same data terms as the HMC runs; the Gaussian z prior is handled exactly by the ellipse,
          so no step size, no leapfrog, no divergences).

ESS update (one proposal):
    nu   ~ N(0, sigma^2 I)
    logy = -U_data(z) + log(unif)
    theta ~ U(0, 2pi) ; thmin = theta - 2pi ; thmax = theta
    repeat: z' = z cos(theta) + nu sin(theta)
            if -U_data(z') >= logy: accept z'
            else: shrink bracket (thmin/thmax) and resample theta ~ U(thmin, thmax)
Only potential evaluations are needed (no gradients), so a proposal costs ~1-4 U evals.

usage: sub_ess.py probe <k> <sigma>
       sub_ess.py chain <tag> <k> <c> <nprop> <sigma>
Anomaly: non-finite state, >1000 shrinkage steps, or remaining stuck (no move for 500 proposals)
         -> flag sub_fail_{tag}_c{c}.flag, save, exit 3.
"""
import os, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P

DB = P.DBASE
SIGK2, SIGR2, WRF, CHUNK = 1e-2, 1e2, 0.1, 2000
T0 = time.time()

mode = sys.argv[1]
if mode == "probe":
    K = int(sys.argv[2]); SIGMA = float(sys.argv[3]); TAG = "probe"; C = 0; NPROP = 5
else:
    TAG = sys.argv[2]; K = int(sys.argv[3]); C = int(sys.argv[4])
    NPROP = int(sys.argv[5]); SIGMA = float(sys.argv[6])
BURN = 2 * K
THIN = 5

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
XD = np.asarray(Pw, np.float64)
print("ESS tag=%s k=%d sigma=%.3f  sqrt(lam)=%s  prior |z| scale=%.3f"
      % (TAG, K, SIGMA, np.round(np.sqrt(lam), 3).tolist(), SIGMA * np.sqrt(K)), flush=True)

KDF = jnp.asarray(P.KD["f"]); KDU = jnp.asarray(P.KD["u"])
KDY = jnp.asarray(P.KD["y"]); KDS = jnp.asarray(P.KD["s"]); KDW = jnp.asarray(P.KD["w"])
RF = jnp.asarray(P.RES["f"]); RU = jnp.asarray(P.RES["u"])
RY = jnp.asarray(P.RES["y"]); RS = jnp.asarray(P.RES["s"]); RW = jnp.asarray(P.RES["w"])
NKD, NRES = KDF.shape[0], RF.shape[0]


def kd_mse_full(p):
    tot = 0.0
    for i in range(0, NKD, CHUNK):
        j = min(i + CHUNK, NKD)
        pr = vmap(lambda f, u, t, x, w: P.student_op(p, f, u, t, x, w),
                  in_axes=(0, 0, 0, 0, 0))(KDF[i:j], KDU[i:j], KDY[i:j, 0], KDY[i:j, 1], KDW[i:j])
        tot = tot + jnp.sum((pr - KDS[i:j]) ** 2)
    return tot / NKD


def _row(p, f, u, t, x, w):
    def op_(tt, xx):
        return P.student_op(p, f, u, tt, xx, w)
    sv = op_(t, x)
    st = grad(lambda tt: op_(tt, x))(t)
    sxx = grad(grad(lambda xx: op_(t, xx)))(x)
    return st - sxx - sv


def res_mse_full(p):
    tot = 0.0
    for i in range(0, NRES, CHUNK):
        j = min(i + CHUNK, NRES)
        r = vmap(lambda f2, u2, t2, x2, w2: _row(p, f2, u2, t2, x2, w2),
                 in_axes=(0, 0, 0, 0, 0))(RF[i:j], RU[i:j], RY[i:j, 0], RY[i:j, 1], RW[i:j])
        tot = tot + jnp.sum((r - RS[i:j]) ** 2)
    return tot / NRES


XMAP = jnp.asarray(xmap)
PW = jnp.asarray(Pw)


def Udata(z):
    p = P.UNF(XMAP + PW @ z)
    return 0.5 * kd_mse_full(p) / SIGK2 + WRF * 0.5 * res_mse_full(p) / SIGR2


jit_U = jit(Udata)
_ = jit_U(jnp.zeros(K)); jax.block_until_ready(_)
print("compiled (%.0fs)" % (time.time() - T0), flush=True)

if mode == "probe":
    z = jnp.zeros(K)
    t0 = time.time()
    for _ in range(5):
        v = jit_U(z)
    jax.block_until_ready(v)
    per_u = (time.time() - t0) / 5.0
    print("TIMING: one U_data evaluation = %.1f ms (no gradient, k=%d)" % (per_u * 1e3, K), flush=True)
    print("TIMING: one ESS proposal with ~2.5 evals ~ %.3f s ; NPROP for 10/20/30/60 min = %d / %d / %d / %d"
          % (per_u * 2.5, int(600 / (per_u * 2.5)), int(1200 / (per_u * 2.5)),
             int(1800 / (per_u * 2.5)), int(3600 / (per_u * 2.5))), flush=True)
    print("SUB-ESS-PROBE-DONE %.0fs" % (time.time() - T0), flush=True)
    sys.exit(0)

out = os.path.join(DB, "pi1_sub_%s_c%d.npz" % (TAG, C))
flag = os.path.join(DB, "sub_fail_%s_c%d.flag" % (TAG, C))
if os.path.exists(flag):
    print("flag exists, refusing to run: %s" % flag, flush=True)
    sys.exit(3)

rng = np.random.default_rng(4242 + C)
z = np.zeros(K)
zs, evals, moved, xns = [], [], [], []
nacc = 0
status = "ok"
t_start = time.time()

for it in range(NPROP):
    zc = np.asarray(z, np.float64)
    nu = rng.normal(size=K) * SIGMA
    u0 = rng.random()
    logy = -float(jit_U(jnp.asarray(zc, jnp.float32))) + float(np.log(max(u0, 1e-300)))
    theta = 2.0 * np.pi * rng.random()
    thmin, thmax = theta - 2.0 * np.pi, theta
    nev = 0
    while True:
        zz = zc * np.cos(theta) + nu * np.sin(theta)
        uzz = float(jit_U(jnp.asarray(zz, jnp.float32)))
        nev += 1
        if np.isfinite(uzz) and -uzz >= logy:
            break
        if not np.isfinite(uzz):
            uzz = np.inf                      # shrink away from non-finite regions
        if theta < 0:
            thmin = theta
        else:
            thmax = theta
        theta = thmin + (thmax - thmin) * rng.random()
        if nev > 1000:
            status = "ESS stuck (>1000 shrinkages) at prop %d" % it
            break
    if status != "ok":
        break
    z = zz
    nacc += 1
    evals.append(nev)
    moved.append(float(np.linalg.norm(zz - zc)))
    xns.append(float(np.linalg.norm(np.asarray(XMAP) + Pw @ z)))
    if (it >= BURN) and ((it - BURN) % THIN == 0):
        zs.append(np.asarray(z, np.float32))
    if it % 200 == 0 or it == NPROP - 1:
        print("  prop %6d moved=%.3f evals_mean=%.2f |z|=%.2f xnorm=%.2f (%.0fs)"
              % (it, moved[-1], float(np.mean(evals)), float(np.linalg.norm(z)), xns[-1],
                 time.time() - t_start), flush=True)
    if it > 500 and (it % 100 == 0) and (np.mean(evals[-100:]) > 500):
        status = "mean shrinkages >500 at prop %d (mixing collapse)" % it
        break

tot = len(evals)
print("ESS tag=%s c=%d: nprop=%d moved=%d evals_mean=%.2f samples=%d status=%s wall=%.0fs"
      % (TAG, C, NPROP, nacc, float(np.mean(evals)) if tot else float("nan"), len(zs), status,
         time.time() - t_start), flush=True)
np.savez(out, zs=np.array(zs, np.float32), evals=np.array(evals, np.float32),
         moved=np.array(moved, np.float32), xnorm=np.array(xns, np.float32), z_final=z,
         nprop=np.array(NPROP), n_kept=np.array(len(zs)), k=np.array(K), sigma=np.array(SIGMA),
         status=np.asarray(status), burn=np.array(BURN), thin=np.array(THIN), tag=np.asarray(TAG))
if status != "ok":
    open(flag, "w").write("%s\n" % status)
    print("ANOMALY -> wrote %s (scene preserved)" % flag, flush=True)
    print("SUB-ESS-DONE status=%s" % status, flush=True)
    sys.exit(3)
print("SUB-ESS-DONE status=ok", flush=True)
