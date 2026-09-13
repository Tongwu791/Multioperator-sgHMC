"""vhf_pi1.py MODE [CHAIN] — PI_1 joint KD+res posterior (NO lambda_c prior).

U(x) = E_kd / (2 sigma_k^2) + 0.1 * E_res / (2 sigma_r^2),  sigma_k=0.1 (SIGK2=1e-2),
sigma_r=10 (SIGR2=1e2).  Full batch: KD 88,560 rows + res 30,000 rows (chunked 2000).
Startpoint = w_res=0.1 MAP (pi1_wr01_map.npz).  identity mass, leapfrog L=300.
mode probe: h in {3e-4,5e-4,1e-3}, 5 proposals each -> freeze h to vhf_h.txt
mode chain C: 1200 proposals, burn 200, thin 2 (500 samples); guards -> flag file.
"""
import os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from jax import grad, jit, vmap

import phase2_pi1 as P

DB = P.DBASE
SIGK2 = 1e-2
SIGR2 = 1e2
WRF = 0.1
CHUNK = 2000
L = 300
NPROP, BURN, THIN = 1200, 200, 2

P.build_data()
with open(DB + "/teacher_model_params.pkl", "rb") as f:
    import pickle
    tp = pickle.load(f)
P.FEAT = tp[0]
from jax.flatten_util import ravel_pytree
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf
X0 = jnp.asarray(np.load(DB + "/pi1_wr01_map.npz")["xmap"], jnp.float32)

KDF = jnp.asarray(P.KD["f"]); KDU = jnp.asarray(P.KD["u"])
KDY = jnp.asarray(P.KD["y"]); KDS = jnp.asarray(P.KD["s"]); KDW = jnp.asarray(P.KD["w"])
RF = jnp.asarray(P.RES["f"]); RU = jnp.asarray(P.RES["u"])
RY = jnp.asarray(P.RES["y"]); RS = jnp.asarray(P.RES["s"]); RW = jnp.asarray(P.RES["w"])
NKD = KDF.shape[0]; NRES = RF.shape[0]


def kd_mse_full(p):
    tot = 0.0
    for i in range(0, NKD, CHUNK):
        j = min(i + CHUNK, NKD)
        pr = vmap(lambda f, u, t, x, w: P.student_op(p, f, u, t, x, w),
                  in_axes=(0, 0, 0, 0, 0))(KDF[i:j], KDU[i:j], KDY[i:j, 0], KDY[i:j, 1], KDW[i:j])
        tot = tot + jnp.sum((pr - KDS[i:j]) ** 2)
    return tot / NKD


def _resrow(p, f, u, t, x, w):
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
        r = vmap(lambda f2, u2, t2, x2, w2: _resrow(p, f2, u2, t2, x2, w2),
                 in_axes=(0, 0, 0, 0, 0))(RF[i:j], RU[i:j], RY[i:j, 0], RY[i:j, 1], RW[i:j])
        tot = tot + jnp.sum((r - RS[i:j]) ** 2)
    return tot / NRES


def U(x):
    p = unf(x)
    return 0.5 * kd_mse_full(p) / SIGK2 + WRF * (0.5 * res_mse_full(p) / SIGR2)


gU = jit(grad(U))
_ = gU(X0); jax.block_until_ready(_)

mode = sys.argv[1]
if mode == "probe":
    hs = [3e-4, 5e-4, 1e-3]
    best = None
    for h in hs:
        x = np.asarray(X0, np.float64)
        rngp = np.random.default_rng(int(1e6 * h))
        rnga = np.random.default_rng(int(2e6 * h))
        acc = 0; dHs = []; xns = []
        t0 = time.time()
        for it in range(5):
            p0 = rngp.normal(size=x.shape[0])
            H0 = float(U(jnp.asarray(x))) + 0.5 * float(np.dot(p0, p0))
            xx = x.copy(); pp = p0.copy()
            g = np.asarray(gU(jnp.asarray(xx))); pp = pp - 0.5 * h * g
            for _ in range(L - 1):
                xx = xx + h * pp
                g = np.asarray(gU(jnp.asarray(xx))); pp = pp - h * g
            xx = xx + h * pp
            g = np.asarray(gU(jnp.asarray(xx))); pp = pp - 0.5 * h * g
            fin = bool(np.isfinite(xx).all())
            if not fin:
                dHs.append(np.inf); xns.append(np.inf); break
            H1 = float(U(jnp.asarray(xx))) + 0.5 * float(np.dot(pp, pp))
            dH = H1 - H0
            ok = np.log(rnga.random()) < -dH
            if ok:
                x = xx; acc += 1
            dHs.append(dH); xns.append(float(np.linalg.norm(x)))
        dt = time.time() - t0
        per_prop = dt / max(1, len(dHs))
        print("PROBE h=%.1e acc=%d/%d dH=%.3f xnorm=%.2f (%.1f s/proposal)"
              % (h, acc, len(dHs), float(np.mean([d for d in dHs if np.isfinite(d)])), xns[-1], per_prop), flush=True)
        if np.isfinite(xns[-1]) and acc >= 3:
            if best is None or h > best[0]:
                best = (h, acc)
    if best is None:
        print("PROBE-FAIL no stable h", flush=True)
        sys.exit(3)
    with open(DB + "/vhf_h.txt", "w") as fh:
        fh.write(str(best[0]))
    print("FROZEN h=%.1e (acc=%d/5) -> vhf_h.txt" % (best[0], best[1]), flush=True)
    sys.exit(0)

ch = int(sys.argv[2])
out = DB + "/pi1_vhf_chain%d.npz" % ch
flag = DB + "/vhf_fail_c%d.flag" % ch
if os.path.exists(out):
    print("cached", out, flush=True)
    sys.exit(0)
if os.path.exists(flag):
    os.remove(flag)
h = float(open(DB + "/vhf_h.txt").read().strip())
print("chain %d: frozen h=%.1e compiled, start %.0f" % (ch, h, time.time()), flush=True)

x = np.asarray(X0, np.float64)
rngp = np.random.default_rng(7000 + ch)
rnga = np.random.default_rng(8000 + ch)
samples, dHs, xnorms, accw = [], [], [], []
nacc = 0
t0 = time.time()
status = "ok"
for it in range(NPROP):
    p0 = rngp.normal(size=x.shape[0])
    H0 = float(U(jnp.asarray(x))) + 0.5 * float(np.dot(p0, p0))
    xx = x.copy(); pp = p0.copy()
    g = np.asarray(gU(jnp.asarray(xx))); pp = pp - 0.5 * h * g
    for _ in range(L - 1):
        xx = xx + h * pp
        g = np.asarray(gU(jnp.asarray(xx))); pp = pp - h * g
    xx = xx + h * pp
    g = np.asarray(gU(jnp.asarray(xx))); pp = pp - 0.5 * h * g
    if not np.isfinite(xx).all():
        status = "non-finite at prop %d" % it
        break
    H1 = float(U(jnp.asarray(xx))) + 0.5 * float(np.dot(pp, pp))
    dH = H1 - H0
    ok = bool(np.log(rnga.random()) < -dH)
    if ok:
        x = xx; nacc += 1
    accw.append(ok); dHs.append(dH); xnorms.append(float(np.linalg.norm(x)))
    if it >= BURN and (it - BURN) % THIN == 0:
        samples.append(x.astype(np.float32).copy())
    if len(accw) >= 300 and sum(accw[-300:]) == 0:
        status = "acceptance collapse at prop %d" % it
        break
    if xnorms[-1] > 1e6:
        status = "xnorm>1e6 at prop %d" % it
        break
    if it % 200 == 0:
        print("  prop %d acc=%.2f dH=%.3f xnorm=%.2f (%.0fs)"
              % (it, nacc / (it + 1), dH, xnorms[-1], time.time() - t0), flush=True)
if status != "ok":
    open(flag, "w").write(status + "\n")
print("chain %d stop: acc=%.3f samples=%d status=%s (%.0fs)"
      % (ch, nacc / max(1, len(dHs)), len(samples), status, time.time() - t0), flush=True)
if len(samples) == 0:
    samples = [np.asarray(X0, np.float32)]
np.savez(out, samples=np.stack(samples), acc=nacc / max(1, len(dHs)),
         dH=np.array(dHs, np.float32), xnorm=np.array(xnorms, np.float32), status=status, h=h)
print("saved", out, flush=True)
