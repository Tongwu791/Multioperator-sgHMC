"""vh_full_chain.py FAM CHAIN — vanilla HMC chain (B1 config), one GPU per chain.

Target: U(x) = 0.1 * res_energy + 0.5 * LAMC * ||x - x_KD||^2 (family-specific res),
LAMC=50, x_KD = famN_kd_map.npz (PI_1 alias of pi1_kd_map.npz).
Config (frozen): 1200 proposals, burn 200, thinning 2 (-> 500 samples/chain),
L=300, h=1e-3, IDENTITY mass (diag mass files kept for reference only).
Failure guards: non-finite / xnorm>1e6 / 300 consecutive rejections -> write
vh_fail_fam<F>_c<C>.flag and stop (master then halts the family).
Resume: if fam<F>_vh_chain<C>.npz exists, exits immediately.
"""
import os, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap

import phase2_pi1 as P
import family_uq2 as F

DB = P.DBASE
SIGR2 = 1e2
LAMC = 50.0
WRF = 0.1
CHUNK = 2000
NPROP, BURN, THIN, L, H = 1200, 200, 2, 300, 1e-3

fam = int(sys.argv[1]); ch = int(sys.argv[2])
out = DB + "/fam%d_vh_chain%d.npz" % (fam, ch)
flag = DB + "/vh_fail_fam%d_c%d.flag" % (fam, ch)
if os.path.exists(out):
    print("cached", out, flush=True)
    sys.exit(0)
if os.path.exists(flag):
    os.remove(flag)

S = F.build(fam)
unf = S["unf"]
xkd = jnp.asarray(np.load(DB + "/fam%d_kd_map.npz" % fam)["xmap"], jnp.float32)
Nres = S["RES"]["f"].shape[0]
RESF = jnp.asarray(S["RES"]["f"]); RESU = jnp.asarray(S["RES"]["u"])
RESY = jnp.asarray(S["RES"]["y"]); RESS = jnp.asarray(S["RES"]["s"]); RESW = jnp.asarray(S["RES"]["w"])
gf = S["gfun"]


def _row(p, f, u, t, x, w):
    def op_(tt, xx):
        return P.student_op(p, f, u, tt, xx, w)
    sv = op_(t, x)
    st = grad(lambda tt: op_(tt, x))(t)
    sxx = grad(grad(lambda xx: op_(t, xx)))(x)
    return st - sxx - gf(sv)


def res_mse_full(p):
    tot = 0.0
    for i in range(0, Nres, CHUNK):
        j = min(i + CHUNK, Nres)
        r = vmap(lambda f2, u2, t2, x2, w2: _row(p, f2, u2, t2, x2, w2),
                 in_axes=(0, 0, 0, 0, 0))(RESF[i:j], RESU[i:j], RESY[i:j, 0], RESY[i:j, 1], RESW[i:j])
        tot = tot + jnp.sum((r - RESS[i:j]) ** 2)
    return tot / Nres


def U(x):
    return WRF * (0.5 * res_mse_full(unf(x)) / SIGR2) + 0.5 * LAMC * jnp.sum((x - xkd) ** 2)


def Kinv(p):
    return 0.5 * jnp.sum(p * p)


gU = jit(grad(U))
_ = gU(xkd)
jax.block_until_ready(_)
print("chain %d: compiled, start %.0f" % (ch, time.time()), flush=True)

x = np.asarray(xkd, np.float64)
rngp = np.random.default_rng(5000 + 1000 * fam + ch)
rnga = np.random.default_rng(9000 + 1000 * fam + ch)
samples, dHs, xnorms, accw = [], [], [], []
nacc = 0
t0 = time.time()
status = "ok"
for it in range(NPROP):
    p0 = rngp.normal(size=x.shape[0]).astype(np.float64)
    H0 = float(U(jnp.asarray(x))) + 0.5 * float(np.dot(p0, p0))
    xx = x.copy(); pp = p0.copy()
    g = np.asarray(gU(jnp.asarray(xx)), np.float64)
    pp = pp - 0.5 * H * g
    for _ in range(L - 1):
        xx = xx + H * pp
        g = np.asarray(gU(jnp.asarray(xx)), np.float64)
        pp = pp - H * g
    xx = xx + H * pp
    g = np.asarray(gU(jnp.asarray(xx)), np.float64)
    pp = pp - 0.5 * H * g
    if not np.isfinite(xx).all():
        status = "non-finite at prop %d" % it
        print("DIVERGED at proposal %d" % it, flush=True)
        break
    H1 = float(U(jnp.asarray(xx))) + 0.5 * float(np.dot(pp, pp))
    dH = H1 - H0
    accept = bool(np.log(rnga.random()) < -dH)
    if accept:
        x = xx; nacc += 1
    accw.append(accept); dHs.append(dH); xnorms.append(float(np.linalg.norm(x)))
    if it >= BURN and (it - BURN) % THIN == 0:
        samples.append(x.astype(np.float32).copy())
    if len(accw) >= 300 and sum(accw[-300:]) == 0:
        status = "acceptance collapse at prop %d" % it
        print("ACCEPT-COLLAPSE at prop %d" % it, flush=True)
        break
    if xnorms[-1] > 1e6:
        status = "xnorm>1e6 at prop %d" % it
        print("XNORM-EXPLOSION at prop %d" % it, flush=True)
        break
    if it % 200 == 0:
        print("  prop %d acc=%.2f dH=%.3f xnorm=%.2f (%.0fs)"
              % (it, nacc / (it + 1), dH, xnorms[-1], time.time() - t0), flush=True)

if status != "ok":
    with open(flag, "w") as fh:
        fh.write(status + "\n")
print("chain %d stop: acc=%.3f samples=%d status=%s (%.0fs)"
      % (ch, nacc / max(1, len(dHs)), len(samples), status, time.time() - t0), flush=True)
if len(samples) == 0:
    samples = [np.asarray(xkd, np.float32)]
np.savez(out, samples=np.stack(samples), acc=nacc / max(1, len(dHs)),
         dH=np.array(dHs, np.float32), xnorm=np.array(xnorms, np.float32), status=status)
print("saved", out, flush=True)
