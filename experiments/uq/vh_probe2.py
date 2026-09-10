"""vh_probe2.py — second-stage vanilla-HMC probe: larger h / longer trajectories,
to test the acceptance-vs-mixing dilemma (target/architecture identical to vh_probe).
"""
import os, time, pickle
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P

DB = P.DBASE
SIGR2 = 1e2
LAMC = 50.0
WRF = 0.1
CHUNK = 2000
Nres = 30000
T0 = time.time()
P.build_data()
with open(DB + "/teacher_model_params.pkl", "rb") as f:
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf
XKD = jnp.asarray(np.load(DB + "/pi1_kd_map.npz")["xmap"], jnp.float32)
RESF = jnp.asarray(P.RES["f"]); RESU = jnp.asarray(P.RES["u"])
RESY = jnp.asarray(P.RES["y"]); RESS = jnp.asarray(P.RES["s"]); RESW = jnp.asarray(P.RES["w"])


def _row(p, f, u, t, x, w):
    def op_(tt, xx):
        return P.student_op(p, f, u, tt, xx, w)
    sv = op_(t, x)
    st = grad(lambda tt: op_(tt, x))(t)
    sxx = grad(grad(lambda xx: op_(t, xx)))(x)
    return st - sxx - sv


def res_mse_full(p):
    tot = 0.0
    for i in range(0, Nres, CHUNK):
        j = min(i + CHUNK, Nres)
        r = vmap(lambda f2, u2, t2, x2, w2: _row(p, f2, u2, t2, x2, w2),
                 in_axes=(0, 0, 0, 0, 0))(RESF[i:j], RESU[i:j], RESY[i:j, 0], RESY[i:j, 1], RESW[i:j])
        tot = tot + jnp.sum((r - RESS[i:j]) ** 2)
    return tot / Nres


def U(x):
    return WRF * (0.5 * res_mse_full(unf(x)) / SIGR2) + 0.5 * LAMC * jnp.sum((x - XKD) ** 2)


gU = jit(grad(U))
x = jnp.asarray(XKD)
print("== stage2: bigger h / longer L ==", flush=True)
for h in (5e-4, 1e-3, 2e-3):
    for L in (200, 400):
        p0 = jax.random.normal(jax.random.PRNGKey(int(1e6 * h + L)), (x.shape[0],))
        H0 = float(U(x)) + 0.5 * float(jnp.sum(p0 * p0))
        xn0 = float(jnp.linalg.norm(x))
        xx, pp = x, p0
        pp = pp - 0.5 * h * gU(xx)
        div = False
        for _ in range(L - 1):
            xx = xx + h * pp
            pp = pp - h * gU(xx)
        xx = xx + h * pp
        pp = pp - 0.5 * h * gU(xx)
        if not np.isfinite(np.asarray(xx)).all():
            div = True
        if not div:
            H1 = float(U(xx)) + 0.5 * float(jnp.sum(pp * pp))
            dH = H1 - H0
            acc = 1.0 if np.log(np.random.rand()) < -dH else 0.0
            xn1 = float(jnp.linalg.norm(xx))
        else:
            dH = float("nan"); acc = 0.0; xn1 = float("nan")
        print("h=%.1e L=%3d  L*h=%.4f  dH=%+.3e acc=%.0f xnorm %.2f->%.2f drift=%s div=%s"
              % (h, L, L * h, dH, acc, xn0, xn1,
                 ("%+.3f" % (xn1 - xn0)) if np.isfinite(xn1) else "nan", div), flush=True)
print("VH2-DONE %.0fs" % (time.time() - T0), flush=True)
