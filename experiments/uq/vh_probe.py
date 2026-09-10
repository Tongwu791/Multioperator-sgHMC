"""vh_probe.py — vanilla HMC cost/acceptance probe (probe level, not full criteria).

Target (same as kr): U(x) = 0.1 * res_energy + 0.5 * LAMC * ||x - x_KD||^2,
  res_energy = 0.5 * res_mse / SIGR2 over the FULL 30k res rows, SIGR2=1e2, LAMC=50,
  x_KD = pi1_kd_map.npz.  Identity mass (vanilla), leapfrog, exact full-batch grad
  (chunked sum over all rows).  Grid L in {50,100,200} x h in {1e-5,5e-5,1.5e-4},
  few proposals per config, total leapfrog budget ~2000 steps.
Outputs: acceptance, dH, xnorm drift, divergence; full-batch grad wall-clock;
extrapolation of per-independent-sample cost and 4-chain x 200-sample runtime.
Scratch only.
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
T0 = time.time()
Nres = 30000

P.build_data()
with open(DB + "/teacher_model_params.pkl", "rb") as f:
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf
XKD = jnp.asarray(np.load(DB + "/pi1_kd_map.npz")["xmap"], jnp.float32)

RESF = jnp.asarray(P.RES["f"]); RESU = jnp.asarray(P.RES["u"])
RESY = jnp.asarray(P.RES["y"]); RESS = jnp.asarray(P.RES["s"]); RESW = jnp.asarray(P.RES["w"])


def res_mse_full(p):
    tot = 0.0
    for i in range(0, Nres, CHUNK):
        j = min(i + CHUNK, Nres)
        f = RESF[i:j]; u = RESU[i:j]; y = RESY[i:j]; s = RESS[i:j]; w = RESW[i:j]
        r = vmap(lambda f2, u2, t2, x2, w2: _resrow(p, f2, u2, t2, x2, w2),
                 in_axes=(0, 0, 0, 0, 0))(f, u, y[:, 0], y[:, 1], w)
        tot = tot + jnp.sum((r - s) ** 2)
    return tot / Nres


def _resrow(p, f, u, t, x, w):
    def op_(tt, xx):
        return P.student_op(p, f, u, tt, xx, w)
    sv = op_(t, x)
    st = grad(lambda tt: op_(tt, x))(t)
    sxx = grad(grad(lambda xx: op_(t, xx)))(x)
    return st - sxx - sv


def U(x):
    p = unf(x)
    return WRF * (0.5 * res_mse_full(p) / SIGR2) + 0.5 * LAMC * jnp.sum((x - XKD) ** 2)


gU = jit(grad(U))

# --- measure single full-batch gradient wall-clock ---
_ = gU(XKD)
ts = time.time()
for _ in range(3):
    _ = gU(XKD)
tg = (time.time() - ts) / 3.0
print("FULLBATCH_GRAD_SEC=%.4f  (compile+3 runs)" % tg, flush=True)
budget_s = 900.0
max_steps = int(budget_s / max(tg, 1e-6))
print("budget ~900s -> max leapfrog steps ~%d" % max_steps, flush=True)


def leapfrog(x, p, h, L):
    p = p - 0.5 * h * gU(x)
    for _ in range(L - 1):
        x = x + h * p
        p = p - h * gU(x)
    x = x + h * p
    p = p - 0.5 * h * gU(x)
    return x, p


res_tab = []
x = jnp.asarray(XKD)
used = 0
for L in (50, 100, 200):
    for h in (1e-5, 5e-5, 1.5e-4):
        if used + L > max_steps:
            print("skip L=%d h=%.1e (budget)" % (L, h), flush=True)
            continue
        R = 2 if L <= 100 else 1
        acc = 0
        dHs = []
        xn0 = float(jnp.linalg.norm(x))
        div = False
        for _ in range(R):
            p0 = jax.random.normal(jax.random.PRNGKey(int(1e3 * L + 1e5 * h)), (x.shape[0],))
            H0 = float(U(x)) + 0.5 * float(jnp.sum(p0 * p0))
            x1, p1 = leapfrog(x, p0, h, L)
            used += L
            if not np.isfinite(np.asarray(x1)).all():
                div = True
                acc += 0
                dHs.append(float("nan"))
                break
            H1 = float(U(x1)) + 0.5 * float(jnp.sum(p1 * p1))
            dH = H1 - H0
            acc += 1 if (np.log(np.random.rand()) < -dH) else 0
            dHs.append(dH)
            if acc >= 1:
                x = x1
        xn1 = float(jnp.linalg.norm(x))
        rate = acc / max(R, 1)
        dh = float(np.nanmean(dHs))
        tab = dict(L=L, h=h, R=R, acc=rate, dH=dh, xn0=xn0, xn1=xn1,
                   drift=xn1 - xn0, div=div, steps=L * R)
        res_tab.append(tab)
        print("L=%3d h=%.1e R=%d acc=%.2f dH=%+.3e xnorm %.2f->%.2f drift=%+.2f div=%s"
              % (L, h, R, rate, dh, xn0, xn1, xn1 - xn0, div), flush=True)
        if div:
            print("DIVERGED - stop grid", flush=True)
            break
    if any(t["div"] for t in res_tab):
        break

print("used leapfrog steps=%d, wall=%.0fs" % (used, time.time() - T0), flush=True)
print("== extrapolation ==", flush=True)
for t in res_tab:
    a = max(t["acc"], 1e-3)
    per_sample_s = t["L"] * tg / a
    full_s = 800 * per_sample_s
    print("L=%3d h=%.1e acc=%.2f -> per-sample %.2fs ; 4chains x 200 samples = %.2f h"
          % (t["L"], t["h"], a, per_sample_s, full_s / 3600.0), flush=True)
best = max([t for t in res_tab if not t["div"]], key=lambda t: t["acc"], default=None)
if best is not None:
    per_s = best["L"] * tg / max(best["acc"], 1e-3)
    print("BEST(acc): L=%d h=%.1e acc=%.2f -> 4x200 samples = %.2f h"
          % (best["L"], best["h"], best["acc"], 800 * per_s / 3600.0), flush=True)
else:
    print("BEST: none (all diverged)", flush=True)
print("VH-PROBE-DONE %.0fs" % (time.time() - T0), flush=True)
