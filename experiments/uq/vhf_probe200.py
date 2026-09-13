"""vhf_probe200.py — extended single-chain probe (200 proposals) for PI_1 joint posterior.

Same configuration as vhf_probe40.py (so the two windows are directly comparable):
  U(x) = E_kd(x)/(2 sigma_k^2) + 0.1*E_res(x)/(2 sigma_r^2), sigma_k=0.1, sigma_r=10,
  no lambda_c prior, identity mass, leapfrog L=300, start = pi1_wr01_map, h0 = 3e-4.
Energy monitoring: |dH| > 50 or xnorm > 1e5 or non-finite -> halve h, log event, restart from MAP.
Extra records vs probe40: potential U(x) and gradient norm at the accepted state (free: no extra grad calls).

Outputs: vhf_probe200.log (stdout), vhf_probe200.npz, vhf200_h_final.txt
"""
import os, time
import numpy as np
import jax, jax.numpy as jnp
from jax import grad, jit, vmap
from jax.flatten_util import ravel_pytree
import pickle
import phase2_pi1 as P

DB = P.DBASE
SIGK2 = 1e-2
SIGR2 = 1e2
WRF = 0.1
CHUNK = 2000
L = 300
NPROP = 200
H0 = 3e-4
DH_LIM, XN_LIM = 50.0, 1e5
T0 = time.time()

P.build_data()
with open(DB + "/teacher_model_params.pkl", "rb") as f:
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf
X0 = jnp.asarray(np.load(DB + "/pi1_wr01_map.npz")["xmap"], jnp.float32)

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


def U(x):
    p = unf(x)
    return 0.5 * kd_mse_full(p) / SIGK2 + WRF * (0.5 * res_mse_full(p) / SIGR2)


gU = jit(grad(U))
_ = gU(X0); jax.block_until_ready(_)
print("compiled, start (%.0fs) NPROP=%d h0=%.1e" % (time.time() - T0, NPROP, H0), flush=True)

x = np.asarray(X0, np.float64)
h = H0
rngp = np.random.default_rng(4242)
rnga = np.random.default_rng(2424)
acc_log, dh_log, xn_log, h_log, pot_log, gn_log, ev = [], [], [], [], [], [], []
nacc = 0
status = "ok"
for it in range(NPROP):
    pot = float(U(jnp.asarray(x)))
    gn = float(np.linalg.norm(np.asarray(gU(jnp.asarray(x)))))
    p0 = rngp.normal(size=x.shape[0])
    H0v = pot + 0.5 * float(np.dot(p0, p0))
    xx = x.copy(); pp = p0.copy()
    g = np.asarray(gU(jnp.asarray(xx))); pp = pp - 0.5 * h * g
    for _ in range(L - 1):
        xx = xx + h * pp
        g = np.asarray(gU(jnp.asarray(xx))); pp = pp - h * g
    xx = xx + h * pp
    g = np.asarray(gU(jnp.asarray(xx))); pp = pp - 0.5 * h * g
    if not np.isfinite(xx).all():
        status = "non-finite at prop %d (h=%.2e)" % (it, h)
        ev.append(status)
        print("  !! " + status, flush=True)
        break
    H1v = float(U(jnp.asarray(xx))) + 0.5 * float(np.dot(pp, pp))
    dH = H1v - H0v
    ok = bool(np.log(rnga.random()) < -dH)
    if ok:
        x = xx; nacc += 1
    acc_log.append(ok); dh_log.append(dH)
    xn_log.append(float(np.linalg.norm(x))); h_log.append(h)
    pot_log.append(pot); gn_log.append(gn)
    if abs(dH) > DH_LIM or xn_log[-1] > XN_LIM or not np.isfinite(xn_log[-1]):
        h_new = h / 2.0
        ev.append("prop %d: |dH|=%.1f xnorm=%.1f -> halve h %.2e->%.2e" % (it, dH, xn_log[-1], h, h_new))
        print("  " + ev[-1], flush=True)
        h = h_new
        x = np.asarray(X0, np.float64)      # restart from MAP after halving
    if it % 5 == 0 or it >= NPROP - 10:
        print("  prop %3d acc=%.3f dH=%+.3f xnorm=%.2f U=%.4f |g|=%.3e h=%.2e (%.0fs)"
              % (it, nacc / (it + 1), dH, xn_log[-1], pot, gn, h, time.time() - T0), flush=True)

al = np.array(acc_log, bool)
print("SUMMARY: proposals=%d accepted=%d rate=%.3f  dH mean=%.4f sd=%.4f max_abs=%.3f  "
      "xnorm min=%.2f max=%.2f final=%.2f  U min=%.4f max=%.4f  h_final=%.2e  events=%d  status=%s  wall=%.0fs"
      % (len(al), int(al.sum()), al.mean() if len(al) else 0.0,
         float(np.mean(dh_log)) if dh_log else float('nan'),
         float(np.std(dh_log)) if dh_log else float('nan'),
         float(np.max(np.abs(dh_log))) if dh_log else float('nan'),
         float(np.min(xn_log)) if xn_log else float('nan'),
         float(np.max(xn_log)) if xn_log else float('nan'),
         float(xn_log[-1]) if xn_log else float('nan'),
         float(np.min(pot_log)) if pot_log else float('nan'),
         float(np.max(pot_log)) if pot_log else float('nan'),
         h, len(ev), status, time.time() - T0), flush=True)
np.savez(DB + "/vhf_probe200.npz", acc=al, dH=np.array(dh_log), xnorm=np.array(xn_log),
         h=np.array(h_log), pot=np.array(pot_log), gnorm=np.array(gn_log),
         events=np.array(ev, dtype=object), status=status, h_final=h, x_final=x)
open(DB + "/vhf200_h_final.txt", "w").write("%.3e\n" % h)
print("PROBE200-DONE status=%s" % status, flush=True)
