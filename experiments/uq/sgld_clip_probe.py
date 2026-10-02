"""sgld_clip_probe.py — measure minibatch-gradient spike statistics at the MAP to freeze the
robustness guards for the SGLD rerun (RUN 2). Diagnostic only; does not sample.

Reports, over N minibatches at pi1_wr01_map.npz:
  ||g||_2, |g|_inf, ||0.5*eps*M^{-1} g||_2 (drift), ||sqrt(eps*M^{-1}*Bhat)||_2 (noise scale)
for eps = 1.5e-4 (the annealed end point) with M^{-1}/Bhat initialised exactly as in sgld_run.py.
"""
import os, time
import numpy as np
import jax, jax.numpy as jnp
from jax import grad, jit
from jax.flatten_util import ravel_pytree
import phase2_pi1 as P

DB = P.DBASE
WR = 0.1
SIGK2, SIGR2 = 1e-2, 1e2
KD_B, RES_B = 4096, 2048
EPS = 1.5e-4
N = 200
T0 = time.time()

P.build_data()
with open(os.path.join(DB, "teacher_model_params.pkl"), "rb") as f:
    import pickle
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf
XMAP = jnp.asarray(np.load(os.path.join(DB, "pi1_wr01_map.npz"))["xmap"], jnp.float32)
NKD, NRES = P.KD["f"].shape[0], P.Nres


def U_of(x, ki, ri):
    p = P.UNF(x)
    return 0.5 * P.kd_mse(p, ki) / SIGK2 + WR * 0.5 * P.res_mse(p, ri) / SIGR2


gfun = jit(grad(U_of))
_ = gfun(XMAP, jnp.arange(KD_B), jnp.arange(RES_B)); jax.block_until_ready(_)
print("compiled %.0fs d=%d" % (time.time() - T0, XMAP.shape[0]), flush=True)

x = np.asarray(XMAP, np.float64)
rk = jax.random.PRNGKey(1234)
nu = np.zeros(x.shape[0]); g_ema = np.zeros(x.shape[0]); Bhat = np.zeros(x.shape[0])
gn2, ginf, dr, no = [], [], [], []
for i in range(N + 60):
    rk, k1, k2 = jax.random.split(rk, 3)
    ki = jax.random.choice(k1, NKD, (KD_B,), replace=False)
    ri = jax.random.choice(k2, NRES, (RES_B,), replace=False)
    g = np.asarray(gfun(jnp.asarray(x, jnp.float32), ki, ri), np.float64)
    nu = 0.99 * nu + 0.01 * g * g
    g_ema = 0.99 * g_ema + 0.01 * g
    Bhat = 0.9 * Bhat + 0.1 * (g - g_ema) ** 2
    if i < 60:
        continue          # warm-up identical to sgld_run.py initialisation
    m_inv = np.clip(1.0 / (np.sqrt(np.maximum(nu, 1e-30)) + 1e-8), 1e-6, 1e6)
    gn2.append(float(np.linalg.norm(g)))
    ginf.append(float(np.abs(g).max()))
    dr.append(float(np.linalg.norm(0.5 * EPS * m_inv * g)))
    no.append(float(np.linalg.norm(np.sqrt(np.maximum(EPS * m_inv * Bhat, 0.0)))))


def rep(name, v):
    q = np.percentile(v, [50, 90, 99, 99.9])
    print("  %-14s med=%.4e p90=%.4e p99=%.4e p99.9=%.4e max=%.4e"
          % (name, q[0], q[1], q[2], q[3], max(v)), flush=True)


print("== minibatch statistics over %d batches (eps=%.1e) ==" % (N, EPS), flush=True)
rep("||g||_2", gn2)
rep("|g|_inf", ginf)
rep("||drift||_2", dr)
rep("||noise||_2", no)
print("implied per-step displacement p99.9 = %.3e (drift+noise, quadrature) ; max = %.3e"
      % (float(np.percentile(np.hypot(dr, no), 99.9)), float(np.max(np.hypot(dr, no)))), flush=True)
print("GUARD PROPOSAL: Gclip(global-norm) = max(50, p99.9 of ||g||_2) = %.1f ; Dcap(per-step ||dtheta||_2) = 0.05"
      % max(50.0, float(np.percentile(gn2, 99.9))), flush=True)
np.savez(os.path.join(DB, "pi1_sgld_clipprobe.npz"), gnorm2=np.array(gn2), ginf=np.array(ginf),
         drift=np.array(dr), noise=np.array(no), eps=np.array(EPS))
print("SGLD-CLIPPROBE-DONE %.0fs" % (time.time() - T0), flush=True)
