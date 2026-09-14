"""sub_hmc_sig.py — step-size-capped HMC with a CALIBRATED prior scale sigma and a run tag.
Same integrator/target as sub_hmc.py (L=50, identity mass, dual averaging clipped by a stability
scan, |dH|>50 anomaly stop); the z prior is N(0, sigma^2 I_k): U(z) = U_data(z) + 0.5*||z||^2/sigma^2,
with sigma from the prior predictive check (pi1_sub_prior_sigma.txt -> 0.50).
usage: sub_hmc_sig.py probe|scan|chain <tag> <k> <c> <nprop> <sigma>   (tag = e.g. hmc_k10_s05)

theta = theta_MAP + P_w z,  P_w = V_k * sqrt(lambda_k)   (whitened: z ~ N(0, I_k))
U(z)   = E_kd(theta)/(2 sigma_k^2) + 0.1 * E_res(theta)/(2 sigma_r^2) + 0.5*||z||^2
         (first two terms = the original vhf target, sigma_k=0.1, sigma_r=10, no lambda_c;
          the last term is the documented subspace prior: z ~ N(0, I) in whitened coordinates,
          i.e. theta - theta_MAP ~ N(0, P Lambda P^T) restricted to the snapshot subspace,
          following the drbayes/SWAG convention. It is the ONLY term added vs the vhf target.)

gradient: nabla_z = P_w^T nabla_theta + z ; full-batch exact (chunked KD + res), same data as vhf.
integrator: leapfrog L=50, identity mass, dual-averaging adaptive dt starting at DT0=0.1
            (target accept 0.75) during burn-in 2k, then frozen; thinning 5.

modes:  probe <k> <nprop>                     -> timing probe, no chain file
        scan  <k> <nprop> [nsteps]            -> fixed-dt stability scan -> pi1_sub_dtmax.txt
        chain <k> <c> <nprop> [resume]        -> one chain (pi1_sub_chain{c}_k{k}.npz)
Anomaly (RUN 2): non-finite state, |dH| > 50, or catastrophic acceptance (<0.10 running mean
         after 200 proposals) -> write sub_fail_c{c}_k{k}.flag, save what exists, exit 3.
         (RUN 1 used |dH| > 1e3 and no stability cap on dt; chain 1 went non-finite at prop 67
          with dt saturated at the implementation clip 1.0. The scan mode supplies DT_MAX.)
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
L = 50
DT0 = 0.1
TARGET = 0.75
T0 = time.time()

mode = sys.argv[1]
TAG = sys.argv[2]
K = int(sys.argv[3])
C = int(sys.argv[4]) if mode == "chain" else 0
NPROP = int(sys.argv[5]) if mode != "probe" else 0
SIGMA = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
RESUME = (len(sys.argv) > 7 and sys.argv[7] == "resume")
BURN = 2 * K
THIN = 5
SCAN_DTS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75]
SCAN_STEPS = 20
DH_ANOM = 50.0

P.build_data()
with open(os.path.join(DB, "teacher_model_params.pkl"), "rb") as f:
    import pickle
    tp = pickle.load(f)
P.FEAT = tp[0]
_, unf = ravel_pytree(P.prune((tp[1], tp[2]), 50))
P.UNF = unf

pca = np.load(os.path.join(DB, "pi1_sub_pca.npz"))
xmap = np.asarray(pca["xmap"], np.float32)
V = np.asarray(pca["V"][:K], np.float64)
lam = np.asarray(pca["lam"][:K], np.float64)
Pw = (V.T * np.sqrt(lam)[None, :]).astype(np.float32)          # (d, k) whitened basis
print("k=%d  whitened scale sqrt(lam)=%s" % (K, np.round(np.sqrt(lam), 3).tolist()), flush=True)
print("subspace prior: z ~ N(0, I_%d)  (theta-theta_MAP ~ N(0, P Lambda P^T)); trace=%0.4e"
      % (K, lam.sum()), flush=True)

XMAP = jnp.asarray(xmap)
PW = jnp.asarray(Pw)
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


def Uz(z):
    p = P.UNF(XMAP + PW @ z)
    return (0.5 * kd_mse_full(p) / SIGK2 + WRF * 0.5 * res_mse_full(p) / SIGR2
            + 0.5 * jnp.sum(z * z) / (SIGMA ** 2))


gUz = jit(grad(Uz))
jit_Uz = jit(Uz)
_ = gUz(jnp.zeros(K)); jax.block_until_ready(_)
print("compiled (%.0fs)" % (time.time() - T0), flush=True)

# ---------- timing probe ----------
if mode == "probe":
    z = jnp.zeros(K)
    t0 = time.time()
    for _ in range(5):
        g = gUz(z)
    jax.block_until_ready(g)
    dt_sync = (time.time() - t0) / 5.0
    per_prop = dt_sync * (L + 1)
    print("TIMING: one full-batch grad_z = %.1f ms (synchronous, 5 calls, k=%d)" % (dt_sync * 1e3, K), flush=True)
    print("TIMING: one proposal (L=%d -> L+1 grads) ~ %.3f s ; NPROP for 20/30/45/60 min = %d / %d / %d / %d"
          % (L, per_prop, int(1200 / per_prop), int(1800 / per_prop), int(2700 / per_prop), int(3600 / per_prop)),
          flush=True)
    print("SUB-PROBE-DONE %.0fs" % (time.time() - T0), flush=True)
    sys.exit(0)

# ---------- fixed-dt stability scan (RUN 2) ----------
if mode == "scan":
    steps = int(sys.argv[4]) if NPROP == 0 else SCAN_STEPS
    rngp = np.random.default_rng(777)
    rnga = np.random.default_rng(888)
    good = []
    print("== fixed-dt stability scan (from z=0, %d proposals per dt, L=%d) ==" % (steps, L), flush=True)
    for dtv in SCAN_DTS:
        z = np.zeros(K)
        nacc = 0; mx = 0.0; bad = None
        for it in range(steps):
            zc = np.asarray(z, np.float64)
            p0 = rngp.normal(size=K)
            H0 = float(jit_Uz(jnp.asarray(zc, jnp.float32))) + 0.5 * float(np.dot(p0, p0))
            zz = zc.copy(); pp = p0.copy()
            g = np.asarray(gUz(jnp.asarray(zz, jnp.float32))); pp = pp - 0.5 * dtv * g
            for _ in range(L - 1):
                zz = zz + dtv * pp
                g = np.asarray(gUz(jnp.asarray(zz, jnp.float32))); pp = pp - dtv * g
            zz = zz + dtv * pp
            g = np.asarray(gUz(jnp.asarray(zz, jnp.float32))); pp = pp - 0.5 * dtv * g
            if not np.isfinite(zz).all():
                bad = "non-finite at prop %d" % it; break
            H1 = float(jit_Uz(jnp.asarray(zz, jnp.float32))) + 0.5 * float(np.dot(pp, pp))
            dH = H1 - H0
            if not np.isfinite(dH):
                bad = "non-finite dH at prop %d" % it; break
            mx = max(mx, abs(dH))
            if np.log(rnga.random()) < -dH:
                z = zz; nacc += 1
        rate = nacc / max(1, steps if bad is None else it + 1)
        print("  dt=%.3f  acc=%.2f  max|dH|=%.3f  |z|=%.2f  %s"
              % (dtv, rate, mx, float(np.linalg.norm(z)), bad if bad else "ok"), flush=True)
        if bad is None and mx < 5.0 and rate >= 0.5:
            good.append(dtv)
        if bad is not None or mx > 20.0:
            print("  -> stopping scan (stability edge reached)", flush=True)
            break
    dt_max = max(good) if good else 0.05
    open(os.path.join(DB, "pi1_sub_dtmax_%s.txt" % TAG), "w").write("%.4f\n" % dt_max)
    print("SCAN RESULT: DT_MAX=%.4f (accepted dts: %s) -> pi1_sub_dtmax.txt" % (dt_max, good), flush=True)
    print("SUB-SCAN-DONE %.0fs" % (time.time() - T0), flush=True)
    sys.exit(0)

# ---------- chain ----------
out = os.path.join(DB, "pi1_sub_%s_c%d.npz" % (TAG, C))
flag = os.path.join(DB, "sub_fail_%s_c%d.flag" % (TAG, C))
if os.path.exists(flag):
    print("flag exists, refusing to run: %s" % flag, flush=True)
    sys.exit(3)
dtmax_file = os.path.join(DB, "pi1_sub_dtmax_%s.txt" % TAG)
if not os.path.exists(dtmax_file):
    print("missing %s -> run scan first" % dtmax_file, flush=True)
    sys.exit(4)
DT_MAX = float(open(dtmax_file).read().strip())
print("TAG=%s SIGMA=%.3f (prior z ~ N(0, sigma^2 I))" % (TAG, SIGMA), flush=True)
print("DT_MAX from stability scan = %.4f ; dt0 = min(%.3f, DT_MAX) = %.4f ; anomaly |dH| > %.0f"
      % (DT_MAX, DT0, min(DT0, DT_MAX), DH_ANOM), flush=True)

if RESUME and os.path.exists(out):
    dprev = np.load(out)
    z = np.asarray(dprev["z_final"], np.float64)
    dt = float(dprev["dt_final"])
    zs = [np.asarray(a, np.float32) for a in np.asarray(dprev["zs"])]
    accs = [float(a) for a in np.asarray(dprev["acc"])]
    dHs = [float(a) for a in np.asarray(dprev["dH"])]
    dts = [float(a) for a in np.asarray(dprev["dt"])]
    xns = [float(a) for a in np.asarray(dprev["xnorm"])]
    nprop_prev = int(dprev["nprop"])
    rngp = np.random.default_rng(1007 + C)
    rnga = np.random.default_rng(2007 + C)
    adapting = False
    print("RESUME from %s: %d proposals, %d samples, dt=%.4f (dt frozen)" % (out, nprop_prev, len(zs), dt), flush=True)
else:
    z = np.zeros(K)
    dt = min(DT0, DT_MAX)
    zs, accs, dHs, dts, xns = [], [], [], [], []
    nprop_prev = 0
    rngp = np.random.default_rng(1000 + C)
    rnga = np.random.default_rng(2000 + C)
    adapting = True

mu_dt = np.log(10.0 * dt)
Hbar = 0.0
mad = 0
gamma_da, t0_da = 0.05, 10.0
nacc = 0
status = "ok"
t_start = time.time()

for it in range(NPROP):
    zc = np.asarray(z, np.float64)
    p0 = rngp.normal(size=K)
    H0 = float(jit_Uz(jnp.asarray(zc, np.float32))) + 0.5 * float(np.dot(p0, p0))
    zz = zc.copy(); pp = p0.copy()
    g = np.asarray(gUz(jnp.asarray(zz, jnp.float32))); pp = pp - 0.5 * dt * g
    for _ in range(L - 1):
        zz = zz + dt * pp
        g = np.asarray(gUz(jnp.asarray(zz, jnp.float32))); pp = pp - dt * g
    zz = zz + dt * pp
    g = np.asarray(gUz(jnp.asarray(zz, jnp.float32))); pp = pp - 0.5 * dt * g
    if not np.isfinite(zz).all():
        status = "non-finite z at prop %d (dt=%.3e)" % (it, dt)
        break
    H1 = float(jit_Uz(jnp.asarray(zz, jnp.float32))) + 0.5 * float(np.dot(pp, pp))
    dH = H1 - H0
    if not np.isfinite(dH) or abs(dH) > DH_ANOM:
        status = "|dH|=%.3e at prop %d (dt=%.3e) -> anomaly" % (dH, it, dt)
        break
    a_prob = float(min(1.0, np.exp(-dH)))
    ok = bool(np.log(rnga.random()) < -dH)
    if ok:
        z = zz
        nacc += 1
    if adapting:
        mad += 1
        eta = 1.0 / (mad + t0_da)
        Hbar = (1 - eta) * Hbar + eta * (TARGET - a_prob)
        logdt = float(np.clip(mu_dt - np.sqrt(mad) / gamma_da * Hbar, np.log(1e-5), np.log(DT_MAX)))
        dt = float(np.exp(logdt))
        if mad >= BURN:
            adapting = False
    accs.append(ok); dHs.append(dH); dts.append(dt)
    xns.append(float(np.linalg.norm(np.asarray(XMAP) + Pw @ z)))
    if (it >= BURN) and ((it - BURN) % THIN == 0):
        zs.append(np.asarray(z, np.float32))
    if it % 50 == 0 or it == NPROP - 1:
        print("  prop %5d acc=%.3f dH=%+.3f dt=%.4f |z|=%.2f xnorm=%.2f (%.0fs)"
              % (it, nacc / (it + 1), dH, dt, float(np.linalg.norm(z)), xns[-1], time.time() - t_start), flush=True)
    if it > 200 and (it % 100 == 0) and (nacc / (it + 1)) < 0.10:
        status = "acceptance collapse at prop %d (acc=%.3f)" % (it, nacc / (it + 1))
        break

tot = len(accs)
rate = nacc / max(1, tot)
print("CHAIN k=%d c=%d: nprop=%d(+%d) accepted=%d rate=%.3f dt_final=%.4f samples=%d status=%s wall=%.0fs"
      % (K, C, tot, nprop_prev, nacc, rate, dt, len(zs), status, time.time() - t_start), flush=True)
np.savez(out, zs=np.array(zs, np.float32), acc=np.array(accs, np.float32), dH=np.array(dHs, np.float32),
         dt=np.array(dts, np.float32), xnorm=np.array(xns, np.float32), z_final=z, dt_final=dt,
         nprop=np.array(nprop_prev + tot), n_kept=np.array(len(zs)), rate=np.array(rate), k=np.array(K),
         status=np.asarray(status), burn=np.array(BURN), thin=np.array(THIN), L=np.array(L),
         sigma=np.array(SIGMA), tag=np.asarray(TAG))
if status != "ok":
    open(flag, "w").write("%s\n" % status)
    print("ANOMALY -> wrote %s (scene preserved)" % flag, flush=True)
    print("SUB-CHAIN-DONE status=%s" % status, flush=True)
    sys.exit(3)
print("SUB-CHAIN-DONE status=ok", flush=True)
