"""sgld_run.py — full-space (d=45500) preconditioned SGLD, single chain (PI_1, joint KD+res target).

Update (standard preconditioned SGLD, as pre-registered):
    theta <- theta - (eps/2) * M^{-1} grad U + sqrt(eps * M^{-1} * Bhat) * N(0, I)
with U = 0.5*E_kd/(SIGK2) + 0.1*0.5*E_res/(SIGR2)  (SIGK2=1e-2, SIGR2=1e2; same target as the wr round),
minibatch gradients KD 4096 rows / RES 2048 rows (fresh indices every step), RMSprop-style diagonal
M^{-1} and Bhat (components as in sghmc.py: nu = EMA_rho2(g^2) -> M^{-1} = clip(1/sqrt(nu),1e-6,1e6);
g_ema = EMA_rho1(g); Bhat = EMA_rho1((g-g_ema)^2)), eps linearly annealed 5e-5 -> 1.5e-4 over the first
10000 steps then constant, 30000 steps, thinning 20 after a 5000-step burn-in, started from the wr=.1 MAP.

modes: run  -> samples + per-step records -> pi1_sgld_chain.npz (+ flag on anomaly)
       eval -> the four pre-registered single-chain criteria -> pi1_sgld_uq.npz
Anomaly (auto stop, scene preserved): non-finite state, or xnorm > 1e4.
"""
import os, sys, time
import numpy as np
import scipy.io
import jax, jax.numpy as jnp
from jax import grad, jit, vmap
from jax.flatten_util import ravel_pytree
from scipy.stats import norm
import phase2_pi1 as P
import sghmc

DB = P.DBASE
WR = 0.1
SIGK2, SIGR2 = 1e-2, 1e2
KD_B, RES_B = 4096, 2048
EPS0, EPS1, NANNEAL = 5e-5, 1.5e-4, 10000
NSTEPS, THIN, BURN = 30000, 20, 5000
RHO_M, RHO_B, RHO_G = 0.99, 0.9, 0.99
M_LO, M_HI = 1e-6, 1e6
XN_ANOM = 1e4
# RUN 2 robustness guards (frozen after the RUN 1 explosion; see the RUN 2 block in sgld.log):
#   Gclip: global-norm gradient clip; measured ||g||_2 at the MAP = med 11.2 / p99.9 16.0 / max 16.2
#          over 200 minibatches -> Gclip = 50 (3.1x the MAP p99.9, i.e. inert near the MAP)
#   Dcap : per-step displacement cap; measured ||dtheta||_2 (drift+noise quadrature) at the MAP =
#          med 0.154 / p99.9 0.275 -> Dcap = 0.5 (1.8x margin, inert in normal operation)
GCLIP, DCAP = 50.0, 0.5
ZQ = np.array([0.6744897502, 0.8416212336, 1.0364333895, 1.2815515655, 1.6448536270, 1.9599639845])
LEVELS = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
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
print("compiled %.0fs; d=%d" % (time.time() - T0, XMAP.shape[0]), flush=True)


def bands(rows):
    return (("in", rows[:, 1] <= 0.009),
            ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
            ("ext", rows[:, 1] > 0.011))


def eval_grid():
    data = scipy.io.loadmat(os.path.join(DB, "data_Ex.mat"))
    arr = np.asarray(data["u_1_test"], np.float32)
    wall = np.asarray(data["w"], np.float32)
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
    return rows, truth, fA, uA, wA


if MODE == "run":
    # --- RMSprop-style preconditioner initialised at the MAP (same component as sghmc.py) ---
    x = np.asarray(XMAP, np.float64)
    rk = jax.random.PRNGKey(1234)
    nu = np.zeros(x.shape[0]); g_ema = np.zeros(x.shape[0]); Bhat = np.zeros(x.shape[0])
    for i in range(60):
        rk, k1, k2 = jax.random.split(rk, 3)
        ki = jax.random.choice(k1, NKD, (KD_B,), replace=False)
        ri = jax.random.choice(k2, NRES, (RES_B,), replace=False)
        g = np.asarray(gfun(jnp.asarray(x, jnp.float32), ki, ri), np.float64)
        nu = RHO_M * nu + (1 - RHO_M) * g * g
        g_ema = RHO_G * g_ema + (1 - RHO_G) * g
        Bhat = RHO_B * Bhat + (1 - RHO_B) * (g - g_ema) ** 2
    m_inv = np.clip(1.0 / (np.sqrt(np.maximum(nu, 1e-30)) + 1e-8), M_LO, M_HI)
    print("M^{-1} quantiles 1/25/50/75/99: %s ; Bhat med=%.3e"
          % (np.round(np.percentile(m_inv, [1, 25, 50, 75, 99]), 4).tolist(), float(np.median(Bhat))), flush=True)

    rng = np.random.default_rng(777)
    rk = jax.random.PRNGKey(4321)
    xn, gn, eps_r, bhat_r, dnorm = [], [], [], [], []
    samples = []
    status = "ok"; t_start = time.time(); nclip = 0; ncap = 0
    for k in range(NSTEPS):
        rk, k1, k2 = jax.random.split(rk, 3)
        ki = jax.random.choice(k1, NKD, (KD_B,), replace=False)
        ri = jax.random.choice(k2, NRES, (RES_B,), replace=False)
        g = np.asarray(gfun(jnp.asarray(x, jnp.float32), ki, ri), np.float64)
        if not np.isfinite(g).all():
            status = "non-finite gradient at step %d" % k; break
        gnorm = float(np.linalg.norm(g))
        if gnorm > GCLIP:                      # RUN 2 guard (a): global-norm gradient clip
            g = g * (GCLIP / gnorm)
            nclip += 1
        nu = RHO_M * nu + (1 - RHO_M) * g * g
        g_ema = RHO_G * g_ema + (1 - RHO_G) * g
        Bhat = RHO_B * Bhat + (1 - RHO_B) * (g - g_ema) ** 2
        m_inv = np.clip(1.0 / (np.sqrt(np.maximum(nu, 1e-30)) + 1e-8), M_LO, M_HI)
        eps = EPS0 + (EPS1 - EPS0) * (min(k, NANNEAL) / NANNEAL)
        drift = -0.5 * eps * m_inv * g
        noise = np.sqrt(np.maximum(eps * m_inv * Bhat, 0.0)) * rng.normal(size=x.shape[0])
        step = drift + noise
        snorm = float(np.linalg.norm(step))
        if snorm > DCAP:                       # RUN 2 guard (b): per-step displacement cap
            step = step * (DCAP / snorm)
            ncap += 1
        x = x + step
        if not np.isfinite(x).all():
            status = "non-finite state at step %d" % k; break
        xn.append(float(np.linalg.norm(x))); gn.append(float(np.linalg.norm(g)))
        eps_r.append(eps); bhat_r.append(float(np.median(Bhat))); dnorm.append(float(np.linalg.norm(step)))
        if xn[-1] > XN_ANOM:
            status = "xnorm %.3e > %.1e at step %d (drift explosion)" % (xn[-1], XN_ANOM, k); break
        if k >= BURN and (k - BURN) % THIN == 0:
            samples.append(np.asarray(x, np.float32).copy())
        if k % 2000 == 0 or k == NSTEPS - 1:
            print("  step %5d xnorm=%.3f |g|=%.3e |dtheta|=%.3e eps=%.2e medBhat=%.2e (%.0fs)"
                  % (k, xn[-1], gn[-1], dnorm[-1], eps, bhat_r[-1], time.time() - t_start), flush=True)
    S = np.stack(samples, 0) if samples else np.zeros((0, x.shape[0]), np.float32)
    print("SGLD: steps=%d samples=%d status=%s wall=%.0fs xnorm first/last=%.3f/%.3f "
          "guards: gradclips=%d stepcaps=%d (Gclip=%.1f Dcap=%.2f)"
          % (len(xn), S.shape[0], status, time.time() - t_start, xn[0], xn[-1], nclip, ncap, GCLIP, DCAP), flush=True)
    np.savez(os.path.join(DB, "pi1_sgld_chain.npz"), samples=S, xnorm=np.array(xn, np.float32),
             gnorm=np.array(gn, np.float32), eps=np.array(eps_r, np.float32),
             bhat_med=np.array(bhat_r, np.float32), dtheta=np.array(dnorm, np.float32),
             m_inv=m_inv.astype(np.float32), status=np.asarray(status), nsteps=np.array(len(xn)),
             thin=np.array(THIN), burn=np.array(BURN), eps0=np.array(EPS0), eps1=np.array(EPS1),
             gclip=np.array(GCLIP), dcap=np.array(DCAP), nclip=np.array(nclip), ncap=np.array(ncap))
    if status != "ok":
        open(os.path.join(DB, "sgld_fail.flag"), "w").write("%s\n" % status)
        print("ANOMALY -> sgld_fail.flag (scene preserved)", flush=True)
        print("SGLD-RUN-DONE status=%s" % status, flush=True)
        sys.exit(3)
    print("SGLD-RUN-DONE status=ok", flush=True)

else:  # eval
    d = np.load(os.path.join(DB, "pi1_sgld_chain.npz"), allow_pickle=True)
    S = np.asarray(d["samples"], np.float32); xn = np.asarray(d["xnorm"], np.float64)
    print("SGLD chain: samples=%d d=%d status=%s steps=%d thin=%d burn=%d"
          % (S.shape[0], S.shape[1], str(d["status"]), int(d["nsteps"]), int(d["thin"]), int(d["burn"])), flush=True)

    # (1) drift / plateau test  (primary: thinned records; secondary: literal per-step window)
    def plateau(v, label):
        last = v[-50:]
        dx = np.diff(last)
        rate = float(dx.mean()) if len(dx) else float("nan")
        neg = int((dx < 0).sum())
        mono = bool((dx > 0).all() or (dx < 0).all())
        ok = bool(abs(rate) < 0.1 and not mono)
        print("  [%s] last50: mean d=%+.4f  neg steps=%d/%d  monotone=%s -> %s"
              % (label, rate, neg, len(dx), mono, ok), flush=True)
        return ok, rate, neg, mono

    print("PI_1 SGLD criterion (1) drift/plateau:", flush=True)
    ok1a, r1a, n1a, m1a = plateau(xn, "per-step records")
    ok1b, r1b, n1b, m1b = plateau(xn[BURN::THIN][:], "thinned records")
    seg = []
    for i in range(0, len(xn), 2000):
        blk = xn[i:i + 2000]
        seg.append((i, blk[0], blk[-1], (blk[-1] - blk[0]) / max(1, len(blk) - 1)))
    print("  xnorm segment table (start, x_start, x_end, d/step):", flush=True)
    for s0, a, b, r in seg:
        print("    steps %5d-%5d  %.2f -> %.2f   %.5f/step"
              % (s0, s0 + 1999, a, b, r), flush=True)

    # (2) ESS (single chain, per-dim Sokal on a 400-dim subset)
    sub = S[:, ::max(1, S.shape[1] // 400)]
    ess = np.array([sghmc.ess_per_series(sub[:, j].astype(np.float64)) for j in range(sub.shape[1])])
    ok2 = bool(ess.min() > 200)
    print("PI_1 SGLD criterion (2) ESS>200 (single chain, %d dims sampled): min=%.1f med=%.1f max=%.1f -> %s"
          % (sub.shape[1], ess.min(), np.median(ess), ess.max(), ok2), flush=True)

    # (3)(4) predictive metrics, same grid and limits as the wr round
    rows, truth, fA, uA, wA = eval_grid()
    nrow = rows.shape[0]
    pf = jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(P.UNF(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))
    keep = np.linspace(0, S.shape[0] - 1, min(600, S.shape[0])).astype(int)
    mu = np.zeros(nrow); sq = np.zeros(nrow)
    for i in keep:
        pv = np.asarray(pf(jnp.asarray(S[i], jnp.float32)), np.float32)
        mu += pv; sq += pv * pv
    n = len(keep)
    mu /= n; sd = np.sqrt(np.maximum(sq / n - mu ** 2, 0))

    def stats(xl):
        m = np.zeros(nrow); s2 = np.zeros(nrow)
        for xv in xl:
            pv = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
            m += pv; s2 += pv * pv
        k2 = max(1, len(xl))
        return m / k2, np.sqrt(np.maximum(s2 / k2 - (m / k2) ** 2, 0))

    xmap = np.asarray(np.load(os.path.join(DB, "pi1_wr01_map.npz"))["xmap"], np.float32)
    ze = np.load(os.path.join(DB, "fam1_wr01_ens.npz"))
    ens = [np.asarray(ze["xmap"], np.float32)] + [np.asarray(ze["xens"][i], np.float32) for i in range(5)]
    mu_map, _ = stats([xmap]); mu_en, sd_en = stats(ens)
    tsd = float(truth.std())
    print("PI_1 SGLD criteria (3)(4):", flush=True)
    ok3 = ok4 = True
    bo = {}
    for bn, bm in bands(rows):
        y = truth[bm]
        f = lambda m: float(np.sqrt(np.mean((m[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
        rp, rw, re = f(mu), f(mu_map), f(mu_en)
        lim3 = 1.1 * rw; lim4 = 5.0 * float(np.mean(2 * ZQ[5] * sd_en[bm])) / tsd
        s = sd[bm]; m = mu[bm]
        cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s)) for lev in LEVELS}
        ece = float(np.mean([abs(cov[l] - l) for l in LEVELS]))
        mpiw = float(np.mean(2 * ZQ[5] * s)) / tsd
        p3 = rp <= lim3; p4 = mpiw <= lim4
        ok3 = ok3 and p3; ok4 = ok4 and p4
        print("  %-5s relL2=%.4f (MAP=%.4f lim %.4f -> %s | ens5=%.4f) PICP90=%.3f PICP95=%.3f ECE=%.3f "
              "MPIWn=%.4f (lim %.3f -> %s)"
              % (bn, rp, rw, lim3, p3, re, cov[0.9], cov[0.95], ece, mpiw, lim4, p4), flush=True)
        bo[bn] = dict(relL2=rp, relL2_map=rw, lim3=lim3, relL2_ens=re, picp90=cov[0.9], picp95=cov[0.95],
                      ece=ece, mpiw=mpiw, lim4=lim4, ok3=p3, ok4=p4)
    print("PI_1 SGLD PREREG1 drift/plateau: %s" % (ok1a and ok1b), flush=True)
    print("PI_1 SGLD PREREG2 ESS>200: %s" % ok2, flush=True)
    print("PI_1 SGLD PREREG3 relL2<=1.1xMAP: %s" % ok3, flush=True)
    print("PI_1 SGLD PREREG4 MPIWn<=5xens5: %s" % ok4, flush=True)
    verdict = "PASS" if (ok1a and ok1b and ok2 and ok3 and ok4) else "FAIL"
    print("PI_1 SGLD VERDICT: %s" % verdict, flush=True)
    np.savez(os.path.join(DB, "pi1_sgld_uq.npz"), rows=rows, truth=truth, mu_sgld=mu, sd_sgld=sd,
             mu_map=mu_map, mu_en=mu_en, sd_en=sd_en, ess_sub=ess.astype(np.float32),
             xnorm=xn.astype(np.float32), pr1=np.array(ok1a and ok1b), pr2=np.array(ok2),
             pr3=np.array(ok3), pr4=np.array(ok4), verdict=np.asarray(verdict),
             band_json=np.asarray(str(bo)))
    print("SGLD-EVAL-DONE", flush=True)
