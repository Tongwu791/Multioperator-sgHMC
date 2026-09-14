"""sub_fam.py — family-generic subspace v2 protocol for PI_2 / PI_3 (identical protocol to PI_1 v2).

Subcommands:
  snap  <fam>                     a) 5000-step wr=.1 aligned training, snapshot every 50 steps (100)
                                     + family MAP + 5 ens5 finals -> 106 points; centered PCA (KMAX=25)
  prior <fam> <k> [nsample]       c) prior predictive check over sigma grid -> sigma* (frozen in log)
  ess   <fam> <tag> <k> <c> <nprop> <sigma>   d) one elliptical-slice-sampling chain
  eval  <fam> <tag> <k>           e) v2 criteria (1)-(5) + PICP/ECE/sigma(t) + MAP/ens5 comparison

Protocol constants (NOT tuned per family, as instructed):
  SIGK2 = 1e-2 (sigma_k = 0.1), SIGR2 = 1e2 (sigma_r = 10), WRF = 0.1
  U_data(z) = 0.5*E_kd/(SIGK2) + WRF*0.5*E_res/(SIGR2)   with full-batch chunked (CHUNK=2000) gradients
  prior: z ~ N(0, sigma^2 I_k) in the whitened PCA coordinates (theta = theta_MAP + P_w z)
  ESS: no step size; burn-in 2k, thinning 5; anomaly -> flag sub_fail_<tag>_c<c>.flag, exit 3
  criteria: (1) Rhat<1.1 both spaces (2) ESS>200/chain (3) relL2 <= 1.1 x same-grid MAP
            (4) MPIWn <= 5 x ens5 (5) after in-domain temperature scaling: in-band PICP90 in
            [0.85,0.97] and in-band ECE <= 0.15

PI_3 uses the unified fixed (signfix) convention f = -u(1-u) as implemented by family_uq2.build(3)
(see experiments/README.md section 1: the student-side sign flip +u0(1-u0) -> -u0(1-u0)).
Data/target come from family_uq2.build(fam): KD 88560 rows, RES 30000 rows, same builder that trained
the family MAP / ens5, so the subspace posterior and the reference models live on the same data.
"""
import os, sys, time
import numpy as np
import scipy.io
import jax, jax.numpy as jnp
from jax import grad, jit, vmap
from jax.flatten_util import ravel_pytree
from scipy.stats import norm
import family_uq2 as F
import phase2_pi1 as P

DB = F.DB
SIGK2, SIGR2, WRF, CHUNK = 1e-2, 1e2, 0.1, 2000
KMAX, STEPS, EVERY, LR = 25, 5000, 50, 1e-4
LEVELS = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
ZQ = np.array([0.6744897502, 0.8416212336, 1.0364333895, 1.2815515655, 1.6448536270, 1.9599639845])
SIGMAS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
TAU = 0.01
T0 = time.time()

cmd = sys.argv[1]
FAM = int(sys.argv[2])

# ---------------------------------------------------------------- shared setup
S = F.build(FAM)
P.FEAT = None
import pickle
with open(os.path.join(DB, "teacher_model_params.pkl"), "rb") as fh:
    _tp = pickle.load(fh)
P.FEAT = _tp[0]
unf = S["unf"]
XMAP_NP = np.asarray(np.load(os.path.join(DB, "fam%d_wr01_map.npz" % FAM))["xmap"], np.float32)
ZE = np.load(os.path.join(DB, "fam%d_wr01_ens.npz" % FAM))
ENS = [np.asarray(ZE["xmap"], np.float32)] + [np.asarray(ZE["xens"][i], np.float32) for i in range(5)]
GFUN = S["gfun"]

KDf = jnp.asarray(S["KD"]["f"]); KDu = jnp.asarray(S["KD"]["u"])
KDy = jnp.asarray(S["KD"]["y"]); KDs = jnp.asarray(S["KD"]["s"]); KDw = jnp.asarray(S["KD"]["w"])
RF = jnp.asarray(S["RES"]["f"]); RU = jnp.asarray(S["RES"]["u"])
RY = jnp.asarray(S["RES"]["y"]); RS = jnp.asarray(S["RES"]["s"]); RW = jnp.asarray(S["RES"]["w"])
NKD, NRES = KDf.shape[0], RF.shape[0]


def kd_mse_full(p):
    tot = 0.0
    for i in range(0, NKD, CHUNK):
        j = min(i + CHUNK, NKD)
        pr = vmap(lambda a, b, c, d, e: P.student_op(p, a, b, c, d, e),
                  in_axes=(0, 0, 0, 0, 0))(KDf[i:j], KDu[i:j], KDy[i:j, 0], KDy[i:j, 1], KDw[i:j])
        tot = tot + jnp.sum((pr - KDs[i:j]) ** 2)
    return tot / NKD


def _row(p, f, u, t, x, w):
    def op_(tt, xx):
        return P.student_op(p, f, u, tt, xx, w)
    sv = op_(t, x)
    st = grad(lambda tt: op_(tt, x))(t)
    sxx = grad(grad(lambda xx: op_(t, xx)))(x)
    return st - sxx - GFUN(sv)


def res_mse_full(p):
    tot = 0.0
    for i in range(0, NRES, CHUNK):
        j = min(i + CHUNK, NRES)
        r = vmap(lambda a, b, c, d, e: _row(p, a, b, c, d, e),
                 in_axes=(0, 0, 0, 0, 0))(RF[i:j], RU[i:j], RY[i:j, 0], RY[i:j, 1], RW[i:j])
        tot = tot + jnp.sum((r - RS[i:j]) ** 2)
    return tot / NRES


def kd_mse_batch(xflat, ki):
    p = unf(xflat)
    f = jnp.asarray(S["KD"]["f"])[ki]; u = jnp.asarray(S["KD"]["u"])[ki]
    y = jnp.asarray(S["KD"]["y"])[ki]; s = jnp.asarray(S["KD"]["s"])[ki]; w = jnp.asarray(S["KD"]["w"])[ki]
    pr = vmap(lambda a, b, c, d, e: P.student_op(p, a, b, c, d, e),
              in_axes=(0, 0, 0, 0, 0))(f, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pr - s) ** 2)


def res_mse_batch(xflat, ri):
    p = unf(xflat)
    f = jnp.asarray(S["RES"]["f"])[ri]; u = jnp.asarray(S["RES"]["u"])[ri]
    y = jnp.asarray(S["RES"]["y"])[ri]; s = jnp.asarray(S["RES"]["s"])[ri]; w = jnp.asarray(S["RES"]["w"])[ri]
    r = vmap(lambda a, b, c, d, e: _row(p, a, b, c, d, e),
             in_axes=(0, 0, 0, 0, 0))(f, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)


def eval_grid():
    data = scipy.io.loadmat(os.path.join(DB, "data_Ex.mat"))
    arr = np.asarray(data[S["key"]], np.float32)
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
    fA = jnp.asarray(np.asarray(S["ffun"](jnp.asarray(u0)), np.float32)); uA = jnp.asarray(u0)
    wA = jnp.asarray(wall[[int(rows[r, 0]) for r in range(nrow)]].astype(np.float32))
    return rows, truth, u0, fA, uA, wA


def bands(rows):
    return (("in", rows[:, 1] <= 0.009),
            ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
            ("ext", rows[:, 1] > 0.011))


def load_basis(k):
    d = np.load(os.path.join(DB, "pi%d_sub_pca.npz" % FAM))
    V = np.asarray(d["V"][:k], np.float64); lam = np.asarray(d["lam"][:k], np.float64)
    xmap = np.asarray(d["xmap"], np.float32)
    Pw = (V.T * np.sqrt(lam)[None, :]).astype(np.float32)
    return xmap, Pw, lam


# ---------------------------------------------------------------- snap
def do_snap():
    x0 = jnp.asarray(XMAP_NP)
    obj = lambda xx, ki, ri: 10.0 * jnp.sqrt(kd_mse_batch(xx, ki)) + np.sqrt(WRF) * jnp.sqrt(res_mse_batch(xx, ri))
    gm = jit(grad(obj))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    r = jax.random.PRNGKey(99 + FAM)
    _ = gm(x0, jnp.arange(4096), jnp.arange(2048)); jax.block_until_ready(_)
    print("PI_%d snapshot run: d=%d, compiled %.0fs" % (FAM, x0.shape[0], time.time() - T0), flush=True)
    snaps = []
    for it in range(1, STEPS + 1):
        r, k1, k2 = jax.random.split(r, 3)
        ki = jax.random.choice(k1, NKD, (4096,), replace=False)
        ri = jax.random.choice(k2, NRES, (2048,), replace=False)
        g = gm(x0, ki, ri)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        x0 = x0 - LR * (m / (1 - 0.9 ** it)) / (jnp.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
        if it % EVERY == 0:
            snaps.append(np.asarray(x0, np.float32))
            if (it // EVERY) % 20 == 0:
                print("  snap %3d/100 step=%d (%.0fs)" % (len(snaps), it, time.time() - T0), flush=True)
    Sn = np.stack(snaps, 0)
    X = np.concatenate([XMAP_NP[None, :]] + [e[None, :] for e in ENS[1:]] + [Sn], axis=0)
    print("PI_%d snapshot set: %d points (%d trajectory + MAP + 5 ens finals)" % (FAM, X.shape[0], Sn.shape[0]), flush=True)
    Xc = X.astype(np.float64) - XMAP_NP.astype(np.float64)[None, :]
    print("centering |theta-MAP|: min=%.2f med=%.2f max=%.2f"
          % (np.linalg.norm(Xc, axis=1).min(), np.median(np.linalg.norm(Xc, axis=1)),
             np.linalg.norm(Xc, axis=1).max()), flush=True)
    U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = sv ** 2 / (X.shape[0] - 1)
    ratio = lam / lam.sum(); cum = np.cumsum(ratio)
    print("== PI_%d PCA spectrum (lambda, ratio, cumulative) ==" % FAM, flush=True)
    for i in range(min(25, len(lam))):
        print("  i=%2d lambda=%.4e ratio=%.4e cum=%.4f" % (i + 1, lam[i], ratio[i], cum[i]), flush=True)
    print("cumulative at k: " + "  ".join("k=%d %.4f" % (k, cum[k - 1]) for k in (1, 2, 3, 5, 10, 25)), flush=True)
    print("sqrt(lambda) i<=10: %s" % np.round(np.sqrt(lam[:10]), 3).tolist(), flush=True)
    np.savez(os.path.join(DB, "pi%d_sub_snap_full.npz" % FAM), X=X.astype(np.float32),
             xmap=XMAP_NP, lam=lam)
    K = min(KMAX, len(lam))
    np.savez(os.path.join(DB, "pi%d_sub_pca.npz" % FAM), V=Vt[:K].astype(np.float32),
             lam=lam[:K].astype(np.float64), xmap=XMAP_NP,
             spectrum=np.stack([lam[:25], ratio[:25], cum[:25]]), n_snap=np.array(X.shape[0]))
    print("PI_%d SUB-FAM-SNAP-DONE %.0fs" % (FAM, time.time() - T0), flush=True)


# ---------------------------------------------------------------- prior check
def do_prior():
    k = int(sys.argv[3]); NS = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    xmap, Pw, lam = load_basis(k)
    rows, truth, u0, fA, uA, wA = eval_grid()
    pf = jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(unf(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))
    tsd = float(truth.std())

    def stats(xl):
        mu = np.zeros(rows.shape[0]); sq = np.zeros(rows.shape[0])
        for xv in xl:
            p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
            mu += p; sq += p * p
        n = max(1, len(xl))
        return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))

    mu_en, sd_en = stats(ENS)
    ref = {bn: float(np.mean(2 * ZQ[5] * sd_en[bm])) / tsd for bn, bm in bands(rows)}
    print("PI_%d prior predictive check: k=%d draws/sigma=%d" % (FAM, k, NS), flush=True)
    print("ens5 reference MPIWn: in %.4f / bound %.4f / ext %.4f" % (ref["in"], ref["bound"], ref["ext"]), flush=True)
    print("%-7s %-8s %-10s %-10s %-10s" % ("sigma", "|dz|", "MPIWn_in", "MPIWn_bd", "MPIWn_ext"), flush=True)
    rng = np.random.default_rng(2026 + FAM)
    tab = []
    for sg in SIGMAS:
        Zs = rng.normal(size=(NS, k)) * sg
        TH = xmap[None, :] + Zs @ Pw.T
        mu = np.zeros(rows.shape[0]); sq = np.zeros(rows.shape[0])
        for i in range(NS):
            p = np.asarray(pf(jnp.asarray(TH[i], jnp.float32)), np.float32)
            mu += p; sq += p * p
        mu /= NS; sd = np.sqrt(np.maximum(sq / NS - mu ** 2, 0))
        m = {bn: float(np.mean(2 * ZQ[5] * sd[bm])) / tsd for bn, bm in bands(rows)}
        dz = float(np.linalg.norm(TH - xmap[None, :], axis=1).mean())
        tab.append((sg, dz, m["in"], m["bound"], m["ext"]))
        print("%-7.3f %-8.3f %-10.4f %-10.4f %-10.4f" % (sg, dz, m["in"], m["bound"], m["ext"]), flush=True)
    ok = [t[0] for t in tab if t[2] >= ref["in"]]
    s_star = min(ok) if ok else max(t[0] for t in tab)
    print("PI_%d chosen sigma* = %.3f (smallest grid sigma with prior in-band MPIWn >= ens5 in-band %.4f)"
          % (FAM, s_star, ref["in"]), flush=True)
    open(os.path.join(DB, "pi%d_sub_prior_sigma.txt" % FAM), "w").write("%.4f\n" % s_star)
    np.savez(os.path.join(DB, "pi%d_sub_prior_check.npz" % FAM), sigmas=np.array([t[0] for t in tab]),
             dz=np.array([t[1] for t in tab]), mpiw_in=np.array([t[2] for t in tab]),
             mpiw_bound=np.array([t[3] for t in tab]), mpiw_ext=np.array([t[4] for t in tab]),
             ref_in=np.array(ref["in"]), ref_bound=np.array(ref["bound"]), ref_ext=np.array(ref["ext"]),
             sigma_star=np.array(s_star), k=np.array(k))
    print("PI_%d SUB-FAM-PRIOR-DONE %.0fs" % (FAM, time.time() - T0), flush=True)


# ---------------------------------------------------------------- ESS chain
def do_ess():
    tag = sys.argv[3]; k = int(sys.argv[4]); c = int(sys.argv[5])
    nprop = int(sys.argv[6]); sigma = float(sys.argv[7])
    burn, thin = 2 * k, 5
    xmap, Pw, lam = load_basis(k)
    XMAP = jnp.asarray(xmap); PW = jnp.asarray(Pw)

    def Udata(z):
        p = unf(XMAP + PW @ z)
        return 0.5 * kd_mse_full(p) / SIGK2 + WRF * 0.5 * res_mse_full(p) / SIGR2

    jit_U = jit(Udata)
    _ = jit_U(jnp.zeros(k)); jax.block_until_ready(_)
    print("PI_%d ESS tag=%s k=%d c=%d sigma=%.3f compiled %.0fs" % (FAM, tag, k, c, sigma, time.time() - T0), flush=True)
    out = os.path.join(DB, "pi%d_sub_%s_c%d.npz" % (FAM, tag, c))
    flag = os.path.join(DB, "sub_fail_%s_c%d.flag" % (tag, c))
    rng = np.random.default_rng(4242 + 100 * FAM + c)
    z = np.zeros(k)
    zs, evals, moved, xns = [], [], [], []
    nacc = 0; status = "ok"; t_start = time.time()
    for it in range(nprop):
        zc = np.asarray(z, np.float64)
        nu = rng.normal(size=k) * sigma
        u0 = rng.random()
        logy = -float(jit_U(jnp.asarray(zc, jnp.float32))) + float(np.log(max(u0, 1e-300)))
        theta = 2.0 * np.pi * rng.random()
        thmin, thmax = theta - 2.0 * np.pi, theta
        nev = 0
        while True:
            zz = zc * np.cos(theta) + nu * np.sin(theta)
            uzz = float(jit_U(jnp.asarray(zz, jnp.float32)))
            nev += 1
            a = -np.inf if not np.isfinite(uzz) else -uzz
            if a >= logy:
                break
            if theta < 0: thmin = theta
            else: thmax = theta
            theta = thmin + (thmax - thmin) * rng.random()
            if nev > 1000:
                status = "ESS stuck (>1000 shrinkages) at prop %d" % it
                break
        if status != "ok":
            break
        z = zz; nacc += 1
        evals.append(nev); moved.append(float(np.linalg.norm(zz - zc)))
        xns.append(float(np.linalg.norm(np.asarray(XMAP) + Pw @ z)))
        if (it >= burn) and ((it - burn) % thin == 0):
            zs.append(np.asarray(z, np.float32))
        if it % 2000 == 0 or it == nprop - 1:
            print("  prop %6d evals_mean=%.2f |z|=%.2f xnorm=%.2f (%.0fs)"
                  % (it, float(np.mean(evals)), float(np.linalg.norm(z)), xns[-1], time.time() - t_start), flush=True)
        if it > 500 and (it % 200 == 0) and (np.mean(evals[-100:]) > 500):
            status = "mixing collapse (mean shrinkages >500) at prop %d" % it
            break
    print("PI_%d ESS tag=%s c=%d nprop=%d moved=%d evals_mean=%.2f samples=%d status=%s wall=%.0fs"
          % (FAM, tag, c, nprop, nacc, float(np.mean(evals)) if evals else float("nan"), len(zs), status,
             time.time() - t_start), flush=True)
    np.savez(out, zs=np.array(zs, np.float32), evals=np.array(evals, np.float32),
             moved=np.array(moved, np.float32), xnorm=np.array(xns, np.float32), z_final=z,
             nprop=np.array(nprop), n_kept=np.array(len(zs)), k=np.array(k), sigma=np.array(sigma),
             status=np.asarray(status), burn=np.array(burn), thin=np.array(thin), tag=np.asarray(tag),
             fam=np.array(FAM))
    if status != "ok":
        open(flag, "w").write("%s\n" % status)
        print("PI_%d ANOMALY -> wrote %s" % (FAM, flag), flush=True)
        print("PI_%d SUB-FAM-ESS-DONE status=%s" % (FAM, status), flush=True)
        sys.exit(3)
    print("PI_%d SUB-FAM-ESS-DONE status=ok" % FAM, flush=True)


# ---------------------------------------------------------------- eval (+ criterion 5)
def do_eval():
    tag = sys.argv[3]; k = int(sys.argv[4])
    import sghmc
    xmap, Pw, lam = load_basis(k)
    Zs, xns, nprops, stats_, extra = [], [], [], [], []
    sig = None
    for c in range(4):
        d = np.load(os.path.join(DB, "pi%d_sub_%s_c%d.npz" % (FAM, tag, c)))
        Zs.append(np.asarray(d["zs"], np.float32)); xns.append(np.asarray(d["xnorm"], np.float32))
        nprops.append(int(d["nprop"])); stats_.append(str(d["status"]))
        if "sigma" in d: sig = float(d["sigma"])
        extra.append("evals_mean=%.2f" % float(np.asarray(d["evals"]).mean()) if "evals" in d else "dt=%.3f" % float(d["dt_final"]))
    N = min(z.shape[0] for z in Zs)
    Z = np.stack([z[:N] for z in Zs], 0)
    print("PI_%d tag=%s k=%d sigma=%s proposals/chain=%s samples/chain=%d per-chain=%s status=%s"
          % (FAM, tag, k, sig, nprops, N, extra, stats_), flush=True)
    print("PI_%d |z| per chain (mean/max): %s" % (FAM, [(round(float(np.linalg.norm(Z[c], axis=1).mean()), 2),
          round(float(np.linalg.norm(Z[c], axis=1).max()), 2)) for c in range(4)]), flush=True)
    print("PI_%d xnorm(theta) first/last: %s" % (FAM, [(round(float(x[0]), 1), round(float(x[-1]), 1)) for x in xns]), flush=True)
    Rz = sghmc.rhat(Z); Ez = sghmc.ess(Z) / 4.0
    print("PI_%d DIAG z-space: Rhat max=%.3f med=%.3f ESS/chain min=%.1f med=%.1f"
          % (FAM, Rz.max(), np.median(Rz), Ez.min(), np.median(Ez)), flush=True)

    rows, truth, u0, fA, uA, wA = eval_grid()
    nrow = rows.shape[0]
    pf = jit(lambda xv: vmap(lambda f, u, t, x, w: P.student_op(unf(xv), f, u, t, x, w),
                             in_axes=(0, 0, 0, 0, 0))(fA, uA, rows[:, 1], rows[:, 2], wA))
    sel = np.linspace(0, N - 1, min(500, N)).astype(int)
    PRED = np.zeros((4, len(sel), nrow), np.float32)
    for c in range(4):
        for i, si in enumerate(sel):
            PRED[c, i] = np.asarray(pf(jnp.asarray(xmap + Pw @ Z[c, si], jnp.float32)), np.float32)
    PRF = np.asarray(PRED, np.float64)
    sdrow = PRF.reshape(-1, nrow).std(0)
    valid = np.where(sdrow > 1e-12)[0]
    Rp = sghmc.rhat(PRF[:, :, valid])
    sub = valid[np.linspace(0, len(valid) - 1, min(200, len(valid))).astype(int)]
    Ep = sghmc.ess(PRF[:, :, sub]) / 4.0
    print("PI_%d DIAG pred-space: Rhat max=%.3f med=%.3f frac>1.1=%.4f (%d/%d non-degenerate rows); "
          "ESS/chain subset min=%.1f med=%.1f" % (FAM, Rp.max(), np.median(Rp), float((Rp > 1.1).mean()),
          len(valid), nrow, Ep.min(), np.median(Ep)), flush=True)
    mu_p = PRED.reshape(-1, nrow).mean(0); sd_p = PRED.reshape(-1, nrow).std(0)

    def stats(xl):
        mu = np.zeros(nrow); sq = np.zeros(nrow)
        for xv in xl:
            p = np.asarray(pf(jnp.asarray(xv, jnp.float32)), np.float32)
            mu += p; sq += p * p
        n = max(1, len(xl))
        return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0))

    mu_map, _ = stats([xmap]); mu_en, sd_en = stats(ENS)
    tsd = float(truth.std())
    ref_map = {}; ref_en = {}
    for bn, bm in bands(rows):
        y = truth[bm]
        ref_map[bn] = float(np.sqrt(np.mean((mu_map[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
        ref_en[bn] = float(np.mean(2 * ZQ[5] * sd_en[bm])) / tsd
    lim3 = {bn: 1.1 * ref_map[bn] for bn in ref_map}
    lim4 = {bn: 5.0 * ref_en[bn] for bn in ref_en}
    print("PI_%d same-grid MAP relL2 = %s ; v2 limits (1.1x) = %s" % (FAM,
          {k2: round(v, 4) for k2, v in ref_map.items()}, {k2: round(v, 4) for k2, v in lim3.items()}), flush=True)
    print("PI_%d ens5 MPIWn = %s ; v2 limits (5x) = %s" % (FAM,
          {k2: round(v, 4) for k2, v in ref_en.items()}, {k2: round(v, 4) for k2, v in lim4.items()}), flush=True)
    ok3 = ok4 = True
    band_out = {}
    for bn, bm in bands(rows):
        y = truth[bm]
        f = lambda m: float(np.sqrt(np.mean((m[bm] - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
        rp, rw, re = f(mu_p), ref_map[bn], f(mu_en)
        s = sd_p[bm]; m = mu_p[bm]
        cov = {lev: float(np.mean(np.abs(y - m) <= norm.ppf(0.5 + lev / 2) * s)) for lev in LEVELS}
        ece = float(np.mean([abs(cov[l] - l) for l in LEVELS]))
        mpiw = float(np.mean(2 * ZQ[5] * s)) / tsd
        p3 = rp <= lim3[bn]; p4 = mpiw <= lim4[bn]
        ok3 = ok3 and p3; ok4 = ok4 and p4
        print("PI_%d %-5s post relL2=%.4f (MAP=%.4f lim %.4f -> %s | ens5=%.4f) PICP90=%.3f PICP95=%.3f "
              "ECE=%.3f MPIWn=%.4f (lim %.3f -> %s)"
              % (FAM, bn, rp, rw, lim3[bn], p3, re, cov[0.9], cov[0.95], ece, mpiw, lim4[bn], p4), flush=True)
        band_out[bn] = dict(relL2=rp, relL2_map=rw, relL2_ens=re, picp90=cov[0.9], picp95=cov[0.95],
                            ece=ece, mpiw=mpiw, ok3=p3, ok4=p4)
    # criterion (5): in-domain temperature scaling, identical program to ens5
    calm = rows[:, 1] <= TAU + 1e-9
    inb = rows[:, 1] <= 0.009

    def fit_s(mu, sd, mask):
        for s in np.arange(1.0, 12.0, 0.01):
            if np.mean(np.abs(truth[mask] - mu[mask]) <= ZQ[4] * s * sd[mask]) >= 0.900:
                return float(s)
        return float("nan")

    def cov_ece(mu, sd, s, mask):
        c = np.array([np.mean(np.abs(truth[mask] - mu[mask]) <= z * s * sd[mask]) for z in ZQ])
        return c, float(np.mean(np.abs(c - LEVELS)))

    s_sub = fit_s(mu_p, sd_p, calm); s_en = fit_s(mu_en, sd_en, calm)
    c_un, e_un = cov_ece(mu_p, sd_p, 1.0, inb)
    c_cal, e_cal = cov_ece(mu_p, sd_p, s_sub, inb)
    c_en_un, e_en_un = cov_ece(mu_en, sd_en, 1.0, inb)
    c_en_cal, e_en_cal = cov_ece(mu_en, sd_en, s_en, inb)
    c5 = bool(0.85 <= c_cal[4] <= 0.97 and e_cal <= 0.15)
    print("PI_%d calibration: subspace s=%.2f -> in-band PICP90 %.3f->%.3f ECE %.3f->%.3f | ens5 s=%.2f -> "
          "PICP90 %.3f->%.3f ECE %.3f->%.3f" % (FAM, s_sub, c_un[4], c_cal[4], e_un, e_cal,
          s_en, c_en_un[4], c_en_cal[4], e_en_un, e_en_cal), flush=True)
    cx = np.abs(rows[:, 2] - 1.0) < 1e-4
    prof = []
    for a in np.linspace(0, 0.02, 21):
        tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
        if tm.sum():
            prof.append((float(a), float(sd_p[tm].mean()), float(sd_p[tm].mean() * s_sub), float(sd_en[tm].mean())))
    print("PI_%d sigma(t)@x=1: t=0.001/0.005/0.01/0.015/0.02 sub=%.4f/%.4f/%.4f/%.4f/%.4f  cal=%.4f/%.4f/%.4f/%.4f/%.4f  ens5=%.4f/%.4f/%.4f/%.4f/%.4f"
          % (FAM, prof[1][1], prof[5][1], prof[10][1], prof[15][1], prof[20][1],
             prof[1][2], prof[5][2], prof[10][2], prof[15][2], prof[20][2],
             prof[1][3], prof[5][3], prof[10][3], prof[15][3], prof[20][3]), flush=True)
    c1 = bool(Rz.max() < 1.1 and Rp.max() < 1.1); c2 = bool(Ez.min() > 200.0)
    print("PI_%d PREREG1 Rhat<1.1 both spaces: %s (z %.3f / pred %.3f)" % (FAM, c1, Rz.max(), Rp.max()), flush=True)
    print("PI_%d PREREG2 ESS>200/chain: %s (z min %.1f med %.1f | pred subset min %.1f med %.1f)"
          % (FAM, c2, Ez.min(), np.median(Ez), Ep.min(), np.median(Ep)), flush=True)
    print("PI_%d PREREG3 relL2<=1.1xMAP: %s" % (FAM, ok3), flush=True)
    print("PI_%d PREREG4 MPIWn<=5x ens5: %s" % (FAM, ok4), flush=True)
    print("PI_%d PREREG5 calibration: %s (s=%.2f, in-band PICP90 %.3f, ECE %.3f)"
          % (FAM, c5, s_sub, c_cal[4], e_cal), flush=True)
    verdict = "PASS" if (c1 and c2 and ok3 and ok4 and c5) else "FAIL"
    print("PI_%d VERDICT %s: %s" % (FAM, tag, verdict), flush=True)
    np.savez(os.path.join(DB, "pi%d_sub_uq_%s.npz" % (FAM, tag)), rows=rows, truth=truth,
             mu_post=mu_p, sd_post=sd_p, mu_map=mu_map, mu_en=mu_en, sd_en=sd_en,
             rhat_z=Rz.astype(np.float32), ess_z=Ez.astype(np.float32), tprof=np.array(prof, np.float32),
             zs=np.asarray(Z, np.float32), s_cal=np.array(s_sub), s_cal_ens=np.array(s_en),
             pr1=np.array(c1), pr2=np.array(c2), pr3=np.array(ok3), pr4=np.array(ok4), pr5=np.array(c5),
             verdict=np.asarray(verdict), k=np.array(k), sigma=np.array(sig if sig else np.nan),
             band_json=np.asarray(str(band_out)), tag=np.asarray(tag), fam=np.array(FAM))
    print("PI_%d SUB-FAM-EVAL-DONE" % FAM, flush=True)


if cmd == "snap":
    do_snap()
elif cmd == "prior":
    do_prior()
elif cmd == "ess":
    do_ess()
elif cmd == "eval":
    do_eval()
else:
    print("unknown cmd", cmd)
    sys.exit(2)
