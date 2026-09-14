"""calibrate_sub_v2.py — criterion (5) of the subspace HMC v2 pre-registration.

Applies the SAME in-domain temperature-scaling program as ens5 (experiments/uq/calibrate_temp.py):
  - calibration band: in-domain t <= tau = 0.01 (8 test samples x 11 t-levels x 21 x-levels)
  - s fitted as the smallest value on the grid [1.0, 12.0] with step 0.01 such that the aggregated
    in-domain PICP90 (intervals mu +- 1.6448536 * s * sd) is >= 0.900
  - z-quantiles hardcoded as ppf(0.5 + lev/2) for lev in {0.5, 0.6, 0.7, 0.8, 0.9, 0.95}
  - ECE = mean |coverage - level| over those six levels
Then grades v2 criterion (5): in-band (t <= 0.009) PICP90 in [0.85, 0.97] AND in-band ECE <= 0.15.

usage: calibrate_sub_v2.py <tag> [k]      (default tag ess_k10_s05, k 10)
Reads pi1_sub_uq_<tag>.npz (written by sub_eval2.py); writes pi1_sub_calib_v2.npz and prints a table.
"""
import os, sys
import numpy as np

DB = "/home/wutong/Multioperator-sgHMC-run/student_unified"
if not os.path.isdir(DB):
    DB = os.path.dirname(os.path.abspath(__file__))
TAG = sys.argv[1] if len(sys.argv) > 1 else "ess_k10_s05"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LEVELS = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
Z = np.array([0.6744897502, 0.8416212336, 1.0364333895, 1.2815515655, 1.6448536270, 1.9599639845])
TAU = 0.01
GRID = np.arange(1.0, 12.0, 0.01)


def bands(rows):
    return (("in", rows[:, 1] <= 0.009),
            ("bound", (rows[:, 1] > 0.009) & (rows[:, 1] <= 0.011)),
            ("ext", rows[:, 1] > 0.011))


def cov_ece(truth, mu, sd, s):
    cov = np.array([np.mean(np.abs(truth - mu) <= z * s * sd) for z in Z])
    return cov, float(np.mean(np.abs(cov - LEVELS)))


def fit_s(truth, mu, sd, band, target=0.900):
    for s in GRID:
        if np.mean(np.abs(truth[band] - mu[band]) <= Z[4] * s * sd[band]) >= target:
            return float(s)
    return float("nan")


def main():
    d = np.load(os.path.join(DB, "pi1_sub_uq_%s.npz" % TAG))
    rows, truth = d["rows"], d["truth"]
    mu, sd = d["mu_post"], d["sd_post"]
    mu_en, sd_en = d["mu_en"], d["sd_en"]
    mu_map = d["mu_map"]
    tsd = float(truth.std())
    calm = rows[:, 1] <= TAU + 1e-9
    inb = rows[:, 1] <= 0.009

    print("== subspace HMC v2 criterion (5): in-domain temperature scaling ==", flush=True)
    print("program (identical to ens5 calibrate_temp.py): smallest s on [1,12]/0.01 with in-domain "
          "(t<=%g) PICP90 >= 0.900; intervals mu +- z_lev * s * sd" % TAU, flush=True)
    print("tag=%s k=%s (reused chains, no new sampling); n_rows=%d; calibration band rows=%d"
          % (TAG, K, rows.shape[0], int(calm.sum())), flush=True)

    out = {}
    rows_out = []
    for name, m_, s_ in (("subspace-ESS(sigma*=0.50)", mu, sd), ("ens5 (reference)", mu_en, sd_en)):
        s_cal = fit_s(truth, m_, s_, calm, 0.900)
        s_in = fit_s(truth, m_, s_, inb, 0.900)
        cin, ein = cov_ece(truth[inb], m_[inb], s_[inb], 1.0)
        ccal, ecal = cov_ece(truth[inb], m_[inb], s_[inb], s_cal)
        ccal_in, ecal_in = cov_ece(truth[inb], m_[inb], s_[inb], s_in)
        print("-- %s: s_cal(t<=%.2f)=%.2f   s_cal(t<=0.009)=%.2f" % (name, TAU, s_cal, s_in), flush=True)
        print("   in-band (t<=0.009): uncal PICP90=%.3f PICP95=%.3f ECE=%.3f | cal@s_cal PICP90=%.3f "
              "PICP95=%.3f ECE=%.3f | cal@s_in PICP90=%.3f ECE=%.3f"
              % (cin[4], cin[5], ein, ccal[4], ccal[5], ecal, ccal_in[4], ecal_in), flush=True)
        for bn, bm in bands(rows):
            y, mm, g = truth[bm], m_[bm], s_[bm]
            cu, eu = cov_ece(y, mm, g, 1.0)
            cc, ec = cov_ece(y, mm, g, s_cal)
            mpi = float(np.mean(2 * Z[5] * g)) / tsd
            print("   %-5s uncal PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn(uncal)=%.4f | cal@s_cal "
                  "PICP90=%.3f PICP95=%.3f ECE=%.3f MPIWn(cal)=%.4f"
                  % (bn, cu[4], cu[5], eu, mpi, cc[4], cc[5], ec, mpi * s_cal), flush=True)
            out["%s_%s" % (name[:3], bn)] = np.array([cu[4], cu[5], eu, mpi, cc[4], cc[5], ec, mpi * s_cal])
        out["%s_s" % name[:3]] = np.array([s_cal, s_in])
        rows_out.append((name, s_cal, s_in, ccal[4], ecal, cin[4], ein))

    # criterion (5) grading on the subspace run, in-band, calibrated with s_cal(t<=tau)
    name, s_cal, s_in, picp90_cal, ece_cal, picp90_un, ece_un = rows_out[0]
    c5 = bool(0.85 <= picp90_cal <= 0.97 and ece_cal <= 0.15)
    print("CRITERION5 s=%.2f  in-band PICP90(uncal)=%.3f -> (cal)=%.3f  ECE(uncal)=%.3f -> (cal)=%.3f  "
          "[need PICP90 in 0.85-0.97 and ECE <= 0.15] -> %s"
          % (s_cal, picp90_un, picp90_cal, ece_un, ece_cal, c5), flush=True)

    # sigma(t) @ x=1 profile, uncalibrated and calibrated, vs ens5
    cx = np.abs(rows[:, 2] - 1.0) < 1e-4
    print("== sigma(t) @ x=1: subspace (uncal, cal@s, ens5) ==", flush=True)
    prof = []
    for a in np.linspace(0, 0.02, 21):
        tm = (np.abs(rows[:, 1] - a) < 1e-6) & cx
        if tm.sum():
            v1 = float(sd[tm].mean()); v2 = float(sd_en[tm].mean())
            prof.append((float(a), v1, v1 * s_cal, v2))
            print("  t=%.3f  sub=%.4f  sub*s=%.4f (x%.2f)  ens5=%.4f  ratio sub/ens5=%.2f"
                  % (a, v1, v1 * s_cal, s_cal, v2, v1 / max(v2, 1e-9)), flush=True)
    np.savez(os.path.join(DB, "pi1_sub_calib_v2.npz"), tprof=np.array(prof, np.float32),
             s_cal=np.array(s_cal), s_in=np.array(s_in), picp90_un=np.array(picp90_un),
             picp90_cal=np.array(picp90_cal), ece_un=np.array(ece_un), ece_cal=np.array(ece_cal),
             crit5=np.array(c5), **out)
    print("SUB-CALIB-V2-DONE tag=%s" % TAG, flush=True)


if __name__ == "__main__":
    main()
