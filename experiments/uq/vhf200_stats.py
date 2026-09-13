"""vhf200_stats.py — plateau assessment for the extended probe, per PRE-REGISTERED criteria.

Pre-registered rules (user, 2026-09-13):
  PLATEAU (mode 3 -> "stable but off-solution"):
      last 50 proposals: mean dxnorm/step < 0.1  AND  series is zero-mean wandering (NOT monotone).
  INFEASIBLE (mode 3 stays closed):
      xnorm keeps growing monotonically (regardless of whether the rate decays), OR
      non-finite / any halving event occurred.
Reads a local copy of vhf_probe200.npz.
"""
import sys
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else r"E:\Deepseek Harness\test\_phase1\vhf_probe200.npz"
d = np.load(path, allow_pickle=True)
xn = d["xnorm"].astype(float)
dH = d["dH"].astype(float)
acc = d["acc"].astype(bool)
pot = d["pot"].astype(float)
gn = d["gnorm"].astype(float)
ev = list(d["events"])
status = str(d["status"])
n = len(xn)
print("== header ==")
print("n=%d status=%s h_final=%.3e events=%d" % (n, status, float(d["h_final"]), len(ev)))

print("\n== acceptance / energy ==")
print("accepted=%d rate=%.3f" % (int(acc.sum()), acc.mean()))
print("dH mean=%+.4f sd=%.4f min=%+.4f max=%+.4f |dH|>1:%d |dH|>10:%d"
      % (dH.mean(), dH.std(), dH.min(), dH.max(), int((np.abs(dH) > 1).sum()), int((np.abs(dH) > 10).sum())))
q = np.percentile(dH, [5, 25, 50, 75, 95])
print("dH percentiles 5/25/50/75/95: %+.4f %+.4f %+.4f %+.4f %+.4f" % tuple(q))

print("\n== xnorm trajectory ==")
print("min=%.2f max=%.2f first=%.2f last=%.2f  (max/first = x%.2f)" % (xn.min(), xn.max(), xn[0], xn[-1], xn.max() / xn[0]))
dx = np.diff(xn)
print("dxnorm: mean=%.4f sd=%.4f min=%.4f max=%.4f  negative steps=%d/%d"
      % (dx.mean(), dx.std(), dx.min(), dx.max(), int((dx < 0).sum()), len(dx)))
print("segment mean dxnorm/step (10-proposal blocks):")
for i in range(0, n, 10):
    blk = dx[i:min(i + 9, len(dx))]
    if len(blk) == 0:
        break
    print("  props %3d-%3d: %+.4f   (xnorm %.2f -> %.2f)" % (i + 1, i + len(blk), blk.mean(), xn[i], xn[i + len(blk)]))
last20 = dx[-20:]; last50 = dx[-50:]
print("last20 mean dxnorm/step = %+.4f ; last50 mean = %+.4f" % (last20.mean(), last50.mean()))

print("\n== potential / gradient ==")
print("U: first=%.4f last=%.4f min=%.4f max=%.4f  range=%.4f" % (pot[0], pot[-1], pot.min(), pot.max(), pot.max() - pot.min()))
print("|grad|: first=%.3e last=%.3e min=%.3e max=%.3e median=%.3e" % (gn[0], gn[-1], gn.min(), gn.max(), np.median(gn)))
print("sign changes of dxnorm in last 50: %d" % int((np.diff(np.sign(dx[-50:])) != 0).sum()))

print("\n== PRE-REGISTERED VERDICT ==")
plateau_rate = last50.mean() < 0.1
non_monotone = int((dx[-50:] < 0).sum()) >= 5 and int((np.diff(np.sign(dx[-50:])) != 0).sum()) >= 3
monotone_growth = bool((dx > 0).all())
fatal = (len(ev) > 0) or status != "ok"
print("plateau rate criterion  (last50 mean dx < 0.1)      : %s (%+.4f)" % (plateau_rate, last50.mean()))
print("non-monotone wandering criterion (last 50)          : %s (neg steps=%d, sign changes=%d)"
      % (non_monotone, int((dx[-50:] < 0).sum()), int((np.diff(np.sign(dx[-50:])) != 0).sum())))
print("PLATEAU  = %s" % bool(plateau_rate and non_monotone))
print("monotone growth (any rate)                          : %s" % monotone_growth)
print("fatal (non-finite / halving event)                  : %s  events=%s" % (fatal, ev))
print("INFEASIBLE (monotone growth OR fatal) = %s" % bool(monotone_growth or fatal))
