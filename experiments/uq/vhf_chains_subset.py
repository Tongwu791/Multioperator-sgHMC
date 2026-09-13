"""vhf_chains_subset.py — build a small archival subset of the vhf chains.

Keeps full per-proposal diagnostics (dH, xnorm) and at most 32 evenly spaced
samples per chain, so the failure record fits the repo without the 32MB blobs.
"""
import numpy as np, os

CAP = 32
out = {}
for c in range(4):
    f = "pi1_vhf_chain%d.npz" % c
    d = np.load(f, allow_pickle=True)
    s = d["samples"]
    n = s.shape[0]
    idx = np.unique(np.linspace(0, n - 1, min(CAP, n)).astype(int)) if n > 0 else np.array([], int)
    out["c%d_samples" % c] = np.asarray(s[idx], np.float32)
    out["c%d_idx" % c] = idx.astype(np.int32)
    out["c%d_acc" % c] = np.asarray(d["acc"], np.float64)
    out["c%d_dH" % c] = np.asarray(d["dH"], np.float32)
    out["c%d_xnorm" % c] = np.asarray(d["xnorm"], np.float32)
    out["c%d_status" % c] = np.asarray(str(d["status"]))
    out["c%d_h" % c] = np.asarray(float(d["h"]), np.float64)
    out["c%d_n_prop" % c] = np.asarray(int(n), np.int32)
    print(c, "n=%d kept=%d dH_len=%d status=%s" % (n, len(idx), len(d["dH"]), str(d["status"])), flush=True)

np.savez_compressed("vhf_chains_subset.npz", **out)
print("saved vhf_chains_subset.npz %.2f MB" % (os.path.getsize("vhf_chains_subset.npz") / 1e6), flush=True)
