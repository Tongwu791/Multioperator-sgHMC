"""sgld_subset.py — archival subset of the 228 MB SGLD chain (GitHub-friendly).

Keeps: every K-th sample (evenly spaced) so that the saved subset <= ~6 MB, ALL diagnostic arrays
(xnorm, gnorm, eps, bhat_med, dtheta per step), the preconditioner, the guard counters and the
status. The full chain stays on the server (path recorded in the notes).
"""
import os
import numpy as np

DB = "/home/wutong/Multioperator-sgHMC-run/student_unified"
os.chdir(DB)
d = np.load("pi1_sgld_chain.npz", allow_pickle=True)
S = np.asarray(d["samples"], np.float32)
n, dim = S.shape
# even spacing; target <= 120 samples (120 x 45500 x 4 B ~ 21.8 MB raw, npz-compressed ~ 6 MB)
K = max(1, n // 120)
idx = np.arange(0, n, K)
Sub = np.ascontiguousarray(S[idx])
out = dict(samples=Sub, sample_idx=idx.astype(np.int32), n_samples_full=np.array(n, np.int32),
           dim=np.array(dim, np.int32), xnorm=np.asarray(d["xnorm"], np.float32),
           gnorm=np.asarray(d["gnorm"], np.float32), eps=np.asarray(d["eps"], np.float32),
           bhat_med=np.asarray(d["bhat_med"], np.float32), dtheta=np.asarray(d["dtheta"], np.float32),
           m_inv=np.asarray(d["m_inv"], np.float32), status=np.asarray(str(d["status"])),
           nsteps=np.asarray(d["nsteps"]), thin=np.asarray(d["thin"]), burn=np.asarray(d["burn"]),
           eps0=np.asarray(d["eps0"]), eps1=np.asarray(d["eps1"]), gclip=np.asarray(d["gclip"]),
           dcap=np.asarray(d["dcap"]), nclip=np.asarray(d["nclip"]), ncap=np.asarray(d["ncap"]))
np.savez_compressed("pi1_sgld_chain_subset.npz", **out)
print("subset: %d/%d samples, kept=%d, file=%.2f MB"
      % (len(idx), n, Sub.shape[0], os.path.getsize("pi1_sgld_chain_subset.npz") / 1e6), flush=True)
