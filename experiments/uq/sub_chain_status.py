import os
import numpy as np
DB = "/home/wutong/Multioperator-sgHMC-run/student_unified"
print("%-22s %-6s %-7s %-10s %-8s %-12s %-6s" % ("chain file", "nprop", "samples", "status", "evals", "|z|max", "mtime"))
for tag in ("ess_k10_s1", "ess_k10_s05", "ess_k25_s05"):
    for c in range(4):
        f = os.path.join(DB, "pi1_sub_%s_c%d.npz" % (tag, c))
        if not os.path.exists(f):
            print("%-22s MISSING" % ("%s_c%d" % (tag, c)))
            continue
        d = np.load(f, allow_pickle=True)
        zs = np.asarray(d["zs"])
        ev = float(np.asarray(d["evals"]).mean()) if "evals" in d else float("nan")
        zmax = float(np.linalg.norm(zs, axis=1).max()) if zs.size else float("nan")
        import time
        mt = time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(f)))
        print("%-22s %-6d %-7d %-10s %-8.2f %-12.2f %-6s"
              % ("%s_c%d" % (tag, c), int(d["nprop"]), zs.shape[0], str(d["status"]), ev, zmax, mt))
for f in ("pi1_sub_uq_ess_k10_s05.npz", "pi1_sub_uq_ess_k25_s05.npz", "pi1_sub_calib_v2.npz", "pi1_sub_uq_ess_k10_s1.npz"):
    p = os.path.join(DB, f)
    print("%-30s %s" % (f, "OK %.1f KB" % (os.path.getsize(p) / 1e3) if os.path.exists(p) else "MISSING"))
