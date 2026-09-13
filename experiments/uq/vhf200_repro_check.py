import numpy as np
p40 = np.load(r"E:\Deepseek Harness\test\_phase1\vhf_probe40.npz", allow_pickle=True)
p200 = np.load(r"E:\Deepseek Harness\test\_phase1\vhf_probe200.npz", allow_pickle=True)
a = p40["xnorm"].astype(float); b = p200["xnorm"].astype(float)[:len(a)]
c = p40["dH"].astype(float); d = p200["dH"].astype(float)[:len(c)]
print("n overlap =", len(a))
print("xnorm max |diff| = %.3e   identical=%s" % (np.abs(a - b).max(), np.allclose(a, b)))
print("dH    max |diff| = %.3e   identical=%s" % (np.abs(c - d).max(), np.allclose(c, d)))
print("probe40 last xnorm = %.2f ; probe200 prop39 xnorm = %.2f" % (a[-1], b[-1]))
print("acc identical =", bool((p40["acc"].astype(bool) == p200["acc"].astype(bool)[:len(a)]).all()))
