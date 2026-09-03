import pickle
import scipy.io
import jax.numpy as np
from jax import vmap


def make_apply(act):
    def apply(params, inputs):
        for W, b in params[:-1]:
            outputs = np.dot(inputs, W) + b
            inputs = act(outputs)
        W, b = params[-1]
        outputs = np.dot(inputs, W) + b
        return outputs
    return apply


def u_init(x, w):
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1)


def operator(params, f, u, t, x, w):
    fp, bp, tp = params
    I = fa(fp, f)
    B = ba(bp, u) * I
    T = ta(tp, np.stack([t, x], axis=-1))
    return ((1 - t / 0.01) * u_init(x, w) + t / 0.01
            + (t / 0.01) * (x * (2 - x) / 4) * np.sum(B * T))


fa = make_apply(np.tanh)
ba = make_apply(np.tanh)
ta = make_apply(np.tanh)

with open('/home/wutong/Multioperator-sgHMC-run/teacher_model_params.pkl', 'rb') as fh:
    params = pickle.load(fh)
data = scipy.io.loadmat('/home/wutong/Multioperator-sgHMC-run/data_Ex.mat')

cases = [
    ('u_1_test', 'u_1_test', lambda u0: -1.0 * u0),
    ('u_2_test', 'u_2_test', lambda u0: -5.0 * u0 ** 2),
    ('u_3_test', 'u_3_test', lambda u0: u0 * (1.0 - u0)),              # PI_3 original + sign
    ('u_3_test_minus', 'u_3_test', lambda u0: -1.0 * u0 * (1.0 - u0)),  # family-3 teacher-trained sign
]
T2, P, K, L, Ntest = 0.02, 161, 273, 2.0, 50
t = np.linspace(0, T2, K)
x = np.linspace(0, L, P)
TT, XX = np.meshgrid(t, x)
y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
w = np.array(data['w'])
w_test = w[-Ntest:]

op = lambda pp, ff, uu, tt2, xx2, ww: operator(pp, ff, uu, tt2, xx2, ww)
for label, dkey, ffun in cases:
    u = np.array(data[dkey])
    u_test = np.transpose(u[-Ntest:], (0, 2, 1))
    err = np.zeros(Ntest)
    for i in range(Ntest):
        s0 = u_test[i, ::4, 0]
        f = ffun(s0)
        f = np.tile(f, (P * K, 1))
        u0 = s0[None, :]
        u0 = np.tile(u0, (P * K, 1))
        wi = w_test[i, :]
        wi = np.tile(wi, (P * K, 1))
        pred = vmap(op, in_axes=(None, 0, 0, 0, 0, 0))(params, f, u0, y_test[:, 0], y_test[:, 1], wi)
        pred = pred.reshape(P, K)
        err = err.at[i].set(np.linalg.norm(u_test[i] - pred, ord='fro') / np.linalg.norm(u_test[i], ord='fro'))
    print('TRUE-TEACHER-ARCH err2  %-16s = %.10f' % (label, float(np.mean(err))))
print('EVAL-TEACHER-ERR2-DONE')