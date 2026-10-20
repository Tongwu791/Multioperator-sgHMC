#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Unseen-operator generalization test on data_Ex_u.mat (NEW experiment, touches
no existing pipeline code).

Setting (user spec, 2026-10):
- data_Ex_u.mat: 4 operators x 350 samples on the native (273,161) grid
  covering [0,0.02]x[0,2]; shared w in [-1,1]^4; parametric IC
  u(x,0)=sum w_k sin(k pi x)+1 (verified to 5e-15); BCs u(0,t)=u(2,t)=1.
- All four PDEs share the spatial source f(x)=sin(x); reactions unchanged:
    g1(u) = -u          g2(u) = -5u^2
    g3(u) = -u(1-u)     g4(u) = -(u-0.5)(u-1)   <-- UNSEEN in training
- Train a teacher on families 1-3 ONLY (first 300 samples, cropped to the
  18x41 subgrid covering [0,0.01] -- exact subgrid: t idx 8k, x idx 4k).
- Test the teacher zero-shot on family 4 (last 50 samples, full [0,0.02]
  grid). Family-4 data NEVER enters training.

Usage (server, repo root, env myjax):
  python experiments/unseen_operator/teacher_u.py --mode train --gpu 0
  python experiments/unseen_operator/teacher_u.py --mode eval   --gpu 0
"""
import argparse
import itertools
import json
import os
import pickle
import sys
import time
from functools import partial

import numpy as onp
import scipy.io
from tqdm import trange

# --gpu must reach CUDA before jax import
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from torch.utils import data as torch_data

TAU = 0.01
T_STUD = 0.02
L_DOMAIN = 2.0
M_SENSORS = 41
K_TRAIN, P_TRAIN = 18, 41
N_TRAIN, N_TEST = 300, 50
T_IDX = onp.arange(K_TRAIN) * 8     # exact subgrid: t = k/1700
X_IDX = onp.arange(P_TRAIN) * 4     # exact subgrid: x = k/20
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PKL = os.path.join(OUT_DIR, 'teacher_u_params.pkl')


def g_reaction(family, u):
    if family == 1:
        return -1.0 * u
    if family == 2:
        return -5.0 * u ** 2
    if family == 3:
        return -u * (1.0 - u)
    if family == 4:
        return -(u - 0.5) * (u - 1.0)
    raise ValueError(family)


def u_init(x, w):
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def MLP(layers, activation=np.tanh):
    """Identical to teacher_model.ipynb (no tail activation)."""
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            glorot_stddev = 1. / np.sqrt((d_in + d_out) / 2.)
            W = glorot_stddev * random.normal(key, (d_in, d_out))
            b = np.zeros(d_out)
            return W, b
        key, *keys = random.split(rng_key, len(layers))
        return list(map(init_layer, keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:
            outputs = np.dot(inputs, W) + b
            inputs = activation(outputs)
        W, b = params[-1]
        return np.dot(inputs, W) + b
    return init, apply


class DataGenerator(torch_data.Dataset):
    def __init__(self, f, u, y, s, w, batch_size=64, rng_key=random.PRNGKey(6666)):
        self.f, self.u, self.y, self.s, self.w = f, u, y, s, w
        self.N = u.shape[0]
        self.batch_size = batch_size
        self.key = rng_key

    def __getitem__(self, index):
        self.key, subkey = random.split(self.key)
        return self.__data_generation(subkey)

    @partial(jit, static_argnums=(0,))
    def __data_generation(self, key):
        idx = random.choice(key, self.N, (self.batch_size,), replace=False)
        return (self.f[idx, :], self.u[idx, :], self.y[idx, :], self.w[idx, :]), self.s[idx, :]


class TeacherModel:
    """Verbatim architecture/ansatz of teacher_model.ipynb."""

    def __init__(self, m=M_SENSORS, width=100):
        self.feature_init, self.feature_apply = MLP([m] + [width] * 7)
        self.branch_init, self.branch_apply = MLP([m] + [width] * 7)
        self.trunk_init, self.trunk_apply = MLP([2] + [width] * 7)
        params = (self.feature_init(random.PRNGKey(1234)),
                  self.branch_init(random.PRNGKey(1243)),
                  self.trunk_init(random.PRNGKey(2134)))
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(1e-3, decay_steps=2000, decay_rate=0.9))
        self.opt_state = self.opt_init(params)
        self.itercount = itertools.count()
        self.loss_log = []

    def operator_net(self, params, f, u, t, x, w):
        feature_params, branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        I = self.feature_apply(feature_params, f)
        B = self.branch_apply(branch_params, u) * I
        T = self.trunk_apply(trunk_params, y)
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * np.sum(B * T)

    def loss(self, params, batch):
        inputs, outputs = batch
        f, u, y, w = inputs
        pred = vmap(self.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(params, f, u, y[:, 0], y[:, 1], w)
        return np.sqrt(np.mean((outputs.flatten() - pred.flatten()) ** 2))

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, batch):
        params = self.get_params(opt_state)
        return self.opt_update(i, grad(self.loss)(params, batch), opt_state)

    def train(self, dataset, nIter):
        it = iter(dataset)
        t0 = time.time()
        for it_num in trange(nIter):
            batch = next(it)
            self.opt_state = self.step(next(self.itercount), self.opt_state, batch)
            if it_num % 100 == 0:
                v = self.loss(self.get_params(self.opt_state), batch)
                self.loss_log.append(float(v))
        return time.time() - t0


def build_training_data(mat):
    """Families 1-3, first 300 samples, cropped to the 18x41 subgrid on [0,0.01]."""
    t18 = onp.linspace(0, TAU, K_TRAIN)
    x41 = onp.linspace(0, L_DOMAIN, P_TRAIN)
    assert onp.allclose(t18, 0.02 * T_IDX / 272) and onp.allclose(x41, 2.0 * X_IDX / 160)
    TT, XX = onp.meshgrid(t18, x41)             # (41,18)
    y_grid = onp.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    fs, us, ss, ys, ws = [], [], [], [], []
    for fam in (1, 2, 3):
        u_full = onp.asarray(mat[f'u_{fam}_test'])[:N_TRAIN]          # (300,273,161)
        w = onp.asarray(mat['w'])[:N_TRAIN]                           # (300,4)
        u0 = u_full[:, 0, ::4]                                        # (300,41) == t=0 sensors
        s_crop = u_full[:, 8 * onp.arange(K_TRAIN)][:, :, ::4]        # (300,18,41)
        n_rows = N_TRAIN * K_TRAIN * P_TRAIN
        fs.append(onp.tile(g_reaction(fam, u0)[:, None, :], (1, K_TRAIN, P_TRAIN)).reshape(n_rows, M_SENSORS))
        us.append(onp.tile(u0[:, None, :], (1, K_TRAIN, P_TRAIN)).reshape(n_rows, M_SENSORS))
        ss.append(s_crop.transpose(0, 2, 1).reshape(n_rows))          # (x,t) order matches y_grid
        ys.append(onp.tile(y_grid[None, :, :], (N_TRAIN, 1, 1)).reshape(n_rows, 2))
        ws.append(onp.tile(w[:, None, :], (1, K_TRAIN * P_TRAIN, 1)).reshape(n_rows, 4))
    return (np.array(onp.concatenate(fs)), np.array(onp.concatenate(us)),
            np.array(onp.concatenate(ys)), np.array(onp.concatenate(ss))[:, None],
            np.array(onp.concatenate(ws)))


def evaluate(model, params, u_test, w_test, fam_input, k_split=136):
    """Relative Frobenius on the native (273,161) grid; split at t<=0.01 (row 136)."""
    K, P = u_test.shape[1], u_test.shape[2]
    t = np.linspace(0, T_STUD, K)
    x = np.linspace(0, L_DOMAIN, P)
    TT, XX = np.meshgrid(t, x)                     # (161,273) via 'xy' -> shape (P,K)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    n = u_test.shape[0]
    e_full = onp.zeros(n); e_in = onp.zeros(n); e_out = onp.zeros(n)
    for i in range(n):
        u0 = u_test[i, 0, ::4]
        f = g_reaction(fam_input, u0)
        f = onp.tile(onp.asarray(f), (P * K, 1))
        u0t = onp.tile(onp.asarray(u0)[None, :], (P * K, 1))
        wt = onp.tile(onp.asarray(w_test[i]), (P * K, 1))
        pred = vmap(model.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(
            params, f, u0t, y_test[:, 0], y_test[:, 1], wt).reshape(P, K)
        ut = onp.asarray(u_test[i]).T                               # (161,273) = (x,t)
        e_full[i] = onp.linalg.norm(ut - pred) / onp.linalg.norm(ut)
        e_in[i] = onp.linalg.norm(ut[:, :k_split + 1] - pred[:, :k_split + 1]) / onp.linalg.norm(ut[:, :k_split + 1])
        e_out[i] = onp.linalg.norm(ut[:, k_split + 1:] - pred[:, k_split + 1:]) / onp.linalg.norm(ut[:, k_split + 1:])
    return dict(full=float(e_full.mean()), in_domain=float(e_in.mean()), extrapolation=float(e_out.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['train', 'eval'], required=True)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--steps', type=int, default=50000)
    args = ap.parse_args()
    print(f"devices: {jax.devices()}  mode={args.mode}", flush=True)

    mat = scipy.io.loadmat('data_Ex_u.mat')

    if args.mode == 'train':
        f, u, y, s, w = build_training_data(mat)
        print(f"train rows: {u.shape[0]} (families 1-3 x {N_TRAIN} samples x 18x41)", flush=True)
        ds = DataGenerator(f, u, y, s, w, batch_size=20000, rng_key=random.PRNGKey(6666))
        model = TeacherModel()
        secs = model.train(ds, args.steps)
        with open(PKL, 'wb') as fh:
            pickle.dump(model.get_params(model.opt_state), fh)
        onp.save(os.path.join(OUT_DIR, 'teacher_u_loss.npy'), onp.array(model.loss_log))
        print(f"final train RMSE: {model.loss_log[-1]:.6f}  ({secs:.0f}s, {args.steps} steps)", flush=True)
        print(f"saved -> {PKL}", flush=True)
        return

    with open(PKL, 'rb') as fh:
        params = pickle.load(fh)
    model = TeacherModel()
    w_all = onp.asarray(mat['w'])

    results = {}
    for fam in (1, 2, 3):   # seen operators, unseen w (last 50)
        u_test = onp.asarray(mat[f'u_{fam}_test'])[-N_TEST:]
        results[f'fam{fam}_proper'] = evaluate(model, params, u_test, w_all[-N_TEST:], fam)
        print(f"family {fam} (seen op, f{fam} input): {results[f'fam{fam}_proper']}", flush=True)

    u4 = onp.asarray(mat['u_4_test'])[-N_TEST:]
    results['fam4_g4'] = evaluate(model, params, u4, w_all[-N_TEST:], 4)
    print(f"family 4 with g4 input (UNSEEN op): {results['fam4_g4']}", flush=True)
    for fam_in in (1, 2, 3):   # diagnostics: nearest learned pathway?
        results[f'fam4_via_g{fam_in}'] = evaluate(model, params, u4, w_all[-N_TEST:], fam_in)
        print(f"family 4 data with g{fam_in} input: {results[f'fam4_via_g{fam_in}']}", flush=True)

    with open(os.path.join(OUT_DIR, 'unseen_operator_results.json'), 'w') as fh:
        json.dump(dict(results=results, steps_note='teacher 50k steps, families 1-3, '
                        'first 300 samples, 18x41 crop on [0,0.01]; test = last 50, full grid'), fh, indent=2)
    print("saved -> unseen_operator_results.json", flush=True)


if __name__ == '__main__':
    main()
