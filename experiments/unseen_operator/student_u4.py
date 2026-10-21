#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Family-4 student distillation on data_Ex_u.mat (continues the unseen-operator
study; touches no existing pipeline code).

Question: the teacher (trained on families 1-3) reaches only 4.72% in-domain
accuracy on the UNSEEN operator g4(u)=-(u-0.5)(u-1) via its g4 input pathway.
Is that accurate enough to serve as a KD reference when distilling a family-4
student?

Arms (both follow the teacher-student pipeline: KMeans(100->50) compression of
teacher_u as student init, frozen teacher feature gate, tail-none student,
45,500 trainable params):
  --kd 1 : L = 10*L_data + 10*L_KD + 1*L_phys   (KD labels = teacher_u via g4)
  --kd 0 : L = 10*L_data              + 1*L_phys

Data: family-4 first 300 samples cropped to the 18x41 subgrid on [0,0.01]
(L_data, exact solver labels); 250 random-w KD set on [0,0.01] (PRNGKey 42);
100k physics collocation points on [0,0.02] (PRNGKey 0), residual target
sin(x). PDE: u_t - u_xx - g4(u) = sin(x). Eval: last 50 samples, native
273x161 grid, in/out split at t=0.01; plus KMeans zero-shot.

Usage: python experiments/unseen_operator/student_u4.py --kd 1 --lr 1e-3 \
          --seed 0 --gpu 0 [--niter 5000]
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
from sklearn.cluster import KMeans
from tqdm import trange

for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree
from torch.utils import data as torch_data

TAU = 0.01
T_STUD = 0.02
L_DOMAIN = 2.0
M_SENSORS = 41
K_TRAIN, P_TRAIN = 18, 41
N_TRAIN, N_TEST = 300, 50
N_KD = 250
P_RES = 100000
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PKL = os.path.join(OUT_DIR, 'teacher_u_params.pkl')

STUDENT_BRANCH_LAYERS = [M_SENSORS, 50, 50, 50, 50, 50, 100, 100]
STUDENT_TRUNK_LAYERS = [2, 50, 50, 50, 50, 50, 50, 100]


def g4(u):
    return -(u - 0.5) * (u - 1.0)


def u_init(x, w):
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def u0_calculator(w, m, L):
    x = np.linspace(0, L, m)
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def MLP(layers, activation=np.tanh, tail_activation=False):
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
        outputs = np.dot(inputs, W) + b
        if tail_activation:
            outputs = activation(outputs)
        return outputs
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
    def __init__(self, m=M_SENSORS, width=100):
        self.feature_init, self.feature_apply = MLP([m] + [width] * 7)
        self.branch_init, self.branch_apply = MLP([m] + [width] * 7)
        self.trunk_init, self.trunk_apply = MLP([2] + [width] * 7)
        params = (self.feature_init(random.PRNGKey(1234)),
                  self.branch_init(random.PRNGKey(1243)),
                  self.trunk_init(random.PRNGKey(2134)))
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(1e-3)
        self.opt_state = self.opt_init(params)

    def operator_net(self, params, f, u, t, x, w):
        feature_params, branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        I = self.feature_apply(feature_params, f)
        B = self.branch_apply(branch_params, u) * I
        T = self.trunk_apply(trunk_params, y)
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * np.sum(B * T)


def compress_layer(params, layer_idx, n_clusters):
    w, b = params[layer_idx]
    w_np = onp.array(w)
    b_np = onp.array(b)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(w_np.T)
    new_w = onp.zeros((w_np.shape[0], n_clusters))
    new_b = onp.zeros(n_clusters)
    for c in range(n_clusters):
        mask = (labels == c)
        new_w[:, c] = onp.mean(w_np[:, mask], axis=1)
        new_b[c] = onp.mean(b_np[mask])
    new_params = list(params)
    new_params[layer_idx] = (np.array(new_w), np.array(new_b))
    if layer_idx + 1 < len(params):
        w_next, b_next = params[layer_idx + 1]
        w_next_np = onp.array(w_next)
        new_w_next = onp.zeros((n_clusters, w_next_np.shape[1]))
        for c in range(n_clusters):
            mask = (labels == c)
            new_w_next[c, :] = onp.sum(w_next_np[mask, :], axis=0)
        new_params[layer_idx + 1] = (np.array(new_w_next), b_next)
    return new_params


def kmeans_prune(params, n_clusters):
    branch_params, trunk_params = params
    for i in range(len(STUDENT_BRANCH_LAYERS) - 3):
        branch_params = compress_layer(branch_params, i, n_clusters)
    for i in range(len(STUDENT_TRUNK_LAYERS) - 2):
        trunk_params = compress_layer(trunk_params, i, n_clusters)
    return list(branch_params), list(trunk_params)


class StudentModel:
    def __init__(self, teacher, w_data=10., w_kd=0., w_res=1., lr=1e-3):
        self.w_data, self.w_kd, self.w_res = float(w_data), float(w_kd), float(w_res)
        self.teacher = teacher
        self.branch_init, self.branch_apply = MLP(STUDENT_BRANCH_LAYERS)
        self.trunk_init, self.trunk_apply = MLP(STUDENT_TRUNK_LAYERS)
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(lr, decay_steps=2000, decay_rate=0.9))
        self.itercount = itertools.count(start=0)
        self.loss_log = {'data': [], 'kd': [], 'res': []}

    def build_from_teacher(self, teacher_params, seed, n_clusters=50):
        _, t_branch, t_trunk = teacher_params
        branch_params, trunk_params = kmeans_prune((t_branch, t_trunk), n_clusters)
        self.fixed_params = teacher_params[0]
        self.opt_state = self.opt_init((branch_params, trunk_params))

    def n_trainable(self):
        return int(ravel_pytree(self.get_params(self.opt_state))[0].shape[0])

    def operator_net(self, params, f, u, t, x, w):
        branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        I = self.teacher.feature_apply(self.fixed_params, f)
        G = np.sum(I * self.branch_apply(branch_params, u) * self.trunk_apply(trunk_params, y))
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * G

    def residual_net(self, params, f, u, t, x, w):
        s = self.operator_net(params, f, u, t, x, w)
        s_t = grad(self.operator_net, argnums=3)(params, f, u, t, x, w)
        s_xx = grad(grad(self.operator_net, argnums=4), argnums=4)(params, f, u, t, x, w)
        return s_t - s_xx - g4(s)          # target: sin(x)

    def _rmse(self, pred, target):
        return np.sqrt(np.mean((target.flatten() - pred.flatten()) ** 2))

    def loss_data(self, params, batch):
        inputs, outputs = batch
        f, u, y, w = inputs
        pred = vmap(self.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(params, f, u, y[:, 0], y[:, 1], w)
        return self._rmse(pred, outputs)

    def loss_res(self, params, batch):
        inputs, outputs = batch
        f, u, y, w = inputs
        pred = vmap(self.residual_net, (None, 0, 0, 0, 0, 0))(params, f, u, y[:, 0], y[:, 1], w)
        return self._rmse(pred, outputs)

    def loss_total(self, params, batches):
        loss = 0.0
        if self.w_data > 0:
            loss = loss + self.w_data * self.loss_data(params, batches['data'])
        if self.w_kd > 0:
            loss = loss + self.w_kd * self.loss_data(params, batches['kd'])
        if self.w_res > 0:
            loss = loss + self.w_res * self.loss_res(params, batches['res'])
        return loss

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, batches):
        params = self.get_params(opt_state)
        g = grad(self.loss_total)(params, batches)
        return self.opt_update(i, g, opt_state)

    def train(self, datasets, nIter):
        iters = {k: iter(v) for k, v in datasets.items()}
        t0 = time.time()
        for it in trange(nIter):
            batches = {k: next(iters[k]) for k in datasets}
            self.opt_state = self.step(next(self.itercount), self.opt_state, batches)
            if it % 100 == 0:
                params = self.get_params(self.opt_state)
                if self.w_data > 0:
                    self.loss_log['data'].append(float(self.loss_data(params, batches['data'])))
                if self.w_kd > 0:
                    self.loss_log['kd'].append(float(self.loss_data(params, batches['kd'])))
                if self.w_res > 0:
                    self.loss_log['res'].append(float(self.loss_res(params, batches['res'])))
        return time.time() - t0


def build_labeled_rows(u4_train, w_train):
    """family-4 first 300 samples, cropped 18x41 on [0,0.01]."""
    t18 = onp.linspace(0, TAU, K_TRAIN)
    x41 = onp.linspace(0, L_DOMAIN, P_TRAIN)
    TT, XX = onp.meshgrid(t18, x41)
    y_grid = onp.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    u0 = u4_train[:, 0, ::4]
    s_crop = u4_train[:, 8 * onp.arange(K_TRAIN)][:, :, ::4]
    n_rows = N_TRAIN * K_TRAIN * P_TRAIN
    f = onp.tile(g4(u0)[:, None, :], (1, K_TRAIN, P_TRAIN)).reshape(n_rows, M_SENSORS)
    u = onp.tile(u0[:, None, :], (1, K_TRAIN, P_TRAIN)).reshape(n_rows, M_SENSORS)
    s = s_crop.transpose(0, 2, 1).reshape(n_rows)
    y = onp.tile(y_grid[None, :, :], (N_TRAIN, 1, 1)).reshape(n_rows, 2)
    w = onp.tile(w_train[:, None, :], (1, K_TRAIN * P_TRAIN, 1)).reshape(n_rows, 4)
    return (np.array(f), np.array(u), np.array(y), np.array(s)[:, None], np.array(w))


def build_kd_rows(teacher, t_params):
    keys = random.split(random.PRNGKey(42), N_KD)
    t18 = onp.linspace(0, TAU, K_TRAIN)
    x41 = onp.linspace(0, L_DOMAIN, P_TRAIN)
    TT, XX = onp.meshgrid(t18, x41)
    y_grid = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])

    def one(key):
        w = 2 * random.uniform(key, (4,)) - 1
        u0 = u_init(x41, w)
        f = g4(u0)
        f_t = np.tile(f, (P_TRAIN * K_TRAIN, 1))
        u_t = np.tile(u0, (P_TRAIN * K_TRAIN, 1))
        w_t = np.tile(w, (P_TRAIN * K_TRAIN, 1))
        s = vmap(teacher.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(
            t_params, f_t, u_t, y_grid[:, 0], y_grid[:, 1], w_t)
        return f_t, u_t, y_grid, s, w_t

    out = vmap(one)(keys)
    n_rows = N_KD * K_TRAIN * P_TRAIN
    return tuple(np.array(a).reshape(n_rows, -1) for a in out)


def build_res_rows():
    subkeys = random.split(random.PRNGKey(0), 3)
    t_res = T_STUD * random.uniform(subkeys[0], (P_RES, 1))
    x_res = L_DOMAIN * random.uniform(subkeys[1], (P_RES, 1))
    w = 2 * random.uniform(subkeys[2], (P_RES, 4)) - 1
    u0 = vmap(u0_calculator, in_axes=(0, None, None))(w, M_SENSORS, L_DOMAIN)
    f = g4(u0)
    y = np.hstack([t_res, x_res])
    s = np.sin(x_res)
    return f, u0, y, s, w


def evaluate(model_or_teacher, params, u_test, w_test):
    K, P = u_test.shape[1], u_test.shape[2]
    t = np.linspace(0, T_STUD, K)
    x = np.linspace(0, L_DOMAIN, P)
    TT, XX = np.meshgrid(t, x)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    n = u_test.shape[0]
    e_full = onp.zeros(n); e_in = onp.zeros(n); e_out = onp.zeros(n)
    for i in range(n):
        u0 = u_test[i, 0, ::4]
        f = g4(u0)
        f_t = np.array(onp.tile(onp.asarray(f), (P * K, 1)))
        u_t = np.array(onp.tile(onp.asarray(u0)[None, :], (P * K, 1)))
        w_t = np.array(onp.tile(onp.asarray(w_test[i]), (P * K, 1)))
        pred = vmap(model_or_teacher.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(
            params, f_t, u_t, y_test[:, 0], y_test[:, 1], w_t).reshape(P, K)
        ut = onp.asarray(u_test[i]).T
        e_full[i] = onp.linalg.norm(ut - pred) / onp.linalg.norm(ut)
        e_in[i] = onp.linalg.norm(ut[:, :137] - pred[:, :137]) / onp.linalg.norm(ut[:, :137])
        e_out[i] = onp.linalg.norm(ut[:, 137:] - pred[:, 137:]) / onp.linalg.norm(ut[:, 137:])
    return dict(full=float(e_full.mean()), in_domain=float(e_in.mean()), extrapolation=float(e_out.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kd', type=int, choices=[0, 1], required=True)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--niter', type=int, default=5000)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--tag', type=str, default='')
    args = ap.parse_args()
    print(f"devices: {jax.devices()}  kd={args.kd} lr={args.lr} seed={args.seed}", flush=True)

    teacher = TeacherModel()
    with open(PKL, 'rb') as fh:
        t_params = pickle.load(fh)

    mat = scipy.io.loadmat('data_Ex_u.mat')
    u4 = onp.asarray(mat['u_4_test'])
    w_all = onp.asarray(mat['w'])

    f_d, u_d, y_d, s_d, w_d = build_labeled_rows(u4[:N_TRAIN], w_all[:N_TRAIN])
    datasets = {'data': DataGenerator(f_d, u_d, y_d, s_d, w_d, 20000,
                                      random.PRNGKey(6666 + args.seed))}
    if args.kd:
        f_k, u_k, y_k, s_k, w_k = build_kd_rows(teacher, t_params)
        datasets['kd'] = DataGenerator(f_k, u_k, y_k, s_k, w_k, 20000,
                                       random.PRNGKey(6666 + args.seed))
    f_r, u_r, y_r, s_r, w_r = build_res_rows()
    datasets['res'] = DataGenerator(f_r, u_r, y_r, s_r, w_r, 20000,
                                    random.PRNGKey(6666 + args.seed))

    student = StudentModel(teacher, w_data=10., w_kd=(10. if args.kd else 0.), w_res=1., lr=args.lr)
    student.build_from_teacher(t_params, args.seed)
    print(f"student trainable params = {student.n_trainable()}", flush=True)

    u_test, w_test = u4[-N_TEST:], w_all[-N_TEST:]
    zero_shot = evaluate(student, student.get_params(student.opt_state), u_test, w_test)
    print(f"zero-shot (KMeans only): {zero_shot}", flush=True)

    secs = student.train(datasets, args.niter)
    final = evaluate(student, student.get_params(student.opt_state), u_test, w_test)
    print(f"student kd={args.kd}: {final}  ({secs:.0f}s)", flush=True)

    tag = args.tag or f"u4_kd{args.kd}_lr{args.lr:g}_seed{args.seed}"
    with open(os.path.join(OUT_DIR, f'student_{tag}.json'), 'w') as fh:
        json.dump(dict(kd=args.kd, lr=args.lr, seed=args.seed, niter=args.niter,
                       n_trainable=student.n_trainable(), train_seconds=secs,
                       zero_shot=zero_shot, student=final,
                       loss_log={k: v for k, v in student.loss_log.items() if v}), fh, indent=2)
    print(f"saved -> student_{tag}.json", flush=True)


if __name__ == '__main__':
    main()
