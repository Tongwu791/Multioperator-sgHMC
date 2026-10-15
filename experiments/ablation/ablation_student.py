#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Multi-operator DeepONet teacher-student distillation: ablation experiments.

Five ablation arms per equation family m in {1,2,3}:

  arm 1  random-init  + data          (STANDARD DeepONet: branch(u0)+trunk(t,x), no feature net,
                                       zero teacher knowledge; labels on t in [0, T_teacher])
  arm 2  random-init  + data + physics (standard DeepONet; data [0,T_teacher], physics [0,T_stud])
  arm 3  cluster-init + data + physics          (no KD; compressed student arch)
  arm 4  cluster-init + data + KD               (no physics)
  arm 5  cluster-init + data + physics + KD     (full)

Arms 1/2 are the "standard practice" baselines: a plain PI-DeepONet of the same
trainable size (branch 27,500 + trunk 18,000 = 45,500 params) trained from
scratch on the single-operator problem -- no frozen teacher feature net, since
within one family the reaction term f_m(u0) is a deterministic functional of
u0 and the feature gate carries no information a single-operator branch cannot
learn. Arms 3-5 keep the shipped architecture (frozen teacher feature gate +
KMeans-compressed branch/trunk), so A2 -> A3 measures the full value of
teacher transfer (initialization + feature pathway) under equal physics.

Ground-truth PDEs (x in [0,2], u(x,0) = u_init(x;w), u(0,t)=u(2,t)=1, hard-constraint ansatz):
  m=1: u_t - u_xx - f_1(u) = e^x    f_1(u) = -u
  m=2: u_t - u_xx - f_2(u) = x^2    f_2(u) = -5u^2
  m=3: u_t - u_xx - f_3(u) = sin(x) f_3(u) = -u(1-u)   (signfix convention, cf. experiments/README.md)

Time domains (match the notebooks): T_teacher = 0.01 (teacher data / KD supervision),
T_stud = 0.02 (physics collocation and evaluation). Arms 3-5 share the frozen teacher
feature net; arms 1/2 are standard single-operator DeepONets.

Baseline v2 defaults (2026-10): every student is tail-none (the KMeans-compressed
initialization is applied faithfully -- no tail-tanh wrapper) and every arm trains
with lr 1e-3. Legacy behavior: --student-tail tanh.

Run on the server inside the repo root (next to diffusion.mat, data_Ex.mat,
teacher_model_params.pkl), environment myjax, e.g.:

  python experiments/ablation/ablation_student.py --family 1 --arm 5 --seed 0 --gpu 0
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

# --gpu must reach CUDA before jax is imported
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree
from torch.utils import data as torch_data


# --------------------------------------------------------------------------
# family definitions (f = reaction term fed to the feature net, g = manufactured
# source term of the PDE, res = residual expression whose target is g(x))
# --------------------------------------------------------------------------
def f_reaction(family, u0):
    if family == 1:
        return -1.0 * u0
    if family == 2:
        return -5.0 * u0 ** 2
    if family == 3:
        return -u0 * (1.0 - u0)
    raise ValueError(family)


def g_source(family, x):
    if family == 1:
        return np.exp(x)
    if family == 2:
        return x ** 2
    if family == 3:
        return np.sin(x)
    raise ValueError(family)


def residual_expr(family, s, s_t, s_xx):
    if family == 1:
        return s_t - s_xx - s
    if family == 2:
        return s_t - s_xx - 5.0 * s ** 2
    if family == 3:
        return s_t - s_xx + s * (1.0 - s)
    raise ValueError(family)


def u_init(x, w):
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


TAU = 0.01          # hard-coded in the ansatz of the notebooks (= T_teacher)
T_TEACHER = 0.01    # teacher data / KD supervision horizon
T_STUD = 0.02       # physics + evaluation horizon
L_DOMAIN = 2.0
M_SENSORS = 41


# --------------------------------------------------------------------------
# network blocks (verbatim from the notebooks, plus a tail_activation switch)
# --------------------------------------------------------------------------
def MLP(layers, activation=np.tanh, tail_activation=True):
    """Vanilla MLP. The student notebooks apply the activation on the last
    layer as well (tail_activation=True); teacher_model.ipynb does not."""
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
    """Batch sampler, identical to the notebooks."""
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
        inputs = (self.f[idx, :], self.u[idx, :], self.y[idx, :], self.w[idx, :])
        return inputs, self.s[idx, :]


# --------------------------------------------------------------------------
# teacher (true architecture of teacher_model.ipynb: no tail activation)
# --------------------------------------------------------------------------
class TeacherModel:
    def __init__(self, m=M_SENSORS, width=100, tail_activation=False):
        self.feature_init, self.feature_apply = MLP([m] + [width] * 7, np.tanh, tail_activation)
        self.branch_init, self.branch_apply = MLP([m] + [width] * 7, np.tanh, tail_activation)
        self.trunk_init, self.trunk_apply = MLP([2] + [width] * 7, np.tanh, tail_activation)
        params = (self.feature_init(random.PRNGKey(1234)),
                  self.branch_init(random.PRNGKey(1243)),
                  self.trunk_init(random.PRNGKey(2134)))
        self.opt_init, _, self.get_params = optimizers.adam(1e-3)
        self.opt_state = self.opt_init(params)

    def load(self, pkl_path):
        with open(pkl_path, 'rb') as fh:
            self.opt_state = self.opt_init(pickle.load(fh))
        return self.params()

    def params(self):
        return self.get_params(self.opt_state)

    def operator_net(self, params, f, u, t, x, w):
        feature_params, branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        I = self.feature_apply(feature_params, f)
        B = self.branch_apply(branch_params, u) * I
        T = self.trunk_apply(trunk_params, y)
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * np.sum(B * T)


# --------------------------------------------------------------------------
# KMeans neuron compression (verbatim logic of the student notebooks:
# branch hidden layers 0..len(branch_layers)-4, trunk hidden layers
# 0..len(trunk_layers)-3, KMeans random_state=42)
# --------------------------------------------------------------------------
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


def student_K_means_prune(branch_params, trunk_params, n_clusters,
                          branch_layers, trunk_layers):
    branch_params = list(branch_params)
    for i in range(len(branch_layers) - 3):
        branch_params = compress_layer(branch_params, i, n_clusters)
    trunk_params = list(trunk_params)
    for i in range(len(trunk_layers) - 2):
        trunk_params = compress_layer(trunk_params, i, n_clusters)
    return list(branch_params), list(trunk_params)


# --------------------------------------------------------------------------
# student
# --------------------------------------------------------------------------
class StudentModel:
    """Same operator_net / losses as the student notebooks, generalised to
    activate/deactivate the data / KD / physics terms via their weights
    (inactive terms are excluded at trace time), and to switch between the
    compressed-student architecture (frozen teacher feature gate) and a
    standard single-operator DeepONet (no feature net at all)."""

    STUDENT_FEATURE_LAYERS = [M_SENSORS, 50, 50, 50, 50, 50, 50, 100]
    STUDENT_BRANCH_LAYERS = [M_SENSORS, 50, 50, 50, 50, 50, 100, 100]
    STUDENT_TRUNK_LAYERS = [2, 50, 50, 50, 50, 50, 50, 100]

    def __init__(self, teacher, w_data=0., w_kd=0., w_res=0.,
                 lr=1e-3, student_tail=False, feature_mode='frozen-teacher'):
        self.w_data, self.w_kd, self.w_res = float(w_data), float(w_kd), float(w_res)
        assert feature_mode in ('none', 'frozen-teacher')
        self.feature_mode = feature_mode
        self.teacher = teacher
        self.feature_init, self.feature_apply = MLP(self.STUDENT_FEATURE_LAYERS, np.tanh, student_tail)
        self.branch_init, self.branch_apply = MLP(self.STUDENT_BRANCH_LAYERS, np.tanh, student_tail)
        self.trunk_init, self.trunk_apply = MLP(self.STUDENT_TRUNK_LAYERS, np.tanh, student_tail)
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(lr, decay_steps=2000, decay_rate=0.9))
        self.itercount = itertools.count(start=0)
        self.loss_log = {'data': [], 'kd': [], 'res': []}

    # ---- parameter assembly -------------------------------------------------
    def build_params(self, init_mode, seed, teacher_params, n_clusters):
        _, t_branch, t_trunk = teacher_params
        branch_rng = random.PRNGKey(seed * 1000 + 11)
        trunk_rng = random.PRNGKey(seed * 1000 + 22)
        branch_params = self.branch_init(branch_rng)
        trunk_params = self.trunk_init(trunk_rng)
        if init_mode == 'cluster':
            branch_params, trunk_params = student_K_means_prune(
                t_branch, t_trunk, n_clusters,
                self.STUDENT_BRANCH_LAYERS, self.STUDENT_TRUNK_LAYERS)
        if self.feature_mode == 'frozen-teacher':
            self.fixed_params = teacher_params[0]
            params = (branch_params, trunk_params)
        else:  # 'none': standard DeepONet -- branch(u0) + trunk(t,x) only
            params = (branch_params, trunk_params)
        self.opt_state = self.opt_init(params)
        return params

    def n_trainable(self):
        return int(ravel_pytree(self.get_params(self.opt_state))[0].shape[0])

    # ---- forward ------------------------------------------------------------
    def operator_net(self, params, f, u, t, x, w):
        y = np.stack([t, x], axis=-1)
        if self.feature_mode == 'none':
            # standard single-operator DeepONet: the feature input f (= f_m(u0),
            # a deterministic functional of u0 within a family) is not used
            branch_params, trunk_params = params
            G = np.sum(self.branch_apply(branch_params, u) * self.trunk_apply(trunk_params, y))
        else:  # frozen teacher feature gate (compressed-student architecture)
            branch_params, trunk_params = params
            I = self.feature_apply(self.fixed_params, f)
            G = np.sum(I * self.branch_apply(branch_params, u) * self.trunk_apply(trunk_params, y))
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * G

    def residual_net(self, params, family, f, u, t, x, w):
        s = self.operator_net(params, f, u, t, x, w)
        s_t = grad(self.operator_net, argnums=3)(params, f, u, t, x, w)
        s_xx = grad(grad(self.operator_net, argnums=4), argnums=4)(params, f, u, t, x, w)
        return residual_expr(family, s, s_t, s_xx)

    # ---- losses (RMSE form, as in the notebooks) -----------------------------
    def _rmse(self, pred, target):
        return np.sqrt(np.mean((target.flatten() - pred.flatten()) ** 2))

    def loss_data(self, params, batch):
        inputs, outputs = batch
        f, u, y, w = inputs
        pred = vmap(self.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(params, f, u, y[:, 0], y[:, 1], w)
        return self._rmse(pred, outputs)

    def loss_kd(self, params, batch):
        return self.loss_data(params, batch)

    # physics loss: the dataset's `s` column carries the manufactured source
    # target g(x) (e^x / x^2 / sin x), exactly like the notebooks
    def loss_res_targets(self, params, batch, family):
        inputs, outputs = batch
        f, u, y, w = inputs
        pred = vmap(self.residual_net, (None, None, 0, 0, 0, 0, 0))(params, family, f, u, y[:, 0], y[:, 1], w)
        return self._rmse(pred, outputs)

    # ---- total loss ----------------------------------------------------------
    def loss_total(self, params, batches, family):
        loss = 0.0
        if self.w_data > 0:
            loss = loss + self.w_data * self.loss_data(params, batches['data'])
        if self.w_kd > 0:
            loss = loss + self.w_kd * self.loss_kd(params, batches['kd'])
        if self.w_res > 0:
            loss = loss + self.w_res * self.loss_res_targets(params, batches['res'], family)
        return loss

    @partial(jit, static_argnums=(0, 4))
    def step(self, i, opt_state, batches, family):
        params = self.get_params(opt_state)
        g = grad(self.loss_total)(params, batches, family)
        return self.opt_update(i, g, opt_state)

    def train(self, datasets, family, nIter):
        iters = {name: iter(ds) for name, ds in datasets.items()}
        t0 = time.time()
        for it in trange(nIter):
            batches = {name: next(iters[name]) for name in datasets}
            self.opt_state = self.step(next(self.itercount), self.opt_state, batches, family)
            if it % 100 == 0:
                params = self.get_params(self.opt_state)
                postfix = {}
                if self.w_data > 0:
                    v = self.loss_data(params, batches['data']); self.loss_log['data'].append(float(v)); postfix['data'] = v
                if self.w_kd > 0:
                    v = self.loss_kd(params, batches['kd']); self.loss_log['kd'].append(float(v)); postfix['kd'] = v
                if self.w_res > 0:
                    v = self.loss_res_targets(params, batches['res'], family); self.loss_log['res'].append(float(v)); postfix['res'] = v
                if (it // 100) % 10 == 0:
                    print(f"it={it} " + " ".join(f"{k}={float(v):.4f}" for k, v in postfix.items()), flush=True)
        return time.time() - t0


# --------------------------------------------------------------------------
# dataset generation (verbatim from the notebooks)
# --------------------------------------------------------------------------
def generate_one_labeled_data(family, u, w, P, K, T, L):
    """Teacher-style labeled data from diffusion.mat (ground-truth solver labels)."""
    u0 = u[0, :]
    f = f_reaction(family, u0)
    t = np.linspace(0, T, K)
    x = np.linspace(0, L, P)
    Tm, Xm = np.meshgrid(t, x)
    y = np.hstack([Tm.flatten()[:, None], Xm.flatten()[:, None]])
    f = np.tile(f, (P * K, 1))
    u0 = np.tile(u0, (P * K, 1))
    s = u.T.flatten()
    w = np.tile(w, (P * K, 1))
    return f, u0, s, y, w


def generate_one_kd_training_data(key, teacher, family, P, K, T, L):
    """KD data: teacher labels on random w ~ U[-1,1]^4, grid t in [0, T_teacher]."""
    t = np.linspace(0, T, K)
    x = np.linspace(0, L, P)
    TT, XX = np.meshgrid(t, x)
    w = 2 * random.uniform(key, (4,)) - 1
    u0 = u_init(x.flatten(), w)
    f = f_reaction(family, u0)
    f = np.tile(f, (P * K, 1))
    u0 = np.tile(u0, (P * K, 1))
    y = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    w = np.tile(w, (P * K, 1))
    s = vmap(teacher.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(
        teacher.params(), f, u0, y[:, 0], y[:, 1], w)
    return f, u0, y, s, w


def u0_calculator(w, m, L):
    x = np.linspace(0, L, m)
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def generate_res_training_data(key, family, P, T, L, m):
    """Physics collocation: t in [0, T_stud], per-point random w, target g(x)."""
    subkeys = random.split(key, 3)
    t_res = T * random.uniform(subkeys[0], (P, 1))
    x_res = L * random.uniform(subkeys[1], (P, 1))
    w = 2 * random.uniform(subkeys[2], (P, 4)) - 1
    u0 = vmap(u0_calculator, in_axes=(0, None, None))(w, m, L)
    f = f_reaction(family, u0)
    y = np.hstack([t_res, x_res])
    s = g_source(family, x_res)
    return f, u0, y, s, w


# --------------------------------------------------------------------------
# evaluation: notebook cell-12 protocol + in-domain / extrapolation split
# --------------------------------------------------------------------------
def evaluate_operator(op_net, params, u_test, w_test, family,
                      T=T_STUD, P=161, K=273, L=L_DOMAIN):
    t = np.linspace(0, T, K)
    x = np.linspace(0, L, P)
    TT, XX = np.meshgrid(t, x)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    n_test = u_test.shape[0]
    err_full = onp.zeros(n_test)
    err_in = onp.zeros(n_test)
    err_out = onp.zeros(n_test)
    k_split = int(round((T_TEACHER / T) * (K - 1)))  # t<=0.01 -> columns 0..k_split
    for i in range(n_test):
        f = f_reaction(family, u_test[i, ::4, 0])
        f = np.tile(f, (P * K, 1))
        u0 = np.tile(u_test[i, ::4, 0][None, :], (P * K, 1))
        wi = np.tile(w_test[i, :], (P * K, 1))
        pred = vmap(op_net, in_axes=(None, 0, 0, 0, 0, 0))(params, f, u0, y_test[:, 0], y_test[:, 1], wi)
        pred = pred.reshape(P, K)
        ut = u_test[i]
        err_full[i] = onp.linalg.norm(ut - pred, 'fro') / onp.linalg.norm(ut, 'fro')
        err_in[i] = onp.linalg.norm(ut[:, :k_split + 1] - pred[:, :k_split + 1], 'fro') / onp.linalg.norm(ut[:, :k_split + 1], 'fro')
        err_out[i] = onp.linalg.norm(ut[:, k_split + 1:] - pred[:, k_split + 1:], 'fro') / onp.linalg.norm(ut[:, k_split + 1:], 'fro')
    return dict(full=float(err_full.mean()), in_domain=float(err_in.mean()),
                extrapolation=float(err_out.mean()))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
ARM_PRESETS = {
    #            init      feature             w_data w_kd  w_res  lr      niter
    # 2026-10 v2 defaults: ALL students tail-none (faithful KMeans init) and a
    # unified lr of 1e-3 across every arm (teacher/scratch/micro-tune alike).
    1: dict(init='random',  feature='none',           w_data=10., w_kd=0.,  w_res=0., lr=1e-3, niter=50000),
    2: dict(init='random',  feature='none',           w_data=10., w_kd=0.,  w_res=1., lr=1e-3, niter=50000),
    3: dict(init='cluster', feature='frozen-teacher', w_data=10., w_kd=0.,  w_res=1., lr=1e-3, niter=5000),
    4: dict(init='cluster', feature='frozen-teacher', w_data=10., w_kd=10., w_res=0., lr=1e-3, niter=5000),
    5: dict(init='cluster', feature='frozen-teacher', w_data=10., w_kd=10., w_res=1., lr=1e-3, niter=5000),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family', type=int, choices=[1, 2, 3], required=True)
    ap.add_argument('--arm', type=int, choices=[1, 2, 3, 4, 5], required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--kmeans-clusters', type=int, default=50)
    ap.add_argument('--w-data', type=float, default=None, help='default: arm preset (10)')
    ap.add_argument('--w-kd', type=float, default=None, help='default: arm preset')
    ap.add_argument('--w-res', type=float, default=None, help='default: arm preset')
    ap.add_argument('--lr', type=float, default=None, help='default: arm preset')
    ap.add_argument('--niter', type=int, default=None, help='default: arm preset')
    ap.add_argument('--kd-labels', choices=['true', 'wrapped'], default='true',
                    help="teacher used for KD labels: true architecture (no tail tanh) "
                         "or the tail-tanh-wrapped rebuild of the student notebooks")
    ap.add_argument('--student-tail', choices=['tanh', 'none'], default='none',
                    help='student MLP tail activation; default none (baseline v2: '
                         'faithful KMeans initialization, no tail-tanh wrapper; '
                         "'tanh' reproduces the legacy shipped architecture)")
    ap.add_argument('--feature', choices=['none', 'frozen-teacher'], default=None,
                    help="default: arm preset. Arms 1/2 use 'none' = standard single-operator "
                         "DeepONet (branch+trunk, no feature net, zero teacher knowledge); "
                         "arms 3-5 use 'frozen-teacher' (shipped compressed-student arch). "
                         "Override e.g. --arm 2 --feature frozen-teacher isolates the pure "
                         "clustering-init effect (appendix variant)")
    ap.add_argument('--n-train', type=int, default=250)
    ap.add_argument('--n-kd', type=int, default=250)
    ap.add_argument('--p-res', type=int, default=100000)
    ap.add_argument('--batch-size', type=int, default=20000)
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--out-dir', type=str, default='results/ablation')
    args = ap.parse_args()

    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))
    print(f"devices: {jax.devices()}  family={args.family} arm={args.arm} seed={args.seed}", flush=True)

    preset = ARM_PRESETS[args.arm]
    init_mode = preset['init']
    feature_mode = args.feature if args.feature is not None else preset['feature']
    if init_mode == 'cluster' and feature_mode != 'frozen-teacher':
        raise ValueError('cluster init inherits the teacher pathway and requires '
                         "--feature frozen-teacher; standard DeepONet (--feature none) "
                         'only makes sense with random init (arms 1/2)')
    w_data = args.w_data if args.w_data is not None else preset['w_data']
    w_kd = args.w_kd if args.w_kd is not None else preset['w_kd']
    w_res = args.w_res if args.w_res is not None else preset['w_res']
    lr = args.lr if args.lr is not None else preset['lr']
    niter = args.niter if args.niter is not None else preset['niter']
    if w_data <= 0:
        raise ValueError('the ablation protocol always keeps the data anchor on [0, T_teacher]')

    # ---- teacher ------------------------------------------------------------
    teacher = TeacherModel(tail_activation=False)
    teacher_params = teacher.load('teacher_model_params.pkl')
    teacher_wrapped = TeacherModel(tail_activation=True)   # notebook-rebuild variant
    teacher_wrapped.opt_state = teacher_wrapped.opt_init(teacher_params)
    kd_teacher = teacher if args.kd_labels == 'true' else teacher_wrapped

    # ---- labeled data (diffusion.mat, t in [0, T_teacher]) --------------------
    mat = scipy.io.loadmat('diffusion.mat')
    u_key = f'u_{args.family}'
    u_train_all = np.array(mat[u_key])
    w_train_all = np.array(mat['w'])
    del mat
    n_test = 50
    f_lab, u0_lab, s_lab, y_lab, w_lab = vmap(
        generate_one_labeled_data, in_axes=(None, 0, 0, None, None, None, None)
    )(args.family, u_train_all[:args.n_train], w_train_all[:args.n_train],
      M_SENSORS, 18, T_TEACHER, L_DOMAIN)
    R = args.n_train * 18 * M_SENSORS
    f_lab = f_lab.reshape(R, -1); u0_lab = u0_lab.reshape(R, -1)
    s_lab = s_lab.reshape(R, -1); y_lab = y_lab.reshape(R, -1); w_lab = w_lab.reshape(R, -1)

    datasets = {}
    datasets['data'] = DataGenerator(f_lab, u0_lab, y_lab, s_lab, w_lab,
                                     args.batch_size, random.PRNGKey(6666 + args.seed))

    # ---- KD data (teacher labels, t in [0, T_teacher]) ------------------------
    if w_kd > 0:
        keys = random.split(random.PRNGKey(42), args.n_kd)
        f_kd, u0_kd, y_kd, s_kd, w_kd_arr = vmap(
            generate_one_kd_training_data, in_axes=(0, None, None, None, None, None, None)
        )(keys, kd_teacher, args.family, M_SENSORS, 18, T_TEACHER, L_DOMAIN)
        Rk = args.n_kd * 18 * M_SENSORS
        f_kd = f_kd.reshape(Rk, -1); u0_kd = u0_kd.reshape(Rk, -1)
        s_kd = s_kd.reshape(Rk, -1); y_kd = y_kd.reshape(Rk, -1); w_kd_arr = w_kd_arr.reshape(Rk, -1)
        datasets['kd'] = DataGenerator(f_kd, u0_kd, y_kd, s_kd, w_kd_arr,
                                       args.batch_size, random.PRNGKey(6666 + args.seed))

    # ---- physics collocation (t in [0, T_stud]) -------------------------------
    if w_res > 0:
        f_r, u0_r, y_r, s_r, w_r = generate_res_training_data(
            random.PRNGKey(0), args.family, args.p_res, T_STUD, L_DOMAIN, M_SENSORS)
        datasets['res'] = DataGenerator(f_r, u0_r, y_r, s_r, w_r,
                                        args.batch_size, random.PRNGKey(6666 + args.seed))

    # ---- student --------------------------------------------------------------
    student = StudentModel(teacher, w_data=w_data, w_kd=w_kd, w_res=w_res, lr=lr,
                           student_tail=(args.student_tail == 'tanh'),
                           feature_mode=feature_mode)
    student.build_params(init_mode, args.seed, teacher_params, args.kmeans_clusters)
    n_params = student.n_trainable()
    print(f"arm={args.arm} init={init_mode} feature={feature_mode} "
          f"trainable params={n_params}", flush=True)

    # ---- test data (data_Ex.mat, t in [0, T_stud], notebook cell-12 protocol) --
    tex = scipy.io.loadmat('data_Ex.mat')
    u_test = np.array(tex[f'u_{args.family}_test'])[-n_test:, :, :]
    u_test = np.transpose(u_test, (0, 2, 1))
    w_test = np.array(tex['w'])[-n_test:, :]
    del tex

    zero_shot = None
    if init_mode == 'cluster':
        zero_shot = evaluate_operator(student.operator_net, student.get_params(student.opt_state),
                                      u_test, w_test, args.family)
        print(f"zero-shot (KMeans only): {zero_shot}", flush=True)

    train_time = student.train(datasets, args.family, niter)

    final = evaluate_operator(student.operator_net, student.get_params(student.opt_state),
                              u_test, w_test, args.family)
    teacher_err = evaluate_operator(teacher.operator_net, teacher_params, u_test, w_test, args.family)
    print(f"student  err: {final}", flush=True)
    print(f"teacher  err (true arch): {teacher_err}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or f"fam{args.family}_arm{args.arm}_seed{args.seed}"
    result = dict(
        family=args.family, arm=args.arm, seed=args.seed,
        init=init_mode, w_data=w_data, w_kd=w_kd, w_res=w_res,
        lr=lr, niter=niter, kd_labels=args.kd_labels,
        student_tail=args.student_tail, feature=feature_mode,
        kmeans_clusters=args.kmeans_clusters, n_trainable=n_params,
        train_seconds=train_time, zero_shot=zero_shot,
        student=final, teacher=teacher_err,
        loss_log={k: v for k, v in student.loss_log.items() if v},
    )
    with open(os.path.join(args.out_dir, f'ablation_{tag}.json'), 'w') as fh:
        json.dump(result, fh, indent=2)
    onp.savez(os.path.join(args.out_dir, f'ablation_{tag}_losses.npz'),
              **{f'loss_{k}': onp.array(v) for k, v in student.loss_log.items() if v})
    print(f"saved -> {args.out_dir}/ablation_{tag}.json", flush=True)


if __name__ == '__main__':
    main()
