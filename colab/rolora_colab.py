# RoLoRA reproduction and extensions in one Colab notebook.
# Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems, project 9.
# colab/make_notebook.py turns this file into colab/RoLoRA_colab.ipynb: each '# %% [markdown]' section becomes a text
# cell and each other section a code cell, without comments. '# %% run' cells do the work as plain top-level code;
# the few '# %%' cells define the pieces that run many times (the LoRA layer, loading a task, the model's outputs for a
# batch, the federated training and the privacy accountant).

# %% [markdown]
# # RoLoRA: reproduction and extensions
# Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems (project 9). One notebook for every
# experiment of our report: the paper's MNIST toy model, RoBERTa-Large with LoRA on RTE, MRPC and MNLI in federated
# learning (FedAvg-LoRA, FFA-LoRA and RoLoRA), and our extensions (partial participation, server momentum, privacy).
#
# **How to run:** *Runtime > Change runtime type > T4 GPU*, put what to run in `RUN` below, then *Runtime > Run all*
# and allow access to Google Drive. Results go to `OUT_DIR` on Drive. Every entry of `RUN` is a separate experiment
# that saves each of its runs, so a stop never loses finished work: if Colab stops (the laptop sleeps, the tab closes
# or `HOURS` runs out), *Run all* again with the same `RUN`. Finished runs and a finished `bench` are skipped, and the
# run in progress continues from its last save, at most 2 minutes back. With `RUN = []` nothing trains and the
# notebook only shows the results so far.
#
# **What you see while it runs:** the cell of each experiment shows a table of its runs (done, training now,
# waiting), a live chart of the run in progress (validation and test accuracy and the training loss by round) and a
# progress line with the round, the client and the time left. The chart and the progress line are also saved as
# `progress.png` and `progress.txt` in `OUT_DIR`, so you can check them in Google Drive on your phone.
#
# ### 1. Settings
# `RUN` takes these entries; several run one after another, in the order of their cells below (not their order in
# `RUN`). Times are for a T4, from `bench` and the first runs.
#
# | entry | what it runs | time on a T4 |
# |:--|:--|--:|
# | `check` | a quick test of every part; run it first | 3 min |
# | `bench` | time per training step with each speed-up (measured once per type of GPU) | 15 min |
# | `toy` | the 31 runs of the MNIST toy model | 1 h |
# | `rank1` | the rank-1 simulation (no GPU needed) | seconds |
# | `rte_tune` | RTE learning-rate tuning (24 short runs) | 7 h |
# | `rte_table1` | RTE with 50, 20 and 3 clients, the paper's Table 1 (9 runs per seed) | 5 h per seed |
# | `mrpc_tune`, `mrpc_table1` | MRPC, our new dataset (9 runs; 9 runs per seed) | 2 h; 3.5 h per seed |
# | `mnli_tune`, `mnli_table1` | MNLI (9 runs; 9 runs per seed) | 9 h; 16 h per seed |
# | `mnli_dirichlet` | MNLI over 10 clients with a Dirichlet split (4 runs per seed) | 7 h per seed |
# | `rte_partial`, `mnli_partial` | partial participation (15 runs per seed each) | 6 h; 20 h per seed |
# | `dp_try` | differential privacy on RTE and MNLI, and clipping alone on MNLI (6 runs per seed) | 8 h per seed |
# | `rte_head` | RTE with 20 clients that also train the classifier head (3 runs per seed) | 1.5 h per seed |
# | `rte_steps` | RTE with 20 clients and 70 local steps per round instead of 20 (3 runs per seed) | 5 h per seed |
# | `rte_rounds` | RTE with 20 clients and 150 rounds instead of 30 (3 runs per seed) | 7 h per seed |
# | `mnli_lr` | MNLI with 50 clients at the next learning rate of the grid (3 runs per seed) | 5 h per seed |
# | `mnli_authors` | MNLI, 50 clients, the authors' LoRA: all 24 layers, rank 8 (3 runs per seed) | 9 h per seed |
# | `mnli_authors_lr` | the same at the next learning rate of the grid (3 runs per seed) | 9 h per seed |
# | `mnli_authors_fp32` | `mnli_authors` in fp32, as in the authors' code (3 runs per seed) | 27 h per seed |
# | `block_partial` | RoLoRA trained B, B, A, A; RTE and MNLI, 20% of 50 clients (2 runs per seed) | 2.5 h per seed |
# | `adamw_chain` | AdamW on the clients, and clients in a chain as in the authors' code (22 runs per seed) | 33 h per seed |
#
# `RUN` and `SEEDS` below are set for the error bars of the final report: seeds 1 and 2 of Table 1 on RTE and MRPC (36
# runs, about 14 hours on a T4; RTE runs first). Keep them as they are when you run all again. The draft's runs (the
# check, the benchmark, tuning and seed 0 of Table 1 for RTE, MRPC and MNLI, and the rank-1 simulation) are done.
# `RoLoRA_final_colab.ipynb` is this notebook set up for the next runs of the final report, these included.
#
# `SEEDS` sets the seeds of the RoBERTa-Large runs in Table 1, and `EXTRA_SEEDS` those of the Dirichlet split,
# partial participation, `dp_try`, `rte_head`, `rte_steps`, `rte_rounds` and `mnli_lr`. `[0]` gives one result for every
# setting, enough for the draft; `[0, 1, 2]` gives three: the runs that have finished are skipped, so only seeds 1 and
# 2 run. The GLUE entries after `rte_tune` use the learning rates it chose, so run `rte_tune` before them, and
# `mnli_tune` before `mnli_dirichlet`, `mnli_partial`, `dp_try` and `mnli_lr`. `HOURS` pauses the runs after that many
# hours (0 means no limit). The speed settings (`PRECISION`: fp16 on a T4; `ATTENTION`: fused attention; `PADDING`:
# each batch padded to its longest example; `LAYER_CACHE`: the frozen lower layers computed once when they fit, never
# for MNLI) are the ones `bench` compares. `DATA_DIR` holds the downloaded data (empty means `/content/rolora_cache`).

# %% run
RUN = ['rte_table1', 'mrpc_table1']
SEEDS = [0, 1, 2]
EXTRA_SEEDS = [0]
OUT_DIR = '/content/drive/MyDrive/rolora_results'
HOURS = 0

DEVICE = 'auto'
PRECISION = 'auto'
ATTENTION = 'sdpa'
PADDING = 'batch'
LAYER_CACHE = 'auto'
DATA_DIR = ''


# %% [markdown]
# ### 2. Imports
# Python's standard library, NumPy, PyTorch, Matplotlib for the graphs and IPython to show the tables.

# %% run
import contextlib
import copy
import gc
import glob
import gzip
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# %% [markdown]
# ### 3. Setup
# Installs Hugging Face `transformers` and `datasets` if they are missing, connects Google Drive, picks the GPU and
# shows the machine. It stops if the runtime has no GPU. With `check` in `RUN`, it also empties `OUT_DIR/check`, so
# every check starts from scratch.

# %% run
missing = [m for m in ('transformers', 'datasets') if importlib.util.find_spec(m) is None]
if missing:
    print('installing', ' '.join(missing))
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
    importlib.invalidate_caches()
import transformers
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

if OUT_DIR.startswith('/content/drive') and not os.path.isdir('/content/drive/MyDrive'):
    from google.colab import drive
    drive.mount('/content/drive')
for sub in ('glue', 'toy', 'figures'):
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
data_dir = DATA_DIR or ('/content/rolora_cache' if os.path.isdir('/content')
                        else os.path.join(os.path.expanduser('~'), '.cache', 'rolora'))
deadline = time.time() + HOURS * 3600 if HOURS > 0 else None

device = torch.device(DEVICE if DEVICE != 'auto' else 'cuda' if torch.cuda.is_available()
                      else 'mps' if torch.backends.mps.is_available() else 'cpu')
machine = device.type
if device.type == 'cuda':
    machine = f'{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GB'
machine += f'; Python {sys.version.split()[0]}, PyTorch {torch.__version__}, transformers {transformers.__version__}'
print(f'RUN = {RUN}; results in {OUT_DIR}' + (f'; pausing after {HOURS:g} h' if HOURS > 0 else ''))
print('machine:', machine)
if device.type == 'cpu' and set(RUN) - {'rank1'}:
    raise RuntimeError('this runtime has no GPU: choose Runtime > Change runtime type > T4 GPU, then Run all again')

check_dir = os.path.join(OUT_DIR, 'check')
if 'check' in RUN:
    shutil.rmtree(check_dir, ignore_errors=True)
    for sub in ('toy', 'glue'):
        os.makedirs(os.path.join(check_dir, sub))


# %% [markdown]
# ## Toy model on MNIST
# The paper's toy experiment (its Figure 2): f(x) = ReLU(x·A·B)·W_out with A of size 784×16 and B of size 16×784.
# Only A and B are trained; W_out stays fixed. Each client holds only some of the digits, so the clients differ.
#
# ### 4. Toy model: settings and runs
# Every toy run of our report, by name: learning-rate sweeps over the paper's grid, Figure 2 at the chosen rates with
# three seeds, rates above the grid, partial participation with 50 clients, differential privacy, and record-level
# clipping without noise, with the same runs without privacy beside it. A configuration
# is written `method:learning rate`, plus options: server momentum (`mom`, with server learning rate `slr`), FedProx
# (`prox`), and client-level (`cdp=clip/noise`) or record-level (`rdp=clip/noise`) privacy. `rolora_block2` trains B
# for two rounds, then A for two.

# %% run
TOY_D, TOY_R, TOY_C, TOY_BS, TOY_EPOCHS = 784, 16, 10, 64, 5
TOY_LRS = [5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
MNIST_FILES = {
    'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
    'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
}
MNIST_MIRRORS = ('https://ossci-datasets.s3.amazonaws.com/mnist/', 'https://storage.googleapis.com/cvdf-datasets/mnist/')

SWEEP = [f'{m}:{lr:g}' for m in ('fedavg', 'ffa', 'rolora') for lr in TOY_LRS]
FIG2 = {5: ['fedavg:0.0005', 'ffa:0.1', 'rolora:0.005', 'fedavg:0.0002', 'fedavg:0.0001', 'ffa:0.2'],
        10: ['fedavg:0.0005', 'ffa:0.1', 'rolora:0.05', 'fedavg:0.0002', 'fedavg:0.0001', 'ffa:0.2']}
HIGH = {5: ['fedavg:0.2', 'fedavg:0.5', 'rolora:0.2', 'rolora:0.5', 'ffa:0.5'],
        10: ['fedavg:0.2', 'fedavg:0.5', 'rolora:0.2', 'rolora:0.5', 'ffa:0.5'],
        50: ['fedavg:0.2', 'ffa:0.2', 'rolora:0.2', 'fedavg:0.5', 'ffa:0.5', 'rolora:0.5']}
PP = ['fedavg:0.1', 'ffa:0.1', 'rolora:0.1', 'rolora_block2:0.1', 'rolora:0.1:mom=0.9:slr=0.1',
      'fedavg:0.1:mom=0.9:slr=0.1', 'rolora:0.1:prox=0.1', 'fedavg:0.1:prox=0.1', 'fedavg:0.5', 'rolora:0.5']
TOY_DP = (['fedavg:0.1', 'ffa:0.1', 'rolora:0.1']
          + [f'{m}:0.1:cdp={clip}/{z}' for clip in ('0.1', '1') for z in range(4) for m in ('fedavg', 'ffa', 'rolora')]
          + [f'{m}:0.1:rdp=1/{z}' for z in (1, 2, 3) for m in ('fedavg', 'ffa', 'rolora')])
TOY_CLIP = ['fedavg:0.1', 'ffa:0.1', 'rolora:0.1'] + [f'{m}:0.1:rdp=1/0' for m in ('fedavg', 'ffa', 'rolora')]

TOY_RUN = dict(clients=10, seed=0, rounds=100, participation=1.0, eval_every=1)
TOY_RUNS = {}
TOY_RUNS.update({f'sweep_c{c}_s0': dict(TOY_RUN, clients=c, configs=SWEEP) for c in (5, 10, 50)})
TOY_RUNS.update({f'fig2_c{c}_s{seed}': dict(TOY_RUN, clients=c, seed=seed, configs=FIG2[c])
                 for seed in (0, 1, 2) for c in (5, 10)})
TOY_RUNS.update({f'sweep_c{c}_s0_high': dict(TOY_RUN, clients=c, configs=HIGH[c]) for c in (5, 10, 50)})
TOY_RUNS.update({f'pp_p{round(100 * p)}_s{seed}': dict(TOY_RUN, clients=50, seed=seed, participation=p,
                                                        rounds=round(100 / p), eval_every=round(1 / p), configs=PP)
                 for seed in (0, 1, 2) for p in (1.0, 0.5, 0.2)})
TOY_RUNS.update({f'high_c{c}_s{seed}': dict(TOY_RUN, clients=c, seed=seed, configs=['fedavg:0.5', 'rolora:0.5'])
                 for seed in (1, 2) for c in (5, 10)})
TOY_RUNS.update({f'dp_p20_s{seed}': dict(TOY_RUN, clients=50, seed=seed, participation=0.2, rounds=500, eval_every=5,
                                         configs=TOY_DP) for seed in (0, 1, 2)})
TOY_RUNS.update({f'clip_p20_s{seed}': dict(TOY_RUN, clients=50, seed=seed, participation=0.2, rounds=500, eval_every=5,
                                           configs=TOY_CLIP) for seed in (0, 1, 2)})
CHECK_TOY = dict(TOY_RUN, clients=5, rounds=3, participation=0.6,
                 configs=['fedavg:0.05', 'ffa:0.1', 'rolora:0.05', 'rolora_block2:0.05', 'rolora:0.05:mom=0.9:slr=0.1',
                          'fedavg:0.05:prox=0.1', 'rolora:0.05:cdp=1/0.5', 'rolora:0.05:rdp=1/0.5'])
print(f'{len(TOY_RUNS)} toy runs: ' + ', '.join(TOY_RUNS))


# %% [markdown]
# ### 5. Toy model: MNIST data
# When `check` or `toy` needs it: downloads the four MNIST files (checked by MD5, with a second mirror), holds out
# 5,000 training digits for validation (the same split for every run) and moves the data to the GPU.

# %% run
mnist_dir = os.path.join(data_dir, 'mnist')
if {'check', 'toy'} & set(RUN):
    os.makedirs(mnist_dir, exist_ok=True)
    for name, md5 in MNIST_FILES.items():
        path = os.path.join(mnist_dir, name)
        ok = os.path.exists(path) and hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest() == md5
        for mirror in MNIST_MIRRORS:
            if ok:
                break
            try:
                urllib.request.urlretrieve(mirror + name, path)
                ok = hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest() == md5
            except OSError as e:
                print(f'  {mirror + name}: {e}')
        if not ok:
            raise RuntimeError(f'could not download {name}')

    mnist = {}
    for name in MNIST_FILES:
        with gzip.open(os.path.join(mnist_dir, name)) as f:
            mnist[name] = np.frombuffer(f.read(), np.uint8, offset=16 if 'images' in name else 8)
    images = mnist['train-images-idx3-ubyte.gz'].reshape(-1, TOY_D).astype(np.float32) / 255
    labels = mnist['train-labels-idx1-ubyte.gz'].astype(np.int64)
    holdout = np.random.default_rng(12345).permutation(len(images))
    toy_ytr = labels[holdout[5000:]]
    toy_X = torch.tensor(images[holdout[5000:]], device=device)
    toy_Y = torch.tensor(np.eye(TOY_C, dtype=np.float32)[toy_ytr], device=device)
    toy_xva = torch.tensor(images[holdout[:5000]], device=device)
    toy_yva = torch.tensor(labels[holdout[:5000]], device=device)
    toy_xte = torch.tensor(mnist['t10k-images-idx3-ubyte.gz'].reshape(-1, TOY_D).astype(np.float32) / 255,
                           device=device)
    toy_yte = torch.tensor(mnist['t10k-labels-idx1-ubyte.gz'].astype(np.int64), device=device)
    print(f'MNIST: {len(toy_X)} training, {len(toy_xva)} validation and {len(toy_xte)} test digits')


# %% [markdown]
# ### 6. Toy model: training
# `toy` trains every toy run that has not finished; with `check`, a 3-round test run comes first. All configurations
# of a run train together as one batched computation on the GPU. In each round the joining clients do 5 local epochs
# of batch 64 on the matrices their method trains this round, and the server averages the changes. The gradients are
# written out by hand, with per-example clipping for record-level privacy. Each run is saved as a JSON file in
# `OUT_DIR/toy`; a stopped run continues from its checkpoint, saved every minute.

# %% run
toy_todo = [('check', CHECK_TOY, os.path.join(check_dir, 'toy', 'check.json'))] if 'check' in RUN else []
toy_done = [name for name in TOY_RUNS if os.path.exists(os.path.join(OUT_DIR, 'toy', name + '.json'))]
print(f'toy: {len(toy_done)} of {len(TOY_RUNS)} runs done')
if 'toy' in RUN:
    toy_todo += [(name, run, os.path.join(OUT_DIR, 'toy', name + '.json')) for name, run in TOY_RUNS.items()
                 if name not in toy_done]

for k, (name, run, out_path) in enumerate(toy_todo, 1):
    print(f'[{k}/{len(toy_todo)}] toy run {name}: {run["clients"]} clients, seed {run["seed"]}, participation '
          f'{run["participation"]:g}, {run["rounds"]} rounds, {len(run["configs"])} configurations')
    configs = []
    for text in run['configs']:
        method, rate, *options = text.split(':')
        cfg = dict(name=text, method=method, lr=float(rate), mom=0.0, slr=1.0, prox=0.0, cdp_clip=0.0, cdp_z=0.0,
                   rdp_clip=0.0, rdp_z=0.0)
        for option in options:
            key, value = option.split('=')
            if key in ('cdp', 'rdp'):
                cfg[key + '_clip'], cfg[key + '_z'] = (float(v) for v in value.split('/'))
            else:
                cfg[key] = float(value)
        configs.append(cfg)
    K, N, seed = len(configs), run['clients'], run['seed']

    rng = np.random.default_rng([seed, 0])
    if N == 5:
        parts = [rng.permutation(np.flatnonzero(toy_ytr // 2 == c)) for c in range(5)]
    elif N == 10:
        parts = [rng.permutation(np.flatnonzero(toy_ytr == c)) for c in range(10)]
    else:
        parts = [part for digit in range(10)
                 for part in np.array_split(rng.permutation(np.flatnonzero(toy_ytr == digit)), N // 10)]
    m = min(len(p) for p in parts)
    parts = np.stack([p[:m] for p in parts])
    spe = m // TOY_BS
    steps = spe * TOY_EPOCHS

    g = torch.Generator().manual_seed(1000 + seed)
    A0 = (torch.rand((TOY_D, TOY_R), generator=g) * 2 - 1) / math.sqrt(TOY_D)
    B0 = (torch.rand((TOY_R, TOY_D), generator=g) * 2 - 1) / math.sqrt(TOY_R)
    W = ((torch.rand((TOY_D, TOY_C), generator=g) * 2 - 1) / math.sqrt(TOY_D)).to(device)
    col = {key: torch.tensor([c[key] for c in configs], device=device, dtype=torch.float32)
           for key in ('lr', 'mom', 'slr', 'prox', 'cdp_clip', 'cdp_z', 'rdp_clip', 'rdp_z')}
    lr, prox = col['lr'].view(K, 1, 1, 1), col['prox'].view(K, 1, 1, 1)
    mom, slr = col['mom'].view(K, 1, 1), col['slr'].view(K, 1, 1)
    cdp_clip, cdp_z = col['cdp_clip'], col['cdp_z']
    rdp_clip, rdp_z = col['rdp_clip'].view(K, 1, 1), col['rdp_z'].view(K, 1, 1)
    any_cdp, any_rdp, any_prox = bool((cdp_clip > 0).any()), bool((rdp_clip > 0).any()), bool((prox > 0).any())

    ckpt_path = out_path + '.ckpt.pt'
    gen = torch.Generator()
    gen_rdp = torch.Generator(device=device)
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, weights_only=False)
        if st.get('run') != run:
            raise RuntimeError(f'{ckpt_path} belongs to another run; delete it to start that run over')
        A, B, vA, vB = (st[key].to(device) for key in ('A', 'B', 'vA', 'vB'))
        rng_part, rng_batch = np.random.default_rng(), np.random.default_rng()
        rng_part.bit_generator.state, rng_batch.bit_generator.state = st['rng_part'], st['rng_batch']
        gen.set_state(st['gen'])
        gen_rdp.set_state(st['gen_rdp'])
        hist, start, spent = st['hist'], st['round'] + 1, st['seconds']
        print(f'  resuming after round {st["round"]}')
    else:
        A = A0.to(device).expand(K, TOY_D, TOY_R).clone()
        B = B0.to(device).expand(K, TOY_R, TOY_D).clone()
        vA, vB = torch.zeros_like(A), torch.zeros_like(B)
        rng_part, rng_batch = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
        gen.manual_seed(7919 * (seed + 1))
        gen_rdp.manual_seed(7919 * (seed + 1) + 1)
        hist = dict(round=[], val=[], test=[], agg_err=[], joined=[], loss=[])
        start, spent = 0, 0.0

    t0 = last_save = time.time()
    for rnd in range(start, run['rounds'] + 1):
        n, err, loss_round = 0, [0.0] * K, [float('nan')] * K
        if rnd > 0:
            if run['participation'] >= 1:
                join = np.arange(N)
            else:
                join = np.flatnonzero(rng_part.random(N) < run['participation'])
                while len(join) == 0 and not any_cdp:
                    join = np.flatnonzero(rng_part.random(N) < run['participation'])
            n = len(join)
            masks = [dict(fedavg=(1.0, 1.0), ffa=(0.0, 1.0), rolora=(float(rnd % 2 == 0), float(rnd % 2 == 1)),
                          rolora_block2=(float((rnd - 1) // 2 % 2 == 1), float((rnd - 1) // 2 % 2 == 0)))[c['method']]
                     for c in configs]
            mA = torch.tensor([mk[0] for mk in masks], device=device).view(K, 1, 1, 1)
            mB = torch.tensor([mk[1] for mk in masks], device=device).view(K, 1, 1, 1)
            sumA, sumB = torch.zeros_like(A), torch.zeros_like(B)
            if n:
                a = A.unsqueeze(1).expand(K, n, TOY_D, TOY_R).clone()
                b = B.unsqueeze(1).expand(K, n, TOY_R, TOY_D).clone()
                order = np.stack([np.concatenate([parts[c][rng_batch.permutation(m)[:spe * TOY_BS]]
                                                  for _ in range(TOY_EPOCHS)]) for c in join])
                order = torch.tensor(order.reshape(n, steps, TOY_BS).transpose(1, 0, 2), device=device)
                loss_sum = torch.zeros(K, device=device)
                for step in range(steps):
                    xb, yb = toy_X[order[step]].unsqueeze(0), toy_Y[order[step]].unsqueeze(0)
                    z = xb @ a
                    h = z @ b
                    pos = h > 0
                    logp = torch.log_softmax((h * pos) @ W, -1)
                    loss = -(logp * yb).sum(-1).mean(-1)
                    dh = ((logp.exp() - yb) @ W.T) * pos
                    dz = dh @ b.transpose(-1, -2)
                    if any_rdp:
                        na2 = (xb * xb).sum(-1) * (dz * dz).sum(-1)
                        nb2 = (z * z).sum(-1) * (dh * dh).sum(-1)
                        norm = torch.sqrt(mA[..., 0] * na2 + mB[..., 0] * nb2) + 1e-12
                        scale = torch.where(rdp_clip > 0, torch.clamp(rdp_clip / norm, max=1.0), torch.ones_like(norm))
                        dh, dz = dh * scale.unsqueeze(-1), dz * scale.unsqueeze(-1)
                    gB, gA = z.transpose(-1, -2) @ dh, xb.transpose(-1, -2) @ dz
                    if any_rdp:
                        std = (rdp_z * rdp_clip).unsqueeze(-1)
                        gA = gA + std * torch.randn(gA.shape, device=device, generator=gen_rdp)
                        gB = gB + std * torch.randn(gB.shape, device=device, generator=gen_rdp)
                    gA, gB = gA / TOY_BS, gB / TOY_BS
                    if any_prox:
                        gA = gA + prox * (a - A.unsqueeze(1))
                        gB = gB + prox * (b - B.unsqueeze(1))
                    a = a - lr * mA * gA
                    b = b - lr * mB * gB
                    if step >= steps - spe:
                        loss_sum += loss.mean(1)
                loss_round = (loss_sum / spe).cpu().tolist()

                dA, dB = a - A.unsqueeze(1), b - B.unsqueeze(1)
                cA, cB = dA - dA.mean(1, keepdim=True), dB - dB.mean(1, keepdim=True)
                U, V = cA.permute(0, 2, 1, 3).reshape(K, TOY_D, n * TOY_R) / n, cB.reshape(K, n * TOY_R, TOY_D)
                gap2 = ((U.transpose(-1, -2) @ U) * (V @ V.transpose(-1, -2))).sum((-1, -2))
                U = torch.cat([dA.mean(1), A, dA.permute(0, 2, 1, 3).reshape(K, TOY_D, n * TOY_R) / n], -1)
                V = torch.cat([B, dB.mean(1), dB.reshape(K, n * TOY_R, TOY_D)], -2)
                upd2 = ((U.transpose(-1, -2) @ U) * (V @ V.transpose(-1, -2))).sum((-1, -2))
                err = torch.sqrt(gap2.clamp(min=0) / upd2.clamp(min=1e-30)).cpu().tolist()

                if any_cdp:
                    norm = torch.sqrt(mA[:, :, 0, 0] * dA.pow(2).sum((-1, -2)) + mB[:, :, 0, 0] * dB.pow(2).sum((-1, -2)))
                    scale = torch.where(cdp_clip.view(K, 1) > 0, torch.clamp(cdp_clip.view(K, 1) / (norm + 1e-12), max=1.0),
                                        torch.ones_like(norm))
                    dA, dB = dA * scale.view(K, n, 1, 1), dB * scale.view(K, n, 1, 1)
                sumA, sumB = dA.sum(1), dB.sum(1)
            if any_cdp:
                std = (cdp_z * cdp_clip).view(K, 1, 1)
                sumA = sumA + std * torch.randn(sumA.shape, generator=gen).to(device)
                sumB = sumB + std * torch.randn(sumB.shape, generator=gen).to(device)
            denom = torch.where(cdp_clip > 0, torch.full_like(cdp_clip, run['participation'] * N),
                                torch.full_like(cdp_clip, max(n, 1))).view(K, 1, 1)
            mA3, mB3 = mA.view(K, 1, 1), mB.view(K, 1, 1)
            vA = mA3 * (mom * vA + sumA / denom) + (1 - mA3) * vA
            vB = mB3 * (mom * vB + sumB / denom) + (1 - mB3) * vB
            A = A + mA3 * slr * vA
            B = B + mB3 * slr * vB

        if rnd % run['eval_every'] == 0 or rnd == run['rounds']:
            for key, x, y in (('val', toy_xva, toy_yva), ('test', toy_xte, toy_yte)):
                hit = torch.zeros(K, device=device)
                for i in range(0, len(x), 2000):
                    hit += ((torch.relu((x[i:i + 2000] @ A) @ B) @ W).argmax(-1) == y[i:i + 2000]).sum(1)
                hist[key].append((100 * hit / len(x)).cpu().tolist())
            hist['round'].append(rnd)
            hist['agg_err'].append(err)
            hist['joined'].append(int(n))
            hist['loss'].append(loss_round)
        if rnd > 0 and (rnd % 10 == 0 or rnd == run['rounds']):
            best = max(range(K), key=lambda j: hist['test'][-1][j])
            print(f'  round {rnd}/{run["rounds"]}  {time.time() - t0:.0f} s  joined {n}  '
                  f'best test {hist["test"][-1][best]:.2f} ({configs[best]["name"]})')
        out_of_time = deadline is not None and time.time() > deadline
        if 0 < rnd < run['rounds'] and (out_of_time or time.time() - last_save > 60):
            torch.save(dict(run=run, A=A.cpu(), B=B.cpu(), vA=vA.cpu(), vB=vB.cpu(), rng_part=rng_part.bit_generator.state,
                            rng_batch=rng_batch.bit_generator.state, gen=gen.get_state(), gen_rdp=gen_rdp.get_state(),
                            hist=hist, round=rnd, seconds=spent + time.time() - t0), ckpt_path + '.tmp')
            os.replace(ckpt_path + '.tmp', ckpt_path)
            last_save = time.time()
            if out_of_time:
                raise TimeoutError(f'toy run {name} paused after round {rnd}; run all cells again to continue')

    result = dict(command=name, clients=N, examples_per_client=m, local_steps=steps, seed=seed, rounds=run['rounds'],
                  participation=run['participation'], configs=configs,
                  bytes_per_client_round=[2 * 4 * TOY_D * TOY_R * (2 if c['method'] == 'fedavg' else 1) for c in configs],
                  device=str(device), seconds=spent + time.time() - t0, **hist)
    with open(out_path + '.tmp', 'w') as f:
        json.dump(result, f)
    os.replace(out_path + '.tmp', out_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f'  saved {out_path}')


# %% [markdown]
# ## RoBERTa-Large on GLUE
# Federated fine-tuning of RoBERTa-Large with LoRA: FedAvg-LoRA averages A and B separately, so the average of the
# products B·A is not exact; FFA-LoRA freezes A; RoLoRA trains B in odd rounds and A in even rounds, so every average
# is exact.
#
# ### 7. RoBERTa-Large: settings
# The paper's setup: its learning-rate grid, the rounds with 3 clients and the batch size of each task (its Table 6),
# LoRA of rank 4 on W_q and W_v of the top layers (its Table 7), plain SGD with weight decay and 20 local steps, and
# its accuracies for comparison. With N clients a run has rounds_3 × 3 / N rounds, so every run trains on the same
# number of examples. MRPC, our new dataset, gets RTE's settings. `AUTHORS_LORA` is the LoRA of the authors' code
# (the OpenReview supplement): its `LoraConfig` has no layer list, so PEFT puts LoRA on W_q and W_v of all 24 layers,
# with rank 8 and alpha 32. A run takes it with `layers`, `rank` and `prec` ('fp32' as in that code) in its settings.
# A run in progress is saved every `CKPT_SECONDS`
# seconds, and the progress line shows the time of Colab's UTC clock plus `CLOCK_OFFSET` hours (3 for Turkey). The
# cell also sets the colours and the style of the graphs.

# %% run
MODEL_NAME = 'FacebookAI/roberta-large'
GLUE_LRS = [5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
GLUE_TASKS = {
    'rte': dict(cols=('sentence1', 'sentence2'), labels=2, test='validation', rounds3=200, bs=32, layers=(16, 24)),
    'mrpc': dict(cols=('sentence1', 'sentence2'), labels=2, test='validation', rounds3=200, bs=32, layers=(16, 24)),
    'mnli': dict(cols=('premise', 'hypothesis'), labels=3, test='validation_matched', rounds3=500, bs=32,
                 layers=(15, 24)),
}
RANK, ALPHA, LORA_DROPOUT, WEIGHT_DECAY = 4, 32, 0.1, 2e-4
LOCAL_STEPS, MAX_LEN, EVAL_BS, CKPT_SECONDS, CLOCK_OFFSET = 20, 128, 256, 120, 3
VAL_FRACTION, VAL_MAX, MIN_CLIENT_SIZE = 0.1, 2000, 32
METHODS = ('fedavg', 'ffa', 'rolora')
NAMES = dict(fedavg='FedAvg-LoRA', ffa='FFA-LoRA', rolora='RoLoRA', rolora_block2='RoLoRA (B, B, A, A)')
TUNE_ORDER = (5e-3, 2e-2, 1e-3, 5e-2, 1e-2, 2e-3, 1e-1, 5e-4)
MOMENTUM = dict(mom=0.9, slr=0.1)
DELTA = 1e-6
AUTHORS_LORA = dict(layers=[0, 24], rank=8)
SPEC = dict(task=None, clients=None, method=None, lr=None, seed=0, split='iid', p=1.0, frac=1.0, mom=0.0, slr=1.0,
            prox=0.0, cdp=None, rdp=None, rounds=None, steps=None, bs=None, evalcap=None, tag=None, head=None,
            layers=None, rank=None, prec=None)
PAPER = {
    ('mnli', 'iid', 3): dict(fedavg=86.20, ffa=84.58, rolora=85.70),
    ('mnli', 'iid', 20): dict(fedavg=78.55, ffa=80.99, rolora=85.28),
    ('mnli', 'iid', 50): dict(fedavg=52.64, ffa=69.97, rolora=82.98),
    ('rte', 'iid', 3): dict(fedavg=81.46, ffa=81.10, rolora=82.43),
    ('rte', 'iid', 20): dict(fedavg=51.87, ffa=57.16, rolora=78.82),
    ('rte', 'iid', 50): dict(fedavg=52.23, ffa=55.72, rolora=75.57),
    ('mnli', 'dir0.5', 10): dict(fedavg=81.19, ffa=75.60, rolora=82.60),
}
MAJORITY = dict(rte=52.7, mrpc=68.4)
arange = torch.arange(MAX_LEN, device=device)
lab = None

COLOR = dict(fedavg='#257de0', ffa='#f47230', rolora='#00b894', rolora_block2='#f2a600', rolora_mom='#ee7fac',
             fedavg_mom='#008a17')
BLUES = ('#0e3d7e', '#1b64be', '#338ced', '#84b9f3')
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 10,
    'axes.titlesize': 11, 'axes.titlelocation': 'left', 'legend.fontsize': 9, 'legend.frameon': False,
    'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'axes.grid.axis': 'y', 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'lines.linewidth': 2,
    'lines.solid_capstyle': 'round', 'axes.axisbelow': True, 'svg.fonttype': 'none', 'savefig.dpi': 200,
})


# %% [markdown]
# ### 8. LoRA layer
# A frozen linear layer plus the low-rank update scaling·B·A·x, with A and B laid out as in Hugging Face PEFT. For
# record-level privacy it keeps what each example's gradient needs. `FromCache` takes the place of the embedding layer
# when the output of the frozen lower layers comes from the cache.

# %%
class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.capture = None

    def forward(self, x):
        xd = self.dropout(x)
        z = F.linear(xd, self.lora_A)
        out = F.linear(z, self.lora_B) * self.scaling
        if self.capture is not None and out.requires_grad:
            cap = self.capture
            cap['x'], cap['z'] = xd, z
            out.register_hook(lambda grad: cap.__setitem__('g', grad))
        return self.base(x) + out


class FromCache(nn.Module):
    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        return inputs_embeds


# %% [markdown]
# ### 9. Privacy accounting
# `epsilon(q, sigma, steps)`: the privacy guarantee ε at δ = 10⁻⁶ after `steps` uses of the sampled Gaussian mechanism
# with sampling rate q and noise multiplier sigma, from its Rényi differential privacy (Mironov et al. 2019) and the
# conversion of Balle et al. (2020), taking the best order from 2 to 256.

# %%
def epsilon(q, sigma, steps, delta=DELTA):
    if steps <= 0 or q <= 0:
        return 0.0
    if sigma <= 0:
        return math.inf
    q, best = min(q, 1.0), math.inf
    for a in range(2, 257):
        if q >= 1.0:
            rdp = a / (2 * sigma ** 2)
        else:
            terms = [math.lgamma(a + 1) - math.lgamma(k + 1) - math.lgamma(a - k + 1) + k * math.log(q)
                     + (a - k) * math.log1p(-q) + (k * k - k) / (2 * sigma ** 2) for k in range(a + 1)]
            top = max(terms)
            rdp = (top + math.log(sum(math.exp(t - top) for t in terms))) / (a - 1)
        best = min(best, steps * rdp + math.log1p(-1 / a) - (math.log(delta) + math.log(a)) / (a - 1))
    return best


# %% [markdown]
# ### 10. Loading a task
# `load_task(task)` tokenizes a GLUE task (once per session), loads RoBERTa-Large with every weight frozen, the random
# classifier head too (kept in 32 bits, so that a run can train it), and adds LoRA. When it fits in GPU memory, it computes the output of the frozen lower layers once
# for every example and keeps only the top layers, after checking that the top layer then gives the same output as the
# full model (the random head is left out of this test). `logits_of(lab, part, idx)` runs the model on a batch, padded
# to its longest example. MNLI never uses this cache: it does not fit on a T4, and leaving it out on larger GPUs too
# keeps MNLI's runs the same on every GPU. `layers` and `rank` change where LoRA goes and its rank (the task's top
# layers and `RANK` if not given); with LoRA on the first layer no layer is frozen, so there is no cache.

# %%
def load_task(task, precision=PRECISION, attention=ATTENTION, padding=PADDING, layer_cache=LAYER_CACHE, layers=None,
              rank=RANK):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    cfg = GLUE_TASKS[task]
    lora_layers = tuple(layers or cfg['layers'])
    key = (task, lora_layers, rank, precision, attention, padding, layer_cache)
    path = os.path.join(data_dir, f'glue_{task}_{MAX_LEN}.pt')
    if not os.path.exists(path):
        t = time.time()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        dataset = load_dataset('nyu-mll/glue', task)
        raw = dict(pad=tokenizer.pad_token_id)
        for part, split in (('train', 'train'), ('test', cfg['test'])):
            d = dataset[split]
            enc = tokenizer(list(d[cfg['cols'][0]]), list(d[cfg['cols'][1]]), truncation=True,
                            max_length=MAX_LEN)['input_ids']
            ids = np.full((len(enc), MAX_LEN), tokenizer.pad_token_id, dtype=np.int32)
            for row, x in enumerate(enc):
                ids[row, :len(x)] = x
            raw[part] = dict(ids=ids, lengths=np.array([len(x) for x in enc], dtype=np.int64),
                             labels=np.array(list(d['label']), dtype=np.int64))
        os.makedirs(data_dir, exist_ok=True)
        torch.save(raw, path + '.tmp')
        os.replace(path + '.tmp', path)
        print(f'  {task}: {len(raw["train"]["labels"])} training and {len(raw["test"]["labels"])} test examples '
              f'tokenized in {time.time() - t:.0f} s')
    raw = torch.load(path, weights_only=False)
    data = {part: dict(ids=torch.as_tensor(raw[part]['ids'], device=device), lengths=np.asarray(raw[part]['lengths']),
                       len_dev=torch.as_tensor(np.asarray(raw[part]['lengths']), device=device),
                       labels=torch.as_tensor(np.asarray(raw[part]['labels']), device=device),
                       n=len(raw[part]['lengths'])) for part in ('train', 'test')}

    amp = {'fp32': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}.get(
        precision, (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
        if device.type == 'cuda' else None)
    t = time.time()
    try:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=cfg['labels'],
                                                                   attn_implementation=attention)
    except (ValueError, ImportError, TypeError) as e:
        print(f'  {attention} attention is not available ({str(e).splitlines()[0][:100]}); using eager attention')
        attention = 'eager'
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=cfg['labels'],
                                                                   attn_implementation=attention)
    model.requires_grad_(False)
    if amp is not None:
        model.to(amp)
        model.classifier.float()
    model.to(device)
    mods = []
    for layer in model.roberta.encoder.layer[lora_layers[0]:lora_layers[1]]:
        for proj in ('query', 'value'):
            setattr(layer.attention.self, proj, LoRALinear(getattr(layer.attention.self, proj), rank, ALPHA, LORA_DROPOUT))
            mods.append(getattr(layer.attention.self, proj))
    model.train()
    precision_name = {None: 'fp32', torch.float16: 'fp16 mixed precision', torch.bfloat16: 'bf16 mixed precision'}[amp]
    print(f'  model ready in {time.time() - t:.0f} s ({model.config.num_hidden_layers} layers, {attention} attention, '
          f'{precision_name}; LoRA of rank {rank} on W_q and W_v of layers {lora_layers[0]}-{lora_layers[1] - 1})')
    out = dict(task=task, model=model, mods=mods, data=data, labels=np.asarray(raw['train']['labels']), amp=amp,
               scaler_on=amp == torch.float16 and device.type == 'cuda', precision=precision_name, attention=attention,
               padding=padding, cache=None, layers=lora_layers, rank=rank, key=key)

    first = lora_layers[0]
    need = (int(data['train']['lengths'].sum() + data['test']['lengths'].sum()) * model.config.hidden_size
            * (2 if amp is not None else 4))
    if first == 0:
        print('  frozen-layer cache: off, as LoRA starts at the first layer, so no layer is frozen')
    elif layer_cache == 'auto' and device.type == 'cuda' and task == 'mnli':
        print('  frozen-layer cache: off for MNLI, as on a T4, where it would not fit, so every step runs all layers')
    elif layer_cache == 'auto' and device.type == 'cuda' and need > 0.35 * torch.cuda.mem_get_info()[0]:
        print(f'  frozen-layer cache: {need / 2 ** 30:.1f} GB would not fit, so every step runs all layers')
    elif layer_cache == 'on' or layer_cache == 'auto' and device.type == 'cuda':
        t = time.time()
        store = torch.float16 if amp is not None else torch.float32
        layers, embeddings = model.roberta.encoder.layer, model.roberta.embeddings
        model.eval()
        model.roberta.encoder.layer = nn.ModuleList(list(layers)[:first])
        flat, offsets = {}, {}
        with torch.no_grad():
            for part, d in data.items():
                offsets[part] = np.concatenate([[0], np.cumsum(d['lengths'])[:-1]]).astype(np.int64)
                flat[part] = torch.empty(int(d['lengths'].sum()), model.config.hidden_size, dtype=store, device=device)
                order = np.argsort(d['lengths'], kind='stable')
                for start in range(0, len(order), 64):
                    idx = order[start:start + 64]
                    L = int(d['lengths'][idx].max())
                    it = torch.as_tensor(idx, device=device)
                    mask = arange[:L][None, :] < d['len_dev'][it][:, None]
                    with torch.autocast(device.type, dtype=amp) if amp is not None else contextlib.nullcontext():
                        h = model.roberta(input_ids=d['ids'][it, :L].long(), attention_mask=mask.long()).last_hidden_state
                    rows = torch.as_tensor(offsets[part][idx], device=device)[:, None] + arange[:L][None, :]
                    flat[part][rows[mask]] = h[mask].to(store)
            model.roberta.encoder.layer = layers
            d, idx = data['train'], np.arange(min(16, data['train']['n']))
            L = int(d['lengths'][idx].max())
            it = torch.as_tensor(idx, device=device)
            mask = arange[:L][None, :] < d['len_dev'][it][:, None]
            rows = np.minimum(np.arange(L)[None, :], d['lengths'][idx][:, None] - 1) + offsets['train'][idx][:, None]
            with torch.autocast(device.type, dtype=amp) if amp is not None else contextlib.nullcontext():
                full = model.roberta(input_ids=d['ids'][it, :L].long(), attention_mask=mask.long()).last_hidden_state
                model.roberta.embeddings, model.roberta.encoder.layer = FromCache(), nn.ModuleList(list(layers)[first:])
                cached = model.roberta(inputs_embeds=flat['train'][torch.as_tensor(rows, device=device)].float(),
                                       attention_mask=mask.long()).last_hidden_state
            out['cache'] = dict(first=first, flat=flat, offsets=offsets)
        err = float((full[mask] - cached[mask]).float().norm() / (full[mask].float().norm() + 1e-6))
        if err < (2e-2 if amp is not None else 1e-4):
            out['cache'].update(err=err, seconds=time.time() - t,
                                gb=sum(x.numel() * x.element_size() for x in flat.values()) / 2 ** 30)
            print(f'  frozen-layer cache: layers 0-{first - 1} computed once in {out["cache"]["seconds"]:.0f} s '
                  f'({out["cache"]["gb"]:.2f} GB; the top layer output differs from the full model by a relative '
                  f'{err:.1g})')
        else:
            model.roberta.embeddings, model.roberta.encoder.layer = embeddings, layers
            out['cache'] = None
            print(f'  frozen-layer cache: cached and full forward passes differ ({err:.2g}), so the cache is not used')
        model.train()
    return out


def logits_of(lab, part, idx):
    d, cache = lab['data'][part], lab['cache']
    L = MAX_LEN if lab['padding'] == 'max' else int(d['lengths'][idx].max())
    it = torch.as_tensor(idx, device=device)
    mask = (arange[:L][None, :] < d['len_dev'][it][:, None]).long()
    with torch.autocast(device.type, dtype=lab['amp']) if lab['amp'] is not None else contextlib.nullcontext():
        if cache is None:
            return lab['model'](input_ids=d['ids'][it, :L].long(), attention_mask=mask).logits
        rows = np.minimum(np.arange(L)[None, :], d['lengths'][idx][:, None] - 1) + cache['offsets'][part][idx][:, None]
        return lab['model'](inputs_embeds=cache['flat'][part][torch.as_tensor(rows, device=device)].float(),
                            attention_mask=mask).logits


# %% [markdown]
# ### 11. Federated training
# `train_runs(name, runs)` says how many of the runs have finished and, if `name` is in `RUN`, trains the others one
# after another. It returns their results (None for a run that has not finished). A run splits our training part
# over the clients (equally, or by a Dirichlet distribution of the labels). In each round the joining clients take 20
# local SGD steps on the matrices their method trains in that round (with the FedProx term, or with per-example
# clipping and noise for record-level privacy), and the server averages their changes (clipped and noised for
# client-level privacy, with server momentum if set). The classifier head stays frozen at its random start, as in the
# authors' code, unless the run sets `head='train'`: then every joining client also trains it in every round, and the
# server averages it like FedAvg. `rolora_block2` is RoLoRA that trains B for two rounds and then A for two. A run with
# `layers`, `rank` or `prec` set loads the model again with that LoRA and precision. It evaluates about 15 times,
# saves a checkpoint every 2 minutes and writes the finished run to `OUT_DIR/glue`. While it trains it shows the table
# of runs, the live chart and the progress line, and copies the chart and the line to `progress.png` and
# `progress.txt` next to the results (if they cannot be drawn, the training goes on). RTE and MRPC runs need the
# frozen-layer cache (unless their LoRA starts at the first layer): it stops if the cache is off, and trains again a
# result or a checkpoint that an older version of this notebook made without the cache.

# %%
def train_runs(name, runs, folder=None):
    global lab
    folder = folder or os.path.join(OUT_DIR, 'glue')
    if not runs:
        print(f'{name}: waits for the learning rates from the tuning runs')
        return []
    use_cache = LAYER_CACHE == 'on' or LAYER_CACHE == 'auto' and device.type == 'cuda'
    names, results, stale = [], [], []
    for s in runs:
        bits = [s['task'], f'c{s["clients"]}', s['split'] != 'iid' and s['split'], s['p'] < 1 and f'p{s["p"]:g}',
                s['method'], f'lr{s["lr"]:g}', s['mom'] and f'mom{s["mom"]:g}', s['slr'] != 1 and f'slr{s["slr"]:g}',
                s['prox'] and f'prox{s["prox"]:g}', s['cdp'] and 'cdp{:g}-{:g}'.format(*s['cdp']),
                s['rdp'] and 'rdp{:g}-{:g}'.format(*s['rdp']), s['frac'] != 1 and f'frac{s["frac"]:g}']
        bits += [f'{key}{s[key]}' for key in ('rounds', 'steps', 'bs', 'evalcap', 'tag', 'head')
                 if s[key] is not None]
        bits += [s['layers'] and 'layers{}-{}'.format(*s['layers']), s['rank'] and f'r{s["rank"]}', s['prec']]
        names.append('_'.join([b for b in bits if b] + [f's{s["seed"]}']))
        if s['head'] not in (None, 'train') or s['head'] and (s['mom'] or s['slr'] != 1 or s['cdp'] or s['rdp']):
            raise ValueError(f"{names[-1]}: head is None or 'train', and a trained head does not go with server "
                             'momentum, a server learning rate or privacy')
        path = os.path.join(folder, names[-1] + '.json')
        result = json.loads(pathlib.Path(path).read_text()) if os.path.exists(path) else None
        stale.append(bool(result) and s['task'] in ('rte', 'mrpc') and use_cache and not result.get('cached_layers')
                     and (s['layers'] or GLUE_TASKS[s['task']]['layers'])[0] > 0)
        results.append(None if stale[-1] else result)
    todo = [i for i, r in enumerate(results) if r is None]
    print(f'{name}: {len(runs) - len(todo)} of {len(runs)} runs done'
          + (f'; {sum(stale)} ran without the frozen-layer cache and will run again' if any(stale) else ''))
    if name not in RUN:
        return results
    os.makedirs(folder, exist_ok=True)
    progress_dir = os.path.dirname(folder)
    states = []
    for i, s in enumerate(runs):
        ckpt_path = os.path.join(folder, names[i] + '.ckpt.pt')
        expected = ((s['layers'] or GLUE_TASKS[s['task']]['layers'])[0]
                    if s['task'] in ('rte', 'mrpc') and use_cache else 0)
        if os.path.exists(ckpt_path) and not results[i]:
            saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state']
            states.append(f'continues after round {saved["round"]}' if saved.get('cached_layers', 0) == expected
                          or s['task'] not in ('rte', 'mrpc') else 'starts over: its checkpoint used another cache setting')
        else:
            states.append('runs again: it ran without the frozen-layer cache' if stale[i] else 'waiting')
    status = display(Markdown(' '), display_id=True)
    chart = display(Markdown(' '), display_id=True)
    note = display(Markdown(' '), display_id=True)
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 3.4))
    plt.close(fig)

    for k, i in enumerate(todo + [None], 1):
        if i is not None:
            states[i] = '▶ training now'
        try:
            status.update(Markdown(
                f'**{name}** (entry {RUN.index(name) + 1} of {len(RUN)} in `RUN`): '
                f'{sum(r is not None for r in results)} of {len(runs)} runs done\n\n| | run | state |\n|--:|:--|:--|\n'
                + '\n'.join(f'| {j + 1} | `{rn}` | '
                            + (f'✓ done: validation {r["final_val"]:.2f}, test {r["final_test"]:.2f}, '
                               f'{r["seconds"] / 60:.0f} min' if r else state) + ' |'
                            for j, (rn, r, state) in enumerate(zip(names, results, states)))))
        except Exception as e:
            print(f'  (the table of runs could not be shown: {e})')
        if i is None:
            break
        s, run_name = runs[i], names[i]
        print(f'[{k}/{len(todo)}] {run_name}')
        out_path, ckpt_path = os.path.join(folder, run_name + '.json'), os.path.join(folder, run_name + '.ckpt.pt')
        lora_layers, rank = tuple(s['layers'] or GLUE_TASKS[s['task']]['layers']), s['rank'] or RANK
        want = (s['task'], lora_layers, rank, s['prec'] or PRECISION, ATTENTION, PADDING, LAYER_CACHE)
        if lab is None or lab.get('key') != want:
            lab = model = mods = data = None
            lab = load_task(s['task'], precision=want[3], layers=lora_layers, rank=rank)
        model, mods, data, task = lab['model'], lab['mods'], lab['data'], GLUE_TASKS[s['task']]
        cached_now = lab['cache']['first'] if lab['cache'] else 0
        if not cached_now and s['task'] in ('rte', 'mrpc') and use_cache and lora_layers[0] > 0:
            raise RuntimeError(f'the frozen-layer cache is off for {s["task"].upper()} (the lines above say why), and '
                               'its runs need it, so the notebook stops here')

        n_train = data['train']['n']
        holdout = np.random.default_rng(12345).permutation(n_train)
        n_val = min(int(round(VAL_FRACTION * n_train)), VAL_MAX)
        train_idx, val_idx, test_idx = np.sort(holdout[n_val:]), np.sort(holdout[:n_val]), np.arange(data['test']['n'])
        if s['evalcap']:
            val_idx, test_idx = val_idx[:s['evalcap']], test_idx[:s['evalcap']]
        rng = np.random.default_rng([s['seed'], 0])
        if s['split'] == 'iid':
            parts = [np.sort(p) for p in np.array_split(rng.permutation(train_idx), s['clients'])]
        else:
            y_train = lab['labels'][train_idx]
            for attempt in range(1000):
                parts = [[] for _ in range(s['clients'])]
                for label in np.unique(y_train):
                    members = rng.permutation(train_idx[y_train == label])
                    shares = rng.dirichlet(np.full(s['clients'], float(s['split'][3:])))
                    for c, chunk in enumerate(np.split(members, (np.cumsum(shares) * len(members)).astype(np.int64)[:-1])):
                        parts[c].extend(chunk.tolist())
                if min(len(p) for p in parts) >= MIN_CLIENT_SIZE:
                    break
            else:
                raise RuntimeError('no Dirichlet split with every client above the minimum size')
            parts = [np.sort(np.array(p, dtype=np.int64)) for p in parts]
        N, sizes = len(parts), [len(p) for p in parts]
        rounds = s['rounds'] or max(1, int(round(task['rounds3'] * 3 / s['clients'] / s['p'] * s['frac'])))
        steps, bs = s['steps'] or LOCAL_STEPS, s['bs'] or task['bs']
        eval_every = max(1, rounds // 15)

        g = torch.Generator().manual_seed(1000 + s['seed'])
        A0 = [((torch.rand(m.lora_A.shape, generator=g) * 2 - 1) / math.sqrt(m.lora_A.shape[1])).to(device) for m in mods]
        B0 = [torch.zeros(m.lora_B.shape, device=device) for m in mods]
        with torch.no_grad():
            for head in (model.classifier.dense, model.classifier.out_proj):
                head.weight.copy_(torch.randn(head.weight.shape, generator=g) * model.config.initializer_range)
                head.bias.zero_()
        heads = [model.classifier.dense.weight, model.classifier.dense.bias, model.classifier.out_proj.weight,
                 model.classifier.out_proj.bias]
        H0 = [h.detach().clone() for h in heads] if s['head'] else []
        nA, nB, nH = sum(a.numel() for a in A0), sum(b.numel() for b in B0), sum(h.numel() for h in H0)
        scaler = torch.amp.GradScaler(device.type, init_scale=2.0 ** 12, enabled=lab['scaler_on'])
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False) if os.path.exists(ckpt_path) else None
        if ck and any(ck['spec'].get(key, SPEC[key]) != value for key, value in s.items()):
            raise RuntimeError(f'{ckpt_path} belongs to a different run; delete it to start that run over')
        if ck and ck['state'].get('cached_layers', 0) != cached_now:
            print('  its checkpoint was made with another frozen-layer cache setting, so this run starts over')
            ck = None
        if ck:
            st = dict(ck['state'], **{key: [x.to(device) for x in ck['state'].get(key, [])]
                                      for key in ('A', 'B', 'vA', 'vB', 'H')})
            if lab['scaler_on'] and st['scaler']:
                scaler.load_state_dict(st['scaler'])
            print(f'  resuming after round {st["round"]} of {rounds}')
        else:
            st = dict(round=0, A=A0, B=B0, H=H0, vA=[torch.zeros_like(a) for a in A0],
                      vB=[torch.zeros_like(b) for b in B0], stream=(np.zeros(N, np.int64), np.zeros(N, np.int64)),
                      ver=np.zeros(2, np.int64), ver_client=np.zeros((N, 2), np.int64), bytes=0, client_rounds=0,
                      seconds=0.0, loss_scale=1024.0 if lab['amp'] == torch.float16 else 1.0, good_steps=0, scaler={},
                      cached_layers=cached_now,
                      hist=dict(eval_round=[], val=[], test=[], minutes=[], loss=[], agg_err=[], upd_norm=[],
                                client_norm=[], joined=[]))
        print(f'  {N} clients with {min(sizes)}-{max(sizes)} examples, {rounds} rounds of {steps} steps (batch {bs}), '
              f'learning rate {s["lr"]:g}')

        chance = 100.0 * float(torch.bincount(data['test']['labels'][torch.as_tensor(test_idx, device=device)]).max()
                               ) / len(test_idx)
        paper = (PAPER.get((s['task'], s['split'], N), {}).get(s['method']) if s['p'] >= 1 and s['frac'] == 1
                 and s['rounds'] is None and not (s['mom'] or s['prox'] or s['cdp'] or s['rdp']) else None)
        setup_text = ((f'frozen-layer cache on (layers 0-{cached_now - 1})' if cached_now else 'no frozen-layer cache')
                      + f', {lab["precision"]}, {lab["attention"]} attention')
        color, r_start, last_note, last_draw, warned = COLOR[s['method']], st['round'], 0.0, 0.0, False
        lines = [f'**{run_name}**: starting ' + (f'after round {r_start} of {rounds}' if st['hist']['eval_round']
                                                  else f'at round 0 of {rounds}'), setup_text]
        try:
            note.update(Markdown('  \n'.join(lines)))
        except Exception as e:
            print(f'  (the progress line could not be shown: {e})')
            warned = True

        t0 = last_save = time.time()
        spent = st['seconds']
        try:
            for rnd in range(st['round'] + 1 if st['hist']['eval_round'] else 0, rounds + 1):
                hist = copy.deepcopy(st['hist'])
                new = dict(st, hist=hist)
                if rnd > 0:
                    if s['p'] >= 1:
                        join = np.arange(N)
                    else:
                        draw = np.random.default_rng([s['seed'], 1, rnd])
                        join = np.flatnonzero(draw.random(N) < s['p'])
                        while len(join) == 0 and not s['cdp']:
                            join = np.flatnonzero(draw.random(N) < s['p'])
                    tA, tB = dict(fedavg=(True, True), ffa=(False, True), rolora=(rnd % 2 == 0, rnd % 2 == 1),
                                  rolora_block2=((rnd - 1) // 2 % 2 == 1, (rnd - 1) // 2 % 2 == 0))[s['method']]
                    # tag 'warm<K>' (our change): RoLoRA trains only B in the first K rounds, then A, B, A, B, ...
                    if str(s['tag'] or '').startswith('warm') and s['method'] == 'rolora':
                        K = int(s['tag'][4:])
                        tA, tB = (False, True) if rnd <= K else ((rnd - K) % 2 == 1, (rnd - K) % 2 == 0)
                    # tag 'stall<tau>': train both matrices, then freeze A once the relative improvement of the training
                    # loss falls below tau after 5 rounds, the switch rule of ReverseAdaptive (arXiv 2609.13512)
                    if str(s['tag'] or '').startswith('stall') and s['method'] == 'rolora':
                        L, tau = st['hist']['loss'], float(s['tag'][5:])
                        stalled = any((L[k - 1] - L[k]) / L[k - 1] < tau for k in range(5, len(L)))
                        tA, tB = not stalled, True
                    # tag 'sw<v>' (our change): train both matrices, as FedAvg-LoRA does, until an evaluation reaches v%
                    # validation accuracy, and alternate from then on; 'swf<v>' freezes A from then on instead
                    if str(s['tag'] or '').startswith('sw') and s['method'] == 'rolora':
                        freeze = s['tag'][2] == 'f'
                        if max(st['hist']['val'], default=0.0) < float(s['tag'][3 if freeze else 2:]):
                            tA, tB = True, True
                        elif freeze:
                            tA, tB = False, True
                    pos, epoch = st['stream'][0].copy(), st['stream'][1].copy()
                    ver, ver_client = st['ver'].copy(), st['ver_client'].copy()
                    sumA = [torch.zeros_like(a) for a in st['A']] if tA else None
                    sumB = [torch.zeros_like(b) for b in st['B']] if tB else None
                    sumH = [torch.zeros_like(h) for h in st['H']]
                    keep = [] if tA and tB else None
                    norms, client_losses, sent, shuffles = [], [], 0, {}
                    dp_scale, dp_good = st['loss_scale'], st['good_steps']

                    for jc, c in enumerate(join.tolist()):
                        # tag 'leak<N>' (as in the authors' released code): from round 2 on, a client starts the matrix it
                        # trains from where the client before it stopped, in chains of N clients
                        chained = rnd > 1 and str(s['tag'] or '').startswith('leak') and jc % int(s['tag'][4:]) > 0
                        for m, a, b in zip(mods, st['A'], st['B']):
                            with torch.no_grad():
                                if not (chained and tA):
                                    m.lora_A.copy_(a)
                                if not (chained and tB):
                                    m.lora_B.copy_(b)
                            m.lora_A.requires_grad_(tA)
                            m.lora_B.requires_grad_(tB)
                        for p, h in zip(heads, st['H']):
                            with torch.no_grad():
                                p.copy_(h)
                            p.requires_grad_(True)
                        params = (([m.lora_A for m in mods] if tA else []) + ([m.lora_B for m in mods] if tB else [])
                                  + (heads if st['H'] else []))
                        anchors = (list(st['A']) if tA else []) + (list(st['B']) if tB else []) + list(st['H'])
                        # tag 'lra<k>' multiplies the rate of the rounds that train only A by k (RoLoRA's A-rounds)
                        lr_a = float(s['tag'][3:]) if str(s['tag'] or '').startswith('lra') and tA and not tB else 1.0
                        # tag 'adam' (our change): AdamW on the clients instead of SGD, started anew for every client and
                        # round. Two tests of which part of it helps: 'rms' is AdamW without momentum (beta1 = 0), and
                        # 'sgdm' is SGD with momentum 0.9
                        make_opt = torch.optim.AdamW if s['tag'] in ('adam', 'rms') else torch.optim.SGD
                        more = {'rms': dict(betas=(0.0, 0.999)), 'sgdm': dict(momentum=0.9)}.get(s['tag'], {})
                        opt = make_opt(params, lr=s['lr'] * lr_a, weight_decay=WEIGHT_DECAY, **more)
                        # tag 'scl' or 'sclf<floor>' (scaled RoLoRA, our change): in a round that trains one matrix, its gradient
                        # is multiplied by the inverse Gram matrix of the frozen matrix, as in ScaledGD, so the round
                        # changes B A by about as much whatever the sizes of A and B. The frozen matrix is the same on
                        # every client and fixed during the round, so this costs no communication and RoLoRA's
                        # aggregation stays exact. Dividing by 3, the mean squared norm of a row of the initial A, makes
                        # a B-round at the start match plain SGD. The absolute floor limits the step while B is
                        # still small; without it A jumps in round 2. Not used with record-level privacy.
                        gram_inv = None
                        if str(s['tag'] or '').startswith('scl') and tA != tB and not s['rdp']:
                            floor = float(s['tag'][4:]) if s['tag'][3:4] == 'f' else 1e-12
                            gram_inv = []
                            for a, b in zip(st['A'], st['B']):
                                gram = b.T @ b if tA else a @ a.T
                                lam = 0.1 * float(torch.trace(gram)) / gram.shape[0] + floor
                                gram_inv.append(torch.linalg.inv(gram + lam * torch.eye(gram.shape[0], device=gram.device))
                                                / 3)
                        torch.manual_seed(int(np.random.SeedSequence([s['seed'], 4, rnd, c]).generate_state(1)[0]))
                        if s['rdp']:
                            gen = torch.Generator(device=device if device.type in ('cpu', 'cuda') else 'cpu')
                            gen.manual_seed(int(np.random.SeedSequence([s['seed'], 6, rnd, c]).generate_state(1)[0]))
                        total = torch.zeros((), device=device)
                        for step in range(steps):
                            pieces, need = [], bs
                            while need:
                                if (c, int(epoch[c])) not in shuffles:
                                    shuffles[(c, int(epoch[c]))] = np.random.default_rng(
                                        [s['seed'], 3, c, int(epoch[c])]).permutation(len(parts[c]))
                                shuffle = shuffles[(c, int(epoch[c]))]
                                take = min(need, len(shuffle) - int(pos[c]))
                                pieces.append(parts[c][shuffle[pos[c]:pos[c] + take]])
                                pos[c] += take
                                need -= take
                                if pos[c] == len(shuffle):
                                    pos[c], epoch[c] = 0, epoch[c] + 1
                            idx = np.concatenate(pieces)
                            if s['rdp']:
                                for m in mods:
                                    m.capture = {}
                            losses = F.cross_entropy(logits_of(lab, 'train', idx).float(),
                                                     data['train']['labels'][torch.as_tensor(idx, device=device)],
                                                     reduction='none')
                            if s['rdp']:
                                clip, noise = s['rdp']
                                (losses.sum() * dp_scale).backward()
                                per_A, per_B = [], []
                                sq = torch.zeros(len(idx), device=device)
                                for m in mods:
                                    cap, m.capture = m.capture, None
                                    grad_out = cap['g'].float() / dp_scale
                                    if tA:
                                        per_A.append(torch.einsum('btr,bti->bri', grad_out @ m.lora_B.detach(),
                                                                  cap['x'].float()) * m.scaling)
                                        sq += per_A[-1].pow(2).sum((1, 2))
                                    if tB:
                                        per_B.append(torch.einsum('bto,btr->bor', grad_out, cap['z'].float()) * m.scaling)
                                        sq += per_B[-1].pow(2).sum((1, 2))
                                opt.zero_grad(set_to_none=True)
                                if bool(torch.isfinite(sq).all()):
                                    factor = (clip / (sq.sqrt() + 1e-12)).clamp(max=1.0)
                                    for p, anchor, per in zip(params, anchors, per_A + per_B):
                                        grad = (factor.view(-1, 1, 1) * per).sum(0)
                                        draw = torch.randn(grad.shape, generator=gen, device=gen.device).to(grad.device)
                                        grad = (grad + noise * clip * draw) / len(idx)
                                        if s['prox']:
                                            grad = grad + s['prox'] * (p.detach() - anchor)
                                        p.grad = grad
                                    opt.step()
                                    opt.zero_grad(set_to_none=True)
                                    dp_good += 1
                                    if lab['amp'] == torch.float16 and dp_good % 500 == 0:
                                        dp_scale = min(dp_scale * 2, 2.0 ** 16)
                                else:
                                    dp_scale, dp_good = dp_scale / 2, 0
                            else:
                                loss = losses.mean()
                                if s['prox']:
                                    loss = loss + 0.5 * s['prox'] * sum((p - anchor).pow(2).sum()
                                                                        for p, anchor in zip(params, anchors))
                                scaler.scale(loss).backward()
                                if gram_inv is not None:
                                    scaler.unscale_(opt)
                                    with torch.no_grad():
                                        for m, P in zip(mods, gram_inv):
                                            if tA and m.lora_A.grad is not None:
                                                m.lora_A.grad.copy_(P @ m.lora_A.grad)
                                            elif tB and m.lora_B.grad is not None:
                                                m.lora_B.grad.copy_(m.lora_B.grad @ P)
                                scaler.step(opt)
                                scaler.update()
                                opt.zero_grad(set_to_none=True)
                            total += losses.detach().mean()

                        dA = [m.lora_A.detach() - a for m, a in zip(mods, st['A'])] if tA else None
                        dB = [m.lora_B.detach() - b for m, b in zip(mods, st['B'])] if tB else None
                        dH = [p.detach() - h for p, h in zip(heads, st['H'])]
                        for m in mods:
                            m.lora_A.requires_grad_(False)
                            m.lora_B.requires_grad_(False)
                            m.capture = None
                        for p in heads:
                            p.requires_grad_(False)
                        client_losses.append(float(total) / steps)
                        norm = math.sqrt(float(torch.stack([x.pow(2).sum() for x in (dA or []) + (dB or [])]).sum()))
                        norms.append(norm)
                        if keep is not None:
                            keep.append((dA, dB))
                        if s['cdp']:
                            f = min(1.0, s['cdp'][0] / (norm + 1e-12))
                            dA = [x * f for x in dA] if tA else None
                            dB = [x * f for x in dB] if tB else None
                        for acc, upd in ((sumA, dA), (sumB, dB), (sumH, dH)):
                            if acc is not None:
                                for x, delta in zip(acc, upd):
                                    x.add_(delta)
                        sent += 4 * (nA * int(ver_client[c, 0] != ver[0]) + nB * int(ver_client[c, 1] != ver[1])
                                     + nA * tA + nB * tB + 2 * nH)
                        ver_client[c] = ver

                        if time.time() - last_note > 2:
                            try:
                                done_now = rnd - 1 + (jc + 1) / len(join)
                                left = (time.time() - t0) / (done_now - r_start) * (rounds - done_now)
                                bar, later = int(20 * done_now / rounds), len(todo) - k
                                lines = [
                                    f'**{run_name}** {"█" * bar}{"░" * (20 - bar)} round {rnd} of {rounds}, client '
                                    f'{jc + 1} of {len(join)}',
                                    f'{(spent + time.time() - t0) / 60:.1f} min so far, about {left / 60:.0f} min left in '
                                    f'this run' + (f', then about {later * (spent + time.time() - t0 + left) / 3600:.1f} h '
                                                   f'for the {later} runs of {name} after it' if later else ''),
                                    (f'last evaluation (round {hist["eval_round"][-1]}): validation {hist["val"][-1]:.2f}, '
                                     f'test {hist["test"][-1]:.2f}; ' if hist['eval_round'] else '')
                                    + (f'training loss {hist["loss"][-1]:.3f}; ' if hist['loss'] else '') + setup_text
                                    + f'; updated {time.strftime("%H:%M", time.gmtime(time.time() + CLOCK_OFFSET * 3600))}'
                                    + f' (UTC+{CLOCK_OFFSET:g})']
                                note.update(Markdown('  \n'.join(lines)))
                            except Exception as e:
                                if not warned:
                                    print(f'  (the progress line could not be shown: {e})')
                                    warned = True
                            last_note = time.time()

                    if s['cdp']:
                        seed_cdp = int(np.random.SeedSequence([s['seed'], 5, rnd]).generate_state(1)[0])
                        gen_cdp = torch.Generator().manual_seed(seed_cdp)
                        std = s['cdp'][0] * s['cdp'][1]
                        if tA:
                            sumA = [x + std * torch.randn(x.shape, generator=gen_cdp).to(x.device) for x in sumA]
                        if tB:
                            sumB = [x + std * torch.randn(x.shape, generator=gen_cdp).to(x.device) for x in sumB]
                        denom = s['p'] * N
                    else:
                        denom = max(len(join), 1)
                    A, B, vA, vB = st['A'], st['B'], st['vA'], st['vB']
                    H = [h + x / denom for h, x in zip(st['H'], sumH)]
                    step2 = 0.0
                    if tA:
                        vA = [s['mom'] * v + x / denom for v, x in zip(vA, sumA)]
                        A = [a + s['slr'] * v for a, v in zip(A, vA)]
                        step2 += sum(float((s['slr'] * v).pow(2).sum()) for v in vA)
                        ver[0] = rnd
                    if tB:
                        vB = [s['mom'] * v + x / denom for v, x in zip(vB, sumB)]
                        B = [b + s['slr'] * v for b, v in zip(B, vB)]
                        step2 += sum(float((s['slr'] * v).pow(2).sum()) for v in vB)
                        ver[1] = rnd

                    agg_err = 0.0
                    if keep:
                        gap2 = upd2 = 0.0
                        for j in range(len(mods)):
                            dAs, dBs = torch.stack([d[0][j] for d in keep]), torch.stack([d[1][j] for d in keep])
                            nk, rows_out, r = len(keep), dBs.shape[1], dBs.shape[2]
                            cA, cB = dAs - dAs.mean(0), dBs - dBs.mean(0)
                            U, V = cB.permute(1, 0, 2).reshape(rows_out, nk * r) / nk, cA.reshape(nk * r, -1)
                            gap2 += float(((U.T @ U) * (V @ V.T)).sum())
                            U = torch.cat([dBs.mean(0), st['B'][j], dBs.permute(1, 0, 2).reshape(rows_out, nk * r) / nk], 1)
                            V = torch.cat([st['A'][j], dAs.mean(0), dAs.reshape(nk * r, -1)], 0)
                            upd2 += float(((U.T @ U) * (V @ V.T)).sum())
                        agg_err = math.sqrt(max(gap2, 0.0) / max(upd2, 1e-30))
                    hist['loss'].append(float(np.mean(client_losses)) if client_losses else float('nan'))
                    hist['agg_err'].append(agg_err)
                    hist['upd_norm'].append(math.sqrt(step2))
                    hist['client_norm'].append(float(np.median(norms)) if norms else float('nan'))
                    hist['joined'].append(len(join))
                    new.update(round=rnd, A=A, B=B, H=H, vA=vA, vB=vB, stream=(pos, epoch), ver=ver,
                               ver_client=ver_client, bytes=st['bytes'] + sent,
                               client_rounds=st['client_rounds'] + len(join), loss_scale=dp_scale, good_steps=dp_good,
                               scaler=scaler.state_dict())

                if rnd % eval_every == 0 or rnd == rounds:
                    with torch.no_grad():
                        for m, a, b in zip(mods, new['A'], new['B']):
                            m.lora_A.copy_(a)
                            m.lora_B.copy_(b)
                        for p, h in zip(heads, new['H']):
                            p.copy_(h)
                    model.eval()
                    accuracy = []
                    for part, chosen in (('train', val_idx), ('test', test_idx)):
                        by_length = chosen[np.argsort(data[part]['lengths'][chosen], kind='stable')]
                        hits = 0
                        with torch.no_grad():
                            for start in range(0, len(by_length), EVAL_BS):
                                chunk = by_length[start:start + EVAL_BS]
                                pred = logits_of(lab, part, chunk).argmax(-1)
                                hits += int((pred == data[part]['labels'][torch.as_tensor(chunk, device=device)]).sum())
                        accuracy.append(100.0 * hits / len(by_length) if len(by_length) else float('nan'))
                    model.train()
                    hist['eval_round'].append(rnd)
                    hist['val'].append(accuracy[0])
                    hist['test'].append(accuracy[1])
                    hist['minutes'].append((spent + time.time() - t0) / 60)
                    print(f'    round {rnd:>3}/{rounds}  loss ' + (f'{hist["loss"][-1]:.3f}' if hist['loss'] else '  -  ')
                          + f'  val {accuracy[0]:6.2f}  test {accuracy[1]:6.2f}  ({hist["minutes"][-1]:.1f} min)')
                st = new

                if hist['eval_round'] and (hist['eval_round'][-1] == rnd or time.time() - last_draw > 30):
                    try:
                        curve = np.array(hist['loss'], dtype=float)
                        ax_acc.clear()
                        ax_acc.plot(hist['eval_round'], hist['val'], '--o', color=color, lw=1.5, ms=3, label='validation')
                        ax_acc.plot(hist['eval_round'], hist['test'], '-o', color=color, ms=3, label='test')
                        ax_acc.axhline(chance, color=INK2, lw=1, ls=':', label='always the most common label')
                        if paper:
                            ax_acc.axhline(paper, color=INK, lw=1, ls='-.', label='the paper')
                        ax_acc.set(xlim=(0, rounds), ylim=(0, 100), xlabel='round', ylabel='accuracy (%)',
                                   title='accuracy')
                        ax_acc.legend(loc='lower right')
                        fig.suptitle(f'{name}: {run_name}, round {rnd} of {rounds}', x=0.01, ha='left', fontsize=11)
                        finite = np.isfinite(curve)
                        ax_loss.clear()
                        ax_loss.plot(np.arange(1, len(curve) + 1), np.where(finite, curve, np.nan), color=color)
                        ax_loss.axhline(math.log(task['labels']), color=INK2, lw=1, ls=':', label='guessing at random')
                        ax_loss.set(xlim=(0, rounds), xlabel='round', ylabel='training loss',
                                    title='training loss' + ('' if finite.all() else ', not finite in some rounds'))
                        ax_loss.legend(loc='upper right')
                        fig.tight_layout()
                        chart.update(fig)
                        if hist['eval_round'][-1] == rnd:
                            fig.savefig(os.path.join(progress_dir, 'progress.png'), dpi=100, facecolor='white')
                        pathlib.Path(progress_dir, 'progress.txt').write_text('\n'.join(lines).replace('**', '') + '\n')
                    except Exception as e:
                        if not warned:
                            print(f'  (the live chart could not be drawn: {e})')
                            warned = True
                    last_draw = time.time()

                out_of_time = deadline is not None and time.time() > deadline
                if 0 < rnd < rounds and (out_of_time or time.time() - last_save > CKPT_SECONDS):
                    state = {key: [x.cpu() for x in st[key]] for key in ('A', 'B', 'vA', 'vB', 'H')}
                    torch.save(dict(spec=s, state=dict(st, seconds=spent + time.time() - t0, **state)), ckpt_path + '.tmp')
                    os.replace(ckpt_path + '.tmp', ckpt_path)
                    last_save = time.time()
                    if out_of_time:
                        raise TimeoutError(f'{run_name} paused after round {rnd} of {rounds}; '
                                           'run all cells again to continue')
        except KeyboardInterrupt:
            state = {key: [x.cpu() for x in st[key]] for key in ('A', 'B', 'vA', 'vB', 'H')}
            torch.save(dict(spec=s, state=dict(st, seconds=spent + time.time() - t0, **state)), ckpt_path + '.tmp')
            os.replace(ckpt_path + '.tmp', ckpt_path)
            print(f'{run_name} stopped; running all cells again continues it from round {st["round"] + 1}')
            raise

        h, p_join = st['hist'], min(1.0, s['p'])
        eps = None
        if s['cdp']:
            eps = epsilon(p_join, s['cdp'][1], rounds)
        elif s['rdp']:
            eps = epsilon(min(1.0, bs / min(sizes)), s['rdp'][1], int(round(rounds * p_join * steps)))
        res = dict(name=run_name, spec=s, task=s['task'], clients=N, rounds=rounds, local_steps=steps, batch_size=bs,
                   rank=lab['rank'], alpha=ALPHA, lora_dropout=LORA_DROPOUT, weight_decay=WEIGHT_DECAY, max_len=MAX_LEN,
                   lora_layers=list(range(*lab['layers'])), params_A=nA, params_B=nB, params_head=nH,
                   examples_per_client=sizes, val_size=len(val_idx), test_size=len(test_idx),
                   bytes_per_client_round=st['bytes'] / max(st['client_rounds'], 1), client_rounds=st['client_rounds'],
                   epsilon=eps, delta=DELTA if eps is not None else None, device=str(device),
                   gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None, precision=lab['precision'],
                   attention=lab['attention'], padding=lab['padding'],
                   cached_layers=lab['cache']['first'] if lab['cache'] else 0,
                   versions=dict(torch=torch.__version__, transformers=transformers.__version__),
                   seconds=spent + time.time() - t0, final_val=h['val'][-1], final_test=h['test'][-1], **h)
        with open(out_path + '.tmp', 'w') as f:
            json.dump(res, f)
        os.replace(out_path + '.tmp', out_path)
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        print(f'  done: test {h["test"][-1]:.2f}, val {h["val"][-1]:.2f}, {res["seconds"] / 60:.1f} min')
        results[i] = res
    return results


# %% [markdown]
# ## Check and speed benchmark
# ### 12. Check
# `check`: a quick test of every part on this GPU. The toy model's 3-round test ran in cell 6; here come the privacy
# accountant, RTE with RoBERTa-Large and the cache, two-round runs of each method (with momentum, FedProx, both kinds
# of privacy and a trained classifier head) with the live chart, and runs that pause and resume (with the head frozen
# and trained), which must give the same numbers as runs that go straight through. Run it first, and again after
# switching to another type of GPU; it takes a few minutes, so it can stay in `RUN`.

# %% run
CHECK_RUNS = (('fedavg', {}), ('ffa', {}), ('rolora', {}), ('rolora', dict(mom=0.9, slr=0.1, prox=0.01)),
              ('fedavg', dict(cdp=[0.5, 0.5])), ('rolora', dict(rdp=[1.0, 0.5])), ('rolora', dict(head='train')),
              ('rolora_block2', dict(rounds=4)), ('rolora', dict(layers=[22, 24], rank=8)))

if 'check' in RUN:
    check_start = time.time()
    toy_check = json.loads(pathlib.Path(check_dir, 'toy', 'check.json').read_text())
    if not all(math.isfinite(v) for v in toy_check['test'][-1]):
        raise RuntimeError('the toy model produced NaN')
    print('[1/5] toy model, test accuracy after 3 rounds: '
          + ', '.join(f'{c["name"]} {v:.1f}' for c, v in zip(toy_check['configs'], toy_check['test'][-1])))
    check_eps = epsilon(0.2, 1.0, 60)
    print(f'[2/5] privacy accountant: client-level privacy with 20% of the clients per round, noise multiplier 1 and '
          f'60 rounds gives epsilon {check_eps:.2f} at delta 1e-6')

    print('[3/5] RoBERTa-Large on RTE: data, model, LoRA, frozen-layer cache')
    lab = None
    lab = load_task('rte')
    nA = sum(m.lora_A.numel() for m in lab['mods'])
    nB = sum(m.lora_B.numel() for m in lab['mods'])
    print(f'      {lab["data"]["train"]["n"]} training and {lab["data"]["test"]["n"]} test examples; LoRA on W_q and W_v '
          f'of layers 16-23: {nA:,} numbers in A and {nB:,} in B; frozen-layer cache {"on" if lab["cache"] else "off"}')
    if lab['cache'] is None and LAYER_CACHE != 'off' and device.type == 'cuda':
        raise RuntimeError('the frozen-layer cache should be on for RTE (the lines above say why it is not); without it '
                           'RTE and MRPC train much more slowly, so the check stops here')

    print('[4/5] short federated runs: 3 clients, 2 rounds of 3 local steps, 96 evaluation examples')
    check_runs = [dict(SPEC, task='rte', clients=3, method=m, lr=0.01, rounds=2, steps=3, evalcap=96, **extra)
                  for m, extra in CHECK_RUNS]
    check_results = train_runs('check', check_runs, os.path.join(check_dir, 'glue'))
    for r in check_results:
        if not all(math.isfinite(v) for v in r['loss']):
            raise RuntimeError(f'{r["name"]}: the training loss is not finite')
        print(f'      {r["name"]}: {r["bytes_per_client_round"] / 1000:.1f} kB per client and round, {r["seconds"]:.0f} s')
    if not os.path.exists(os.path.join(check_dir, 'progress.png')):
        raise RuntimeError('the live chart was not drawn (the lines above say why)')
    frozen_head = check_results[CHECK_RUNS.index(('rolora', {}))]
    trained_head = check_results[CHECK_RUNS.index(('rolora', dict(head='train')))]
    if trained_head['loss'] == frozen_head['loss'] or not trained_head['params_head']:
        raise RuntimeError('the run that trains the classifier head trained exactly like the run that does not')
    print(f'      the trained classifier head ({trained_head["params_head"]:,} numbers) changed the training loss')
    block = check_results[CHECK_RUNS.index(('rolora_block2', dict(rounds=4)))]
    if [n > 0 for n in block['upd_norm']] != [True] * 4:
        raise RuntimeError('the B, B, A, A schedule did not train one matrix in each of its 4 rounds')
    small = check_results[CHECK_RUNS.index(('rolora', dict(layers=[22, 24], rank=8)))]
    if small['params_A'] != 2 * 2 * 8 * 1024 or small['lora_layers'] != [22, 23] or small['rank'] != 8:
        raise RuntimeError('the run with LoRA of rank 8 on layers 22-23 did not get that LoRA')
    print(f'      the B, B, A, A schedule trained in each round, and LoRA of rank 8 on layers 22-23 has '
          f'{small["params_A"]:,} numbers in A')

    print('[5/5] pause and resume, with the classifier head frozen and trained')
    resume_gaps = []
    for extra in ({}, dict(head='train')):
        straight = dict(SPEC, task='rte', clients=3, method='rolora', lr=0.01, rounds=3, steps=2, evalcap=96,
                        tag='straight', **extra)
        straight_result = train_runs('check', [straight], os.path.join(check_dir, 'glue'))[0]
        deadline, saved_deadline = time.time(), deadline
        paused = False
        try:
            train_runs('check', [dict(straight, tag='resume')], os.path.join(check_dir, 'glue'))
        except TimeoutError as e:
            paused = True
            print('     ', e)
        deadline = saved_deadline
        resumed = train_runs('check', [dict(straight, tag='resume')], os.path.join(check_dir, 'glue'))[0]
        resume_gaps.append(max(abs(x - y) for x, y in zip(straight_result['loss'], resumed['loss'])))
        if (not paused or resumed['eval_round'] != [0, 1, 2, 3] or len(resumed['loss']) != 3
                or resume_gaps[-1] > 1e-3):
            raise RuntimeError('pause and resume did not continue the run correctly')
    resume_gap = max(resume_gaps)
    print(f'      ok: the training loss differs from the runs without a pause by at most {resume_gap:.1e}')

    check_summary = dict(when=time.strftime('%Y-%m-%d %H:%M'), machine=machine,
                         minutes=(time.time() - check_start + toy_check['seconds']) / 60,
                         toy={c['name']: v for c, v in zip(toy_check['configs'], toy_check['test'][-1])},
                         epsilon=check_eps, params_A=nA, params_B=nB, cache=lab['cache'] is not None,
                         cache_info={key: lab['cache'][key] for key in ('gb', 'seconds', 'err')} if lab['cache'] else None,
                         runs={r['name']: dict(kB=r['bytes_per_client_round'] / 1000, test=r['final_test'],
                                               seconds=r['seconds']) for r in check_results},
                         resume_gap=resume_gap)
    with open(os.path.join(check_dir, 'summary.json'), 'w') as f:
        json.dump(check_summary, f)
    print(f'\ncheck passed in {check_summary["minutes"]:.1f} min'
          + ('' if len(RUN) > 1 else '. Next: add bench, rte_tune and the other experiments to RUN.'))


# %% [markdown]
# ### 13. Speed benchmark
# `bench`: for RTE, MRPC and MNLI, the time of one training step (batch 32, LoRA's B trained) as each speed-up is
# added: mixed precision, fused attention, dynamic padding (the idea of the DCP paper) and the cached frozen layers
# (from the PEFT lecture). It also measures one evaluation and gives the hours a full run takes on this GPU. The table
# is saved in `OUT_DIR` with the GPU's name after each task, and the tasks already measured on this type of GPU are
# skipped, so `bench` can stay in `RUN`.

# %% run
BENCH_VARIANTS = (
    ('fp32, standard attention, padded to 128', 'fp32', 'eager', 'max', 'off'),
    ('+ mixed precision', 'auto', 'eager', 'max', 'off'),
    ('+ fused attention (SDPA)', 'auto', 'sdpa', 'max', 'off'),
    ('+ dynamic padding (DCP idea)', 'auto', 'sdpa', 'batch', 'off'),
    ('+ cached frozen layers (PEFT lecture)', 'auto', 'sdpa', 'batch', 'auto'),
)
bench_path = os.path.join(OUT_DIR, f'bench_{machine.split(";")[0].split(",")[0].replace(" ", "_")}.json')
bench = json.loads(pathlib.Path(bench_path).read_text()) if os.path.exists(bench_path) else {}
if bench.get('variants') != [v[0] for v in BENCH_VARIANTS]:
    bench = dict(machine=machine, variants=[v[0] for v in BENCH_VARIANTS], tasks={})
bench_todo = [task for task in ('rte', 'mrpc', 'mnli') if task not in bench['tasks']]
print(f'bench: {3 - len(bench_todo)} of 3 tasks measured on this type of GPU')

if 'bench' in RUN and bench_todo:
    if device.type != 'cuda':
        raise RuntimeError('bench measures an NVIDIA GPU: choose Runtime > Change runtime type > T4 GPU')
    print('bench on', machine)
    for task in bench_todo:
        cfg = GLUE_TASKS[task]
        total_steps = cfg['rounds3'] * 3 * LOCAL_STEPS
        print(f'\n{task.upper()}: one local step of batch {cfg["bs"]} (LoRA on layers {cfg["layers"][0]}-'
              f'{cfg["layers"][1] - 1}); a run has {total_steps:,} steps and about 16 evaluations')
        rows = []
        for label, precision, attention, padding, layer_cache in BENCH_VARIANTS:
            lab = None
            lab = load_task(task, precision, attention, padding, layer_cache)
            if layer_cache != 'off' and lab['cache'] is None:
                print(f'  {label:<40} skipped: no frozen-layer cache (the line above says why)')
                continue
            g = torch.Generator().manual_seed(1000)
            with torch.no_grad():
                for m in lab['mods']:
                    m.lora_A.copy_((torch.rand(m.lora_A.shape, generator=g) * 2 - 1) / math.sqrt(m.lora_A.shape[1]))
                    m.lora_B.zero_()
            for m in lab['mods']:
                m.lora_B.requires_grad_(True)
            opt = torch.optim.SGD([m.lora_B for m in lab['mods']], lr=0.01, weight_decay=WEIGHT_DECAY)
            scaler = torch.amp.GradScaler('cuda', init_scale=2.0 ** 12, enabled=lab['scaler_on'])
            n_train = lab['data']['train']['n']
            order = np.random.default_rng([0, 3, 0, 0]).permutation(n_train)
            torch.manual_seed(0)
            for step in range(23):
                if step == 3:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.time()
                idx = order[step * cfg['bs']:(step + 1) * cfg['bs']]
                loss = F.cross_entropy(logits_of(lab, 'train', idx).float(),
                                       lab['data']['train']['labels'][torch.as_tensor(idx, device=device)])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            ms = (time.time() - t) / 20 * 1000
            for m in lab['mods']:
                m.lora_B.requires_grad_(False)

            holdout = np.random.default_rng(12345).permutation(n_train)
            val_idx = np.sort(holdout[:min(int(round(VAL_FRACTION * n_train)), VAL_MAX)])
            t = time.time()
            lab['model'].eval()
            with torch.no_grad():
                for part, chosen in (('train', val_idx), ('test', np.arange(lab['data']['test']['n']))):
                    by_length = chosen[np.argsort(lab['data'][part]['lengths'][chosen], kind='stable')]
                    for start in range(0, len(by_length), EVAL_BS):
                        logits_of(lab, part, by_length[start:start + EVAL_BS]).argmax(-1)
            torch.cuda.synchronize()
            ev = time.time() - t
            lab['model'].train()
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            hours = (total_steps * ms / 1000 + 16 * ev) / 3600
            rows.append(dict(label=label, ms_per_step=ms, peak_gb=peak, eval_seconds=ev, hours_per_run=hours))
            print(f'  {label:<40}{ms:8.0f} ms/step{peak:7.1f} GB   evaluation {ev:5.1f} s   about {hours:.2f} h per run')
        bench['tasks'][task] = rows
        with open(bench_path + '.tmp', 'w') as f:
            json.dump(bench, f)
        os.replace(bench_path + '.tmp', bench_path)
        print('  saved', bench_path)
    lab = None


# %% [markdown]
# ## Experiments
# Each cell says how many of its runs have finished, and trains the others when its name is in `RUN`.
#
# ### 14. RTE: learning-rate tuning
# `rte_tune`: 20 clients, seed 0 and half the rounds, at every learning rate of the paper's grid (24 runs). Each method
# keeps the rate with the best accuracy on our validation split (the mean of its last three evaluations); a tie goes
# to the lower training loss over the last five rounds. The test set is not used for this.

# %% run
rte_tune = [dict(SPEC, task='rte', clients=20, method=m, lr=lr, frac=0.5) for lr in TUNE_ORDER for m in METHODS]
rte_tune_results = train_runs('rte_tune', rte_tune)
rte_lrs = None
if None not in rte_tune_results:
    rte_lrs = {m: max((r for r in rte_tune_results if r['spec']['method'] == m),
                      key=lambda r: (np.mean(r['val'][-3:]), -np.mean(r['loss'][-5:])))['spec']['lr'] for m in METHODS}
    print('RTE learning rates:', rte_lrs)


# %% [markdown]
# ### 15. RTE: Table 1
# `rte_table1`: 50, 20 and 3 clients for each seed in `SEEDS`, at the chosen learning rates (the paper's Table 1, 9 runs
# per seed). With several seeds, every setting of the first seed runs before the next seed starts.

# %% run
rte_table1 = [dict(SPEC, task='rte', clients=clients, method=m, lr=rte_lrs[m], seed=seed)
              for seed in SEEDS for clients in (50, 20, 3) for m in METHODS] if rte_lrs else []
rte_table1_results = train_runs('rte_table1', rte_table1)


# %% [markdown]
# ### 16. MRPC: learning-rate tuning
# Our new dataset, which the paper does not use: do two sentences from the news mean the same thing? `mrpc_tune`: 20
# clients, seed 0 and half the rounds, at RTE's best learning rate and its two neighbours in the grid, for each method
# (9 runs). FFA-LoRA and RoLoRA answered "same" for every validation pair at all three rates, so for them the training
# loss breaks the tie.

# %% run
mrpc_tune = [dict(SPEC, task='mrpc', clients=20, method=m, lr=lr, frac=0.5) for m in METHODS
             for lr in GLUE_LRS[max(0, GLUE_LRS.index(rte_lrs[m]) - 1):GLUE_LRS.index(rte_lrs[m]) + 2]] if rte_lrs else []
mrpc_tune_results = train_runs('mrpc_tune', mrpc_tune)
mrpc_lrs = None
if mrpc_tune and None not in mrpc_tune_results:
    mrpc_lrs = {m: max((r for r in mrpc_tune_results if r['spec']['method'] == m),
                       key=lambda r: (np.mean(r['val'][-3:]), -np.mean(r['loss'][-5:])))['spec']['lr'] for m in METHODS}
    print('MRPC learning rates:', mrpc_lrs)


# %% [markdown]
# ### 17. MRPC: Table 1
# `mrpc_table1`: 50, 20 and 3 clients for each seed in `SEEDS`, at the chosen learning rates (9 runs per seed). 279 of
# the 408 test pairs mean the same, so always answering "same" scores 68.4%; an accuracy near that means the model
# learned nothing. `RoLoRA_lr_fix.ipynb` already trained seed 0 of FFA-LoRA and RoLoRA at these rates; the cell copies
# those runs from `OUT_DIR/lr_fix/glue`, so they are not trained again.

# %% run
for f in sorted(glob.glob(os.path.join(OUT_DIR, 'lr_fix', 'glue', 'mrpc_*.json'))):
    if not os.path.exists(os.path.join(OUT_DIR, 'glue', os.path.basename(f))):
        shutil.copy(f, os.path.join(OUT_DIR, 'glue'))
        print('copied from lr_fix:', os.path.basename(f))
mrpc_table1 = [dict(SPEC, task='mrpc', clients=clients, method=m, lr=mrpc_lrs[m], seed=seed)
               for seed in SEEDS for clients in (50, 20, 3) for m in METHODS] if mrpc_lrs else []
mrpc_table1_results = train_runs('mrpc_table1', mrpc_table1)


# %% [markdown]
# ### 18. MNLI: learning-rate tuning
# `mnli_tune`: 20 clients, seed 0 and half the rounds, at RTE's best learning rate and its two neighbours in the grid,
# for each method (9 runs). An MNLI run has 2.5 times the steps of an RTE run, and its training set is too large for
# the frozen-layer cache, so MNLI takes the longest.

# %% run
mnli_tune = [dict(SPEC, task='mnli', clients=20, method=m, lr=lr, frac=0.5) for m in METHODS
             for lr in GLUE_LRS[max(0, GLUE_LRS.index(rte_lrs[m]) - 1):GLUE_LRS.index(rte_lrs[m]) + 2]] if rte_lrs else []
mnli_tune_results = train_runs('mnli_tune', mnli_tune)
mnli_lrs = None
if mnli_tune and None not in mnli_tune_results:
    mnli_lrs = {m: max((r for r in mnli_tune_results if r['spec']['method'] == m),
                       key=lambda r: (np.mean(r['val'][-3:]), -np.mean(r['loss'][-5:])))['spec']['lr'] for m in METHODS}
    print('MNLI learning rates:', mnli_lrs)


# %% [markdown]
# ### 19. MNLI: Table 1
# `mnli_table1`: 50, 20 and 3 clients for each seed in `SEEDS`, at the chosen learning rates (9 runs per seed).

# %% run
mnli_table1 = [dict(SPEC, task='mnli', clients=clients, method=m, lr=mnli_lrs[m], seed=seed)
               for seed in SEEDS for clients in (50, 20, 3) for m in METHODS] if mnli_lrs else []
mnli_table1_results = train_runs('mnli_table1', mnli_table1)


# %% [markdown]
# ### 20. MNLI: Dirichlet split
# `mnli_dirichlet`: 10 clients whose labels follow a Dirichlet(0.5) distribution, for each seed in `EXTRA_SEEDS` (the
# paper's Table 2). RoLoRA is unstable at its tuned rate with this split, so it also runs at the next smaller rate of
# the grid (4 runs per seed).

# %% run
dirichlet_rates = ([(m, mnli_lrs[m]) for m in METHODS]
                   + [('rolora', GLUE_LRS[GLUE_LRS.index(mnli_lrs['rolora']) - 1])]) if mnli_lrs else []
mnli_dirichlet = [dict(SPEC, task='mnli', clients=10, method=m, lr=lr, seed=seed, split='dir0.5')
                  for seed in EXTRA_SEEDS for m, lr in dirichlet_rates]
mnli_dirichlet_results = train_runs('mnli_dirichlet', mnli_dirichlet)


# %% [markdown]
# ### 21. Partial participation: RTE
# Our extension: 50 clients that each join a round with probability 1, 0.5 or 0.2, for FedAvg-LoRA, FFA-LoRA and
# RoLoRA, and for RoLoRA and FedAvg-LoRA with server momentum (on the toy model momentum helped FedAvg-LoRA even more
# than RoLoRA). The rounds are divided by the probability, so the expected work stays the same. `rte_partial` uses the
# seeds in `EXTRA_SEEDS` (15 runs per seed); the runs where every client joins, without momentum, are the 50-client
# runs of Table 1 and share their results.

# %% run
partial_methods = (('fedavg', {}), ('ffa', {}), ('rolora', {}), ('rolora', MOMENTUM), ('fedavg', MOMENTUM))
rte_partial = [dict(SPEC, task='rte', clients=50, method=m, lr=rte_lrs[m], seed=seed, p=p, **extra)
               for seed in EXTRA_SEEDS for p in (1.0, 0.5, 0.2) for m, extra in partial_methods] if rte_lrs else []
rte_partial_results = train_runs('rte_partial', rte_partial)


# %% [markdown]
# ### 22. Partial participation: MNLI
# `mnli_partial`: the same on MNLI for each seed in `EXTRA_SEEDS` (15 runs per seed); its runs where every client
# joins, without momentum, are the 50-client runs of MNLI's Table 1.

# %% run
mnli_partial = [dict(SPEC, task='mnli', clients=50, method=m, lr=mnli_lrs[m], seed=seed, p=p, **extra)
                for seed in EXTRA_SEEDS for p in (1.0, 0.5, 0.2) for m, extra in partial_methods] if mnli_lrs else []
mnli_partial_results = train_runs('mnli_partial', mnli_partial)


# %% [markdown]
# ### 23. Differential privacy
# `dp_try`: for each seed in `EXTRA_SEEDS`, RoLoRA on RTE with client-level privacy (DP-FedAvg: 20% of 50 clients per
# round, noise multiplier 1, clipped at the median update size of the same run without noise, which runs first), and
# on MNLI with record-level privacy (DP-SGD: clip 1, noise multiplier 1) and with the same clipping but no noise, and
# FedAvg-LoRA and FFA-LoRA on MNLI with the same record-level privacy (6 runs per seed). The toy model's privacy runs
# are part of `toy`.

# %% run
dp_try = []
if rte_lrs:
    for seed in EXTRA_SEEDS:
        dp_base = dict(SPEC, task='rte', clients=50, method='rolora', lr=rte_lrs['rolora'], seed=seed, p=0.2)
        base = train_runs('dp_try', [dp_base])[0]
        dp_try.append(dp_base)
        if base:
            dp_try.append(dict(dp_base, cdp=[float(f'{float(np.median(base["client_norm"])):.2g}'), 1.0]))
if mnli_lrs:
    dp_try += [dict(SPEC, task='mnli', clients=50, method='rolora', lr=mnli_lrs['rolora'], seed=seed, p=0.2,
                    rdp=[1.0, noise]) for seed in EXTRA_SEEDS for noise in (1.0, 0.0)]
    dp_try += [dict(SPEC, task='mnli', clients=50, method=m, lr=mnli_lrs[m], seed=seed, p=0.2, rdp=[1.0, 1.0])
               for seed in EXTRA_SEEDS for m in ('fedavg', 'ffa')]
elif rte_lrs:
    print('dp_try: the record-level MNLI run waits for the MNLI learning rates (mnli_tune)')
dp_try_results = train_runs('dp_try', dp_try)


# %% [markdown]
# ### 24. Trained classifier head: RTE
# `rte_head`: RTE with 20 clients as in Table 1, but every client also trains the classifier head in every round and the
# server averages it, for each seed in `EXTRA_SEEDS` (3 runs per seed), at the learning rates `rte_tune` chose. The
# authors' code and ours keep the head frozen at its random start and the paper does not say, so this tests whether a
# trained head explains why our runs with 20 clients do not learn. The head has about 1.05 million numbers, 8 times as
# many as LoRA, and goes both ways in every round.

# %% run
rte_head = [dict(SPEC, task='rte', clients=20, method=m, lr=rte_lrs[m], seed=seed, head='train')
            for seed in EXTRA_SEEDS for m in METHODS] if rte_lrs else []
rte_head_results = train_runs('rte_head', rte_head)


# %% [markdown]
# ### 25. More local steps: RTE
# `rte_steps`: RTE with 20 clients, 30 rounds and 70 local steps per round instead of 20, for each seed in
# `EXTRA_SEEDS` (3 runs per seed), at the learning rates `rte_tune` chose. The paper's Table 6 calls its 20 local
# updates epochs, and 20 epochs of an RTE client with 20 clients (112 examples, batch 32) are 70 steps, so this tests
# that reading. A run takes 3.5 times as long as the 20-client run of Table 1.

# %% run
rte_steps = [dict(SPEC, task='rte', clients=20, method=m, lr=rte_lrs[m], seed=seed, steps=70)
             for seed in EXTRA_SEEDS for m in METHODS] if rte_lrs else []
rte_steps_results = train_runs('rte_steps', rte_steps)


# %% [markdown]
# ### 26. More rounds: RTE
# `rte_rounds`: RTE with 20 clients and 150 rounds instead of 30, for each seed in `EXTRA_SEEDS` (3 runs per seed), at
# the learning rates `rte_tune` chose. With 3 clients, FFA-LoRA and RoLoRA leave the plateau near chance only after
# about 95 rounds, so this tests whether our runs with 20 clients only lack rounds. A run takes 5 times as long as the
# 20-client run of Table 1.

# %% run
rte_rounds = [dict(SPEC, task='rte', clients=20, method=m, lr=rte_lrs[m], seed=seed, rounds=150)
              for seed in EXTRA_SEEDS for m in METHODS] if rte_lrs else []
rte_rounds_results = train_runs('rte_rounds', rte_rounds)


# %% [markdown]
# ### 27. Larger learning rate: MNLI
# `mnli_lr`: MNLI with 50 clients as in Table 1, at the next learning rate of the grid above the one `mnli_tune` chose,
# for each seed in `EXTRA_SEEDS` (3 runs per seed). The tuning chose the largest of the three rates it tried for every
# method, so a larger rate may do better, above all with 50 clients, where a run has only 30 rounds.

# %% run
mnli_lr = [dict(SPEC, task='mnli', clients=50, method=m, seed=seed,
                lr=GLUE_LRS[min(GLUE_LRS.index(mnli_lrs[m]) + 1, len(GLUE_LRS) - 1)])
           for seed in EXTRA_SEEDS for m in METHODS] if mnli_lrs else []
mnli_lr_results = train_runs('mnli_lr', mnli_lr)


# %% [markdown]
# ### 28. The authors' LoRA: MNLI
# `mnli_authors`: MNLI with 50 clients as in Table 1, but with the LoRA of the authors' code (`AUTHORS_LORA`): W_q and
# W_v of all 24 layers instead of layers 15-23, and rank 8 instead of 4, with alpha 32 as before, for each seed in
# `EXTRA_SEEDS` (3 runs per seed), at the learning rates `mnli_tune` chose. The code the authors put on OpenReview
# uses this LoRA, while the paper's Table 7 lists the top layers and rank 4, so this tests whether that difference
# explains why RoLoRA does not leave the plateau in our runs. The scaling alpha / rank halves from 8 to 4, and the
# backward pass now goes through all 24 layers, so a step takes about 1.7 times as long. The runs set fp16 mixed
# precision, as in our earlier runs on every GPU, because `PRECISION = 'auto'` picks bf16 on an A100 or L4.
# %% run
mnli_authors = [dict(SPEC, task='mnli', clients=50, method=m, lr=mnli_lrs[m], seed=seed, prec='fp16', **AUTHORS_LORA)
                for seed in EXTRA_SEEDS for m in METHODS] if mnli_lrs else []
mnli_authors_results = train_runs('mnli_authors', mnli_authors)


# %% [markdown]
# ### 29. The authors' LoRA at a larger learning rate: MNLI
# `mnli_authors_lr`: the same at the next learning rate of the grid above the tuned one (3 runs per seed). With SGD,
# halving the scaling makes each step change B·A about four times less, so the tuned rates may now be too small.
# %% run
mnli_authors_lr = [dict(SPEC, task='mnli', clients=50, method=m, seed=seed, prec='fp16', **AUTHORS_LORA,
                        lr=GLUE_LRS[min(GLUE_LRS.index(mnli_lrs[m]) + 1, len(GLUE_LRS) - 1)])
                   for seed in EXTRA_SEEDS for m in METHODS] if mnli_lrs else []
mnli_authors_lr_results = train_runs('mnli_authors_lr', mnli_authors_lr)


# %% [markdown]
# ### 30. The authors' LoRA in fp32: MNLI
# `mnli_authors_fp32`: `mnli_authors` in fp32, as in the authors' code (`is_enable_half: False`), instead of fp16 mixed
# precision (3 runs per seed). A step takes about 3 times as long on a T4 and 2 times as long on an A100, so run it
# on an A100 or L4, and only if `mnli_authors` leaves the plateau.
# %% run
mnli_authors_fp32 = [dict(SPEC, task='mnli', clients=50, method=m, lr=mnli_lrs[m], seed=seed, prec='fp32',
                          **AUTHORS_LORA) for seed in EXTRA_SEEDS for m in METHODS] if mnli_lrs else []
mnli_authors_fp32_results = train_runs('mnli_authors_fp32', mnli_authors_fp32)


# %% [markdown]
# ### 31. B, B, A, A schedule with partial participation
# `block_partial`: RoLoRA with 50 clients that each join a round with probability 0.2, on RTE and MNLI, training B
# for two rounds and then A for two (`rolora_block2`) instead of switching every round, for each seed in
# `EXTRA_SEEDS` (2 runs per seed), at RoLoRA's tuned rates. With partial participation, the clients that train B in
# one round differ from those that train A in the next; the block schedule gives each matrix two groups of clients in
# a row. Our proposal planned this fix, and the toy model already tested it (`toy`). The runs set fp16 mixed
# precision, as in our earlier runs.
# %% run
block_partial = ([dict(SPEC, task='rte', clients=50, method='rolora_block2', lr=rte_lrs['rolora'], seed=seed, p=0.2,
                       prec='fp16') for seed in EXTRA_SEEDS] if rte_lrs else [])
block_partial += ([dict(SPEC, task='mnli', clients=50, method='rolora_block2', lr=mnli_lrs['rolora'], seed=seed,
                        p=0.2, prec='fp16') for seed in EXTRA_SEEDS] if mnli_lrs else [])
block_partial_results = train_runs('block_partial', block_partial)


# %% [markdown]
# ### 32. AdamW on the clients, and clients in a chain
# `adamw_chain`: the settings where RoLoRA stays on the plateau (RTE with 20 and 50 clients, MNLI with 50), changed in
# two ways, for each seed in `EXTRA_SEEDS` (27 runs per seed). The tag `adam` trains the clients with AdamW at the rate
# 5e-4 instead of SGD, for all three methods, also on MNLI with 20 clients, when only 20% of 50 clients join, and with
# the non-IID labels of the paper's Table 2. On RTE with 20 clients RoLoRA also runs at the rates 2e-4 and 1e-3, and the
# tags `rms` (AdamW without momentum) and `sgdm` (SGD with momentum 0.9) test which part of AdamW helps it. The tag
# `leak<N>` repeats a side effect of the authors' released code: from round 2 on, a client starts the matrix it trains
# from where the client before it stopped, in one chain of all N clients, at the rate 0.005 of the authors'
# configuration. The chain is not federated averaging. It only shows how the paper's numbers can arise. The runs set
# fp16 mixed precision, as in our earlier runs.
# %% run
adamw_chain = []
for seed in EXTRA_SEEDS:
    for task, n in (('rte', 20), ('rte', 50), ('mnli', 50)):
        adamw_chain += [dict(SPEC, task=task, clients=n, method=m, lr=5e-4, seed=seed, tag='adam', prec='fp16')
                        for m in METHODS]
        adamw_chain.append(dict(SPEC, task=task, clients=n, method='rolora', lr=5e-3, seed=seed, tag=f'leak{n}',
                                prec='fp16'))
    adamw_chain += [dict(SPEC, task='rte', clients=50, method=m, lr=5e-3, seed=seed, tag='leak50', prec='fp16')
                    for m in ('fedavg', 'ffa')]
    adamw_chain += [dict(SPEC, task=task, clients=50, method=m, lr=5e-4, seed=seed, p=0.2, tag='adam', prec='fp16')
                    for task, m in (('rte', 'rolora'), ('mnli', 'rolora'), ('mnli', 'fedavg'), ('mnli', 'ffa'))]
    adamw_chain += [dict(SPEC, task='mnli', clients=10, method=m, lr=5e-4, seed=seed, split='dir0.5', tag='adam',
                         prec='fp16') for m in ('rolora', 'fedavg')]
    adamw_chain += [dict(SPEC, task='mnli', clients=20, method=m, lr=5e-4, seed=seed, tag='adam', prec='fp16')
                    for m in METHODS]
    adamw_chain += [dict(SPEC, task='rte', clients=20, method='rolora', lr=lr, seed=seed, tag=tag, prec='fp16')
                    for tag, lr in (('adam', 2e-4), ('adam', 1e-3), ('rms', 5e-4), ('sgdm', 0.01))]
adamw_chain_results = train_runs('adamw_chain', adamw_chain)


# %% [markdown]
# ### 33. Rank-1 model under partial participation
# `rank1`: a simulation of the paper's Algorithm 2 on its rank-1 linear model (report Section 6.4) when only some of 50
# clients join: a random group of 50, 25, 10 or 5 clients does the b-step and another random group the a-step. It
# checks the angle formula of Section 6.4, how fast the angle shrinks and the extra loss that partial participation
# leaves. It takes seconds and needs no GPU.

# %% run
RANK1 = dict(clients=50, dim=64, head=10, eta=0.1, iters=300, reps=20, groups=(50, 25, 10, 5), spreads=(1.0, 3.0))
rank1_path = os.path.join(OUT_DIR, 'rank1.json')
if 'rank1' in RUN:
    t0 = time.time()
    N1, eta1, T1 = RANK1['clients'], RANK1['eta'], RANK1['iters']
    rank1 = dict(settings=RANK1, rows=[])
    for gamma in RANK1['spreads']:
        for k in RANK1['groups']:
            curves, ident, factors, grew, reach, excess, ffa, ffa_formula = [], [], [], [], [], [], [], []
            for rep in range(RANK1['reps']):
                rng = np.random.default_rng([rep, k, int(round(100 * gamma))])
                a_star = rng.standard_normal(RANK1['dim'])
                a_star /= np.linalg.norm(a_star)
                b_bar = rng.standard_normal(RANK1['head'])
                b_bar /= np.linalg.norm(b_bar)
                spread = rng.standard_normal((N1, RANK1['head']))
                spread -= spread.mean(0)
                spread *= gamma / np.sqrt((spread ** 2).sum(1).mean())
                heads = b_bar + spread
                target = a_star[None, :, None] * heads[:, None, :]
                a0 = rng.standard_normal(RANK1['dim'])
                a0 /= np.linalg.norm(a0)
                a, c0 = a0.copy(), float(a0 @ a_star)
                sins = [np.linalg.norm(a - (a @ a_star) * a_star)]
                for t in range(T1):
                    S, T = rng.choice(N1, k, replace=False), rng.choice(N1, k, replace=False)
                    c = a @ a_star
                    b = ((a_star @ a) / (a @ a) * heads[S]).mean(0)
                    grads = -2 * np.outer(heads[T] @ b, a_star) + 2 * (b @ b) * a
                    a_hat = a - eta1 * grads.mean(0)
                    a = a_hat / np.linalg.norm(a_hat)
                    sins.append(np.linalg.norm(a - (a @ a_star) * a_star))

                    mS, mT = heads[S].mean(0), heads[T].mean(0)
                    s_t, u_t = c * c * (mS @ mS), c * (mT @ mS)
                    shrink = abs(1 - 2 * eta1 * s_t) / np.sqrt((1 - 2 * eta1 * s_t) ** 2 + 4 * eta1 ** 2 * u_t ** 2
                                                               + 4 * eta1 * (1 - 2 * eta1 * s_t) * c * c * (mT @ mS))
                    if sins[-2] > 1e-6:
                        ident.append(abs(sins[-1] / (sins[-2] * shrink) - 1))
                    if 1e-10 < sins[-2] < 1e-2:
                        factors.append(sins[-1] / sins[-2])
                    if sins[-2] > 1e-10:
                        grew.append(sins[-1] > sins[-2])
                    if t >= T1 - 100:
                        excess.append(((target - np.outer(a, b)) ** 2).sum((1, 2)).mean() - gamma ** 2)
                        ffa.append(((target - np.outer(a0, c0 * mS)) ** 2).sum((1, 2)).mean() - gamma ** 2)
                curves.append(sins)
                reach.append(next((i for i, v in enumerate(sins) if v < 1e-6), None))
                ffa_formula.append(1 - c0 ** 2 + c0 ** 2 * gamma ** 2 * (N1 - k) / (k * (N1 - 1)))
            rank1['rows'].append(dict(
                gamma=gamma, k=k, identity_error=float(max(ident)), median_sin=np.median(curves, 0).tolist(),
                iters_to_1e6=None if None in reach else float(np.median(reach)),
                late_factor=float(np.exp(np.mean(np.log(factors)))),
                full_factor=float(1 - 2 * eta1 * (b_bar @ b_bar)), grew_pct=100 * float(np.mean(grew)),
                excess=float(np.mean(excess)), excess_formula=gamma ** 2 * (N1 - k) / (k * (N1 - 1)),
                ffa_excess=float(np.mean(ffa)), ffa_formula=float(np.mean(ffa_formula))))
    with open(rank1_path + '.tmp', 'w') as f:
        json.dump(rank1, f)
    os.replace(rank1_path + '.tmp', rank1_path)
    print(f'rank1: simulated in {time.time() - t0:.0f} s and saved as {rank1_path}')
else:
    print('rank1: ' + ('done' if os.path.exists(rank1_path) else 'not run yet (it takes seconds)'))


# %% [markdown]
# ## Results
# Every finished result as tables and graphs, next to the paper's numbers (the paper has none for MRPC). The tables
# also go into the text for the draft at the end, and the graphs into `OUT_DIR/figures`. Short test runs are left out.
#
# ### 34. Where each experiment stands
# How many runs of each experiment have finished, where the RoBERTa-Large runs ran, and the last check.

# %% run
glue_results = dict(rte_tune=rte_tune_results, rte_table1=rte_table1_results, mrpc_tune=mrpc_tune_results,
                    mrpc_table1=mrpc_table1_results, mnli_tune=mnli_tune_results, mnli_table1=mnli_table1_results,
                    mnli_dirichlet=mnli_dirichlet_results, rte_partial=rte_partial_results,
                    mnli_partial=mnli_partial_results, dp_try=dp_try_results, rte_head=rte_head_results,
                    rte_steps=rte_steps_results, rte_rounds=rte_rounds_results, mnli_lr=mnli_lr_results,
                    mnli_authors=mnli_authors_results, mnli_authors_lr=mnli_authors_lr_results,
                    mnli_authors_fp32=mnli_authors_fp32_results, block_partial=block_partial_results,
                    adamw_chain=adamw_chain_results)
done = {name: [r for r in results if r] for name, results in glue_results.items()}
toy_results = {os.path.basename(f)[:-5]: json.loads(pathlib.Path(f).read_text())
               for f in sorted(glob.glob(os.path.join(OUT_DIR, 'toy', '*.json')))}
for r in toy_results.values():
    p = min(1.0, r['participation'])
    for c in r['configs']:
        c['epsilon'] = None
        if c['cdp_clip'] > 0:
            c['epsilon'] = epsilon(p, c['cdp_z'], r['rounds'])
        elif c['rdp_clip'] > 0:
            c['epsilon'] = epsilon(min(1.0, TOY_BS / r['examples_per_client']), c['rdp_z'],
                                   int(round(r['rounds'] * p * r['local_steps'])))
benches = [json.loads(pathlib.Path(f).read_text()) for f in sorted(glob.glob(os.path.join(OUT_DIR, 'bench_*.json')))]
rank1 = json.loads(pathlib.Path(rank1_path).read_text()) if os.path.exists(rank1_path) else None
check_path = os.path.join(check_dir, 'summary.json')
check_summary = json.loads(pathlib.Path(check_path).read_text()) if os.path.exists(check_path) else None
doc, tables = [], []

rows = [[f'`{name}`', f'{len(done[name])} of {len(results)}' if results else 'waits for the tuning runs',
         f'{sum(r["seconds"] for r in done[name]) / 3600:.1f}' if done[name] else '-']
        for name, results in glue_results.items()]
toy_finished = [toy_results[name] for name in TOY_RUNS if name in toy_results]
rows.append(['`toy`', f'{len(toy_finished)} of {len(TOY_RUNS)}',
             f'{sum(r["seconds"] for r in toy_finished) / 3600:.1f}' if toy_finished else '-'])
rows.append(['`rank1`', 'done' if rank1 else 'not run', '-'])
rows.append(['`bench`', ', '.join(f'{len(b["tasks"])} of 3 tasks on {b["machine"].split(";")[0]}' for b in benches)
             if benches else 'not run', '-'])
tables.append(('**Where each experiment stands** (hours: the sum over its finished runs)',
               ['experiment', 'runs finished', 'hours'], rows, 1))

setups = {}
for results in done.values():
    for r in results:
        key = (r['gpu'] or r['device'], r['precision'], r['attention'], r['padding'],
               f'0-{r["cached_layers"] - 1}' if r['cached_layers'] else 'none', r['versions']['torch'],
               r['versions']['transformers'])
        setups.setdefault(key, set()).add(r['spec']['task'].upper())
if setups:
    tables.append(('**Where the RoBERTa-Large runs ran**',
                   ['GPU', 'precision', 'attention', 'padding', 'cached layers', 'PyTorch', 'transformers', 'tasks'],
                   [[*key, ', '.join(sorted(tasks))] for key, tasks in setups.items()], 8))

new_runs = [r for name in ('mnli_authors', 'mnli_authors_lr', 'mnli_authors_fp32', 'block_partial', 'adamw_chain')
            for r in done[name]]
if new_runs:
    tables.append(("**The authors' LoRA, the B, B, A, A schedule, and AdamW and the chain** (test accuracy in % after "
                   "the last round; the paper's number where it ran the same setting)",
                   ['run', 'method', 'participation', 'learning rate', 'LoRA', 'precision', 'test accuracy', 'paper'],
                   [[f'`{r["name"]}`', NAMES[r['spec']['method']], f'{r["spec"]["p"]:g}', f'{r["spec"]["lr"]:g}',
                     f'rank {r["rank"]}, layers {r["lora_layers"][0]}-{r["lora_layers"][-1]}', r['precision'],
                     f'{r["final_test"]:.2f}', PAPER.get((r['task'], 'iid', r['clients']), {}).get(r['spec']['method'], '-')
                     if r['spec']['p'] >= 1 else '-'] for r in new_runs], 2))

if check_summary:
    cache_text = 'on' if check_summary['cache'] else 'off'
    if check_summary.get('cache_info'):
        cache_text += (f' ({check_summary["cache_info"]["gb"]:.2f} GB, computed in '
                       f'{check_summary["cache_info"]["seconds"]:.0f} s; with it the top layer output differs from the '
                       f'full model by a relative {check_summary["cache_info"]["err"]:.1g})')
    tables.append((f'**The last check** passed on {check_summary["when"]} in {check_summary["minutes"]:.1f} min on '
                   f'{check_summary["machine"]}. The privacy accountant gave epsilon {check_summary["epsilon"]:.2f} '
                   f'for 60 rounds at 20% participation and noise multiplier 1; LoRA has {check_summary["params_A"]:,} '
                   f'numbers in A and {check_summary["params_B"]:,} in B on RTE; the frozen-layer cache was '
                   f'{cache_text}; paused and resumed runs differed from runs without a pause by at most '
                   f'{check_summary["resume_gap"]:.1e} in the training loss. The short RTE runs:',
                   ['run', 'kB per client and round', 'test accuracy (96 examples)', 'seconds'],
                   [[f'`{name}`', f'{v["kB"]:.1f}', f'{v["test"]:.2f}', f'{v["seconds"]:.0f}']
                    for name, v in check_summary['runs'].items()], 1))

for title, head, rows, left in tables:
    text = title
    if head:
        text += ('\n\n| ' + ' | '.join(head) + ' |\n|' + '|'.join(':--' if i < left else '--:' for i in range(len(head)))
                 + '|\n' + '\n'.join('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows))
    doc.append(text)
    display(Markdown(text))


# %% [markdown]
# ### 35. RoBERTa-Large results
# The learning rates the tuning chose, test accuracy next to the paper's Tables 1 and 2, partial participation,
# privacy, and the runs that change one setting of Table 1 (the classifier head, the local steps and the rounds on RTE,
# the learning rate on MNLI). "a ± b" is the mean and sample standard deviation over seeds.

# %% run
tables = []
for task, chosen in (('rte', rte_lrs), ('mrpc', mrpc_lrs), ('mnli', mnli_lrs)):
    tune = done[f'{task}_tune']
    if tune:
        lrs = sorted({r['spec']['lr'] for r in tune})
        rows = []
        for m in METHODS:
            row = [NAMES[m]]
            for lr in lrs:
                hit = [np.mean(r['val'][-3:]) for r in tune if r['spec']['method'] == m and r['spec']['lr'] == lr]
                row.append('-' if not hit else f'**{hit[0]:.2f}**' if chosen and chosen[m] == lr else f'{hit[0]:.2f}')
            rows.append(row)
        tables.append((f'**{task.upper()}: learning-rate tuning** (20 clients, seed 0, half the rounds; validation '
                       f'accuracy, the mean of the last three evaluations; the chosen rate in bold)',
                       ['method'] + [f'lr {lr:g}' for lr in lrs], rows, 1))

for task in ('rte', 'mrpc', 'mnli'):
    results = done[f'{task}_table1']
    if results:
        rows = []
        for clients in (3, 20, 50):
            for m in METHODS:
                rs = [r for r in results if r['spec']['clients'] == clients and r['spec']['method'] == m]
                acc = [r['final_test'] for r in rs]
                paper = PAPER.get((task, 'iid', clients), {}).get(m)
                rows.append([clients, NAMES[m], f'{rs[0]["spec"]["lr"]:g}' if rs else '-',
                             f'{np.mean(acc):.2f} ± {np.std(acc, ddof=1):.2f}' if len(acc) > 1
                             else f'{acc[0]:.2f}' if acc else '-', len(rs), f'{paper:.2f}' if paper else '-',
                             f'{rs[0]["bytes_per_client_round"] / 1000:.1f}' if rs else '-',
                             f'{np.mean([r["seconds"] for r in rs]) / 60:.0f}' if rs else '-'])
        note = ' (not in the paper)' if task == 'mrpc' else " (the paper's Table 1)"
        if task in MAJORITY:
            note += f'; always answering the most common label scores {MAJORITY[task]:.1f}'
        tables.append((f'**{task.upper()}: test accuracy after the last round, IID split, every client joins**{note}',
                       ['clients', 'method', 'learning rate', 'ours', 'seeds', 'paper', 'kB per client and round',
                        'minutes per run'], rows, 2))

if done['mnli_dirichlet']:
    rows = []
    for m in METHODS:
        acc = [r['final_test'] for r in done['mnli_dirichlet'] if r['spec']['method'] == m]
        rows.append([NAMES[m], f'{np.mean(acc):.2f} ± {np.std(acc, ddof=1):.2f}' if len(acc) > 1
                     else f'{acc[0]:.2f}' if acc else '-', len(acc), f'{PAPER[("mnli", "dir0.5", 10)][m]:.2f}'])
    tables.append(("**MNLI, Dirichlet(0.5) split over 10 clients: test accuracy after the last round** (the paper's "
                   "Table 2)", ['method', 'ours', 'seeds', 'paper'], rows, 1))

for task in ('rte', 'mnli'):
    results = done[f'{task}_partial']
    if results:
        rows = []
        for m, extra in partial_methods:
            row = [NAMES[m] + (' + server momentum' if extra else '')]
            for p in (1.0, 0.5, 0.2):
                acc = [r['final_test'] for r in results if r['spec']['method'] == m and r['spec']['p'] == p
                       and r['spec']['mom'] == extra.get('mom', 0.0)]
                row.append(f'{np.mean(acc):.2f} ± {np.std(acc, ddof=1):.2f}' if len(acc) > 1
                           else f'{acc[0]:.2f}' if acc else '-')
            rows.append(row)
        tables.append((f'**{task.upper()}: partial participation, 50 clients: test accuracy after the last round** '
                       f'(the rounds are divided by the participation, so the expected client work stays the same; '
                       f'without momentum, the first column is the 50-client run of Table 1)',
                       ['method', 'every client', '50% join', '20% join'], rows, 1))

if done['dp_try']:
    rows = []
    for r in done['dp_try']:
        s = r['spec']
        clip, noise = s['cdp'] or s['rdp'] or (None, None)
        rows.append([s['task'].upper(), NAMES[s['method']],
                     'client-level' if s['cdp'] else 'record-level' if s['rdp'] else 'none',
                     f'{clip:g}' if clip else '-', f'{noise:g}' if noise else '-', f'{s["p"]:g}', f'{r["final_test"]:.2f}',
                     f'{r["epsilon"]:.2f}' if r['epsilon'] is not None else '-', f'{np.median(r["client_norm"]):.3g}'])
    tables.append((f'**Differential privacy, RoBERTa-Large, 50 clients** (epsilon at delta = {DELTA:g}; the run '
                   f'without privacy sets the clip of the client-level run)',
                   ['task', 'method', 'privacy', 'clip', 'noise multiplier', 'participation', 'test accuracy',
                    'epsilon', 'median client update norm'], rows, 3))

if rte_lrs and (done['rte_head'] or done['rte_steps'] or done['rte_rounds']):
    rte_why = [(f'Table 1 ({LOCAL_STEPS} local steps, {GLUE_TASKS["rte"]["rounds3"] * 3 // 20} rounds)',
                done['rte_table1']),
               ('trained head', done['rte_head']),
               (f'{rte_steps[0]["steps"]} local steps', done['rte_steps']),
               (f'{rte_rounds[0]["rounds"]} rounds', done['rte_rounds'])]
    rows = []
    for m in METHODS:
        row = [NAMES[m]]
        for _, results in rte_why:
            acc = [r['final_test'] for r in results if r['spec']['clients'] == 20 and r['spec']['method'] == m
                   and r['spec']['seed'] in EXTRA_SEEDS]
            row.append(f'{np.mean(acc):.2f} ± {np.std(acc, ddof=1):.2f}' if len(acc) > 1
                       else f'{acc[0]:.2f}' if acc else '-')
        rows.append(row + [f'{PAPER[("rte", "iid", 20)][m]:.2f}'])
    tables.append(('**RTE, 20 clients: one setting of Table 1 changed at a time** (test accuracy after the last round, '
                   'the seeds in `EXTRA_SEEDS`, at the learning rates of Table 1; the first column is the 20-client '
                   'run of Table 1)', ['method'] + [label for label, _ in rte_why] + ['paper'], rows, 1))

if done['mnli_lr']:
    rows = []
    for m in METHODS:
        row = [NAMES[m]]
        for results in (done['mnli_table1'], done['mnli_lr']):
            rs = [r for r in results if r['spec']['clients'] == 50 and r['spec']['method'] == m
                  and r['spec']['seed'] in EXTRA_SEEDS]
            acc = [r['final_test'] for r in rs]
            row += [f'{rs[0]["spec"]["lr"]:g}' if rs else '-',
                    f'{np.mean(acc):.2f} ± {np.std(acc, ddof=1):.2f}' if len(acc) > 1
                    else f'{acc[0]:.2f}' if acc else '-']
        rows.append(row + [f'{PAPER[("mnli", "iid", 50)][m]:.2f}'])
    tables.append(('**MNLI, 50 clients: the tuned learning rate and the next one of the grid** (test accuracy after the '
                   'last of 30 rounds, the seeds in `EXTRA_SEEDS`; the tuned rate gives the 50-client run of Table 1)',
                   ['method', 'tuned rate', 'accuracy', 'next rate', 'accuracy', 'paper'], rows, 1))

if not tables:
    print('no RoBERTa-Large results yet')
for title, head, rows, left in tables:
    text = title
    if head:
        text += ('\n\n| ' + ' | '.join(head) + ' |\n|' + '|'.join(':--' if i < left else '--:' for i in range(len(head)))
                 + '|\n' + '\n'.join('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows))
    doc.append(text)
    display(Markdown(text))


# %% [markdown]
# ### 36. Speed, toy model and rank-1 results
# The speed benchmark of each GPU, every finished toy run (test accuracy averaged over its last five evaluations;
# "worst" is the lowest of the last 20 evaluations over the seeds) and the rank-1 simulation.

# %% run
tables = []
for bench_run in benches:
    rows = []
    for task, variants in bench_run['tasks'].items():
        for v in variants:
            rows.append([task.upper(), v['label'], f'{v["ms_per_step"]:.0f}',
                         f'{variants[0]["ms_per_step"] / v["ms_per_step"]:.2f}×', f'{v["peak_gb"]:.1f}',
                         f'{v["eval_seconds"]:.1f}', f'{v["hours_per_run"]:.2f}'])
    tables.append((f'**Speed benchmark on {bench_run["machine"]}** (one local step; each row adds one technique to '
                   f'the row above; speed-up against the first row)',
                   ['task', 'setup', 'ms per step', 'speed-up', 'peak GPU memory (GB)', 'one evaluation (s)',
                    'hours per run'], rows, 2))

families = {}
for name, r in toy_results.items():
    families.setdefault(name.replace(f'_s{r["seed"]}', '', 1), []).append(r)
if families:
    tables.append(('**Toy model runs** (test accuracy averaged over the last five evaluations; "worst" is the lowest of '
                   'the last 20 evaluations over the seeds)', [], [], 0))
for family, rs in families.items():
    r0 = rs[0]
    private = any(c['cdp_clip'] or c['rdp_clip'] for c in r0['configs'])
    rows = []
    for k, c in enumerate(r0['configs']):
        vals = [float(np.mean([row[k] for row in r['test'][-5:]])) for r in rs]
        row = ([f'`{c["name"]}`'] + [f'{v:.2f}' for v in vals]
               + [f'{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}' if len(vals) > 1 else f'{vals[0]:.2f}',
                  f'{min(min(acc[k] for acc in r["test"][-20:]) for r in rs):.1f}'])
        if r0['participation'] < 1:
            reach = []
            for r in rs:
                ref = next((q for q in toy_results.values() if q['seed'] == r['seed'] and q['clients'] == r['clients']
                            and q['participation'] >= 1 and c['name'] in [x['name'] for x in q['configs']]), None)
                if ref is None:
                    reach.append('-')
                else:
                    kr = [x['name'] for x in ref['configs']].index(c['name'])
                    goal = 0.95 * np.mean([row[kr] for row in ref['test'][-5:]])
                    reach.append(next((str(rd) for rd, acc in zip(r['round'], r['test']) if acc[k] >= goal), 'never'))
            row.append('-' if set(reach) == {'-'} else ', '.join(reach))
        if private:
            row.append('-' if c['epsilon'] is None else '∞' if math.isinf(c['epsilon']) else f'{c["epsilon"]:.2f}')
        rows.append(row)
    head = (['configuration'] + [f'seed {r["seed"]}' for r in rs] + ['mean ± std', 'worst']
            + (['round reaching 95% of the all-clients accuracy, per seed'] if r0['participation'] < 1 else [])
            + (['epsilon'] if private else []))
    tables.append((f'**Toy model: {family}** ({r0["clients"]} clients, participation {r0["participation"]:g}, '
                   f'{r0["rounds"]} rounds, {r0["examples_per_client"]} examples and {r0["local_steps"]} local steps per '
                   f'client and round; {r0["device"]})', head, rows, 1))

if rank1:
    st = rank1['settings']
    rows = [[f'{row["gamma"]:g}', f'{row["k"]} of {st["clients"]}', f'{row["identity_error"]:.1e}',
             '-' if row['iters_to_1e6'] is None else f'{row["iters_to_1e6"]:.0f}', f'{row["late_factor"]:.4f}',
             f'{row["full_factor"]:.4f}', f'{row["grew_pct"]:.1f}', f'{row["excess"]:.4f}',
             f'{row["excess_formula"]:.4f}', f'{row["ffa_excess"]:.4f}', f'{row["ffa_formula"]:.4f}']
            for row in rank1['rows']]
    tables.append((f'**Rank-1 model, Algorithm 2 with partial participation** (simulation: {st["clients"]} clients; a in '
                   f'R^{st["dim"]}; heads b_i* in R^{st["head"]}, whose mean has length 1 and whose client variance is '
                   f'gamma^2; step size {st["eta"]}; {st["iters"]} iterations; {st["reps"]} repetitions; a random group '
                   f'of k clients does the b-step and another the a-step; excess loss: the global loss above its minimum '
                   f'gamma^2, mean over the last 100 iterations)',
                   ['gamma', 'group size k', 'largest relative error of the angle formula',
                    'iterations until sin(angle) < 1e-6 (median)', 'shrink factor per iteration near the end',
                    'full participation: 1 - 2 eta ‖mean head‖²', 'iterations where the angle grew (%)',
                    'excess loss, RoLoRA', 'gamma^2 (N-k) / (k (N-1))', 'excess loss, FFA-LoRA (a frozen)',
                    'FFA-LoRA formula'], rows, 2))

if not tables:
    print('no speed, toy or rank-1 results yet')
for title, head, rows, left in tables:
    text = title
    if head:
        text += ('\n\n| ' + ' | '.join(head) + ' |\n|' + '|'.join(':--' if i < left else '--:' for i in range(len(head)))
                 + '|\n' + '\n'.join('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows))
    doc.append(text)
    display(Markdown(text))


# %% [markdown]
# ### 37. Graphs: RoBERTa-Large on GLUE
# Test accuracy by number of clients next to the paper's (diamonds), the accuracy over the rounds (the mean over seeds
# with a band of one standard deviation) and the learning-rate tuning.

# %% run
fig_dir = os.path.join(OUT_DIR, 'figures')
method_lines = [Line2D([], [], color=COLOR[m], label=NAMES[m]) for m in METHODS]
glue_panels = [(task, done[f'{task}_table1']) for task in ('rte', 'mrpc', 'mnli') if done[f'{task}_table1']]

if glue_panels or done['mnli_dirichlet']:
    n_panels = len(glue_panels) + bool(done['mnli_dirichlet'])
    fig, axes = plt.subplots(1, n_panels, figsize=(4.4 * n_panels, 3.6), squeeze=False)
    for ax, (task, results) in zip(axes[0], glue_panels):
        for i, clients in enumerate((3, 20, 50)):
            for j, m in enumerate(METHODS):
                acc = [r['final_test'] for r in results if r['spec']['clients'] == clients and r['spec']['method'] == m]
                x = i + (j - 1) * 0.27
                if acc:
                    ax.bar(x, np.mean(acc), 0.25, color=COLOR[m])
                    if len(acc) > 1:
                        ax.errorbar(x, np.mean(acc), np.std(acc, ddof=1), color=INK, lw=1, capsize=2)
                if PAPER.get((task, 'iid', clients), {}).get(m):
                    ax.plot(x, PAPER[(task, 'iid', clients)][m], 'D', ms=6, mfc='white', mec=INK)
        if task in MAJORITY:
            ax.axhline(MAJORITY[task], color=INK2, lw=1, ls='--')
        ax.set_xticks(range(3), ['3 clients', '20 clients', '50 clients'])
        ax.set_title(task.upper())
    if done['mnli_dirichlet']:
        ax = axes[0][-1]
        for j, m in enumerate(METHODS):
            acc = [r['final_test'] for r in done['mnli_dirichlet'] if r['spec']['method'] == m]
            if acc:
                ax.bar(j, np.mean(acc), 0.6, color=COLOR[m])
                if len(acc) > 1:
                    ax.errorbar(j, np.mean(acc), np.std(acc, ddof=1), color=INK, lw=1, capsize=2)
            ax.plot(j, PAPER[('mnli', 'dir0.5', 10)][m], 'D', ms=6, mfc='white', mec=INK)
        ax.set_xticks(range(3), [NAMES[m] for m in METHODS])
        ax.set_title('MNLI, Dirichlet(0.5), 10 clients')
    for ax in axes[0]:
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel('test accuracy after the last round (%)')
    fig.tight_layout()
    handles = ([Patch(color=COLOR[m], label=NAMES[m]) for m in METHODS]
               + [Line2D([], [], marker='D', ls='', ms=6, mfc='white', mec=INK, label='paper')])
    if any(task in MAJORITY for task, _ in glue_panels):
        handles.append(Line2D([], [], color=INK2, lw=1, ls='--', label='always the most common label'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'glue_accuracy.{ext}'), bbox_inches='tight', facecolor='white')
    plt.show()

if glue_panels:
    fig, axes = plt.subplots(len(glue_panels), 3, figsize=(13, 3.1 * len(glue_panels)), squeeze=False)
    for row_axes, (task, results) in zip(axes, glue_panels):
        for ax, clients in zip(row_axes, (3, 20, 50)):
            for m in METHODS:
                rs = [r for r in results if r['spec']['clients'] == clients and r['spec']['method'] == m]
                if rs:
                    n = min(len(r['test']) for r in rs)
                    x, y = np.array(rs[0]['eval_round'][:n]), np.array([r['test'][:n] for r in rs])
                    ax.plot(x, y.mean(0), color=COLOR[m])
                    if len(rs) > 1:
                        ax.fill_between(x, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1),
                                        color=COLOR[m], alpha=0.2, lw=0)
            ax.set_ylim(0, 100)
            ax.set_title(f'{task.upper()}, {clients} clients')
        row_axes[0].set_ylabel('test accuracy (%)')
    for ax in axes[-1]:
        ax.set_xlabel('round')
    fig.tight_layout()
    fig.legend(handles=method_lines, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'glue_curves.{ext}'), bbox_inches='tight', facecolor='white')
    plt.show()

tune_panels = [(task, done[f'{task}_tune'], chosen) for task, chosen in
               (('rte', rte_lrs), ('mrpc', mrpc_lrs), ('mnli', mnli_lrs)) if done[f'{task}_tune']]
if tune_panels:
    fig, axes = plt.subplots(1, len(tune_panels), figsize=(4.4 * len(tune_panels), 3.4), squeeze=False)
    for ax, (task, results, chosen) in zip(axes[0], tune_panels):
        for m in METHODS:
            pts = sorted((r['spec']['lr'], float(np.mean(r['val'][-3:]))) for r in results if r['spec']['method'] == m)
            if pts:
                ax.plot([lr for lr, _ in pts], [v for _, v in pts], '-o', color=COLOR[m], ms=5, mec='white', mew=0.8)
                if chosen:
                    ax.plot(chosen[m], dict(pts)[chosen[m]], 'o', ms=13, mfc='none', mec=INK, mew=1.2)
        ax.set_xscale('log')
        ax.set_xlabel('client learning rate')
        ax.set_title(f'{task.upper()}: tuning, 20 clients, half the rounds')
    axes[0][0].set_ylabel('validation accuracy (%)')
    fig.tight_layout()
    fig.legend(handles=method_lines + [Line2D([], [], marker='o', ls='', ms=13, mfc='none', mec=INK, label='chosen')],
               loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'glue_tuning.{ext}'), bbox_inches='tight', facecolor='white')
    plt.show()
if not glue_panels and not done['mnli_dirichlet'] and not tune_panels:
    print('no RoBERTa-Large results to plot yet')


# %% [markdown]
# ### 38. Graphs: extensions
# Partial participation on RoBERTa-Large and on the toy model, the toy model's privacy runs with ε at each noise level,
# and the rank-1 simulation: how fast the angle to the true direction shrinks, and the extra loss that partial
# participation leaves next to the formula.

# %% run
TOY_PP_SERIES = (('fedavg:0.1', 'fedavg'), ('ffa:0.1', 'ffa'), ('rolora:0.1', 'rolora'),
                 ('rolora_block2:0.1', 'rolora_block2'), ('rolora:0.1:mom=0.9:slr=0.1', 'rolora_mom'),
                 ('fedavg:0.1:mom=0.9:slr=0.1', 'fedavg_mom'))
SERIES_NAMES = dict(fedavg='FedAvg-LoRA', ffa='FFA-LoRA', rolora='RoLoRA', rolora_block2='RoLoRA (B,B,A,A)',
                    rolora_mom='RoLoRA + server momentum', fedavg_mom='FedAvg-LoRA + server momentum')
glue_pp = [(task, done[f'{task}_partial']) for task in ('rte', 'mnli') if done[f'{task}_partial']]
toy_pp = [r for name, r in toy_results.items() if name.startswith('pp_')]

if glue_pp or toy_pp:
    n_panels = len(glue_pp) + bool(toy_pp)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 3.6), squeeze=False)
    used = []
    for ax, (task, results) in zip(axes[0], glue_pp):
        for m, extra in partial_methods:
            key = m + ('_mom' if extra else '')
            vals = [[r['final_test'] for r in results if r['spec']['method'] == m and r['spec']['p'] == p
                     and r['spec']['mom'] == extra.get('mom', 0.0)] for p in (1.0, 0.5, 0.2)]
            ax.errorbar(range(3), [np.mean(v) if v else np.nan for v in vals],
                        [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals], color=COLOR[key], marker='o',
                        capsize=2)
            if key not in used:
                used.append(key)
        ax.set_title(f'{task.upper()}, RoBERTa-Large, 50 clients')
    if toy_pp:
        ax = axes[0][-1]
        for cfg_name, key in TOY_PP_SERIES:
            vals = [[np.mean([row[[c['name'] for c in r['configs']].index(cfg_name)] for row in r['test'][-5:]])
                     for r in toy_pp if r['participation'] == p and cfg_name in [c['name'] for c in r['configs']]]
                    for p in (1.0, 0.5, 0.2)]
            if any(vals):
                ax.errorbar(range(3), [np.mean(v) if v else np.nan for v in vals],
                            [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals], color=COLOR[key], marker='o',
                            capsize=2)
                if key not in used:
                    used.append(key)
        ax.set_title(f'Toy model, 50 clients, seeds {", ".join(str(s) for s in sorted({r["seed"] for r in toy_pp}))}')
    for ax in axes[0]:
        ax.set_xticks(range(3), ['every client', '50% join', '20% join'])
    axes[0][0].set_ylabel('test accuracy (%)')
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=COLOR[key], marker='o', label=SERIES_NAMES[key]) for key in used],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'partial_participation.{ext}'), bbox_inches='tight', facecolor='white')
    plt.show()

dp_runs = [r for name, r in toy_results.items() if name.startswith('dp_')]
if dp_runs:
    cfgs = dp_runs[0]['configs']
    keys = [(c['method'], 'client' if c['cdp_clip'] else 'record' if c['rdp_clip'] else 'none',
             c['cdp_clip'] or c['rdp_clip'], c['cdp_z'] if c['cdp_clip'] else c['rdp_z']) for c in cfgs]
    kinds = sorted({(kind, clip) for _, kind, clip, _ in keys if kind != 'none'})
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 3.9), squeeze=False, sharey=True)
    for ax, (kind, clip) in zip(axes[0], kinds):
        levels = [('none', 0.0, 0.0)] + sorted({key[1:] for key in keys if key[1:3] == (kind, clip)})
        labels = ['no privacy']
        for level in levels[1:]:
            eps = cfgs[[key[1:] for key in keys].index(level)]['epsilon']
            labels.append('clipping only' if level[2] == 0 else f'z = {level[2]:g}\nε = {eps:.1f}')
        for m in METHODS:
            vals = [[np.mean([row[keys.index((m,) + level)] for row in r['test'][-5:]]) for r in dp_runs]
                    if (m,) + level in keys else [] for level in levels]
            ax.errorbar(range(len(levels)), [np.mean(v) if v else np.nan for v in vals],
                        [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals], color=COLOR[m], marker='o', capsize=2)
        ax.set_xticks(range(len(levels)), labels)
        ax.set_title(f'{kind.capitalize()}-level privacy, clip {clip:g}')
    axes[0][0].set_ylabel('test accuracy (%)')
    fig.tight_layout()
    fig.legend(handles=method_lines, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'toy_privacy.{ext}'), bbox_inches='tight', facecolor='white')
    plt.show()

if rank1:
    st = rank1['settings']
    gammas = sorted({row['gamma'] for row in rank1['rows']})
    fig, axes = plt.subplots(2, len(gammas), figsize=(5.6 * len(gammas), 7.2), squeeze=False)
    for j, gamma in enumerate(gammas):
        rows_g = [row for row in rank1['rows'] if row['gamma'] == gamma]
        ax = axes[0][j]
        for row, color in zip(rows_g, BLUES):
            ax.semilogy(np.maximum(row['median_sin'], 1e-17), color=color,
                        label=f'{row["k"]} of {st["clients"]} clients per group')
        ax.set_xlabel('iteration')
        ax.set_title(f'Angle to the true direction, γ = {gamma:g}')
        ax.legend()
        ax = axes[1][j]
        ks = [row['k'] for row in rows_g]
        ax.plot(ks, [row['excess_formula'] for row in rows_g], '--', color=INK2, lw=1.5, label='RoLoRA, formula')
        ax.plot(ks, [row['excess'] for row in rows_g], 'o', color=COLOR['rolora'], ms=8, label='RoLoRA, simulated')
        ax.plot(ks, [row['ffa_excess'] for row in rows_g], 's', color=COLOR['ffa'], ms=7, label='FFA-LoRA, simulated')
        ax.set_xscale('log')
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel(f'clients per group (of {st["clients"]})')
        ax.set_title(f'Loss above its minimum at the end, γ = {gamma:g}')
        ax.legend()
    axes[0][0].set_ylabel('sin of the angle (median)')
    axes[1][0].set_ylabel('excess loss')
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'rank1.{ext}'), bbox_inches='tight', facecolor='white')
    plt.show()
if not glue_pp and not toy_pp and not dp_runs and not rank1:
    print('no extension results to plot yet')


# %% [markdown]
# ### 39. Graphs: speed
# The time of one training step as each technique is added (from `bench`), with the speed-up against plain fp32
# training.

# %% run
for bench_run in benches:
    tasks = [task for task, variants in bench_run['tasks'].items() if variants]
    if tasks:
        fig, axes = plt.subplots(len(tasks), 1, figsize=(9, 2.4 * len(tasks)), squeeze=False)
        for ax, task in zip(axes[:, 0], tasks):
            variants = bench_run['tasks'][task]
            y = np.arange(len(variants))[::-1]
            ax.barh(y, [v['ms_per_step'] for v in variants], 0.6, color=INK2)
            for yi, v in zip(y, variants):
                note = f', {variants[0]["ms_per_step"] / v["ms_per_step"]:.1f}× as fast' if yi < y[0] else ''
                ax.text(v['ms_per_step'], yi, f'  {v["ms_per_step"]:.0f} ms{note}', va='center', fontsize=9)
            ax.set_yticks(y, [v['label'] for v in variants])
            ax.set_xlim(0, 1.45 * max(v['ms_per_step'] for v in variants))
            ax.grid(False, axis='y')
            ax.grid(True, axis='x')
            ax.set_title(f'{task.upper()}: one training step of batch {GLUE_TASKS[task]["bs"]}')
        axes[-1][0].set_xlabel('milliseconds per step')
        fig.tight_layout()
        tag = bench_run['machine'].split(';')[0].split(',')[0].replace(' ', '_')
        for ext in ('png', 'svg'):
            fig.savefig(os.path.join(fig_dir, f'speed_{tag}.{ext}'), bbox_inches='tight', facecolor='white')
        plt.show()
if not benches:
    print('no speed benchmark yet (bench)')


# %% [markdown]
# ### 40. Text for the draft
# All the tables above in one text that asks for the report draft to be filled in with them. It is saved as
# `OUT_DIR/draft_results.md` next to the `figures` folder.

# %% run
draft_path = os.path.join(OUT_DIR, 'draft_results.md')
request = ['Here are the results of our RoLoRA notebook. Please update our report draft with them: fill in every '
           'pending number, table and sentence that they cover, compare them with the paper as the draft does, keep '
           "the draft's style, and leave whatever they do not cover marked as pending. Accuracy is in %, and "
           '"a ± b" is the mean and sample standard deviation over seeds. The graphs are in the figures folder next '
           'to this file.',
           f'Written on {time.strftime("%Y-%m-%d at %H:%M")} from the results in `{OUT_DIR}`; this session ran on '
           f'{machine}.']
with open(draft_path, 'w') as f:
    f.write('\n\n'.join(request + doc) + '\n')
print(f'saved as {draft_path}; the text follows\n')
print('\n\n'.join(request + doc))
