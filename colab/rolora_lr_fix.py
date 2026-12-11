# RoLoRA: reruns at corrected learning rates, a separate Colab notebook.
# Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems, project 9.
# colab/make_lr_fix_notebook.py turns this file into colab/RoLoRA_lr_fix.ipynb with the same rules as make_notebook.py.
# Sections 2 and 4-8 are copied unchanged from rolora_colab.py (only their numbers differ). This notebook writes only
# to its own folder, so RoLoRA_colab.ipynb and the results in rolora_results are not changed.

# %% [markdown]
# # RoLoRA: reruns at corrected learning rates
# Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems (project 9). A separate notebook for the
# RoBERTa-Large runs whose learning rates our review of the draft found doubtful. The LoRA layer, the loading of a task
# and the federated training are the same code as in `RoLoRA_colab.ipynb`. Everything goes to this notebook's own
# folder, `OUT_DIR` (`rolora_results/lr_fix` on Drive). The main notebook's results in `rolora_results` are only read,
# never changed.
#
# **Why these runs.** MRPC: in the main notebook's `mrpc_tune`, FFA-LoRA and RoLoRA reached the same validation
# accuracy at all three learning rates (they always answered "same"), and the tie went to the smallest rate, 0.002 and
# 0.005, although their training loss was lowest at the largest, 0.01 and 0.02. FedAvg-LoRA's rate, 0.02, won clearly
# and stays. RTE: with 20 clients none of the 24 tuning runs left chance level in its 15 rounds, so the chosen rates
# were close to arbitrary, and the paper reaches 78.82% with RoLoRA in this setting.
#
# **How to run:** *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all* and allow access to Google Drive.
# If Colab stops, *Run all* again: finished runs are skipped, and the run in progress continues from its last save, at
# most 2 minutes back. With `RUN = []` nothing trains and the last cell shows the results so far.
#
# ### 1. Settings
# `RUN` takes these entries; with both, `mrpc_fix` runs first.
#
# | entry | what it runs | time on a T4 |
# |:--|:--|--:|
# | `mrpc_fix` | MRPC's Table 1 again for RoLoRA (0.02) and FFA-LoRA (0.01), with 20, 50 and 3 clients (6 runs per seed) | 2 h per seed |
# | `rte_lr_check` | RTE with 20 clients for the full 30 rounds at learning rates 0.1 and 0.05, all three methods (6 runs per seed) | 3 h per seed |
#
# `SEEDS` sets the seeds (`[0]` matches the runs in the draft). `OLD_DIR` is the main notebook's `glue` folder, read for
# the tie-break and the comparison. `HOURS` pauses the runs after that many hours (0 means no limit). The speed
# settings (`PRECISION`, `ATTENTION`, `PADDING`, `LAYER_CACHE`) and `DATA_DIR` are the main notebook's.

# %% run
RUN = ['mrpc_fix', 'rte_lr_check']
SEEDS = [0]
OUT_DIR = '/content/drive/MyDrive/rolora_results/lr_fix'
OLD_DIR = '/content/drive/MyDrive/rolora_results/glue'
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
# shows the machine. It stops if the runtime has no GPU, or if `OUT_DIR` is the main notebook's results folder, so
# nothing of it can be replaced.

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
if os.path.normpath(OUT_DIR) in (os.path.normpath(OLD_DIR), os.path.normpath(os.path.dirname(OLD_DIR))):
    raise RuntimeError('OUT_DIR must be a folder of its own, not the main notebook\'s results folder')
for sub in ('glue', 'figures'):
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
print(f'earlier results read from {OLD_DIR}: {len(glob.glob(os.path.join(OLD_DIR, "*.json")))} files')
print('machine:', machine)
if device.type == 'cpu' and RUN:
    raise RuntimeError('this runtime has no GPU: choose Runtime > Change runtime type > T4 GPU, then Run all again')


# %% [markdown]
# ## RoBERTa-Large on GLUE
# Federated fine-tuning of RoBERTa-Large with LoRA: FedAvg-LoRA averages A and B separately, so the average of the
# products B·A is not exact; FFA-LoRA freezes A; RoLoRA trains B in odd rounds and A in even rounds, so every average
# is exact.
#
# ### 4. RoBERTa-Large: settings
# The paper's setup: its learning-rate grid, the rounds with 3 clients and the batch size of each task (its Table 6),
# LoRA of rank 4 on W_q and W_v of the top layers (its Table 7), plain SGD with weight decay and 20 local steps, and
# its accuracies for comparison. With N clients a run has rounds_3 × 3 / N rounds, so every run trains on the same
# number of examples. MRPC, our new dataset, gets RTE's settings. A run in progress is saved every `CKPT_SECONDS`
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
NAMES = dict(fedavg='FedAvg-LoRA', ffa='FFA-LoRA', rolora='RoLoRA')
TUNE_ORDER = (5e-3, 2e-2, 1e-3, 5e-2, 1e-2, 2e-3, 1e-1, 5e-4)
MOMENTUM = dict(mom=0.9, slr=0.1)
DELTA = 1e-6
SPEC = dict(task=None, clients=None, method=None, lr=None, seed=0, split='iid', p=1.0, frac=1.0, mom=0.0, slr=1.0,
            prox=0.0, cdp=None, rdp=None, rounds=None, steps=None, bs=None, evalcap=None, tag=None)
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
# ### 5. LoRA layer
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
# ### 6. Privacy accounting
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
# ### 7. Loading a task
# `load_task(task)` tokenizes a GLUE task (once per session), loads RoBERTa-Large with every weight frozen, the random
# classifier head too, and adds LoRA. When it fits in GPU memory, it computes the output of the frozen lower layers once
# for every example and keeps only the top layers, after checking that the top layer then gives the same output as the
# full model (the random head is left out of this test). `logits_of(lab, part, idx)` runs the model on a batch, padded
# to its longest example.

# %%
def load_task(task, precision=PRECISION, attention=ATTENTION, padding=PADDING, layer_cache=LAYER_CACHE):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    cfg = GLUE_TASKS[task]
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
    model.to(device)
    mods = []
    for layer in model.roberta.encoder.layer[cfg['layers'][0]:cfg['layers'][1]]:
        for proj in ('query', 'value'):
            setattr(layer.attention.self, proj, LoRALinear(getattr(layer.attention.self, proj), RANK, ALPHA, LORA_DROPOUT))
            mods.append(getattr(layer.attention.self, proj))
    model.train()
    precision_name = {None: 'fp32', torch.float16: 'fp16 mixed precision', torch.bfloat16: 'bf16 mixed precision'}[amp]
    print(f'  model ready in {time.time() - t:.0f} s ({model.config.num_hidden_layers} layers, {attention} attention, '
          f'{precision_name})')
    out = dict(task=task, model=model, mods=mods, data=data, labels=np.asarray(raw['train']['labels']), amp=amp,
               scaler_on=amp == torch.float16 and device.type == 'cuda', precision=precision_name, attention=attention,
               padding=padding, cache=None)

    first = cfg['layers'][0]
    need = (int(data['train']['lengths'].sum() + data['test']['lengths'].sum()) * model.config.hidden_size
            * (2 if amp is not None else 4))
    if layer_cache == 'auto' and device.type == 'cuda' and need > 0.35 * torch.cuda.mem_get_info()[0]:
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
# ### 8. Federated training
# `train_runs(name, runs)` says how many of the runs have finished and, if `name` is in `RUN`, trains the others one
# after another. It returns their results (None for a run that has not finished). A run splits our training part
# over the clients (equally, or by a Dirichlet distribution of the labels). In each round the joining clients take 20
# local SGD steps on the matrices their method trains in that round (with the FedProx term, or with per-example
# clipping and noise for record-level privacy), and the server averages their changes (clipped and noised for
# client-level privacy, with server momentum if set). It evaluates about 15 times, saves a checkpoint every 2 minutes
# and writes the finished run to `OUT_DIR/glue`. While it trains it shows the table of runs, the live chart and the
# progress line, and copies the chart and the line to `progress.png` and `progress.txt` next to the results (if they
# cannot be drawn, the training goes on). RTE and MRPC runs need the frozen-layer cache: it stops if the cache is off,
# and trains again a result or a checkpoint that an older version of this notebook made without the cache.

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
        bits += [f'{key}{s[key]}' for key in ('rounds', 'steps', 'bs', 'evalcap', 'tag') if s[key] is not None]
        names.append('_'.join([b for b in bits if b] + [f's{s["seed"]}']))
        path = os.path.join(folder, names[-1] + '.json')
        result = json.loads(pathlib.Path(path).read_text()) if os.path.exists(path) else None
        stale.append(bool(result) and s['task'] in ('rte', 'mrpc') and use_cache and not result.get('cached_layers'))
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
        expected = GLUE_TASKS[s['task']]['layers'][0] if s['task'] in ('rte', 'mrpc') and use_cache else 0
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
        if lab is None or lab['task'] != s['task']:
            lab = model = mods = data = None
            lab = load_task(s['task'])
        model, mods, data, task = lab['model'], lab['mods'], lab['data'], GLUE_TASKS[s['task']]
        cached_now = lab['cache']['first'] if lab['cache'] else 0
        if not cached_now and s['task'] in ('rte', 'mrpc') and use_cache:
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
        nA, nB = sum(a.numel() for a in A0), sum(b.numel() for b in B0)
        scaler = torch.amp.GradScaler(device.type, init_scale=2.0 ** 12, enabled=lab['scaler_on'])
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False) if os.path.exists(ckpt_path) else None
        if ck and ck['spec'] != s:
            raise RuntimeError(f'{ckpt_path} belongs to a different run; delete it to start that run over')
        if ck and ck['state'].get('cached_layers', 0) != cached_now:
            print('  its checkpoint was made with another frozen-layer cache setting, so this run starts over')
            ck = None
        if ck:
            st = dict(ck['state'], **{key: [x.to(device) for x in ck['state'][key]] for key in ('A', 'B', 'vA', 'vB')})
            if lab['scaler_on'] and st['scaler']:
                scaler.load_state_dict(st['scaler'])
            print(f'  resuming after round {st["round"]} of {rounds}')
        else:
            st = dict(round=0, A=A0, B=B0, vA=[torch.zeros_like(a) for a in A0], vB=[torch.zeros_like(b) for b in B0],
                      stream=(np.zeros(N, np.int64), np.zeros(N, np.int64)), ver=np.zeros(2, np.int64),
                      ver_client=np.zeros((N, 2), np.int64), bytes=0, client_rounds=0, seconds=0.0,
                      loss_scale=1024.0 if lab['amp'] == torch.float16 else 1.0, good_steps=0, scaler={},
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
                    tA, tB = dict(fedavg=(True, True), ffa=(False, True), rolora=(rnd % 2 == 0, rnd % 2 == 1))[s['method']]
                    pos, epoch = st['stream'][0].copy(), st['stream'][1].copy()
                    ver, ver_client = st['ver'].copy(), st['ver_client'].copy()
                    sumA = [torch.zeros_like(a) for a in st['A']] if tA else None
                    sumB = [torch.zeros_like(b) for b in st['B']] if tB else None
                    keep = [] if tA and tB else None
                    norms, client_losses, sent, shuffles = [], [], 0, {}
                    dp_scale, dp_good = st['loss_scale'], st['good_steps']

                    for jc, c in enumerate(join.tolist()):
                        for m, a, b in zip(mods, st['A'], st['B']):
                            with torch.no_grad():
                                m.lora_A.copy_(a)
                                m.lora_B.copy_(b)
                            m.lora_A.requires_grad_(tA)
                            m.lora_B.requires_grad_(tB)
                        params = ([m.lora_A for m in mods] if tA else []) + ([m.lora_B for m in mods] if tB else [])
                        anchors = (list(st['A']) if tA else []) + (list(st['B']) if tB else [])
                        opt = torch.optim.SGD(params, lr=s['lr'], weight_decay=WEIGHT_DECAY)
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
                                scaler.step(opt)
                                scaler.update()
                                opt.zero_grad(set_to_none=True)
                            total += losses.detach().mean()

                        dA = [m.lora_A.detach() - a for m, a in zip(mods, st['A'])] if tA else None
                        dB = [m.lora_B.detach() - b for m, b in zip(mods, st['B'])] if tB else None
                        for m in mods:
                            m.lora_A.requires_grad_(False)
                            m.lora_B.requires_grad_(False)
                            m.capture = None
                        client_losses.append(float(total) / steps)
                        norm = math.sqrt(float(torch.stack([x.pow(2).sum() for x in (dA or []) + (dB or [])]).sum()))
                        norms.append(norm)
                        if keep is not None:
                            keep.append((dA, dB))
                        if s['cdp']:
                            f = min(1.0, s['cdp'][0] / (norm + 1e-12))
                            dA = [x * f for x in dA] if tA else None
                            dB = [x * f for x in dB] if tB else None
                        for acc, upd in ((sumA, dA), (sumB, dB)):
                            if acc is not None:
                                for x, delta in zip(acc, upd):
                                    x.add_(delta)
                        sent += 4 * (nA * int(ver_client[c, 0] != ver[0]) + nB * int(ver_client[c, 1] != ver[1])
                                     + nA * tA + nB * tB)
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
                    new.update(round=rnd, A=A, B=B, vA=vA, vB=vB, stream=(pos, epoch), ver=ver, ver_client=ver_client,
                               bytes=st['bytes'] + sent, client_rounds=st['client_rounds'] + len(join),
                               loss_scale=dp_scale, good_steps=dp_good, scaler=scaler.state_dict())

                if rnd % eval_every == 0 or rnd == rounds:
                    with torch.no_grad():
                        for m, a, b in zip(mods, new['A'], new['B']):
                            m.lora_A.copy_(a)
                            m.lora_B.copy_(b)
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
                    state = {key: [x.cpu() for x in st[key]] for key in ('A', 'B', 'vA', 'vB')}
                    torch.save(dict(spec=s, state=dict(st, seconds=spent + time.time() - t0, **state)), ckpt_path + '.tmp')
                    os.replace(ckpt_path + '.tmp', ckpt_path)
                    last_save = time.time()
                    if out_of_time:
                        raise TimeoutError(f'{run_name} paused after round {rnd} of {rounds}; '
                                           'run all cells again to continue')
        except KeyboardInterrupt:
            state = {key: [x.cpu() for x in st[key]] for key in ('A', 'B', 'vA', 'vB')}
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
                   rank=RANK, alpha=ALPHA, lora_dropout=LORA_DROPOUT, weight_decay=WEIGHT_DECAY, max_len=MAX_LEN,
                   lora_layers=list(range(*task['layers'])), params_A=nA, params_B=nB, examples_per_client=sizes,
                   val_size=len(val_idx), test_size=len(test_idx),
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
# ## Reruns
# Each cell says how many of its runs have finished, and trains the others when its name is in `RUN`.
#
# ### 9. MRPC: Table 1 at the rates the training loss prefers
# `mrpc_fix`: the cell first shows `mrpc_tune`'s results for RoLoRA and FFA-LoRA from `OLD_DIR` and picks each method's
# rate again: the best validation accuracy (the mean of the last three evaluations), with ties broken by the lower
# training loss over the last five rounds. If `OLD_DIR` has no tuning results, it takes 0.02 and 0.01. Then it trains
# MRPC with 20, 50 and 3 clients for each seed in `SEEDS`. Always answering "same" scores 68.4%.

# %% run
mrpc_tie = []
for m in ('rolora', 'ffa'):
    for f in sorted(glob.glob(os.path.join(OLD_DIR, f'mrpc_c20_{m}_lr*_frac0.5_s0.json'))):
        r = json.loads(pathlib.Path(f).read_text())
        mrpc_tie.append((m, r['spec']['lr'], float(np.mean(r['val'][-3:])), float(np.mean(r['loss'][-5:]))))
mrpc_fix_lrs = dict(rolora=0.02, ffa=0.01)
for m in mrpc_fix_lrs:
    rows = [t for t in mrpc_tie if t[0] == m]
    if rows:
        mrpc_fix_lrs[m] = max(rows, key=lambda t: (t[2], -t[3]))[1]
if mrpc_tie:
    display(Markdown('| method | learning rate | validation, last 3 evaluations | training loss, last 5 rounds |\n'
                     '|:--|--:|--:|--:|\n'
                     + '\n'.join(f'| {NAMES[m]} | {lr:g} | {v:.2f} | {lo:.4f} |' for m, lr, v, lo in mrpc_tie)))
else:
    print(f'no MRPC tuning results in {OLD_DIR}, so the rerun takes the rates found in the review')
print('MRPC learning rates for the rerun:', mrpc_fix_lrs)
mrpc_fix = [dict(SPEC, task='mrpc', clients=clients, method=m, lr=mrpc_fix_lrs[m], seed=seed)
            for seed in SEEDS for clients in (20, 50, 3) for m in ('rolora', 'ffa')]
mrpc_fix_results = train_runs('mrpc_fix', mrpc_fix)


# %% [markdown]
# ### 10. RTE: 20 clients at larger learning rates
# `rte_lr_check`: RTE with 20 clients for the full 30 rounds at 0.1 and then 0.05, for RoLoRA, FFA-LoRA and
# FedAvg-LoRA and each seed in `SEEDS`. The paper reports 78.82% for RoLoRA in this setting; our runs at the tuned rates
# stayed near the 52.7% of always giving one answer.

# %% run
rte_lr_check = [dict(SPEC, task='rte', clients=20, method=m, lr=lr, seed=seed)
                for seed in SEEDS for lr in (0.1, 0.05) for m in ('rolora', 'ffa', 'fedavg')]
rte_lr_check_results = train_runs('rte_lr_check', rte_lr_check)


# %% [markdown]
# ## Results
# ### 11. Earlier runs against the reruns
# A table with each rerun next to the main notebook's run of the same setting (its learning rate and final test
# accuracy), FedAvg-LoRA's earlier MRPC runs for comparison, and the paper's number; then a graph of the test accuracy
# by round (reruns solid, RTE at 0.05 dash-dotted, earlier runs dashed, the score of always giving one answer dotted).
# Both are saved in `OUT_DIR`, as `lr_fix_results.md` and `figures/lr_fix.png`.

# %% run
mrpc_kept = [dict(SPEC, task='mrpc', clients=clients, method='fedavg', seed=seed) for seed in SEEDS for clients in (20, 50, 3)]
compare = []
for runs, results in ((mrpc_fix, mrpc_fix_results), (rte_lr_check, rte_lr_check_results), (mrpc_kept, None)):
    for i, s in enumerate(runs):
        pattern = os.path.join(OLD_DIR, f'{s["task"]}_c{s["clients"]}_{s["method"]}_lr*_s{s["seed"]}.json')
        found = [f for f in glob.glob(pattern) if '_frac' not in f]
        old = json.loads(pathlib.Path(found[0]).read_text()) if len(found) == 1 else None
        compare.append((s, results[i] if results else None, old))
compare.sort(key=lambda t: (t[0]['task'], t[0]['seed'], -t[0]['clients'], METHODS.index(t[0]['method'])))

lines = ['| task | clients | seed | method | earlier run: rate, test | rerun: rate, test | paper | one answer |',
         '|:--|--:|--:|:--|--:|--:|--:|--:|']
for s, r, old in compare:
    paper = PAPER.get((s['task'], 'iid', s['clients']), {}).get(s['method'])
    rerun = 'not rerun' if s['lr'] is None else f'{s["lr"]:g}, ' + (f'{r["final_test"]:.2f}' if r else 'not run yet')
    lines.append(f'| {s["task"].upper()} | {s["clients"]} | {s["seed"]} | {NAMES[s["method"]]} | '
                 + (f'{old["spec"]["lr"]:g}, {old["final_test"]:.2f}' if old else 'not found') + f' | {rerun} | '
                 + (f'{paper:.2f}' if paper else '–') + f' | {MAJORITY[s["task"]]} |')
table = '\n'.join(lines)
display(Markdown(table))

panels = [('mrpc', 20), ('mrpc', 50), ('mrpc', 3), ('rte', 20)]
fig, axes = plt.subplots(1, len(panels), figsize=(15, 3.4))
for ax, (task, clients) in zip(axes, panels):
    shown = set()
    for s, r, old in compare:
        if (s['task'], s['clients'], s['seed']) != (task, clients, SEEDS[0]):
            continue
        if old and s['method'] not in shown:
            shown.add(s['method'])
            ax.plot(old['eval_round'], old['test'], color=COLOR[s['method']], linestyle='--', linewidth=1.2, alpha=0.8)
        if r:
            ax.plot(r['eval_round'], r['test'], color=COLOR[s['method']],
                    linestyle='-.' if task == 'rte' and s['lr'] != 0.1 else '-')
    ax.axhline(MAJORITY[task], color=INK2, linestyle=':', linewidth=1)
    ax.set_title(f'{task.upper()}, {clients} clients')
    ax.set_xlabel('round')
axes[0].set_ylabel('test accuracy (%)')
handles = ([Line2D([], [], color=COLOR[m], label=NAMES[m]) for m in METHODS]
           + [Line2D([], [], color=INK2, linestyle=ls, label=lb)
              for ls, lb in (('-', 'rerun'), ('-.', 'rerun, RTE at 0.05'), ('--', 'earlier run'),
                             (':', 'always one answer'))])
fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, -0.1))
fig.savefig(os.path.join(OUT_DIR, 'figures', 'lr_fix.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

pathlib.Path(OUT_DIR, 'lr_fix_results.md').write_text(f'# Reruns at corrected learning rates\n\n{machine}\n\n{table}\n')
print('saved', os.path.join(OUT_DIR, 'lr_fix_results.md'), 'and', os.path.join(OUT_DIR, 'figures', 'lr_fix.png'))
