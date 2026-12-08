#!/usr/bin/env python3
"""Federated LoRA on the MNIST toy model from the RoLoRA paper (Section 4.2, Figure 2).

Model (paper Eq. 10): f(x) = ReLU(x A B) W_out with x in R^784, A in R^(784x16),
B in R^(16x784) and W_out in R^(784x10). W_out is fixed; only A and B are trained.
Each client trains 5 local epochs with batch size 64 (plain SGD, constant learning rate).

Methods (the server round counter decides what is trained, so the schedule stays in sync
even when only some clients join a round):
  fedavg         FedAvg of LoRA: train A and B every round, average each separately
  ffa            FFA-LoRA: A stays at its random start, train only B
  rolora         RoLoRA: odd rounds train B (A frozen), even rounds train A (B frozen)
  rolora_block2  extension: B, B, A, A, ... (each matrix gets two rounds in a row)

Options per configuration (written as method:lr[:key=value...]):
  mom=0.9        server momentum (FedAvgM), applied per matrix in the rounds it is trained
  slr=0.1        server learning rate (default 1); mom=0.9:slr=0.1 averages updates over ~10
                 rounds without making the long-run step larger
  prox=0.01      FedProx proximal term mu/2 * ||w - w_global||^2 in the local loss
  cdp=C/z        client-level DP-FedAvg: clip each client update to norm C, add Gaussian
                 noise with std z*C to the sum, divide by the expected number of clients
  rdp=C/z        record-level DP-SGD: clip each example's gradient to norm C and add
                 noise with std z*C to each batch sum

Many configurations (method x learning rate x options) are trained at once as one batched
computation, so one run gives a whole learning-rate sweep. All configurations in a run share
the client split, the initial weights, the batch order and the participation draws, so the
comparison between methods is paired.

Choices the paper does not specify (ours):
  - A, B and W_out use PyTorch's default nn.Linear initialization (uniform in +-1/sqrt(fan_in)).
    LoRA's usual B = 0 start does not work here: ReLU(x A 0) = 0 has zero gradient.
  - 5,000 training images are held out as a validation set for choosing learning rates;
    the 10,000 test images are only used for reporting.
  - Client datasets are cut to equal size so all clients take the same number of steps.

Usage:
  python toy_mnist.py run --clients 10 --seed 0 --methods fedavg,ffa,rolora --lrs paper \
      --rounds 100 --out ../results/toy/fig2_c10_s0.json
  python toy_mnist.py run --clients 50 --participation 0.2 --configs rolora:0.05,rolora:0.05:mom=0.9 ...
  python toy_mnist.py bench --clients 5 --k 24
A run that hits --time-budget saves a checkpoint and exits with code 3; running the same
command again resumes it.
"""
import argparse
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D, R, C, BS, EPOCHS = 784, 16, 10, 64, 5
PAPER_LRS = [5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]  # the paper's grid (Section 5)
METHODS = ('fedavg', 'ffa', 'rolora', 'rolora_block2')


def pick_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ----------------------------------------------------------------------------- data
def load_mnist(data_dir):
    def read(name, offset):
        with gzip.open(os.path.join(data_dir, name + '.gz')) as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)
    xtr = read('train-images-idx3-ubyte', 16).reshape(-1, D).astype(np.float32) / 255
    ytr = read('train-labels-idx1-ubyte', 8).astype(np.int64)
    xte = read('t10k-images-idx3-ubyte', 16).reshape(-1, D).astype(np.float32) / 255
    yte = read('t10k-labels-idx1-ubyte', 8).astype(np.int64)
    perm = np.random.default_rng(12345).permutation(len(xtr))  # same split for every run
    val, tr = perm[:5000], perm[5000:]
    return (xtr[tr], ytr[tr]), (xtr[val], ytr[val]), (xte, yte)


def split_clients(y, n_clients, rng):
    """Label-skewed split used in the paper, plus a 50-client version.
    5 clients: client c holds digits {2c, 2c+1}. 10 clients: client c holds digit c.
    50 clients: each digit's images are split over 5 clients (each client holds one digit).
    Returns an (N, m) array of training indices; clients are cut to the same size m."""
    if n_clients == 5:
        parts = [rng.permutation(np.flatnonzero(y // 2 == c)) for c in range(5)]
    elif n_clients == 10:
        parts = [rng.permutation(np.flatnonzero(y == c)) for c in range(10)]
    elif n_clients == 50:
        parts = []
        for digit in range(10):
            parts += np.array_split(rng.permutation(np.flatnonzero(y == digit)), 5)
    else:
        raise ValueError('clients must be 5, 10 or 50')
    m = min(len(p) for p in parts)
    return np.stack([p[:m] for p in parts])


def init_params(seed):
    g = torch.Generator().manual_seed(1000 + seed)

    def linear(shape, fan_in):  # nn.Linear's default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
        return (torch.rand(shape, generator=g) * 2 - 1) / math.sqrt(fan_in)
    return linear((D, R), D), linear((R, D), R), linear((D, C), D)


# ----------------------------------------------------------------------------- configs
def parse_config(text):
    fields = text.split(':')
    cfg = dict(name=text, method=fields[0], lr=float(fields[1]), mom=0.0, slr=1.0, prox=0.0,
               cdp_clip=0.0, cdp_z=0.0, rdp_clip=0.0, rdp_z=0.0)
    if cfg['method'] not in METHODS:
        raise ValueError(f'unknown method {cfg["method"]}')
    for kv in fields[2:]:
        key, val = kv.split('=')
        if key in ('cdp', 'rdp'):
            clip, z = val.split('/')
            cfg[key + '_clip'], cfg[key + '_z'] = float(clip), float(z)
        elif key in ('mom', 'slr', 'prox'):
            cfg[key] = float(val)
        else:
            raise ValueError(f'unknown option {key}')
    return cfg


def expand_configs(args):
    if args.configs:
        names = args.configs.split(',')
    else:
        lrs = PAPER_LRS if args.lrs == 'paper' else [float(v) for v in args.lrs.split(',')]
        names = [f'{m}:{lr:g}{args.suffix}' for m in args.methods.split(',') for lr in lrs]
    return [parse_config(n) for n in names]


def trains(method, rnd):
    """(train_A, train_B) in server round rnd (1-based)."""
    if method == 'fedavg':
        return 1.0, 1.0
    if method == 'ffa':
        return 0.0, 1.0
    if method == 'rolora':
        return (0.0, 1.0) if rnd % 2 == 1 else (1.0, 0.0)
    if method == 'rolora_block2':
        return (0.0, 1.0) if ((rnd - 1) // 2) % 2 == 0 else (1.0, 0.0)
    raise ValueError(method)


# ----------------------------------------------------------------------------- model math
def lora_grads(xb, yb, a, b, W, mA, mB, rdp_clip=None, rdp_z=None, gen=None):
    """Gradients of the mean cross-entropy of f(x) = ReLU(x a b) W on one batch per client.

    xb (1, n, BS, D) inputs, yb (1, n, BS, C) one-hot labels, a (K, n, D, R), b (K, n, R, D),
    mA/mB (K, 1, 1, 1) masks for the matrices being trained. Returns (gA, gB, loss (K, n)).
    With rdp_clip (K, 1, 1) > 0, every example's gradient on the trained matrices is clipped
    to that norm and Gaussian noise with std rdp_z * rdp_clip is added to the batch sum.
    An example's gradient for A is the outer product x_j dz_j^T, so its norm is |x_j| |dz_j|
    (same for B with z_j and dh_j); this makes per-example clipping cheap for this model."""
    bs = xb.shape[-2]
    z = xb @ a                                   # (K, n, BS, R)
    h = z @ b                                    # (K, n, BS, D)
    pos = h > 0
    logits = (h * pos) @ W                       # (K, n, BS, C)
    logp = torch.log_softmax(logits, -1)
    loss = -(logp * yb).sum(-1).mean(-1)
    g = logp.exp() - yb                          # d loss_j / d logits_j
    dh = (g @ W.T) * pos                         # (K, n, BS, D)
    dz = dh @ b.transpose(-1, -2)                # (K, n, BS, R)
    if rdp_clip is not None:
        na2 = (xb * xb).sum(-1) * (dz * dz).sum(-1)
        nb2 = (z * z).sum(-1) * (dh * dh).sum(-1)
        norm = torch.sqrt(mA[..., 0] * na2 + mB[..., 0] * nb2) + 1e-12
        scale = torch.where(rdp_clip > 0, torch.clamp(rdp_clip / norm, max=1.0), torch.ones_like(norm))
        dh = dh * scale.unsqueeze(-1)
        dz = dz * scale.unsqueeze(-1)
    gB = z.transpose(-1, -2) @ dh                # (K, n, R, D), summed over the batch
    gA = xb.transpose(-1, -2) @ dz               # (K, n, D, R)
    if rdp_clip is not None:
        std = (rdp_z * rdp_clip).unsqueeze(-1)   # (K, 1, 1, 1)
        gA = gA + std * torch.randn(gA.shape, device=gA.device, generator=gen)
        gB = gB + std * torch.randn(gB.shape, device=gB.device, generator=gen)
    return gA / bs, gB / bs, loss


def evaluate(A, B, W, x, y, chunk=2000):
    hit = torch.zeros(A.shape[0], device=A.device)
    for i in range(0, len(x), chunk):
        h = torch.relu((x[i:i + chunk] @ A) @ B)          # (K, M, D)
        hit += ((h @ W).argmax(-1) == y[i:i + chunk]).sum(1)
    return (100 * hit / len(x)).cpu().tolist()


def gram_sq_norm(U, V):
    """||U V||_F^2 computed from small Gram matrices: tr((U^T U)(V V^T))."""
    return ((U.transpose(-1, -2) @ U) * (V @ V.transpose(-1, -2))).sum((-1, -2))


def aggregation_error(a, b, A, B):
    """Relative error of averaging A and B separately:
    ||mean_i(a_i b_i) - mean(a) mean(b)||_F / ||mean_i(a_i b_i) - A B||_F, per configuration.
    Written with deviations so float32 does not subtract large, nearly equal numbers:
      mean_i(a_i b_i) - mean(a) mean(b) = mean_i((a_i - mean(a)) (b_i - mean(b)))
      mean_i(a_i b_i) - A B = mean(da) B + A mean(db) + mean_i(da_i db_i), da_i = a_i - A.
    The error is exactly 0 when every client shares the same A (RoLoRA, FFA-LoRA)."""
    K, n = a.shape[:2]

    def stack_a(x):  # (K, n, D, R) -> (K, D, n*R), scaled by 1/n
        return x.permute(0, 2, 1, 3).reshape(K, D, n * R) / n

    da, db = a - A.unsqueeze(1), b - B.unsqueeze(1)
    ca, cb = da - da.mean(1, keepdim=True), db - db.mean(1, keepdim=True)
    err = gram_sq_norm(stack_a(ca), cb.reshape(K, n * R, D))
    upd = gram_sq_norm(torch.cat([da.mean(1), A, stack_a(da)], -1),
                       torch.cat([B, db.mean(1), db.reshape(K, n * R, D)], -2))
    return torch.sqrt(err.clamp(min=0) / upd.clamp(min=1e-30)).cpu().tolist()


# ----------------------------------------------------------------------------- training
# options that do not change the results, so a paused run may resume on another machine or device
RESUME_IGNORES = ('time_budget', 'device', 'ckpt_every', 'data')


def run_signature(options):
    """The options a checkpoint must match to be resumed."""
    return {k: v for k, v in options.items() if k not in RESUME_IGNORES}


def run(args):
    dev = pick_device(args.device)
    configs = expand_configs(args)
    K = len(configs)
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist(args.data)
    parts = split_clients(ytr, args.clients, np.random.default_rng([args.seed, 0]))
    N, m = parts.shape
    spe = m // BS                               # local steps per epoch
    steps = spe * EPOCHS                        # local steps per round
    X = torch.tensor(xtr, device=dev)
    Y = torch.tensor(np.eye(C, dtype=np.float32)[ytr], device=dev)
    xva, yva, xte, yte = (torch.tensor(t, device=dev) for t in (xva, yva, xte, yte))
    A0, B0, W = init_params(args.seed)
    W = W.to(dev)

    def col(key):
        return torch.tensor([c[key] for c in configs], device=dev, dtype=torch.float32)
    lr, mom, prox = col('lr').view(K, 1, 1, 1), col('mom').view(K, 1, 1), col('prox').view(K, 1, 1, 1)
    slr = col('slr').view(K, 1, 1)
    cdp_clip, cdp_z = col('cdp_clip'), col('cdp_z')
    rdp_clip, rdp_z = col('rdp_clip').view(K, 1, 1), col('rdp_z').view(K, 1, 1)
    any_cdp, any_rdp, any_prox = bool((cdp_clip > 0).any()), bool((rdp_clip > 0).any()), bool((prox > 0).any())

    ckpt_path = args.out + '.ckpt.pt'
    signature = run_signature(dict(vars(args), configs=[c['name'] for c in configs]))
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, weights_only=False)
        if run_signature(st['signature']) != signature:  # older checkpoints also stored the data path
            sys.exit(f'{ckpt_path} belongs to a different command; delete it to start over')
        A, B, vA, vB = (st[k].to(dev) for k in ('A', 'B', 'vA', 'vB'))
        rng_part, rng_batch = np.random.default_rng(), np.random.default_rng()
        rng_part.bit_generator.state, rng_batch.bit_generator.state = st['rng_part'], st['rng_batch']
        gen = torch.Generator(device='cpu')
        gen.set_state(st['gen'])
        hist, start, spent = st['hist'], st['round'] + 1, st['seconds']
        print(f'resuming at round {start}', flush=True)
    else:
        A = A0.to(dev).expand(K, D, R).clone()
        B = B0.to(dev).expand(K, R, D).clone()
        vA, vB = torch.zeros_like(A), torch.zeros_like(B)
        rng_part = np.random.default_rng([args.seed, 1])
        rng_batch = np.random.default_rng([args.seed, 2])
        gen = torch.Generator(device='cpu').manual_seed(7919 * (args.seed + 1))
        hist = dict(round=[], val=[], test=[], agg_err=[], joined=[], loss=[])
        start, spent = 1, 0.0
        acc0 = evaluate(A, B, W, xte, yte)
        hist['round'].append(0); hist['val'].append(evaluate(A, B, W, xva, yva)); hist['test'].append(acc0)
        hist['agg_err'].append([0.0] * K); hist['joined'].append(0); hist['loss'].append([float('nan')] * K)

    def randn(shape):  # DP noise; drawn on the CPU so runs are reproducible on any device
        return torch.randn(shape, generator=gen).to(dev)

    t0 = last_save = time.time()
    for rnd in range(start, args.rounds + 1):
        if args.participation >= 1:
            join = np.arange(N)
        else:
            while True:  # Bernoulli(p) participation, the same draw for every configuration
                join = np.flatnonzero(rng_part.random(N) < args.participation)
                if len(join) or any_cdp:
                    break
        n = len(join)
        masks = [trains(c['method'], rnd) for c in configs]
        mA = torch.tensor([mk[0] for mk in masks], device=dev).view(K, 1, 1, 1)
        mB = torch.tensor([mk[1] for mk in masks], device=dev).view(K, 1, 1, 1)
        sumA, sumB = torch.zeros_like(A), torch.zeros_like(B)
        err, loss_round = [0.0] * K, [float('nan')] * K
        if n:
            a = A.unsqueeze(1).expand(K, n, D, R).clone()
            b = B.unsqueeze(1).expand(K, n, R, D).clone()
            Ag, Bg = A.unsqueeze(1), B.unsqueeze(1)
            order = np.stack([np.concatenate([parts[c][rng_batch.permutation(m)[:spe * BS]]
                                              for _ in range(EPOCHS)]) for c in join])
            order = torch.tensor(order.reshape(n, steps, BS).transpose(1, 0, 2), device=dev)
            loss_sum = torch.zeros(K, device=dev)
            for s in range(steps):
                idx = order[s]
                gA, gB, loss = lora_grads(X[idx].unsqueeze(0), Y[idx].unsqueeze(0), a, b, W, mA, mB,
                                          rdp_clip if any_rdp else None, rdp_z if any_rdp else None,
                                          None)
                if any_prox:
                    gA = gA + prox * (a - Ag)
                    gB = gB + prox * (b - Bg)
                a = a - lr * mA * gA
                b = b - lr * mB * gB
                if s >= steps - spe:  # mean training loss over the last local epoch
                    loss_sum += loss.mean(1)
            loss_round = (loss_sum / spe).cpu().tolist()
            if args.agg_error:
                err = aggregation_error(a, b, A, B)
            dA, dB = a - A.unsqueeze(1), b - B.unsqueeze(1)
            if any_cdp:  # clip each client's update (only the matrices it trained)
                norm = torch.sqrt(mA[:, :, 0, 0] * dA.pow(2).sum((-1, -2)) + mB[:, :, 0, 0] * dB.pow(2).sum((-1, -2)))
                scale = torch.where(cdp_clip.view(K, 1) > 0, torch.clamp(cdp_clip.view(K, 1) / (norm + 1e-12), max=1.0),
                                    torch.ones_like(norm))
                dA, dB = dA * scale.view(K, n, 1, 1), dB * scale.view(K, n, 1, 1)
            sumA, sumB = dA.sum(1), dB.sum(1)
        if any_cdp:  # Gaussian mechanism on the sum, fixed denominator q*N (DP-FedAvg)
            std = (cdp_z * cdp_clip).view(K, 1, 1)
            sumA = sumA + std * randn(sumA.shape)
            sumB = sumB + std * randn(sumB.shape)
        denom = torch.where(cdp_clip > 0, torch.full_like(cdp_clip, args.participation * N),
                            torch.full_like(cdp_clip, max(n, 1))).view(K, 1, 1)
        mA3, mB3 = mA.view(K, 1, 1), mB.view(K, 1, 1)
        # FedAvgM: momentum buffers move only in the rounds where their matrix is trained
        vA = mA3 * (mom * vA + sumA / denom) + (1 - mA3) * vA
        vB = mB3 * (mom * vB + sumB / denom) + (1 - mB3) * vB
        A = A + mA3 * slr * vA
        B = B + mB3 * slr * vB

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            hist['round'].append(rnd)
            hist['val'].append(evaluate(A, B, W, xva, yva))
            hist['test'].append(evaluate(A, B, W, xte, yte))
            hist['agg_err'].append(err)
            hist['joined'].append(int(n))
            hist['loss'].append(loss_round)
        if rnd % 10 == 0 or rnd == args.rounds:
            best = max(range(K), key=lambda k: hist['test'][-1][k])
            print(f'round {rnd}/{args.rounds}  {time.time() - t0:.0f}s  joined {n}  '
                  f'best test {hist["test"][-1][best]:.2f} ({configs[best]["name"]})', flush=True)
        over_budget = args.time_budget and time.time() - t0 > args.time_budget
        if rnd < args.rounds and (over_budget or time.time() - last_save > args.ckpt_every):
            # periodic checkpoint, so an interrupted run loses at most ckpt_every seconds
            torch.save(dict(signature=signature, A=A.cpu(), B=B.cpu(), vA=vA.cpu(), vB=vB.cpu(),
                            rng_part=rng_part.bit_generator.state, rng_batch=rng_batch.bit_generator.state,
                            gen=gen.get_state(), hist=hist, round=rnd, seconds=spent + time.time() - t0),
                       ckpt_path)
            last_save = time.time()
            if over_budget:
                print(f'PAUSED after round {rnd}; run the same command again to continue', flush=True)
                sys.exit(3)

    msg = [2 * 4 * (D * R * (1 if c['method'] != 'fedavg' else 2)) for c in configs]
    out = dict(command=' '.join(sys.argv), clients=N, examples_per_client=int(m), local_steps=steps,
               seed=args.seed, rounds=args.rounds, participation=args.participation,
               configs=configs, bytes_per_client_round=msg, device=str(dev),
               seconds=spent + time.time() - t0, **hist)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print('wrote', args.out, flush=True)


def bench(args):
    args.rounds, args.eval_every, args.time_budget = args.bench_rounds, 1000, 0
    args.configs = ','.join(f'rolora:{lr:g}' for lr in np.geomspace(1e-3, 1e-1, args.k))
    args.out = os.path.join(ROOT, 'results', '_bench.json')
    t = time.time()
    run(args)
    print(f'{(time.time() - t) / args.rounds:.2f} s per round with {args.k} configurations on {pick_device(args.device)}')
    os.remove(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['run', 'bench'])
    p.add_argument('--clients', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--participation', type=float, default=1.0, help='probability that a client joins a round')
    p.add_argument('--methods', default='fedavg,ffa,rolora')
    p.add_argument('--lrs', default='paper', help="'paper' or comma-separated values")
    p.add_argument('--suffix', default='', help="options appended to every config, e.g. ':mom=0.9'")
    p.add_argument('--configs', default='', help='explicit list method:lr[:opt=val...],...')
    p.add_argument('--eval-every', type=int, default=1)
    p.add_argument('--agg-error', type=int, default=1, help='log the FedAvg-LoRA aggregation error')
    p.add_argument('--data', default=os.path.join(ROOT, 'data', 'mnist'))
    p.add_argument('--device', default='auto')
    p.add_argument('--out', default='')
    p.add_argument('--time-budget', type=float, default=0, help='seconds before pausing (0 = no limit)')
    p.add_argument('--ckpt-every', type=float, default=60, help='seconds between checkpoints')
    p.add_argument('--k', type=int, default=24)
    p.add_argument('--bench-rounds', type=int, default=3)
    args = p.parse_args()
    if args.mode == 'bench':
        bench(args)
    else:
        if not args.out:
            p.error('--out is required')
        run(args)


if __name__ == '__main__':
    main()
