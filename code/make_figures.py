#!/usr/bin/env python3
"""Figures and summary tables for the report, built from the JSON files in ../results.

Usage: python make_figures.py            # writes ../figures/*.svg|png and ../results/summary.json
Figures whose results are not there yet are skipped.
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')

# categorical slots in fixed order (validated: adjacent and, for the first three, all pairs)
COLOR = {'fedavg': '#257de0', 'ffa': '#f47230', 'rolora': '#00b894', 'rolora_block2': '#f2a600',
         'mom': '#ee7fac', 'prox': '#008a17', 'high': '#6a4ce2'}
LABEL = {'fedavg': 'FedAvg-LoRA', 'ffa': 'FFA-LoRA', 'rolora': 'RoLoRA', 'rolora_block2': 'RoLoRA, B,B,A,A schedule'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
PAPER_GRID = (5e-4, 1e-1)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.edgecolor': '#bdbdbd',
    'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2, 'text.color': TEXT,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y',
    'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 1.5, 'lines.solid_capstyle': 'round',
    'svg.fonttype': 'none', 'figure.dpi': 150, 'savefig.dpi': 300,
})


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, pattern)))]


def last5(run, k):
    """Mean test accuracy over the last five evaluations (less noisy than the final round)."""
    return float(np.mean([row[k] for row in run['test'][-5:]]))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', name)


def end_labels(ax, ends, x):
    """Direct labels at the right end of the lines, nudged apart so they do not overlap."""
    ends = sorted(ends, key=lambda e: e[0])
    placed = []
    for y, text in ends:
        y_txt = y if not placed else max(y, placed[-1] + 6.5)
        placed.append(y_txt)
        ax.annotate(text, xy=(x, y), xytext=(x + 2, y_txt), fontsize=7.5, color=TEXT, va='center',
                    annotation_clip=False)


# ----------------------------------------------------------------------------- figure 2 (toy)
def fig_toy_curves(summary):
    settings = [(5, 'toy/fig2_c5_s*.json', '5 clients, 2 digits each'), (10, 'toy/fig2_c10_s*.json', '10 clients, 1 digit each')]
    if not all(len(load(p)) == 3 for _, p, _ in settings):
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    summary['toy_fig2'] = {}
    for ax, (n, pattern, title) in zip(axes, settings):
        runs = load(pattern)
        names = [c['name'] for c in runs[0]['configs']]
        rounds = np.array(runs[0]['round'])
        ends, table = [], {}
        for k, name in enumerate(names):
            method = name.split(':')[0]
            curves = np.array([[row[k] for row in r['test']] for r in runs])
            finals = np.array([last5(r, k) for r in runs])
            table[name] = dict(mean=float(finals.mean()), std=float(finals.std(ddof=1)),
                               seeds=[round(float(v), 2) for v in finals],
                               val=float(np.mean([np.mean([row[k] for row in r['val'][-5:]]) for r in runs])),
                               agg_err=float(np.mean([np.mean([row[k] for row in r['agg_err'][1:]]) for r in runs])),
                               agg_err_round1=float(np.mean([r['agg_err'][1][k] for r in runs])))
            if k >= 3:  # the extra learning rates are in the table only
                continue
            mean, std = curves.mean(0), curves.std(0, ddof=1)
            ax.fill_between(rounds, mean - std, mean + std, color=COLOR[method], alpha=0.18, linewidth=0)
            ax.plot(rounds, mean, color=COLOR[method], label=f'{LABEL[method]} (lr {float(name.split(":")[1]):g})')
            ax.plot(rounds[-1], mean[-1], 'o', ms=4.5, color=COLOR[method], mec='white', mew=1.2, zorder=5)
            ends.append((mean[-1], f'{LABEL[method]} {finals.mean():.1f}'))
        end_labels(ax, ends, rounds[-1])
        summary['toy_fig2'][n] = table
        ax.set_title(title, loc='left', color=TEXT)
        ax.set_xlabel('communication round')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel('test accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [lb.split(' (')[0] for lb in labels], loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(wspace=0.45, bottom=0.22)
    save(fig, 'toy_fig2_curves')


def fig_toy_lr(summary):
    sweeps = {5: ['sweep_c5_s0.json', 'sweep_c5_s0_high.json', 'fig2_c5_s0.json'],
              10: ['sweep_c10_s0.json', 'sweep_c10_s0_high.json', 'fig2_c10_s0.json'],
              50: ['sweep_c50_s0.json', 'sweep_c50_s0_high.json']}
    if not all(os.path.exists(os.path.join(RES, 'toy', f)) for files in sweeps.values() for f in files):
        return
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.35), sharey=True)
    summary['toy_lr'] = {}
    for ax, (n, files) in zip(axes, sweeps.items()):
        pts = {}
        for f in files:
            run = json.load(open(os.path.join(RES, 'toy', f)))
            for k, c in enumerate(run['configs']):
                if c['mom'] or c['prox'] or c['cdp_clip'] or c['rdp_clip']:
                    continue
                pts.setdefault(c['method'], {})[c['lr']] = last5(run, k)
        summary['toy_lr'][n] = {m: {f'{lr:g}': round(v, 2) for lr, v in sorted(d.items())} for m, d in pts.items()}
        ax.axvspan(*PAPER_GRID, color='#f3f3f3', zorder=0, linewidth=0)
        for m in ('fedavg', 'ffa', 'rolora'):
            lrs = sorted(pts[m])
            ax.plot(lrs, [pts[m][lr] for lr in lrs], '-o', color=COLOR[m], ms=3.8, mec='white', mew=0.8, label=LABEL[m])
        ax.set_xscale('log')
        ax.set_xlim(7e-5, 0.8)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_title(f'{n} clients', loc='left', color=TEXT)
        ax.set_xlabel('client learning rate')
        ax.text(np.sqrt(PAPER_GRID[0] * PAPER_GRID[1]), 4, "paper's grid", ha='center', fontsize=7, color=TEXT2)
    axes[0].set_ylabel('test accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.subplots_adjust(wspace=0.3, bottom=0.25)
    save(fig, 'toy_lr_sensitivity')


def high_lr_summary(summary):
    """3-seed check of learning rate 0.5 (outside the paper's grid) at 5 and 10 clients."""
    out = {}
    for n in (5, 10):
        files = [os.path.join(RES, 'toy', f'sweep_c{n}_s0_high.json')] + [os.path.join(RES, 'toy', f'high_c{n}_s{s}.json') for s in (1, 2)]
        if not all(os.path.exists(f) for f in files):
            continue
        runs = [json.load(open(f)) for f in files]
        row = {}
        for name in ('fedavg:0.5', 'rolora:0.5'):
            vals, worst = [], []
            for r in runs:
                k = [c['name'] for c in r['configs']].index(name)
                vals.append(last5(r, k))
                worst.append(min(row_[k] for row_ in r['test'][-20:]))
            row[name] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)), worst_last20=float(np.min(worst)))
        out[n] = row
    if out:
        summary['toy_high_lr'] = out


def main():
    summary = {}
    fig_toy_curves(summary)
    fig_toy_lr(summary)
    high_lr_summary(summary)
    with open(os.path.join(RES, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary.get('toy_fig2', {}), indent=1)[:3000])


if __name__ == '__main__':
    main()
