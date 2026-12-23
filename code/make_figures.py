#!/usr/bin/env python3
"""The report's figures and summary tables, built from the JSON files in ../results.

Usage: python make_figures.py            # writes ../figures/*.svg|png and ../results/summary.json
       python make_figures.py instability   # only instability_col and ../results/instability.md

Each figure is drawn at the width it is printed in the report (FIG_W inches), so its text keeps the
sizes set below, and it is saved with equal space left and right, so it sits centered on the page.
The final report has every figure one column wide, except Figures 9 and 13:
  Figure 1   toy_curves_col     toy model, accuracy over the rounds (results/toy_colab)
  Figure 2   toy_lr_col         toy model, accuracy for each learning rate (results/toy_colab)
  Figure 3   glue_curves_col    RoBERTa-Large, accuracy over the rounds, seed 0 (results/glue, lr_fix/glue)
  Figure 4   dirichlet_col      MNLI with the labels split over 10 clients (results/final/glue)
  Figure 5   adamw_col          MNLI with 50 clients, AdamW against SGD on the clients, and the chain (results/adamw_chain/glue)
  Figure 6   partial_glue_col   MNLI with partial participation, SGD, and RoLoRA with AdamW (results/final/glue, adamw_chain/glue)
  Figure 7   toy_privacy_col    toy model with differential privacy (results/toy_colab)
  Figure 8   rank1_col          rank-1 simulation under partial participation (results/rank1.json)
  Figure 9   equal_bytes        accuracy at equal megabytes (results/glue, results/final/glue)
  Figure 10  agg_error_col      FedAvg-LoRA's aggregation error (results/glue, lr_fix/glue)
  Figure 11  one_setting_col    RTE with 20 clients, one setting changed at a time (results/final/glue)
  Figure 12  privacy_glue_col   RoBERTa-Large with record-level privacy (results/final/glue)
  Figure 13  adamw_chain        AdamW against SGD, and RoLoRA's clients in a chain, all three settings (results/adamw_chain/glue)
  (new)      instability_col    loss spikes on MNLI with 3 clients, and RoLoRA's A updates against its B updates
The extended draft (report/draft_base.md) uses these and three figures across both columns, glue_accuracy_wide,
toy_privacy_wide and rank1_wide.
The short draft (report/draft.md) has no figures. The earlier detailed draft (report/draft_detailed.md) uses
toy_curves_col, glue_curves_wide (both columns wide), toy_lr_sensitivity and toy_privacy (appendix), and the
long version (report/draft_long.md) toy_fig2_curves, toy_lr_sensitivity, glue_curves and toy_privacy, drawn
6.3 in wide. toy_privacy_wide is an earlier version of the privacy figure, one row across both columns.
Figures whose results are not there yet are skipped.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullLocator  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
FIG_W = 6.3  # inches, a little less than the appendix's 6.85 in text width
COL_W = 3.3  # one column of the two-column main text (84 mm)
WIDE_W = 6.85  # both columns (174 mm)
TOY = 'toy_colab'  # the Colab toy runs (3 seeds), the source of every toy-model number in the report
MAJORITY = {'rte': 52.71, 'mrpc': 68.38, 'mnli': 35.45}  # always giving the most common test answer

# categorical slots in fixed order (validated: adjacent and, for the first three, all pairs)
COLOR = {'fedavg': '#257de0', 'ffa': '#f47230', 'rolora': '#00b894', 'rolora_block2': '#f2a600',
         'mom': '#ee7fac', 'prox': '#008a17', 'high': '#6a4ce2'}
LABEL = {'fedavg': 'FedAvg-LoRA', 'ffa': 'FFA-LoRA', 'rolora': 'RoLoRA', 'rolora_block2': 'RoLoRA, B,B,A,A schedule'}
METHODS = ('fedavg', 'ffa', 'rolora')
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
PAPER_GRID = (5e-4, 1e-1)
# client learning rates chosen by the tuning (report Section 3.3), the ones behind Table 3 and Figure 3
GLUE_LR = {'rte': {'fedavg': 0.01, 'ffa': 0.005, 'rolora': 0.01},
           'mrpc': {'fedavg': 0.02, 'ffa': 0.01, 'rolora': 0.02},
           'mnli': {'fedavg': 0.02, 'ffa': 0.01, 'rolora': 0.02}}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.titlelocation': 'left', 'axes.titlepad': 7,
    'axes.labelsize': 8, 'axes.labelpad': 5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'xtick.major.pad': 3.5, 'ytick.major.pad': 3.5, 'legend.fontsize': 8, 'legend.frameon': False,
    'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
    'text.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'lines.linewidth': 1.5, 'lines.solid_capstyle': 'round', 'svg.fonttype': 'none', 'figure.dpi': 150,
    'savefig.dpi': 300,
})


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, pattern)))]


def epsilon(q, sigma, steps, delta=1e-6):
    """The notebook's privacy accountant (colab/rolora_colab.py, section 9): ε at δ after `steps` uses of the
    sampled Gaussian mechanism with sampling rate q and noise multiplier sigma, from its Rényi differential
    privacy and the conversion of Balle et al. (2020), taking the best order from 2 to 256."""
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


def last5(run, k):
    """Mean test accuracy over the last five evaluations (less noisy than the final round)."""
    return float(np.mean([row[k] for row in run['test'][-5:]]))


def layout(fig, rows, cols, left, right, top, bottom, wgap, hgap=0.0):
    """Place the panels with margins and gaps given in inches."""
    w, h = fig.get_size_inches()
    pw = (w - left - right - (cols - 1) * wgap) / cols
    ph = (h - top - bottom - (rows - 1) * hgap) / rows
    fig.subplots_adjust(left=left / w, right=1 - right / w, bottom=bottom / h, top=1 - top / h,
                        wspace=wgap / pw, hspace=hgap / ph)


def method_legend(fig, y, marker=None):
    """One legend for the three methods, centered under the panels."""
    handles = [Line2D([], [], color=COLOR[m], marker=marker, ms=4, label=LABEL[m]) for m in METHODS]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, y), handlelength=2.2,
               columnspacing=2.2)


def save(fig, name):
    """Move the panels so the empty space left and right of everything drawn is equal, then save at the
    full width with the empty space above and below cut off."""
    w, h = fig.get_size_inches()
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    shift = ((w - box.x1) - box.x0) / 2 / w
    for ax in fig.axes:
        p = ax.get_position()
        ax.set_position([p.x0 + shift, p.y0, p.width, p.height])
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    if box.x0 < 0.02 or box.x1 > w - 0.02:
        raise ValueError(f'{name}: the content is wider than {w} in')
    crop = Bbox([[0, max(box.y0 - 0.06, 0)], [w, min(box.y1 + 0.06, h)]])
    os.makedirs(FIG, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches=crop, facecolor='white')
    plt.close(fig)
    print(f'wrote {name}: {w:.2f} x {crop.height:.2f} in, {box.x0:.2f} in free on each side')


def end_labels(ax, ends, x, size=7.5):
    """Value labels at the right end of the lines, spread apart just enough not to overlap."""
    lo, hi = ax.get_ylim()
    height = ax.get_position().height * ax.figure.get_size_inches()[1]
    gap = size * 1.25 / 72 / height * (hi - lo)
    ends = sorted(ends)
    pos = [y for y, _ in ends]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap - 1e-9:
                push = (gap - (pos[i] - pos[i - 1])) / 2
                pos[i - 1] -= push
                pos[i] += push
                moved = True
        if not moved:
            break
    for (y, text), y_text in zip(ends, pos):
        ax.annotate(text, xy=(x, y), xytext=(6, (y_text - y) / (hi - lo) * height * 72), textcoords='offset points',
                    fontsize=size, color=TEXT, va='center', annotation_clip=False)


# ----------------------------------------------------------------------------- figure 1 (paper's figure 2)
def fig_toy_curves(summary):
    settings = [(5, f'{TOY}/fig2_c5_s*.json', '5 clients, 2 digits each'),
                (10, f'{TOY}/fig2_c10_s*.json', '10 clients, 1 digit each')]
    if not all(len(load(p)) == 3 for _, p, _ in settings):
        return
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.0), sharey=True)
    layout(fig, 1, 2, left=0.62, right=0.42, top=0.3, bottom=0.82, wgap=0.62)
    summary['toy_fig2'] = {}
    for ax, (n, pattern, title) in zip(axes, settings):
        runs = load(pattern)
        names = [c['name'] for c in runs[0]['configs']]
        rounds = np.array(runs[0]['round'])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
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
            ax.plot(rounds, mean, color=COLOR[method])
            ax.plot(rounds[-1], mean[-1], 'o', ms=4.5, color=COLOR[method], mec='white', mew=1.2, zorder=5,
                    clip_on=False)
            ends.append((mean[-1], f'{finals.mean():.1f}'))
        end_labels(ax, ends, rounds[-1])
        summary['toy_fig2'][n] = table
        ax.set_title(title)
        ax.set_xlabel('communication round')
        ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel('test accuracy (%)')
    method_legend(fig, 0.0)
    save(fig, 'toy_fig2_curves')


def fig_toy_lr(summary, col=False):
    """Figure 2: the toy model's accuracy for each client learning rate. The long version draws one row of three
    panels FIG_W wide (toy_lr_sensitivity), and the final report (col=True, toy_lr_col) a 2 x 2 grid one column
    wide whose last cell holds the legend."""
    sweeps = {5: ['sweep_c5_s0.json', 'sweep_c5_s0_high.json', 'fig2_c5_s0.json'],
              10: ['sweep_c10_s0.json', 'sweep_c10_s0_high.json', 'fig2_c10_s0.json'],
              50: ['sweep_c50_s0.json', 'sweep_c50_s0_high.json']}
    if not all(os.path.exists(os.path.join(RES, TOY, f)) for files in sweeps.values() for f in files):
        return
    with plt.rc_context(SMALL if col else {}):
        if col:
            fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.2), sharey=True)
            layout(fig, 2, 2, left=0.4, right=0.1, top=0.2, bottom=0.4, wgap=0.2, hgap=0.6)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.9), sharey=True)
            layout(fig, 1, 3, left=0.62, right=0.12, top=0.3, bottom=0.82, wgap=0.36)
        summary['toy_lr'] = {}
        for ax, (n, files) in zip(axes.flat, sweeps.items()):
            pts = {}
            for f in files:
                run = json.load(open(os.path.join(RES, TOY, f)))
                for k, c in enumerate(run['configs']):
                    if c['mom'] or c['prox'] or c['cdp_clip'] or c['rdp_clip']:
                        continue
                    pts.setdefault(c['method'], {})[c['lr']] = last5(run, k)
            summary['toy_lr'][n] = {m: {f'{lr:g}': round(v, 2) for lr, v in sorted(d.items())}
                                    for m, d in pts.items()}
            ax.axvspan(*PAPER_GRID, color='#f3f3f3', zorder=0, linewidth=0)
            for m in METHODS:
                lrs = sorted(pts[m])
                ax.plot(lrs, [pts[m][lr] for lr in lrs], '-o', color=COLOR[m], ms=3.2 if col else 3.8, mec='white',
                        mew=0.6 if col else 0.8)
            ax.set_xscale('log')
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(7e-5, 0.8)
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
            ax.set_title(f'{n} clients')
            ax.set_xlabel('client learning rate')
            ax.text(1.5e-2, 4, "paper's grid", ha='center', fontsize=6.5 if col else 7, color=TEXT2)  # clear of the points
        if not col:
            axes[0].set_ylabel('test accuracy (%)')
            method_legend(fig, 0.0, marker='o')
            save(fig, 'toy_lr_sensitivity')
            return
        for ax in axes[:, 0]:
            ax.set_ylabel('test accuracy (%)')
        ax = axes[1, 1]
        ax.axis('off')
        ax.legend(handles=[Line2D([], [], color=COLOR[m], marker='o', ms=3.5, label=LABEL[m]) for m in METHODS],
                  loc='center', handlelength=2.0, labelspacing=0.9)
        save(fig, 'toy_lr_col')


# ----------------------------------------------------------------------------- figure 3 (RoBERTa-Large)
def glue_runs(task, clients, method):
    """The runs at the chosen learning rate, one per seed. A rerun in results/lr_fix replaces the first run."""
    name = f'{task}_c{clients}_{method}_lr{GLUE_LR[task][method]:g}_s'
    runs = {}
    for folder in ('glue', os.path.join('lr_fix', 'glue')):
        for f in glob.glob(os.path.join(RES, folder, name + '[0-9]*.json')):
            runs[os.path.basename(f)] = json.load(open(f))
    return [runs[k] for k in sorted(runs)]


def fig_glue_curves():
    tasks = [t for t in ('rte', 'mrpc', 'mnli') if all(glue_runs(t, c, m) for c in (3, 20, 50) for m in METHODS)]
    if not tasks:
        return
    fig, axes = plt.subplots(len(tasks), 3, figsize=(FIG_W, 0.55 + 2.0 * len(tasks)), sharey=True, squeeze=False)
    layout(fig, len(tasks), 3, left=0.62, right=0.12, top=0.3, bottom=0.82, wgap=0.36, hgap=0.62)
    for row, task in zip(axes, tasks):
        for ax, clients in zip(row, (3, 20, 50)):
            for m in METHODS:
                rs = glue_runs(task, clients, m)
                n = min(len(r['test']) for r in rs)
                x, y = np.array(rs[0]['eval_round'][:n]), np.array([r['test'][:n] for r in rs])
                if len(rs) > 1:
                    ax.fill_between(x, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1),
                                    color=COLOR[m], alpha=0.18, lw=0)
                ax.plot(x, y.mean(0), color=COLOR[m], lw=1.4)
            ax.set_xlim(0, x[-1])
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.set_title(f'{task.upper()}, {clients} clients')
    axes[len(tasks) // 2][0].set_ylabel('test accuracy (%)')
    for ax in axes[-1]:
        ax.set_xlabel('round')
    method_legend(fig, 0.0)
    save(fig, 'glue_curves')


# ----------------------------------------------------------------------------- two-column main text
SMALL = {'font.size': 7, 'axes.titlesize': 7.5, 'axes.titlepad': 5, 'axes.labelsize': 7, 'axes.labelpad': 3,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
         'legend.fontsize': 7, 'lines.linewidth': 1.3}


def small_legend(fig, y, extra=()):
    handles = [Line2D([], [], color=COLOR[m], label=LABEL[m]) for m in METHODS] + list(extra)
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, y), handlelength=1.8,
               columnspacing=1.4, handletextpad=0.5)


def fig_toy_curves_col():
    """Figure 1 of the two-column draft: the toy model's accuracy over the rounds, one column wide."""
    settings = [(5, f'{TOY}/fig2_c5_s*.json', '5 clients'), (10, f'{TOY}/fig2_c10_s*.json', '10 clients')]
    if not all(len(load(p)) == 3 for _, p, _ in settings):
        return
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.95), sharey=True)
        layout(fig, 1, 2, left=0.4, right=0.14, top=0.2, bottom=0.62, wgap=0.2)
        for ax, (n, pattern, title) in zip(axes, settings):
            runs = load(pattern)
            rounds = np.array(runs[0]['round'])
            for k, c in enumerate(runs[0]['configs'][:3]):
                curves = np.array([[row[k] for row in r['test']] for r in runs])
                mean, std = curves.mean(0), curves.std(0, ddof=1)
                ax.fill_between(rounds, mean - std, mean + std, color=COLOR[c['method']], alpha=0.18, linewidth=0)
                ax.plot(rounds, mean, color=COLOR[c['method']])
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
            ax.set_title(title)
            ax.set_xlabel('round')
        axes[0].set_ylabel('test accuracy (%)')
        small_legend(fig, 0.0)
        save(fig, 'toy_curves_col')


def fig_glue_curves_wide():
    """Figure 2 of the two-column draft: RoBERTa-Large accuracy over the rounds, both columns wide, with the
    level of always giving the most common answer."""
    tasks = [t for t in ('rte', 'mrpc', 'mnli') if all(glue_runs(t, c, m) for c in (3, 20, 50) for m in METHODS)]
    if not tasks:
        return
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(len(tasks), 3, figsize=(WIDE_W, 0.62 + 1.25 * len(tasks)), sharey=True,
                                 squeeze=False)
        layout(fig, len(tasks), 3, left=0.5, right=0.1, top=0.2, bottom=0.62, wgap=0.3, hgap=0.42)
        for row, task in zip(axes, tasks):
            for ax, clients in zip(row, (3, 20, 50)):
                ax.axhline(MAJORITY[task], color='#8c8c8c', lw=0.9, ls=(0, (3, 2)), zorder=1)
                for m in METHODS:
                    rs = glue_runs(task, clients, m)
                    n = min(len(r['test']) for r in rs)
                    x, y = np.array(rs[0]['eval_round'][:n]), np.array([r['test'][:n] for r in rs])
                    ax.plot(x, y.mean(0), color=COLOR[m], zorder=3)
                ax.set_xlim(0, x[-1])
                ax.set_ylim(20, 100)
                ax.set_yticks(range(20, 101, 20))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                ax.set_title(f'{task.upper()}, {clients} clients')
        for ax in axes[:, 0]:
            ax.set_ylabel('test accuracy (%)')
        for ax in axes[-1]:
            ax.set_xlabel('round')
        small_legend(fig, 0.0, [Line2D([], [], color='#8c8c8c', lw=0.9, ls=(0, (3, 2)),
                                       label='always the most common answer')])
        save(fig, 'glue_curves_wide')


def fig_glue_curves_col():
    """Figure 3 of the final report: the same curves one column wide, a row for each task and a column for each
    number of clients. The methods' legend and the most-common-answer line's legend are on two lines."""
    tasks = [t for t in ('rte', 'mrpc', 'mnli') if all(glue_runs(t, c, m) for c in (3, 20, 50) for m in METHODS)]
    if not tasks:
        return
    with plt.rc_context(SMALL):
        h = 1.0 + 0.8 * len(tasks)
        fig, axes = plt.subplots(len(tasks), 3, figsize=(COL_W, h), sharey=True, squeeze=False)
        layout(fig, len(tasks), 3, left=0.45, right=0.08, top=0.2, bottom=0.8, wgap=0.17, hgap=0.26)
        for row, task in zip(axes, tasks):
            for ax, clients in zip(row, (3, 20, 50)):
                ax.axhline(MAJORITY[task], color='#8c8c8c', lw=0.8, ls=(0, (3, 2)), zorder=1)
                for m in METHODS:
                    rs = glue_runs(task, clients, m)
                    n = min(len(r['test']) for r in rs)
                    x, y = np.array(rs[0]['eval_round'][:n]), np.array([r['test'][:n] for r in rs])
                    ax.plot(x, y.mean(0), color=COLOR[m], lw=1.1, zorder=3)
                ax.set_xlim(0, x[-1])
                ax.set_ylim(20, 100)
                ax.set_yticks(range(20, 101, 20), ['20', '', '60', '', '100'])
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, steps=[1, 2, 2.5, 5, 10]))
            row[0].set_ylabel(f'{task.upper()} acc. (%)')
        for ax, clients in zip(axes[0], (3, 20, 50)):
            ax.set_title(f'{clients} clients')
        for ax in axes[-1]:
            ax.set_xlabel('round')
        small_legend(fig, 0.16 / h)
        fig.legend(handles=[Line2D([], [], color='#8c8c8c', lw=0.8, ls=(0, (3, 2)),
                                   label='always the most common answer')],
                   loc='lower center', bbox_to_anchor=(0.5, 0.0), handlelength=1.8, handletextpad=0.5)
        save(fig, 'glue_curves_col')


# ----------------------------------------------------------------------------- figure 4 (privacy)
def fig_toy_privacy(form='grid'):
    """Figure 4: the toy model with differential privacy. The earlier draft draws it as a 2 x 2 grid FIG_W wide
    (toy_privacy), the final report (form='col', toy_privacy_col) as three panels one column wide, one under the
    other, and form='wide' (toy_privacy_wide) as one row of three panels across both columns."""
    runs = load('toy_colab/dp_p20_s*.json')
    if not runs:
        return
    clips = {r['seed']: r for r in load('toy_colab/clip_p20_s*.json')}
    for r in runs:  # record-level clipping without noise ran later with the same seeds; its runs without privacy
        c = clips.get(r['seed'])  # repeat these to within 0.01 points, so its clipping-only runs join this figure
        if c:
            extra = [k for k, cfg in enumerate(c['configs']) if cfg['rdp_clip'] and not cfg['rdp_z']]
            r['configs'] = r['configs'] + [c['configs'][k] for k in extra]
            r['test'] = [row + [crow[k] for k in extra] for row, crow in zip(r['test'], c['test'])]
    r0 = runs[0]
    cfgs = r0['configs']
    keys = [(c['method'], 'client' if c['cdp_clip'] else 'record' if c['rdp_clip'] else 'none',
             c['cdp_clip'] or c['rdp_clip'], c['cdp_z'] if c['cdp_clip'] else c['rdp_z']) for c in cfgs]
    kinds = sorted({(kind, clip) for _, kind, clip, _ in keys if kind != 'none'})
    p = min(1.0, r0['participation'])
    for c in cfgs:  # as the notebook does when it loads the toy results; 64 is the toy model's batch size
        c['epsilon'] = (epsilon(p, c['cdp_z'], r0['rounds']) if c['cdp_clip'] else
                        epsilon(min(1.0, 64 / r0['examples_per_client']), c['rdp_z'],
                                int(round(r0['rounds'] * p * r0['local_steps']))) if c['rdp_clip'] else None)
    panels = [[('none', 0.0, 0.0)] + sorted({key[1:] for key in keys if key[1:3] == kind_clip}) for kind_clip in kinds]
    col = form == 'col'
    with plt.rc_context(SMALL if col else {}):
        if form == 'wide':  # panel widths follow the number of levels, so every level gets the same width
            fig, axes = plt.subplots(1, len(kinds), figsize=(WIDE_W, 2.2), sharey=True, squeeze=False,
                                     gridspec_kw={'width_ratios': [len(levels) for levels in panels]})
            layout(fig, 1, len(kinds), left=0.5, right=0.1, top=0.3, bottom=0.68, wgap=0.3)
        elif col:
            fig, axes = plt.subplots(len(kinds), 1, figsize=(COL_W, 0.84 + 0.62 * len(kinds) + 0.5 * (len(kinds) - 1)),
                                     sharey=True, squeeze=False)
            layout(fig, len(kinds), 1, left=0.45, right=0.1, top=0.22, bottom=0.62, wgap=0.0, hgap=0.5)
        else:
            fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.75), sharey=True)
            layout(fig, 2, 2, left=0.62, right=0.12, top=0.3, bottom=0.55, wgap=0.36, hgap=0.85)
        for ax, (kind, clip), levels in zip(axes.flat, kinds, panels):
            labels = ['no\nprivacy']
            for level in levels[1:]:
                eps = cfgs[[key[1:] for key in keys].index(level)]['epsilon']
                labels.append('clipping\nonly' if level[2] == 0 else f'z = {level[2]:g}\nε = {eps:.1f}')
            for m in METHODS:
                vals = [[np.mean([row[keys.index((m,) + level)] for row in r['test'][-5:]]) for r in runs]
                        for level in levels]
                ax.errorbar(range(len(levels)), [np.mean(v) for v in vals],
                            [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals], color=COLOR[m], marker='o',
                            ms=3.5 if col else 4, lw=1.2 if col else 1.4, elinewidth=0.9 if col else 1,
                            capsize=2 if col else 2.5)
            ax.set_xticks(range(len(levels)), labels)
            ax.set_xlim(-0.4, len(levels) - 0.6)
            ax.set_title(f'{kind.capitalize()}-level privacy, clip {clip:g}')
        if col:
            axes[len(kinds) // 2, 0].set_ylabel('test accuracy (%)')
        else:
            for ax in axes[:, 0]:
                ax.set_ylabel('test accuracy (%)')
        if form != 'grid':
            method_legend(fig, 0.0, marker='o')
            save(fig, f'toy_privacy_{form}')
            return
        ax = axes.flat[len(kinds)]
        ax.axis('off')
        ax.legend(handles=[Line2D([], [], color=COLOR[m], marker='o', ms=4, label=LABEL[m]) for m in METHODS],
                  loc='center', handlelength=2.2, labelspacing=1.0)
        save(fig, 'toy_privacy')


# ----------------------------------------------------------------------------- figures 4 to 7, 9 and 10
PAPER = {('rte', 3): dict(fedavg=81.46, ffa=81.10, rolora=82.43),
         ('rte', 20): dict(fedavg=51.87, ffa=57.16, rolora=78.82),
         ('rte', 50): dict(fedavg=52.23, ffa=55.72, rolora=75.57),
         ('mnli', 3): dict(fedavg=86.20, ffa=84.58, rolora=85.70),
         ('mnli', 20): dict(fedavg=78.55, ffa=80.99, rolora=85.28),
         ('mnli', 50): dict(fedavg=52.64, ffa=69.97, rolora=82.98),
         ('mnli_dir', 10): dict(fedavg=81.19, ffa=75.60, rolora=82.60)}
MAJ_LINE = dict(color='#8c8c8c', lw=0.9, ls=(0, (3, 2)))


# Runs repeated on the GPU of the runs they are compared with (results/gpu_check). The report uses these, so that
# the non-IID table, the MNLI privacy runs and the 150-round RTE test each come from one GPU type. The first runs
# stay in results/final/glue, and Appendix B compares the two.
SAME_GPU = {'mnli_c10_dir0.5_fedavg_lr0.02_s0': 'mnli_c10_dir0.5_fedavg_lr0.02_tagl4_s0',
            'mnli_c10_dir0.5_ffa_lr0.01_s0': 'mnli_c10_dir0.5_ffa_lr0.01_tagl4_s0',
            'mnli_c10_dir0.5_rolora_lr0.02_s0': 'mnli_c10_dir0.5_rolora_lr0.02_tagl4_s0',
            'mnli_c50_p0.2_rolora_lr0.02_rdp1-1_s0': 'mnli_c50_p0.2_rolora_lr0.02_rdp1-1_tagl4_s0',
            'rte_c20_rolora_lr0.01_rounds150_s0': 'rte_c20_rolora_lr0.01_rounds150_tagt4_s0'}


def newest(name):
    """A RoBERTa-Large run by name, wildcards allowed. A rerun in lr_fix replaces the first run, and a run in
    SAME_GPU is replaced by its repeat on the other GPU."""
    if name in SAME_GPU:
        return json.load(open(os.path.join(RES, 'gpu_check', SAME_GPU[name] + '.json')))
    for folder in ('final/glue', 'lr_fix/glue', 'glue', 'last_checks', 'adamw_chain/glue'):
        hits = sorted(glob.glob(os.path.join(RES, folder, name + '.json')))
        if hits:
            return json.load(open(hits[0]))
    return None


def three_seeds(name):
    return [r['final_test'] for r in (newest(name.format(s=s)) for s in (0, 1, 2)) if r]


def mean_std(values):
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)


def rows_legend(fig, rows):
    """A legend of several rows, each centered on its own, the first row on top."""
    h = fig.get_size_inches()[1]
    for i, handles in enumerate(reversed(rows)):
        fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.16 * i / h),
                   handlelength=1.8, columnspacing=1.2, handletextpad=0.5)


def method_lines(**kw):
    return [Line2D([], [], color=COLOR[m], label=LABEL[m], **kw) for m in METHODS]


def method_patches():
    return [Patch(facecolor=COLOR[m], label=LABEL[m]) for m in METHODS]


def paper_point():
    return Line2D([], [], ls='', marker='D', ms=3.6, mfc='white', mec=TEXT, mew=0.9, label='paper')


def maj_handle():
    return Line2D([], [], label='always the most common answer', **MAJ_LINE)


def accuracy_axis(ax, lo=0):
    ax.set_ylim(lo, 100)
    ax.set_yticks(range(lo, 101, 20))


def fig_dirichlet_col():
    """MNLI with Dirichlet(0.5) labels over 10 clients: the mean of three seeds over the rounds, RoLoRA at the rate
    0.02 seed by seed, and the paper's final values."""
    def curves(name):
        runs = [newest(name.format(s=s)) for s in (0, 1, 2)]
        return runs[0]['eval_round'], np.array([r['test'] for r in runs])

    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COL_W, 2.06))
        layout(fig, 1, 1, left=0.4, right=0.3, top=0.1, bottom=0.9, wgap=0)
        ax.axhline(MAJORITY['mnli'], zorder=1, **MAJ_LINE)
        x, high = curves('mnli_c10_dir0.5_rolora_lr0.02_s{s}')
        for row in high:
            ax.plot(x, row, color=COLOR['rolora'], lw=0.9, ls=(0, (1.5, 1.5)), zorder=2)
        for m, lr in (('fedavg', 0.02), ('ffa', 0.01), ('rolora', 0.01)):
            x, acc = curves(f'mnli_c10_dir0.5_{m}_lr{lr:g}_s{{s}}')
            ax.plot(x, acc.mean(0), '-o', ms=2.4, color=COLOR[m], zorder=3)
            ax.plot(154 + 5 * (m == 'rolora'), PAPER[('mnli_dir', 10)][m], marker='D', ms=4, mfc='white', mec=COLOR[m],
                    mew=1.1, clip_on=False, zorder=4)
        ax.set_xlim(0, 150)
        ax.set_xticks(range(0, 151, 30))
        accuracy_axis(ax, 20)
        ax.set_xlabel('round')
        ax.set_ylabel('test accuracy (%)')
        lines = [Line2D([], [], color=COLOR[m], marker='o', ms=2.4, label=label) for m, label in
                 (('fedavg', 'FedAvg-LoRA, 0.02'), ('ffa', 'FFA-LoRA, 0.01'), ('rolora', 'RoLoRA, 0.01'))]
        rows_legend(fig, [lines, [Line2D([], [], color=COLOR['rolora'], lw=0.9, ls=(0, (1.5, 1.5)),
                                         label='RoLoRA, 0.02, each seed'), paper_point()], [maj_handle()]])
        save(fig, 'dirichlet_col')


def fig_one_setting_col():
    """RTE with 20 clients when one setting is changed at a time (Table 11)."""
    groups = [('as before', ''), ('trained\nhead', '_headtrain'), ('70 local\nsteps', '_steps70'),
              ('150\nrounds', '_rounds150')]
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COL_W, 2.3))
        layout(fig, 1, 1, left=0.4, right=0.06, top=0.1, bottom=0.75, wgap=0)
        ax.axhline(MAJORITY['rte'], zorder=4, **MAJ_LINE)
        for i, (_, suffix) in enumerate(groups):
            for j, m in enumerate(METHODS):
                v, x = newest(f'rte_c20_{m}_lr{GLUE_LR["rte"][m]:g}{suffix}_s0')['final_test'], i + (j - 1) * 0.28
                ax.bar(x, v, 0.26, color=COLOR[m], zorder=3)
                ax.text(x, 3, f'{v:.0f}', ha='center', va='bottom', fontsize=6.5, color='white', zorder=5)
                if i == 0:
                    ax.plot(x, PAPER[('rte', 20)][m], marker='D', ms=3.6, mfc='white', mec=TEXT, mew=0.9, zorder=6)
        ax.set_xticks(range(len(groups)), [g for g, _ in groups])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        accuracy_axis(ax)
        ax.set_ylabel('test accuracy (%)')
        rows_legend(fig, [method_patches(), [paper_point(), maj_handle()]])
        save(fig, 'one_setting_col')


def fig_agg_error_col():
    """FedAvg-LoRA's median aggregation error at the tuned rates and at a rate that is too large (seed 0)."""
    runs = [(str(c), f'{t}_c{c}_fedavg_lr{GLUE_LR[t]["fedavg"]:g}_s0') for t in ('rte', 'mnli') for c in (3, 20, 50)]
    runs.append(('20', 'rte_c20_fedavg_lr0.05_s0'))
    xs = [0, 1, 2, 3.5, 4.5, 5.5, 7.1]
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COL_W, 1.85))
        layout(fig, 1, 1, left=0.4, right=0.06, top=0.1, bottom=0.5, wgap=0)
        for x, (_, name) in zip(xs, runs):
            v = 100 * float(np.median(newest(name)['agg_err']))
            ax.bar(x, v, 0.72, color=COLOR['fedavg'], zorder=3)
            ax.text(x, v + 0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=7)
        ax.set_xticks(xs, [c for c, _ in runs])
        for x, label in ((1, 'RTE, clients'), (4.5, 'MNLI, clients'), (7.1, 'RTE, rate 0.05')):
            ax.text(x, -0.17, label, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7)
        ax.set_xlim(-0.6, 7.9)
        ax.set_ylim(0, 52)
        ax.set_yticks(range(0, 51, 10))
        ax.set_ylabel('error (% of the update)')
        save(fig, 'agg_error_col')


def fig_partial_glue_col():
    """MNLI with 50 clients under partial participation, three seeds (Table 12), with SGD on the clients, and RoLoRA
    with AdamW on the clients. Server momentum is in Table 12 only, and RTE in Appendix E, because with SGD almost no RTE
    run leaves the plateau."""
    sgd = {m: [mean_std(three_seeds(f'mnli_c50{p}_{m}_lr{GLUE_LR["mnli"][m]:g}_s{{s}}')) for p in ('', '_p0.5', '_p0.2')]
           for m in METHODS}
    adamw = [three_seeds(f'mnli_c50{p}_rolora_lr0.0005_tagadam_fp16_s{{s}}') for p in ('', '_p0.2')]
    line = dict(color=COLOR['rolora'], ls=(0, (4, 1.5)), marker='s', ms=3.8, mfc='white', mew=1.1, lw=1.3)
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COL_W, 2.12))
        layout(fig, 1, 1, left=0.4, right=0.06, top=0.1, bottom=0.69, wgap=0)
        ax.axhline(MAJORITY['mnli'], zorder=1, **MAJ_LINE)
        for k, (m, acc) in enumerate(sgd.items()):
            ax.errorbar(np.arange(3) + (k - 1.5) * 0.06, [a for a, _ in acc], [s for _, s in acc], color=COLOR[m], marker='o',
                        ms=3.4, lw=1.2, elinewidth=0.8, capsize=1.8, zorder=3)
        if len(adamw[1]) == 3:
            acc = [mean_std(v) for v in adamw]
            ax.errorbar(np.array([0, 2]) + 0.09, [a for a, _ in acc], [s for _, s in acc], elinewidth=0.8, capsize=1.8,
                        zorder=4, **line)
        ax.set_xticks(range(3), ['all (30 rounds)', '50% (60)', '20% (150)'])
        ax.set_xlim(-0.3, 2.3)
        accuracy_axis(ax, 20)
        ax.set_xlabel('clients that join each round')
        ax.set_ylabel('test accuracy (%)')
        extra = [Line2D([], [], label='RoLoRA, AdamW', **line)] if len(adamw[1]) == 3 else []
        rows_legend(fig, [method_lines(marker='o', ms=3.4), extra + [maj_handle()]])
        save(fig, 'partial_glue_col')


def fig_privacy_glue_col():
    """The three methods on MNLI with 50 clients and 20% participation, without and with record-level privacy
    (epsilon 1.27): the mean of three seeds and every seed (Table 14)."""
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COL_W, 2.1))
        layout(fig, 1, 1, left=0.4, right=0.06, top=0.1, bottom=0.72, wgap=0)
        ax.axhline(MAJORITY['mnli'], zorder=4, **MAJ_LINE)
        for i, m in enumerate(METHODS):
            for j, suffix in enumerate(('', '_rdp1-1')):
                acc, x = three_seeds(f'mnli_c50_p0.2_{m}_lr{GLUE_LR["mnli"][m]:g}{suffix}_s{{s}}'), i + (j - 0.5) * 0.36
                ax.bar(x, np.mean(acc), 0.34, color=COLOR[m], alpha=1 if j == 0 else 0.45, zorder=3)
                ax.plot([x] * len(acc), acc, 'o', ms=3.2, color=TEXT, mec='white', mew=0.5, zorder=5)
                ax.text(x, 3, f'{np.mean(acc):.0f}', ha='center', va='bottom', fontsize=6.5, color='white' if j == 0
                        else TEXT, zorder=5)
        ax.set_xticks(range(3), [LABEL[m] for m in METHODS])
        ax.set_xlim(-0.55, 2.55)
        accuracy_axis(ax)
        ax.set_ylabel('test accuracy (%)')
        rows_legend(fig, [[Patch(facecolor=TEXT2, label='no privacy'),
                           Patch(facecolor=TEXT2, alpha=0.45, label='record-level, ε = 1.27'),
                           Line2D([], [], ls='', marker='o', ms=3.2, color=TEXT, label='one seed')], [maj_handle()]])
        save(fig, 'privacy_glue_col')


def fig_rank1_col():
    """The rank-1 simulation: extra loss against the number of clients per group, next to the formula."""
    rows = json.load(open(os.path.join(RES, 'rank1.json')))['rows']
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.76))
        layout(fig, 1, 2, left=0.4, right=0.06, top=0.2, bottom=0.6, wgap=0.32)
        for ax, gamma in zip(axes, sorted({r['gamma'] for r in rows})):
            part = sorted((r for r in rows if r['gamma'] == gamma), key=lambda r: r['k'])
            ks = [r['k'] for r in part]
            ax.plot(ks, [r['excess_formula'] for r in part], color=TEXT2, lw=1.0, ls=(0, (3, 2)), zorder=2)
            ax.plot(ks, [r['excess'] for r in part], 'o', ms=4.2, color=COLOR['rolora'], zorder=3)
            ax.plot(ks, [r['ffa_excess'] for r in part], 's', ms=3.8, color=COLOR['ffa'], zorder=3)
            ax.set_xscale('log')
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticks(ks, [str(k) for k in ks])
            ax.set_ylim(bottom=-0.05)
            ax.set_title(f'γ² = {gamma ** 2:g}')
            ax.set_xlabel('clients per group')
        axes[0].set_ylabel('extra loss')
        rows_legend(fig, [[Line2D([], [], ls='', marker='o', ms=4.2, color=COLOR['rolora'], label='RoLoRA'),
                           Line2D([], [], color=TEXT2, lw=1.0, ls=(0, (3, 2)), label='formula'),
                           Line2D([], [], ls='', marker='s', ms=3.8, color=COLOR['ffa'], label='FFA-LoRA')]])
        save(fig, 'rank1_col')


def fig_glue_accuracy_wide():
    """Final accuracy on RoBERTa-Large for every task and number of clients, across both columns."""
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(1, 4, figsize=(WIDE_W, 1.95), sharey=True, gridspec_kw={'width_ratios': [3, 3, 3, 1.5]})
        layout(fig, 1, 4, left=0.45, right=0.08, top=0.22, bottom=0.55, wgap=0.16)
        for ax, task in zip(axes, ('rte', 'mrpc', 'mnli', 'mnli_dir')):
            base = task.split('_')[0]
            ax.axhline(MAJORITY[base], zorder=4, **MAJ_LINE)
            clients = (10,) if task == 'mnli_dir' else (3, 20, 50)
            for i, c in enumerate(clients):
                bars = list(METHODS) + (['rolora_low'] if task == 'mnli_dir' else [])
                for j, m in enumerate(bars):
                    step = 0.28 if len(bars) == 3 else 0.22
                    x = i + (j - (len(bars) - 1) / 2) * step
                    split = '_dir0.5' if task == 'mnli_dir' else ''
                    lr = 0.01 if m == 'rolora_low' else GLUE_LR[base][m]
                    acc = three_seeds(f'{base}_c{c}{split}_{m.split("_")[0]}_lr{lr:g}_s{{s}}')
                    mean, std = mean_std(acc)
                    ax.bar(x, mean, step - 0.02, color=COLOR[m.split('_')[0]], hatch='////' if m == 'rolora_low' else None,
                           edgecolor='white', lw=0, zorder=3)
                    if len(acc) > 1:
                        ax.errorbar(x, mean, std, color=TEXT, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=5)
                    if (task, c) in PAPER and m in METHODS:
                        ax.plot(x, PAPER[(task, c)][m], marker='D', ms=3.4, mfc='white', mec=TEXT, mew=0.8, zorder=6)
            ax.set_xticks(range(len(clients)), [f'{c} clients' for c in clients])
            ax.set_xlim(-0.5, len(clients) - 0.5)
            accuracy_axis(ax)
            ax.set_title('MNLI, non-IID' if task == 'mnli_dir' else task.upper())
        axes[0].set_ylabel('test accuracy (%)')
        low = Patch(facecolor=COLOR['rolora'], hatch='////', edgecolor='white', lw=0, label='RoLoRA, rate 0.01')
        rows_legend(fig, [method_patches() + [low, paper_point(), maj_handle()]])
        save(fig, 'glue_accuracy_wide')


def fig_rank1_wide():
    """The rank-1 simulation across both columns: the angle to the shared direction, and the extra loss."""
    rows = json.load(open(os.path.join(RES, 'rank1.json')))['rows']
    shade = {50: '#0b3f7a', 25: '#257de0', 10: '#7db3ee', 5: '#b9d6f6'}
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(1, 4, figsize=(WIDE_W, 2.15))
        layout(fig, 1, 4, left=0.5, right=0.08, top=0.22, bottom=0.8, wgap=0.46)
        for i, gamma in enumerate(sorted({r['gamma'] for r in rows})):
            part = sorted((r for r in rows if r['gamma'] == gamma), key=lambda r: r['k'])
            ax, ks = axes[i], [r['k'] for r in part]
            for r in reversed(part):
                ax.plot(np.maximum(r['median_sin'], 1e-16), color=shade[r['k']], lw=1.2)
            ax.set_yscale('log')
            ax.set_yticks([1, 1e-5, 1e-10, 1e-15])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(0, 200)
            ax.set_xlabel('iteration')
            ax.set_title(f'angle, γ = {gamma:g}')
            ax = axes[i + 2]
            ax.plot(ks, [r['excess_formula'] for r in part], color=TEXT2, lw=1.0, ls=(0, (3, 2)), zorder=2)
            ax.plot(ks, [r['excess'] for r in part], 'o', ms=4.2, color=COLOR['rolora'], zorder=3)
            ax.plot(ks, [r['ffa_excess'] for r in part], 's', ms=3.8, color=COLOR['ffa'], zorder=3)
            ax.set_xscale('log')
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticks(ks, [str(k) for k in ks])
            ax.set_ylim(bottom=-0.05)
            ax.set_xlabel('clients per group')
            ax.set_title(f'extra loss, γ = {gamma:g}')
        axes[0].set_ylabel('sin of the angle')
        rows_legend(fig, [[Line2D([], [], color=shade[k], lw=1.4, label=f'{k} clients per group') for k in (50, 25, 10, 5)],
                          [Line2D([], [], ls='', marker='o', ms=4.2, color=COLOR['rolora'], label='RoLoRA'),
                           Line2D([], [], color=TEXT2, lw=1.0, ls=(0, (3, 2)), label='formula'),
                           Line2D([], [], ls='', marker='s', ms=3.8, color=COLOR['ffa'], label='FFA-LoRA')]])
        save(fig, 'rank1_wide')


def high_lr_summary(summary):
    """3-seed check of learning rate 0.5 (outside the paper's grid) at 5 and 10 clients."""
    out = {}
    for n in (5, 10):
        files = ([os.path.join(RES, TOY, f'sweep_c{n}_s0_high.json')]
                 + [os.path.join(RES, TOY, f'high_c{n}_s{s}.json') for s in (1, 2)])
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


SPIKE = 0.2  # a rise of the training loss from one round to the next larger than this counts as a spike


def instability_rows():
    """For each Table 1 run (3 seeds): the loss spikes, and for RoLoRA the median client update in its A rounds
    over the median in its B rounds. With plain SGD the gradient of A scales with B, which starts at zero, so A
    moves little while the model is on the plateau."""
    rows = []
    for task in ('rte', 'mrpc', 'mnli'):
        for clients in (3, 20, 50):
            for m in METHODS:
                for seed in (0, 1, 2):
                    r = newest(f'{task}_c{clients}_{m}_lr{GLUE_LR[task][m]:g}_s{seed}')
                    if not r:
                        continue
                    loss = r['loss']
                    spikes = [i + 1 for i in range(1, len(loss)) if loss[i] - loss[i - 1] > SPIKE]
                    ratio = None
                    if m == 'rolora':   # round 1 trains B, round 2 trains A, and so on
                        norms = r['client_norm']
                        ratio = float(np.median(norms[1::2]) / np.median(norms[0::2]))
                    rows.append(dict(task=task, clients=clients, method=m, seed=seed, name=r['name'],
                                     spike_rounds=spikes, a_over_b=ratio, final_test=r['final_test']))
    return rows


def fig_instability_col(summary):
    """Top: training loss of MNLI with 3 clients, three seeds per method, spikes marked. Bottom: RoLoRA's
    median client update in A rounds over B rounds, for every Table 1 setting (bar: mean of the seeds; dots: seeds)."""
    rows = instability_rows()
    if not rows:
        return
    summary['instability'] = rows
    with plt.rc_context(SMALL):
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 3.9))
        layout(fig, 2, 1, left=0.42, right=0.16, top=0.2, bottom=0.62, wgap=0, hgap=0.62)
        for m in METHODS:
            for seed in (0, 1, 2):
                r = newest(f'mnli_c3_{m}_lr{GLUE_LR["mnli"][m]:g}_s{seed}')
                if not r:
                    continue
                loss = np.array(r['loss'])
                x = np.arange(1, len(loss) + 1)
                ax.plot(x, loss, color=COLOR[m], lw=0.7, alpha=0.9 if m == 'rolora' else 0.5,
                        zorder=3 if m == 'rolora' else 2)
                hit = [i for i in range(1, len(loss)) if loss[i] - loss[i - 1] > SPIKE]
                ax.plot(x[hit], loss[hit], ls='', marker='v', ms=3.2, color=TEXT, zorder=4)
        ax.axhline(math.log(3), color=TEXT2, lw=0.8, ls=':', zorder=1)
        ax.text(500, math.log(3) + 0.02, 'loss of a uniform guess', ha='right', va='bottom', fontsize=6.5,
                color=TEXT2)
        ax.set(xlim=(0, 500), ylim=(0.4, 1.25))
        ax.set_xlabel('round')
        ax.set_ylabel('training loss')
        ax.set_title('MNLI, 3 clients (▼ loss rise > 0.2)')
        groups = [(t, c) for t in ('rte', 'mrpc', 'mnli') for c in (3, 20, 50)]
        xs = [i + 0.6 * (i // 3) for i in range(len(groups))]
        for x, (t, c) in zip(xs, groups):
            vals = [r['a_over_b'] for r in rows if r['task'] == t and r['clients'] == c and r['a_over_b']]
            if not vals:
                continue
            bx.bar(x, np.mean(vals), 0.72, color=COLOR['rolora'], zorder=3)
            bx.plot([x] * len(vals), vals, ls='', marker='o', ms=2.4, mfc='white', mec=TEXT, mew=0.6, zorder=4)
        bx.axhline(1, color=TEXT2, lw=0.8, ls=':', zorder=1)
        bx.set_xticks(xs, [str(c) for _, c in groups])
        for x, label in ((xs[1], 'RTE, clients'), (xs[4], 'MRPC, clients'), (xs[7], 'MNLI, clients')):
            bx.text(x, -0.2, label, transform=bx.get_xaxis_transform(), ha='center', va='top', fontsize=7)
        bx.set_ylim(0, 1.1)
        bx.set_ylabel('median update ratio')
        bx.set_title('RoLoRA, A rounds over B rounds')
        handles = method_lines(lw=1.2) + [Line2D([], [], ls='', marker='o', ms=2.4, mfc='white', mec=TEXT, mew=0.6,
                                                 label='seed')]
        fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
                   columnspacing=1.0, handletextpad=0.4)
        save(fig, 'instability_col')
    lines = ['| task | clients | method | loss spikes per seed (seeds 0, 1, 2) | A update / B update per seed |',
             '|:--|--:|:--|:--|:--|']
    for t, c in groups:
        for m in METHODS:
            rs = [r for r in rows if r['task'] == t and r['clients'] == c and r['method'] == m]
            if rs:
                ratio = ', '.join(f'{r["a_over_b"]:.2f}' for r in rs) if m == 'rolora' else '-'
                lines.append(f'| {t.upper()} | {c} | {LABEL[m]} | {", ".join(str(len(r["spike_rounds"])) for r in rs)}'
                             f' | {ratio} |')
    with open(os.path.join(RES, 'instability.md'), 'w') as f:
        f.write('# Loss spikes and RoLoRA\'s A and B updates (Table 1 runs)\n\nWritten by `code/make_figures.py` from '
                'the JSON logs. A spike is a rise of the training loss of more than '
                f'{SPIKE} from one round to the next. "A update / B update" is the median client update norm in '
                "RoLoRA's A rounds over the median in its B rounds.\n\n" + '\n'.join(lines) + '\n')
    print('wrote results/instability.md')


def fig_equal_bytes(summary):
    """Test accuracy against the megabytes each client sent and received, for FedAvg-LoRA and RoLoRA. RoLoRA sends
    half as much per round, so at equal megabytes it has had twice the rounds (and twice the local steps)."""
    panels = [('MNLI, 50 clients, authors\u2019 LoRA, 0.05 (seed 0)',
               'mnli_c50_fedavg_lr0.05_rounds60_layers0-24_r8_fp16_s{s}',
               'mnli_c50_rolora_lr0.05_rounds60_layers0-24_r8_fp16_s{s}', (0,)),
              ('MNLI, 20 clients (3 seeds)', 'mnli_c20_fedavg_lr0.02_s{s}', 'mnli_c20_rolora_lr0.02_s{s}', (0, 1, 2)),
              ('MNLI, Dirichlet(0.5), 10 clients (3 seeds)', 'mnli_c10_dir0.5_fedavg_lr0.02_s{s}',
               'mnli_c10_dir0.5_rolora_lr0.01_s{s}', (0, 1, 2)),
              ('RTE, 20 clients, 150 rounds (3 seeds)', 'rte_c20_fedavg_lr0.01_rounds150_s{s}',
               'rte_c20_rolora_lr0.01_rounds150_s{s}', (0, 1, 2))]
    rows = {}
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 3.9))
        layout(fig, 2, 2, left=0.45, right=0.1, top=0.25, bottom=0.75, wgap=0.45, hgap=0.6)
        for ax, (title, fed, rol, seeds) in zip(axes.flat, panels):
            task = 'rte' if title.startswith('RTE') else 'mnli'
            ax.axhline(MAJORITY[task], zorder=1, **MAJ_LINE)
            ends = {}
            for m, name in (('fedavg', fed), ('rolora', rol)):
                runs = [newest(name.format(s=s)) for s in seeds]
                mb = np.array(runs[0]['eval_round']) * runs[0]['bytes_per_client_round'] / 1e6
                acc = np.array([r['test'] for r in runs]).mean(0)
                ax.plot(mb, acc, '-o', ms=2, color=COLOR[m], zorder=3)
                ends[m] = (mb, np.array([r['test'] for r in runs]))
            # FedAvg-LoRA at RoLoRA's final megabytes, interpolated between its evaluations, seed by seed
            mb_r = ends['rolora'][0][-1]
            fed_at = [float(np.interp(mb_r, ends['fedavg'][0], t)) for t in ends['fedavg'][1]]
            rol_end = [float(t[-1]) for t in ends['rolora'][1]]
            ax.axvline(mb_r, color=TEXT2, lw=0.7, ls=(0, (1, 1.5)), zorder=2)
            rows[title] = dict(megabytes=round(mb_r, 1), fedavg=fed_at, rolora=rol_end)
            ax.set_title(title)
            ax.set_xlim(0, None)
            accuracy_axis(ax, 20)
            ax.set_xlabel('megabytes sent and received per client')
            ax.set_ylabel('test accuracy (%)')
        fig.legend(handles=[Line2D([], [], color=COLOR[m], marker='o', ms=2, label=LABEL[m]) for m in
                            ('fedavg', 'rolora')] + [Line2D([], [], color=TEXT2, lw=0.7, ls=(0, (1, 1.5)),
                                                            label='RoLoRA\u2019s total'), maj_handle()],
                   loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.4)
        save(fig, 'equal_bytes')
    summary['equal_bytes'] = rows
    for title, r in rows.items():
        f, g = np.array(r['fedavg']), np.array(r['rolora'])
        sd = (lambda v: f' \u00b1 {v.std(ddof=1):.1f}' if len(v) > 1 else '')
        print(f'{title}: {r["megabytes"]} MB, FedAvg-LoRA {f.mean():.1f}{sd(f)}, RoLoRA {g.mean():.1f}{sd(g)}')


def fig_adamw():
    """AdamW against SGD on the clients, and RoLoRA with its clients in a chain, over the rounds (Appendix I): the mean
    of the seeds, and the paper's final value for RoLoRA."""
    def curve(name):
        runs = [r for r in (newest(name.format(s=s)) for s in (0, 1, 2)) if r]
        return (runs[0]['eval_round'], np.array([r['test'] for r in runs]).mean(0)) if runs else None

    paper = {('rte', 20): 78.82, ('rte', 50): 75.57, ('mnli', 50): 82.98}
    sgd, chain = dict(lw=1.0, ls=(0, (1.5, 1.5))), dict(lw=1.3, ls=(0, (5, 1.5)), color=COLOR['high'])
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.25))
        layout(fig, 1, 3, left=0.42, right=0.2, top=0.25, bottom=0.8, wgap=0.36)
        for ax, (t, n) in zip(axes, paper):
            ax.axhline(MAJORITY[t], zorder=1, **MAJ_LINE)
            for m in METHODS:
                c = curve(f'{t}_c{n}_{m}_lr{GLUE_LR[t][m]:g}_s{{s}}')
                ax.plot(*c, color=COLOR[m], zorder=2, **sgd)
                c = curve(f'{t}_c{n}_{m}_lr0.0005_tagadam_fp16_s{{s}}')
                if c:
                    ax.plot(*c, color=COLOR[m], zorder=4)
            c = curve(f'{t}_c{n}_rolora_lr0.005_tagleak{n}_fp16_s{{s}}')
            if c:
                ax.plot(*c, zorder=3, **chain)
            end = c[0][-1] if c else ax.get_xlim()[1]
            ax.plot(end * 1.02, paper[(t, n)], marker='D', ms=4, mfc='white', mec=COLOR['rolora'], mew=1.1, clip_on=False, zorder=5)
            ax.set_xlim(0, end)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            accuracy_axis(ax, 20)
            ax.set_xlabel('round')
            ax.set_title(f'{t.upper()}, {n} clients')
        axes[0].set_ylabel('test accuracy (%)')
        rows_legend(fig, [method_lines() + [Line2D([], [], label='AdamW', color=TEXT2), Line2D([], [], label='SGD', color=TEXT2, **sgd)],
                          [Line2D([], [], label='RoLoRA with SGD, clients in a chain', **chain),
                           Line2D([], [], ls='', marker='D', ms=4, mfc='white', mec=COLOR['rolora'], mew=1.1, label='RoLoRA in the paper'), maj_handle()]])
        save(fig, 'adamw_chain')


def fig_adamw_col():
    """MNLI with 50 clients (Section 5.1), one column wide: AdamW against SGD on the clients, the mean of three seeds,
    RoLoRA with SGD and its clients in a chain (seed 0), and the paper's final values."""
    def curve(name):
        runs = [r for r in (newest(name.format(s=s)) for s in (0, 1, 2)) if r]
        return runs[0]['eval_round'], np.array([r['test'] for r in runs]).mean(0)

    sgd, chain = dict(lw=1.0, ls=(0, (1.5, 1.5))), dict(lw=1.2, ls=(0, (5, 1.5)), color=COLOR['high'])
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COL_W, 1.95))
        layout(fig, 1, 1, left=0.4, right=0.14, top=0.08, bottom=0.82, wgap=0)
        ax.axhline(MAJORITY['mnli'], zorder=1, **MAJ_LINE)
        for m in METHODS:
            ax.plot(*curve(f'mnli_c50_{m}_lr{GLUE_LR["mnli"][m]:g}_s{{s}}'), color=COLOR[m], zorder=2, **sgd)
            ax.plot(*curve(f'mnli_c50_{m}_lr0.0005_tagadam_fp16_s{{s}}'), color=COLOR[m], lw=1.4, zorder=4)
            ax.plot(30.6, PAPER['mnli', 50][m], marker='D', ms=3.8, mfc='white', mec=COLOR[m], mew=1.0, clip_on=False, zorder=5)
        ax.plot(*curve('mnli_c50_rolora_lr0.005_tagleak50_fp16_s{s}'), zorder=3, **chain)
        ax.set_xlim(0, 30)
        ax.set_xticks(range(0, 31, 5))
        accuracy_axis(ax, 20)
        ax.set_xlabel('round')
        ax.set_ylabel('test accuracy (%)')
        rows_legend(fig, [method_lines(), [Line2D([], [], label='AdamW', color=TEXT2, lw=1.4), Line2D([], [], label='SGD', color=TEXT2, **sgd),
                                           Line2D([], [], label='RoLoRA, SGD, chain', **chain)], [paper_point(), maj_handle()]])
        save(fig, 'adamw_col')


def main():
    summary = {}
    fig_toy_curves(summary)
    fig_toy_lr(summary)
    fig_toy_lr(summary, col=True)
    fig_glue_curves()
    fig_toy_curves_col()
    fig_glue_curves_wide()
    fig_glue_curves_col()
    fig_toy_privacy()
    fig_toy_privacy('wide')
    fig_toy_privacy('col')
    fig_dirichlet_col()
    fig_one_setting_col()
    fig_agg_error_col()
    fig_partial_glue_col()
    fig_privacy_glue_col()
    fig_rank1_col()
    fig_glue_accuracy_wide()
    fig_rank1_wide()
    fig_adamw()
    fig_adamw_col()
    high_lr_summary(summary)
    fig_instability_col(summary)
    with open(os.path.join(RES, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary.get('toy_fig2', {}), indent=1)[:3000])


if __name__ == '__main__':
    if sys.argv[1:] == ['instability']:   # only the instability figure and table, the other files stay as they are
        fig_instability_col({})
    elif sys.argv[1:] == ['adamw']:   # only the AdamW and chain figures
        fig_adamw()
        fig_adamw_col()
        fig_partial_glue_col()
    elif sys.argv[1:] == ['equal_bytes']:   # only the equal-megabytes figure
        fig_equal_bytes({})
    else:
        main()
