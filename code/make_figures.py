#!/usr/bin/env python3
"""The report's figures and summary tables, built from the JSON files in ../results.

Usage: python make_figures.py            # writes ../figures/*.svg|png and ../results/summary.json

Each figure is drawn at the width it is printed in the report (FIG_W inches), so its text keeps the
sizes set below, and it is saved with equal space left and right, so it sits centered on the page.
The final report (report/main_report.md) has every figure one column wide:
  Figure 1  toy_curves_col      toy model, accuracy over the rounds (results/toy_colab)
  Figure 2  glue_curves_col     RoBERTa-Large, accuracy over the rounds, seed 0 (results/glue, lr_fix/glue)
  Figure 3  toy_privacy_col     toy model with differential privacy (results/toy_colab)
  Figure 4  toy_lr_col          toy model, accuracy for each learning rate (results/toy_colab), in the appendix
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

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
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
# client learning rates chosen by the tuning (report Section 3.3), the ones behind Table 5 and Figure 3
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
        h = 1.0 + 0.92 * len(tasks)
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
            fig, axes = plt.subplots(len(kinds), 1, figsize=(COL_W, 0.84 + 0.72 * len(kinds) + 0.56 * (len(kinds) - 1)),
                                     sharey=True, squeeze=False)
            layout(fig, len(kinds), 1, left=0.45, right=0.1, top=0.22, bottom=0.62, wgap=0.0, hgap=0.56)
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
    high_lr_summary(summary)
    with open(os.path.join(RES, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary.get('toy_fig2', {}), indent=1)[:3000])


if __name__ == '__main__':
    main()
