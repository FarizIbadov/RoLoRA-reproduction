#!/usr/bin/env python3
"""Builds one Colab notebook per test in notebooks/, from rolora_colab.py. Each notebook holds the cells its test
needs and nothing else: its own first text cell (what the test runs, where the report uses it, how long it takes on a
T4, what must have run before it, and our results so far, read from the JSON logs in results/), the settings cell with
RUN set to this one test, and every cell whose names the test's cell reads, found from Python's symbol tables. The
cells keep their code unchanged, a text cell stands before every code cell, run cells define no functions, every name
is defined before a cell reads it, and each notebook has at most six functions and classes, as in
RoLoRA_colab.ipynb. The notebooks save to the same OUT_DIR on Drive, so a test whose runs have finished there skips
them. Run it after make_notebook.py, after every change to rolora_colab.py, and after new results come in."""
import ast
import glob
import json
import os
import re
import statistics as st
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_notebook as mk  # noqa: E402

SOURCE = 'rolora_colab.py'
OUT = os.path.join(ROOT, 'notebooks')
RESULTS = os.path.join(ROOT, 'results')
MAX_DEFINITIONS = 6
REPO = 'https://colab.research.google.com/github/FarizIbadov/RoLoRA-reproduction/blob/main/notebooks/'
TUNED = {'rte': {'fedavg': 0.01, 'ffa': 0.005, 'rolora': 0.01},
         'mrpc': {'fedavg': 0.02, 'ffa': 0.01, 'rolora': 0.02},
         'mnli': {'fedavg': 0.02, 'ffa': 0.01, 'rolora': 0.02}}
NEXT = {'fedavg': 0.05, 'ffa': 0.02, 'rolora': 0.05}
TUNE_NB = {'rte': '05_rte_tune', 'mrpc': '07_mrpc_tune', 'mnli': '09_mnli_tune'}

# entry, file, title, what it runs, where the report uses it, time on a T4, SEEDS, tunings it needs
TESTS = [
    ('check', '01_check', 'Quick check of every part',
     'a short test of every part on the real model: the toy model for 3 rounds, short RTE runs of every method and '
     'option (the trained classifier head included), the privacy accountant, the frozen-layer cache against the full '
     'model, and a paused and resumed run against one without a pause', 'Appendix B', '4 min', [0], ()),
    ('bench', '02_bench', 'Speed benchmark of the course techniques',
     'the time of one training step on RTE, MRPC and MNLI as each technique is added: mixed precision, fused '
     'attention, dynamic padding and the frozen-layer cache', 'Section 5.5, Table 7 and Appendix G', '15 min', [0], ()),
    ('toy', '03_toy', 'MNIST toy model',
     "the 31 runs of the paper's MNIST toy model: learning-rate sweeps, Figure 2 with three seeds, rates above the "
     'grid, partial participation with 50 clients and its fixes, and differential privacy, with record-level clipping '
     'alone in the last three runs',
     'Sections 4.1, 5.2 and 5.3, Figures 1, 2 and 7, Tables 2, 6 and 13', '1 h', [0], ()),
    ('rank1', '04_rank1', 'Rank-1 model under partial participation',
     "a simulation of the paper's Algorithm 2 on the rank-1 model with 50 clients, where the b-step and the a-step "
     'use different random groups of clients', 'Section 5.4 and Appendix F', 'seconds (no GPU needed)', [0], ()),
    ('rte_tune', '05_rte_tune', 'RTE: learning-rate tuning',
     "every rate of the paper's grid for each method on RTE with 20 clients, seed 0 and half the rounds, scored on a "
     'held-out tenth of the training set (24 runs)', 'Appendix A', '7 h', [0], ()),
    ('rte_table1', '06_rte_table1', "RTE: the paper's Table 1",
     'RTE with 3, 20 and 50 clients and the same total training, every client joining every round, for each seed '
     '(9 runs per seed)', 'Section 4.2 and Table 3', '5 h per seed', [0, 1, 2], ('rte',)),
    ('mrpc_tune', '07_mrpc_tune', 'MRPC: learning-rate tuning',
     "RTE's chosen rate and its two neighbours for each method on MRPC, our new dataset (9 runs)", 'Appendix A',
     '2 h', [0], ('rte',)),
    ('mrpc_table1', '08_mrpc_table1', 'MRPC: Table 1 on our new dataset',
     "MRPC with 3, 20 and 50 clients, set up like the paper's Table 1 (9 runs per seed)",
     'Section 4.2 and Table 3', '3.5 h per seed', [0, 1, 2], ('rte', 'mrpc')),
    ('mnli_tune', '09_mnli_tune', 'MNLI: learning-rate tuning',
     "RTE's chosen rate and its two neighbours for each method on MNLI (9 runs)", 'Appendix A', '9 h', [0], ('rte',)),
    ('mnli_table1', '10_mnli_table1', "MNLI: the paper's Table 1",
     'MNLI with 3, 20 and 50 clients and the same total training (9 runs per seed). We ran seeds 1 and 2 on an '
     'A100', 'Section 4.2 and Table 3', '16 h per seed', [0, 1, 2],
     ('rte', 'mnli')),
    ('mnli_dirichlet', '11_mnli_dirichlet', "MNLI with a Dirichlet split: the paper's Table 2",
     'MNLI over 10 clients whose labels follow a Dirichlet(0.5) split, 150 rounds, with RoLoRA also at the next '
     'smaller rate of the grid (4 runs per seed). We ran seed 0 on a T4 and repeated it on an L4, and ran seeds 1 and '
     '2 and RoLoRA at the smaller rate on an L4', 'Section 4.3 and Table 4', '7 h per seed', [0], ('rte', 'mnli')),
    ('rte_partial', '12_rte_partial', 'RTE with partial participation',
     '50 clients that each join a round with probability 1, 0.5 or 0.2, for the three methods and for RoLoRA and '
     'FedAvg-LoRA with server momentum (15 runs per seed, 3 of them shared with Table 1). We ran seeds 1 and 2 on an '
     'A100', 'Section 5.2, Appendix E and Table 12', '6 h per seed', [0], ('rte',)),
    ('mnli_partial', '13_mnli_partial', 'MNLI with partial participation',
     '50 MNLI clients that each join a round with probability 1, 0.5 or 0.2, for the three methods and for RoLoRA and '
     'FedAvg-LoRA with server momentum (15 runs per seed, 3 of them shared with Table 1). We ran its new runs on an '
     'A100, where they took about 5 hours per seed', 'Section 5.2, Appendix E and Table 12', '20 h per seed', [0],
     ('rte', 'mnli')),
    ('dp_try', '14_dp', 'Differential privacy on RoBERTa-Large',
     'RoLoRA with 50 clients and 20% participation, with client-level privacy on RTE (DP-FedAvg, clipped at the '
     'median update norm of the same run without noise) and record-level privacy on MNLI (DP-SGD), on MNLI also with '
     'the same clipping but no noise, and FedAvg-LoRA and FFA-LoRA with the same record-level privacy on MNLI (6 runs '
     'per seed, 1 of them shared with RTE with partial participation). We ran seeds 1 and 2, the MNLI runs without '
     'noise, the runs of FedAvg-LoRA and FFA-LoRA and a repeat of RoLoRA\'s seed 0 on MNLI on an L4',
     'Section 5.3, Appendix E and Table 14', '8 h per seed', [0], ('rte', 'mnli')),
    ('rte_head', '15_rte_head', 'RTE with a trained classifier head',
     'RTE with 20 clients as in Table 1, but every client also trains the classifier head and the server averages it '
     '(3 runs per seed)', 'Section 4.4, Appendix D and Table 11', '1.5 h per seed', [0], ('rte',)),
    ('rte_steps', '16_rte_steps', 'RTE with 70 local steps per round',
     'RTE with 20 clients and 70 local steps per round instead of 20, reading the paper\'s "20 epochs" literally '
     '(3 runs per seed)', 'Section 4.4, Appendix D and Table 11', '5 h per seed', [0], ('rte',)),
    ('rte_rounds', '17_rte_rounds', 'RTE with 150 rounds',
     'RTE with 20 clients and 150 rounds instead of 30 (3 runs per seed). We ran RoLoRA on an A100 and repeated it on '
     'a T4', 'Section 4.4, Appendix D and Table 11', '7 h per seed', [0],
     ('rte',)),
    ('mnli_lr', '18_mnli_lr', 'MNLI with a larger learning rate',
     'MNLI with 50 clients as in Table 1, at the next rate of the grid above the tuned one (3 runs per seed)',
     'Section 4.4, Appendix D and Table 11', '5 h per seed', [0], ('rte', 'mnli')),
    ('mnli_authors', '19_mnli_authors', "MNLI with the authors' LoRA",
     "MNLI with 50 clients as in Table 1, but with the LoRA of the authors' OpenReview code: W_q and W_v of all 24 "
     'layers and rank 8 instead of the top layers and rank 4 of the paper\'s Table 7 (3 runs per seed)',
     'Section 4.4', '9 h per seed', [0], ('rte', 'mnli')),
    ('mnli_authors_lr', '20_mnli_authors_lr', "MNLI with the authors' LoRA at a larger learning rate",
     "MNLI with 50 clients and the authors' LoRA at the next rate of the grid above the tuned one (3 runs per seed)",
     'Section 4.4', '9 h per seed', [0], ('rte', 'mnli')),
    ('mnli_authors_fp32', '21_mnli_authors_fp32', "MNLI with the authors' LoRA in fp32",
     "MNLI with 50 clients and the authors' LoRA in fp32, as in the authors' code (3 runs per seed). Run it on an A100 "
     'or L4', 'Section 4.4', '27 h per seed', [0], ('rte', 'mnli')),
    ('block_partial', '22_block_partial', 'B, B, A, A schedule with partial participation',
     'RoLoRA that trains B for two rounds and then A for two, on RTE and MNLI with 50 clients that each join a round '
     'with probability 0.2 (2 runs per seed)', 'Section 5.2 and Table 12', '2.5 h per seed', [0], ('rte', 'mnli')),
    ('adamw_chain', '25_adamw_chain', 'AdamW on the clients, and clients in a chain',
     "the settings where RoLoRA stays on the plateau or is unstable, with AdamW instead of SGD on the clients (tag "
     "`adam`), and with clients that train one after another as in the authors' released code (tag `leak<N>`) (27 runs "
     "per seed). We ran "
     'it on an A100, several runs at the same time', 'Sections 4.5 and 5.1, Tables 5 and 16 and Appendix I',
     '39 h per seed', [0], ()),
]
TARGET = {'check': 'CHECK_RUNS = ', 'bench': 'BENCH_VARIANTS = ', 'toy': 'toy_todo = ', 'rank1': 'RANK1 = dict('}
ALSO = {'check': ('TOY_D, TOY_R', "mnist_dir = ", 'toy_todo = ')}   # the check reads the file the toy cells write
SETTINGS_TEXT = """\
### 1. Settings
`RUN` holds this notebook's test, `{entry}`. `SEEDS` sets the seeds of the runs of Table 1 and `EXTRA_SEEDS` those of
the other RoBERTa-Large tests. `OUT_DIR` is the results folder on Google Drive, shared by all our notebooks, so runs
that have finished there are skipped. `HOURS` pauses the runs after that many hours (0 means no limit). The speed
settings (`PRECISION`: fp16 on a T4; `ATTENTION`: fused attention; `PADDING`: each batch padded to its longest example;
`LAYER_CACHE`: the frozen lower layers computed once when they fit, never for MNLI) are the ones the benchmark
compares. `DATA_DIR` holds the downloaded data (empty means `/content/rolora_cache`)."""
RUN_OLD = "RUN = ['rte_table1', 'mrpc_table1']\nSEEDS = [0, 1, 2]\nEXTRA_SEEDS = [0]\n"
EXTRA = {'mnli_dirichlet': [0, 1, 2], 'rte_partial': [0, 1, 2], 'mnli_partial': [0, 1, 2], 'dp_try': [0, 1, 2]}   # the tests we ran with three seeds


def logs():
    """Every RoBERTa-Large log by run name, the later folder winning: glue, then lr_fix/glue, then final/glue,
    then adamw_chain/glue. The repeats on another GPU in gpu_check have their own names."""
    runs = {}
    for folder in ('glue', 'lr_fix/glue', 'final/glue', 'gpu_check', 'adamw_chain/glue'):
        for path in sorted(glob.glob(os.path.join(RESULTS, folder, '*.json'))):
            with open(path) as f:
                d = json.load(f)
            d['folder'] = 'results/' + folder
            runs[d['name']] = d
    return runs


def test_of(s):
    """The test a RoBERTa-Large run belongs to, from its settings."""
    task, m = s['task'], s['method']
    if s.get('tag') in ('adam', 'rms', 'sgdm') or (s.get('tag') or '').startswith('leak'):
        return 'adamw_chain'
    if s.get('layers') or s.get('rank'):
        if s.get('prec') == 'fp32':
            return 'mnli_authors_fp32'
        return 'mnli_authors_lr' if s['lr'] == NEXT[m] else 'mnli_authors'
    if m == 'rolora_block2':
        return 'block_partial'
    if (s.get('frac') or 1.0) < 1:
        return task + '_tune'
    if s.get('head') == 'train':
        return 'rte_head'
    if s.get('steps') == 70:
        return 'rte_steps'
    if s.get('rounds') == 150:
        return 'rte_rounds'
    if (s.get('split') or 'iid').startswith('dir'):
        return 'mnli_dirichlet'
    if s.get('cdp') or s.get('rdp'):
        return 'dp_try'
    if (s.get('p') or 1.0) < 1 or (s.get('mom') or 0) > 0:
        return task + '_partial'
    if task == 'mnli' and s['clients'] == 50 and s['lr'] == NEXT[m]:
        return 'mnli_lr'
    if s['lr'] == TUNED[task][m]:
        return task + '_table1'
    if task == 'rte' and s['clients'] == 20 and s['lr'] in (0.05, 0.1):
        return 'rte_lr'
    return 'superseded'


def glue_table(entry, runs):
    rows = sorted((d for d in runs.values() if test_of(d['spec']) == entry),
                  key=lambda d: (d['spec']['clients'], -(d['spec'].get('p') or 1.0), (d['spec'].get('mom') or 0) > 0, d['spec']['method'],
                                 d['spec']['lr'], d['spec']['seed'], d['name']))
    if not rows:
        return 'No run of this test has finished yet.'
    out = ['| run | clients | method | learning rate | seed | rounds | test accuracy (%) | minutes | GPU |',
           '|:--|--:|:--|--:|--:|--:|--:|--:|:--|']
    for d in rows:
        s = d['spec']
        gpu = {'Tesla T4': 'T4'}.get(d['gpu'], d['gpu'].replace('NVIDIA ', '').split('-')[0])
        out.append(f'| `{d["name"]}` | {s["clients"]} | {s["method"]} | {s["lr"]:g} | {s["seed"]} | {d["rounds"]} | '
                   f'{d["final_test"]:.2f} | {d["seconds"] / 60:.0f} | {gpu} |')
    folders = sorted({d['folder'] for d in rows})
    repeat = (' A name with `tagl4` or `tagt4` repeats a seed-0 run on an L4 or a T4, and the report uses the repeat, '
              'so that each table compares runs on one GPU type.' if 'results/gpu_check' in folders else '')
    return ('\n'.join(out) + f'\n\nThe test accuracy is after the last round. The logs are in '
            + ', '.join(f'`{f}`' for f in folders[:-1]) + (' and ' if len(folders) > 1 else '')
            + f'`{folders[-1]}` of the repository.' + repeat)


def toy_table():
    groups = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, 'toy_colab', '*.json'))):
        with open(path) as f:
            d = json.load(f)
        group = d['command'].rsplit('_s', 1)[0]
        finals = [st.mean(t[i] for t in d['test'][-5:]) for i in range(len(d['configs']))]
        g = groups.setdefault(group, dict(info=d, by={}))
        for c, v in zip(d['configs'], finals):
            g['by'].setdefault(c['name'], []).append(v)
    out = []
    for group, g in groups.items():
        d = g['info']
        out.append(f'**{group}** ({d["clients"]} clients, participation {d["participation"]:g}, {d["rounds"]} '
                   'rounds)\n\n| configuration | test accuracy (%) | seeds |\n|:--|--:|--:|')
        for name, vals in g['by'].items():
            txt = f'{st.mean(vals):.1f} ± {st.stdev(vals):.1f}' if len(vals) > 1 else f'{vals[0]:.1f}'
            out.append(f'| `{name}` | {txt} | {len(vals)} |')
        out.append('')
    return ('Test accuracy averaged over the last five evaluations, mean ± std over the seeds. A configuration is '
            '`method:learning rate` plus options (`mom`/`slr`: server momentum, `prox`: FedProx, `cdp`/`rdp`: '
            'client- or record-level privacy as clip/noise). The logs are in `results/toy_colab` of the '
            'repository.\n\n' + '\n'.join(out).rstrip())


def bench_table():
    with open(os.path.join(RESULTS, 'bench_Tesla_T4.json')) as f:
        b = json.load(f)
    tasks = list(b['tasks'])
    labels = [v['label'] for v in b['tasks'][tasks[0]]]
    out = ['| setup | ' + ' | '.join(t.upper() for t in tasks) + ' |', '|:--|' + '--:|' * len(tasks)]
    for i, label in enumerate(labels):
        cells = [f'{b["tasks"][t][i]["ms_per_step"]:,.0f}' if i < len(b['tasks'][t]) else 'does not fit'
                 for t in tasks]
        out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    out.append('| speed-up | ' + ' | '.join(f'{b["tasks"][t][0]["ms_per_step"] / b["tasks"][t][-1]["ms_per_step"]:.1f}×'
                                            for t in tasks) + ' |')
    return (f'Milliseconds per training step on {b["machine"]}:\n\n' + '\n'.join(out)
            + '\n\nThe log is `results/bench_Tesla_T4.json` of the repository.')


def rank1_table():
    with open(os.path.join(RESULTS, 'rank1.json')) as f:
        r = json.load(f)
    out = ['| client variance | clients per group | iterations to sin θ < 1e-6 | RoLoRA extra loss | expected | '
           'FFA-LoRA extra loss |', '|--:|--:|--:|--:|--:|--:|']
    for row in r['rows']:
        out.append(f'| {row["gamma"] ** 2:g} | {row["k"]} | {row["iters_to_1e6"]:g} | {row["excess"]:.4f} | '
                   f'{row["excess_formula"]:.4f} | {row["ffa_excess"]:.2f} |')
    return '\n'.join(out) + '\n\nThe log is `results/rank1.json` of the repository.'


def check_text():
    with open(os.path.join(RESULTS, 'check', 'summary.json')) as f:
        c = json.load(f)
    return (f'The last check passed on {c["when"]} in {c["minutes"]:.1f} minutes on {c["machine"]}. Its summary '
            'is `results/check/summary.json` of the repository.')


def results_of(entry, runs):
    if entry == 'toy':
        return toy_table()
    if entry == 'bench':
        return bench_table()
    if entry == 'rank1':
        return rank1_table()
    if entry == 'check':
        return check_text()
    return glue_table(entry, runs)


def intro(test, number, runs):
    entry, stem, title, what, where, hours, _, needs = test
    before = ''
    if needs:
        names = ' and '.join(f'`{t}_tune` (notebook {TUNE_NB[t][:2]})' for t in needs)
        before = (f' It uses the learning rates that {names} chose, so run that first, or keep its runs in '
                  '`OUT_DIR`.')
    return f"""\
# RoLoRA test {number}: {title}
Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems (project 9). This notebook runs one test
of our report, `{entry}`: {what}. The report uses it in {where}. It takes about {hours} on a T4.{before}

**How to run:** *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all* and allow access to Google Drive.
Results go to `OUT_DIR` on Drive. Every run is saved when it finishes and every 2 minutes while it trains, so if Colab
stops, *Run all* again: finished runs are skipped and the run in progress continues from its last save. While it
runs, the test's cell shows a table of its runs, a live chart and a progress line, also saved as `progress.png` and
`progress.txt` in `OUT_DIR`. `colab/RoLoRA_colab.ipynb` holds every test in one notebook.

**Our results so far**

{results_of(entry, runs)}"""


def sections_of(cells):
    return [(cells[i][1], cells[i + 1][1], cells[i + 1][2]) for i in range(0, len(cells), 2)]


def pick(sections, entry):
    """Indexes of the sections the test needs, in order: settings, imports and setup, the test's own section, and
    every earlier section that defines a name a picked section reads (the last such section before the reader), or
    that a picked section's functions read later."""
    info = [mk.names_of(code) for _, code, _ in sections]
    key = TARGET.get(entry, f"train_runs('{entry}'")
    target = [i for i, (_, code, _) in enumerate(sections) if key in code]
    if len(target) != 1:
        raise AssertionError(f'{entry}: {len(target)} sections hold {key!r}')
    chosen = {0, 1, 2, target[0]} | {i for i, (_, code, _) in enumerate(sections)
                                     if any(k in code for k in ALSO.get(entry, ()))}
    while True:
        added = set()
        for i in sorted(chosen):
            defined, now, later = info[i]
            for name in (now | later) - defined - mk.BUILTINS:
                if any(name in info[j][0] for j in chosen if j < i):
                    continue
                givers = [j for j in range(len(sections)) if name in info[j][0] and (j < i or name in later)]
                if not givers:
                    raise AssertionError(f'{entry}: nothing defines {name}')
                before = [j for j in givers if j < i]
                added.add(before[-1] if before else givers[0])
        if added <= chosen:
            return sorted(chosen)
        chosen |= added


def settings_code(code, entry, seeds):
    if code.count(RUN_OLD) != 1:
        raise AssertionError('the settings cell changed')
    return code.replace(RUN_OLD, f"RUN = ['{entry}']\nSEEDS = {seeds}\nEXTRA_SEEDS = {EXTRA.get(entry, [0])}\n")


def build(test, number, src, runs):
    entry, stem, title, _, _, _, seeds, _ = test
    cells = mk.cells_of(src)
    mk.check(src, cells)
    sections = sections_of(cells)
    chosen = pick(sections, entry)
    out_cells, count = [], iter(range(1, 1000))
    for i in chosen:
        text, code, _ = sections[i]
        if i == 0:
            text = intro(test, number, runs) + '\n\n' + SETTINGS_TEXT.format(entry=entry)
            code = settings_code(code, entry, seeds)
            next(count)
        else:
            text = re.sub(r'^### \d+\. ', lambda m: f'### {next(count)}. ', text, flags=re.M)
        out_cells += [('markdown', text), ('code', code)]
    codes = [c for kind, c in out_cells if kind == 'code']
    mk.check_names(stem, codes)
    defined = [n.name for c in codes for n in ast.parse(c).body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if len(defined) > MAX_DEFINITIONS:
        raise AssertionError(f'{stem}: {len(defined)} functions and classes')
    if f"RUN = ['{entry}']" not in codes[0]:
        raise AssertionError(f'{stem}: the settings cell does not run {entry}')
    name = stem + '.ipynb'
    nb_cells = []
    for i, (kind, text) in enumerate(out_cells, 1):
        cell = dict(cell_type=kind, metadata=dict(id=f'{"text" if kind == "markdown" else "code"}{(i + 1) // 2:02d}'),
                    source=mk.source_lines(text))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    nb = dict(nbformat=4, nbformat_minor=0,
              metadata=dict(accelerator='GPU', colab=dict(name=name, provenance=[], gpuType='T4'),
                            kernelspec=dict(name='python3', display_name='Python 3'),
                            language_info=dict(name='python')),
              cells=nb_cells)
    mk.write_notebook(nb, os.path.join(OUT, name))
    titles = [t.split('\n')[0] for kind, t in out_cells if kind == 'markdown']
    return name, len(codes), defined, titles[1:]


def main():
    with open(os.path.join(HERE, SOURCE)) as f:
        src = f.read()
    if [t[0] for t in TESTS] != list(mk.RUN_ENTRIES):
        raise AssertionError('TESTS must list every RUN entry once, in the order of RUN_ENTRIES')
    os.makedirs(OUT, exist_ok=True)
    runs = logs()
    for test in TESTS:      # the README also counts two tests without a notebook of their own, 23 and 24
        name, n, defined, titles = build(test, int(test[1][:2]), src, runs)
        print(f'{name}: {n} code cells, {len(defined)} functions and classes; cells: ' + ' | '.join(titles))
    print('all checks passed')


if __name__ == '__main__':
    main()
