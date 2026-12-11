#!/usr/bin/env python3
"""Builds RoLoRA_final_colab.ipynb, the notebook for the next runs of the final report: the code of rolora_colab.py
with its own title, its own RUN, a first text cell that lists the runs, and the experiment sections of LATER moved
after the other experiments. Colab runs the cells from top to bottom whatever the order of RUN, so the move is what
makes the new experiments train before the extra seeds. It is built and checked like RoLoRA_colab.ipynb: a text cell
before every code cell, no comments or docstrings in the code, the same syntax tree as the script with these changes,
no functions or classes in the '# %% run' cells, every name defined before a cell reads it, every RUN entry explained
in the first text cell and run by a cell, and at most six functions and classes. It also checks that RUN lists its
entries in the order their cells train them. rolora_colab.py and RoLoRA_colab.ipynb are not touched. Run it after
make_notebook.py, after every change to rolora_colab.py."""
import ast
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_notebook as mk  # noqa: E402

SOURCE, NOTEBOOK = 'rolora_colab.py', 'RoLoRA_final_colab.ipynb'
MAX_DEFINITIONS = 6
LATER = ('rte_partial', 'mnli_partial', 'dp_try', 'mnli_dirichlet', 'rte_table1', 'mrpc_table1',
         'mnli_table1')   # moved, in this order, before the rank-1 cell
LEFT = [  # (entry, what it trains, hours on a T4), in the order the cells train them
    ('check', 'a quick test of every part, the trained classifier head included (it runs again at every *Run '
              'all*)', '4 min'),
    ('rte_head', '20 clients that also train the classifier head, seed 0 (3 runs)', '1.5 h'),
    ('rte_rounds', '20 clients with 150 rounds instead of 30, seed 0 (3 runs)', '7 h'),
    ('mnli_lr', '50 clients at the next learning rate of the grid, seed 0 (3 runs)', '5 h'),
    ('rte_partial', 'FedAvg-LoRA with server momentum, 50 clients that join with probability 1, 0.5 or 0.2, seed 0 '
                    "(3 runs, the other runs of `rte_partial` are done and skipped)", '1.5 h'),
    ('mnli_table1', "seeds 1 and 2 of MNLI's Table 1 (18 runs)", '31 h'),
]
RUN = [entry for entry, _, _ in LEFT]
INTRO_OLD = """\
# RoLoRA: reproduction and extensions
Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems (project 9). One notebook for every
experiment of our report: the paper's MNIST toy model, RoBERTa-Large with LoRA on RTE, MRPC and MNLI in federated
learning (FedAvg-LoRA, FFA-LoRA and RoLoRA), and our extensions (partial participation, server momentum, privacy).
"""
INTRO_NEW = """\
# RoLoRA: the runs for the final report
Fariz Ibadov and Egemen Ayraç, Sabancı University, Scalable Learning Systems (project 9). The code of our notebook
`RoLoRA_colab.ipynb` (the paper's MNIST toy model, RoBERTa-Large with LoRA on RTE, MRPC and MNLI in federated
learning with FedAvg-LoRA, FFA-LoRA and RoLoRA, and our extensions), set up for the next runs of the final report.
Its experiment cells are in another order, so that the new experiments train before the extra seeds. It saves to the
same `OUT_DIR`, so the runs that have finished there are skipped.
"""
HOW_OLD = '*Runtime > Change runtime type > T4 GPU*, put what to run in `RUN` below, then *Runtime > Run all*'
HOW_NEW = '*Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*'
PRESET_OLD = """\
`RUN` and `SEEDS` below are set for the error bars of the final report: seeds 1 and 2 of Table 1 on RTE and MRPC (36
runs, about 14 hours on a T4; RTE runs first). Keep them as they are when you run all again. The draft's runs (the
check, the benchmark, tuning and seed 0 of Table 1 for RTE, MRPC and MNLI, and the rank-1 simulation) are done.
`RoLoRA_final_colab.ipynb` is this notebook set up for the next runs of the final report, these included.
"""
PRESET_NEW = (
    "`RUN` below holds the 30 runs of the final report that are still missing, about 46 hours on a T4, and they train\n"
    "in this order. Keep `RUN`, `SEEDS` and `EXTRA_SEEDS` as they are when you run all again. The other runs of the\n"
    "final report have finished, and their logs are in `results/final` of the repository.\n\n"
    "| entry | what it trains | time on a T4 |\n|:--|:--|--:|\n"
    + ''.join(f'| `{entry}` | {what} | {hours} |\n' for entry, what, hours in LEFT)
    + """
The check comes first, since it also tests the code for the trained classifier head. Then come the three tests of
why our runs with 20 and 50 clients do not learn that are still missing (`rte_head`, `rte_rounds` and `mnli_lr`),
FedAvg-LoRA with server momentum under partial participation, and last the extra seeds of MNLI's Table 1. If time or
compute units run out during `mnli_table1`, stop there, since every finished run is saved. `mnli_partial` (about 20
hours) is left out. The draft's runs (the check, the benchmark, the toy model, tuning and seed 0 of Table 1 for RTE,
MRPC and MNLI, and the rank-1 simulation) are done.
""")
RUN_OLD = "RUN = ['rte_table1', 'mrpc_table1']\n"
RUN_NEW = 'RUN = [' + ', '.join(map(repr, RUN)) + ']\n'


def as_comments(text):
    """Text cell lines as they stand in rolora_colab.py: '# ' before each line, '#' alone on an empty one."""
    return ''.join(f'# {ln}\n' if ln else '#\n' for ln in text.rstrip('\n').split('\n'))


def only(found, what):
    if len(found) != 1:
        raise AssertionError(f'{len(found)} sections {what}, not one')
    return found[0]


def move_later(src):
    """src with the experiment sections of LATER moved, in that order, to just before the rank-1 section. A section
    is a text cell with its code cell: from one '# %% [markdown]' line to the next."""
    lines = src.split('\n')
    starts = [i for i, ln in enumerate(lines) if ln.startswith(mk.TEXT_MARK)]
    sections = [lines[a:b] for a, b in zip(starts, starts[1:] + [len(lines)])]
    moved = [only([s for s in sections if f"train_runs('{entry}'" in '\n'.join(s)], f'that train {entry!r}')
             for entry in LATER]
    rest = [s for s in sections if all(s is not m for m in moved)]
    target = only([s for s in rest if any(ln.startswith('# `rank1`:') for ln in s)], 'that explain `rank1`')
    at = next(i for i, s in enumerate(rest) if s is target)
    return '\n'.join(lines[:starts[0]] + [ln for s in rest[:at] + moved + rest[at:] for ln in s])


def final_source(src):
    """rolora_colab.py with the final notebook's texts and RUN (each old text must occur exactly once), the sections of
    LATER moved and the '### n.' titles numbered again in their new order."""
    for old, new in ((as_comments(INTRO_OLD), as_comments(INTRO_NEW)), (HOW_OLD, HOW_NEW),
                     (as_comments(PRESET_OLD), as_comments(PRESET_NEW)), (RUN_OLD, RUN_NEW)):
        if src.count(old) != 1:
            raise AssertionError(f'{SOURCE} holds this text {src.count(old)} times, not once:\n{old}')
        src = src.replace(old, new)
    count = iter(range(1, 1000))
    return re.sub(r'^# ### \d+\. ', lambda m: f'# ### {next(count)}. ', move_later(src), flags=re.M)


def main():
    with open(os.path.join(HERE, SOURCE)) as f:
        src = final_source(f.read())
    if not set(RUN) <= set(mk.RUN_ENTRIES):
        raise AssertionError('RUN may only hold known entries')
    cells = mk.cells_of(src)
    mk.check(src, cells)
    codes = [c for kind, c, _ in cells if kind == 'code']
    mk.check_names(NOTEBOOK, codes)
    for entry in mk.RUN_ENTRIES:
        if not any(f"'{entry}'" in code for code in codes[1:]):
            raise AssertionError(f'no cell runs {entry!r}')
        if f'`{entry}`' not in cells[0][1]:
            raise AssertionError(f'the first text cell does not explain {entry!r}')
    if RUN_NEW.strip() not in codes[0]:
        raise AssertionError('the settings cell does not hold the new RUN')
    where = [next((i for i, code in enumerate(codes) if f"train_runs('{entry}'" in code), None) for entry in RUN]
    if None in where or where != sorted(where):
        raise AssertionError(f'RUN must list entries that a cell trains, in the order the cells run (cells {where})')
    defined = [n.name for c in codes for n in ast.parse(c).body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if len(defined) > MAX_DEFINITIONS:
        raise AssertionError(f'{len(defined)} functions and classes, more than {MAX_DEFINITIONS}')
    nb_cells = []
    for i, (kind, text, _) in enumerate(cells, 1):
        cell = dict(cell_type=kind, metadata=dict(id=f'{"text" if kind == "markdown" else "code"}{(i + 1) // 2:02d}'),
                    source=mk.source_lines(text))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    nb = dict(
        nbformat=4, nbformat_minor=0,
        metadata=dict(accelerator='GPU', colab=dict(name=NOTEBOOK, provenance=[], gpuType='T4'),
                      kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')),
        cells=nb_cells)
    out = os.path.join(HERE, NOTEBOOK)
    mk.write_notebook(nb, out)
    titles = [text.split('\n')[0] for kind, text, _ in cells if kind == 'markdown']
    print(f'wrote {out} ({os.path.getsize(out) // 1024} KB): {len(codes)} code cells, each after a text cell; all '
          f'checks passed')
    print(f'functions and classes ({len(defined)}): {", ".join(defined)}')
    print(RUN_NEW.strip(), f'(code cells {", ".join(str(i + 1) for i in where)})')
    print('text cells: ' + ' | '.join(titles))


if __name__ == '__main__':
    main()
