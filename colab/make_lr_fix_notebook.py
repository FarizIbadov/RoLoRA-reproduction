#!/usr/bin/env python3
"""Builds the separate Colab notebook RoLoRA_lr_fix.ipynb from rolora_lr_fix.py, with the same cell rules and checks
as make_notebook.py: a text cell before every code cell, no comments or docstrings in the code, the same syntax tree as
the script, no functions or classes in the '# %% run' cells, every name defined before a cell reads it, every RUN entry
explained in the first text cell and run by a cell, and at most six functions and classes. RoLoRA_colab.ipynb and
rolora_colab.py are not touched. Run it after every change to rolora_lr_fix.py."""
import ast
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_notebook as mk  # noqa: E402

SOURCE, NOTEBOOK = 'rolora_lr_fix.py', 'RoLoRA_lr_fix.ipynb'
RUN_ENTRIES = ('mrpc_fix', 'rte_lr_check')
MAX_DEFINITIONS = 6


def main():
    with open(os.path.join(HERE, SOURCE)) as f:
        src = f.read()
    cells = mk.cells_of(src)
    mk.check(src, cells)
    codes = [c for kind, c, _ in cells if kind == 'code']
    mk.check_names(NOTEBOOK, codes)
    for entry in RUN_ENTRIES:
        if not any(f"'{entry}'" in code for code in codes[1:]):
            raise AssertionError(f'no cell runs {entry!r}')
        if f'`{entry}`' not in cells[0][1]:
            raise AssertionError(f'the first text cell does not explain {entry!r}')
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
    sizes = ', '.join(str(c.count('\n') + 1) + ('*' if r else '') for kind, c, r in cells if kind == 'code')
    print(f'wrote {out} ({os.path.getsize(out) // 1024} KB): {len(codes)} code cells ({sizes} lines; * = top-level '
          f'code that does the work), each after a text cell; all checks passed')
    print(f'functions and classes ({len(defined)}): {", ".join(defined)}')
    print('text cells: ' + ' | '.join(text.split('\n')[0] for kind, text, _ in cells if kind == 'markdown'))


if __name__ == '__main__':
    main()
