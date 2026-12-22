#!/usr/bin/env python3
"""Builds the Colab notebook RoLoRA_colab.ipynb from rolora_colab.py. The script is split into cells at its '# %%'
lines (the percent format that VS Code and Jupytext use): a '# %% [markdown]' section becomes a text cell with a short
title and description, and every other section a code cell without comments or docstrings. Cells marked '# %% run' do
the work as plain top-level code (setup, downloads, the toy runs, the check, the benchmark, each experiment, the
results); the few other code cells define the pieces that run many times (the LoRA layer, the privacy accountant,
loading a task, the model's outputs for a batch, the federated training). Where a removed comment separated two steps
of the code, a blank line keeps them apart.

Nothing else in the code changes: the build stops if the code cells' syntax tree differs from the script's
(docstrings aside), if a run cell defines a function or class, if any cell uses __name__, if an entry of RUN has no
cell that runs it, or if a cell reads a name that no earlier cell defines. Run it after every change to
rolora_colab.py."""
import ast
import builtins
import io
import json
import os
import re
import symtable
import tokenize

try:
    import black
except ImportError:
    raise SystemExit('The notebooks are formatted with black. Install it (pip install black) or run '
                     'this script with: uv run --no-project --with black python colab/make_notebook.py')

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = '# %%'
TEXT_MARK = '# %% [markdown]'
RUN_MARK = '# %% run'
STRING_START = {getattr(tokenize, n) for n in ('FSTRING_START', 'TSTRING_START') if hasattr(tokenize, n)}
STRING_END = {getattr(tokenize, n) for n in ('FSTRING_END', 'TSTRING_END') if hasattr(tokenize, n)}
NOT_CODE = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
CONTINUES = re.compile(r'(else|elif|except|finally)\b')   # a blank line before these would split a statement


def docstrings(tree):
    """(owner, statement) for every docstring: a string literal as the first statement of a module, class or
    function."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                yield node, first


def without_docstrings(tree):
    """The tree with its docstrings removed; a body left empty gets 'pass', as strip() writes it."""
    for node, doc in list(docstrings(tree)):
        node.body.remove(doc)
        if not node.body:
            node.body.append(ast.Pass())
    return tree


def layout(src):
    """Per 0-based row: the rows inside a multi-line string literal, the bracket depth where each row starts, and
    the rows that end a block header (their last token is ':' outside brackets)."""
    inside, open_rows, depth_at, last = set(), [], {}, {}
    depth = 0
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        depth_at.setdefault(tok.start[0] - 1, depth)
        if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
            inside.update(range(tok.start[0], tok.end[0] - 1))
        elif tok.type in STRING_START:
            open_rows.append(tok.start[0])
        elif tok.type in STRING_END:
            inside.update(range(open_rows.pop(), tok.end[0] - 1))
        elif tok.type == tokenize.OP and tok.string in ('(', '[', '{'):
            depth += 1
        elif tok.type == tokenize.OP and tok.string in (')', ']', '}'):
            depth -= 1
        if tok.type not in NOT_CODE:
            last[tok.end[0] - 1] = (tok.string, depth)
    headers = {r for r, (text, d) in last.items() if text == ':' and d == 0}
    return inside, depth_at, headers


def char_col(line, byte_col):
    return len(line.encode()[:byte_col].decode())


def strip(src):
    """src without comments and docstrings. A run of comment lines between two statements of the same block
    becomes one blank line (unless blank lines are already there); other blank lines are kept, at most two
    between top-level statements and one inside a block. Text inside strings is left as it is."""
    lines = src.split('\n')
    inside, depth_at, headers = layout(src)
    comment_only = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            r = tok.start[0] - 1
            lines[r] = lines[r][:tok.start[1]].rstrip()
            if not lines[r]:
                comment_only.add(r)
    drop = set()
    for node, doc in docstrings(ast.parse(src)):
        a, b = doc.lineno - 1, doc.end_lineno - 1
        start, end = char_col(lines[a], doc.col_offset), char_col(lines[b], doc.end_col_offset)
        if lines[a][:start].strip() or lines[b][end:].strip():
            raise ValueError(f'line {doc.lineno}: a docstring that shares its line with code')
        if len(node.body) == 1:
            lines[a] = lines[a][:start] + 'pass'
            drop.update(range(a + 1, b + 1))
        else:
            drop.update(range(a, b + 1))
            r = b + 1
            while r < len(lines) and r not in inside and (not lines[r].strip() or r in comment_only):
                drop.add(r)
                r += 1
    out, blank, gap, after_header = [], 0, False, False
    for r, text in enumerate(lines):
        if r in drop:
            continue
        if r in comment_only:
            gap = gap or (bool(out) and not after_header and depth_at.get(r, 0) == 0)
            continue
        if r not in inside and not text.strip():
            blank += 1
            continue
        if out and (blank or gap):
            top_level = r not in inside and not text[:1].isspace()
            n = blank or (0 if CONTINUES.match(text.lstrip()) else 1)
            out.extend([''] * min(n, 2 if top_level else 1))
        blank, gap = 0, False
        out.append(text)
        after_header = r in headers
    return '\n'.join(out)


def text_of(section):
    """The text cell of a '# %% [markdown]' section: its comment lines without the leading '# '."""
    body = section[1:]
    if any(ln.strip() and not ln.startswith('#') for ln in body):
        raise ValueError(f'{section[0]!r}: a text section may only hold comment lines')
    text = '\n'.join(ln[2:] if ln.startswith('# ') else ln[1:] for ln in body).strip()
    if not text:
        raise ValueError('an empty text section')
    return text


LINE_LENGTH = 100
COMPOUND = tuple(getattr(ast, n) for n in ('If', 'For', 'AsyncFor', 'While', 'With', 'AsyncWith', 'Try', 'TryStar',
                                          'FunctionDef', 'AsyncFunctionDef', 'ClassDef', 'Match') if hasattr(ast, n))


def pretty(code):
    """A code cell laid out for reading: black wraps it at LINE_LENGTH characters (quotes kept as they are), and a
    blank line goes before and after every block (if, for, while, with, try, def, class) that has statements next to
    it in the same body. Only the layout changes: the build stops if the syntax tree differs."""
    out = black.format_str(code, mode=black.Mode(line_length=LINE_LENGTH, string_normalization=False))
    tree = ast.parse(out)
    blank_before = set()
    for node in ast.walk(tree):
        bodies = [getattr(node, f, None) for f in ('body', 'orelse', 'finalbody')]
        bodies += [h.body for h in getattr(node, 'handlers', [])] + [c.body for c in getattr(node, 'cases', [])]
        for body in bodies:
            if not isinstance(body, list):
                continue
            for a, b in zip(body, body[1:]):
                if isinstance(a, COMPOUND) or isinstance(b, COMPOUND):
                    blank_before.add(min([b.lineno] + [d.lineno for d in getattr(b, 'decorator_list', [])]) - 1)
    rows, spaced = out.split('\n'), []
    for i, row in enumerate(rows):
        if i in blank_before and spaced and spaced[-1].strip():
            spaced.append('')
        spaced.append(row)
    out = '\n'.join(spaced)
    if ast.dump(ast.parse(out)) != ast.dump(ast.parse(code)):
        raise AssertionError('pretty() changed the code, not only its layout')
    return out


def cells_of(src):
    """The script as a list of ('markdown' | 'code', source, runs) cells, where runs is True for a '# %% run' code
    cell; code sections that hold only comments (the file header) are dropped."""
    sections, current = [], []
    for line in src.split('\n'):
        if line.startswith(MARK):
            sections.append(current)
            current = []
        current.append(line)
    sections.append(current)
    cells = []
    for section in sections:
        if section and section[0].startswith(TEXT_MARK):
            cells.append(('markdown', text_of(section), False))
        else:
            code = strip('\n'.join(section) + '\n')
            if code.strip():
                cells.append(('code', pretty(code), bool(section) and section[0].startswith(RUN_MARK)))
    return cells


def check(src, cells):
    code = [c for kind, c, _ in cells if kind == 'code']
    runs = [r for kind, _, r in cells if kind == 'code']
    for i, (cell, run) in enumerate(zip(code, runs), 1):
        tree = ast.parse(cell)
        if any(isinstance(n, ast.Name) and n.id == '__name__' for n in ast.walk(tree)):
            raise AssertionError(f'code cell {i} uses __name__')
        if run and any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree)):
            raise AssertionError(f'code cell {i} does the work, so it should not define functions or classes')
        if any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(cell).readline)):
            raise AssertionError(f'code cell {i} still has a comment')
        if list(docstrings(tree)):
            raise AssertionError(f'code cell {i} still has a docstring')
        lines = cell.split('\n')
        if any(lines[r].lstrip().startswith('#') for r in layout(cell)[0]):
            raise AssertionError(f'code cell {i} has a string line that looks like a comment')
    if [kind for kind, _, _ in cells] != ['markdown', 'code'] * len(code):
        raise AssertionError('every code cell needs one text cell (title and description) before it')
    if ast.dump(ast.parse('\n\n'.join(code))) != ast.dump(without_docstrings(ast.parse(src))):
        raise AssertionError('the code cells are not the same program as rolora_colab.py')


BUILTINS = set(dir(builtins))
INLINE_SCOPES = {'genexpr', 'listcomp', 'setcomp', 'dictcomp'}   # these run where they are written, unlike functions


def names_of(code):
    """(names the cell defines, names it reads while it runs, names its functions read when they are called later),
    from Python's symbol tables; nothing is run."""
    top = symtable.symtable(code, 'cell', 'exec')
    defined = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
    now = {s.get_name() for s in top.get_symbols() if s.is_referenced()}
    later = set()

    def walk(table, immediate):
        for child in table.get_children():
            inline = immediate and (child.get_name() in INLINE_SCOPES or 'class' in str(child.get_type()).lower())
            for s in child.get_symbols():
                if s.is_global() and s.is_referenced():
                    (now if inline else later).add(s.get_name())
                if s.is_declared_global() and s.is_assigned():
                    defined.add(s.get_name())
            walk(child, inline)
    walk(top, True)
    return defined, now, later


RUN_ENTRIES = ('check', 'bench', 'toy', 'rank1', 'rte_tune', 'rte_table1', 'mrpc_tune', 'mrpc_table1', 'mnli_tune',
               'mnli_table1', 'mnli_dirichlet', 'rte_partial', 'mnli_partial', 'dp_try', 'rte_head', 'rte_steps',
               'rte_rounds', 'mnli_lr', 'mnli_authors', 'mnli_authors_lr', 'mnli_authors_fp32', 'block_partial',
               'adamw_chain')


def check_names(name, codes):
    """Every name a code cell reads while it runs comes from an earlier cell (or the cell itself), and every name its
    functions read comes from some cell of the notebook."""
    seen, later = set(), set()
    for i, code in enumerate(codes, 1):
        defined, now, uses = names_of(code)
        missing = now - seen - defined - BUILTINS
        if missing:
            raise AssertionError(f'{name}: code cell {i} reads {", ".join(sorted(missing))} before a cell defines it')
        seen |= defined
        later |= uses
    missing = later - seen - BUILTINS
    if missing:
        raise AssertionError(f'{name}: functions read {", ".join(sorted(missing))}, which no cell defines')


def source_lines(text):
    rows = text.split('\n')
    return [r + '\n' for r in rows[:-1]] + [rows[-1]]


def write_notebook(nb, path):
    with open(path, 'w') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')


def main():
    with open(os.path.join(HERE, 'rolora_colab.py')) as f:
        src = f.read()
    cells = cells_of(src)
    check(src, cells)
    codes = [c for kind, c, _ in cells if kind == 'code']
    check_names('RoLoRA_colab.ipynb', codes)
    for entry in RUN_ENTRIES:
        if not any(f"'{entry}'" in code for code in codes[1:]):
            raise AssertionError(f'no cell runs {entry!r}')
        if f'`{entry}`' not in cells[0][1]:
            raise AssertionError(f'the first text cell does not explain {entry!r}')
    nb_cells = []
    for i, (kind, text, _) in enumerate(cells, 1):
        cell = dict(cell_type=kind, metadata=dict(id=f'{"text" if kind == "markdown" else "code"}{(i + 1) // 2:02d}'),
                    source=source_lines(text))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    nb = dict(
        nbformat=4, nbformat_minor=0,
        metadata=dict(accelerator='GPU', colab=dict(name='RoLoRA_colab.ipynb', provenance=[], gpuType='T4'),
                      kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')),
        cells=nb_cells)
    out = os.path.join(HERE, 'RoLoRA_colab.ipynb')
    write_notebook(nb, out)
    code = [(c, r) for kind, c, r in cells if kind == 'code']
    sizes = ', '.join(str(c.count('\n') + 1) + ('*' if r else '') for c, r in code)
    defined = [n.name for c in codes for n in ast.parse(c).body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    titles = [text.split('\n')[0] for kind, text, _ in cells if kind == 'markdown']
    print(f'wrote {out} ({os.path.getsize(out) // 1024} KB): {len(code)} code cells ({sizes} lines; * = top-level code '
          f'that does the work), each after a text cell; no comments or docstrings in the code; same syntax tree as '
          f'rolora_colab.py apart from its docstrings; every RUN entry has its cell')
    print(f'functions and classes ({len(defined)}): {", ".join(defined)}')
    print('text cells: ' + ' | '.join(titles))


if __name__ == '__main__':
    main()
