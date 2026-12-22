"""Runs the authors' released program with its own configuration: QNLI, 50 clients, RoLoRA, RoBERTa-Large.

Needs the authors' code (the supplementary file on OpenReview), its QNLI file (sst2/qnli.json) and the packages listed
in README.md, on one GPU with at least 12 GB.

    python run_qnli.py CODE_FOLDER WORK_FOLDER released     the program as released
    python run_qnli.py CODE_FOLDER WORK_FOLDER parallel     with its option share_local_model turned off
    python run_qnli.py CODE_FOLDER WORK_FOLDER table        prints the accuracy after every evaluation of both

Nothing in the training, the messages or the averaging is changed. Three things around them are:

* the counter of floating-point operations (eval.count_flops) is off. It keeps a reference to every batch, so the
  memory grows with each client until the GPU is full,
* the unused GPU memory is freed after every client,
* in the parallel mode every client gets its own LoRA matrices, but the frozen RoBERTa weights exist only once.
  Otherwise 50 copies of the model would not fit in memory.
"""
import copy
import gc
import os
import re
import runpy
import sys

CODE, WORK, MODE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
assert MODE in ('released', 'parallel', 'table')


def table():
    """Test and validation accuracy, averaged over the clients by the number of their examples."""
    for mode in ('released', 'parallel'):
        path, found = os.path.join(WORK, mode, 'log.txt'), {}
        if not os.path.exists(path):
            continue
        with open(path, errors='ignore') as f:
            for line in f:
                if "'Client #" in line and "'test_acc'" in line:
                    value = {k: float(v) for k, v in re.findall(r"'(\w+)': ([\d.]+)", line)}
                    found.setdefault(int(value['Round']) + 1, {})[re.search(r'#(\d+)', line)[1]] = value
        for rnd, clients in sorted(found.items()):
            mean = [100 * sum(c[f'{s}_acc'] * c[f'{s}_total'] for c in clients.values()) /
                    sum(c[f'{s}_total'] for c in clients.values()) for s in ('test', 'val')]
            print(f'{mode:9s} round {rnd:3d}  {len(clients)} clients  test {mean[0]:.2f}  validation {mean[1]:.2f}')


if MODE == 'table':
    table()
    sys.exit()

import torch  # noqa: E402

folder = os.path.join(WORK, MODE)
os.makedirs(folder, exist_ok=True)
if not os.path.exists(os.path.join(folder, 'sst2')):
    os.symlink(os.path.join(CODE, 'sst2'), os.path.join(folder, 'sst2'))
os.chdir(folder)
log = os.open('log.txt', os.O_WRONLY | os.O_CREAT | os.O_APPEND)      # everything the program prints goes there
os.dup2(log, 1)
os.dup2(log, 2)

sys.path.insert(0, CODE)
sys.dont_write_bytecode = True
from federatedscope.core.workers.client import Client  # noqa: E402

train = Client.callback_funcs_for_model_para


def one_client(self, message):
    out = train(self, message)
    gc.collect()
    torch.cuda.empty_cache()
    return out


Client.callback_funcs_for_model_para = one_client

if MODE == 'parallel':
    import federatedscope.core.fed_runner as runner  # noqa: E402
    from federatedscope.llm.trainer.trainer import LLMTrainer  # noqa: E402

    make, first = runner.get_model, []

    def get_model(*args, **kwargs):
        if not first:
            first.append(make(*args, **kwargs))
        return copy.deepcopy(first[0], {id(p): p for p in first[0].parameters() if not p.requires_grad})

    runner.get_model = get_model
    LLMTrainer.discharge_model = lambda self: None      # keeps the shared weights on the GPU

sys.argv = ['main.py', '--cfg', os.path.join(CODE, 'federatedscope', 'llm', 'baseline', 'test_glue.yaml'),
            'eval.count_flops', 'False'] + (['federate.share_local_model', 'False'] if MODE == 'parallel' else [])
runpy.run_path(os.path.join(CODE, 'federatedscope', 'main.py'), run_name='__main__')
