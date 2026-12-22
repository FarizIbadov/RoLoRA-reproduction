"""Shows where every client starts its local training in the authors' released code.

Needs the authors' code (the supplementary file on OpenReview) and the packages listed in README.md.

    python check_chain.py CODE_FOLDER WORK_FOLDER released     the program as released
    python check_chain.py CODE_FOLDER WORK_FOLDER parallel     with its option share_local_model turned off
    python check_chain.py CODE_FOLDER WORK_FOLDER fedavg       FedAvg-LoRA: both matrices are trained and sent

It runs the authors' main program on a CPU with a very small RoBERTa (2 layers), 4 clients, 5 rounds and 20 local
steps. The only addition is a short checksum (SHA-1) of all A and of all B matrices when a client starts and when it
ends its local training. The clients form a chain if client 2 starts with the matrix that client 1 ended with.
"""
import hashlib
import json
import os
import runpy
import sys

import torch
from transformers import AutoTokenizer, RobertaConfig, RobertaForSequenceClassification

CODE, WORK, MODE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
assert MODE in ('released', 'parallel', 'fedavg')
os.makedirs(WORK, exist_ok=True)
MODEL, CONFIG = os.path.join(WORK, 'tinyroberta'), os.path.join(WORK, f'{MODE}.yaml')

AutoTokenizer.from_pretrained('roberta-base').save_pretrained(MODEL)
torch.manual_seed(0)
RobertaForSequenceClassification(RobertaConfig(
    vocab_size=50265, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
    max_position_embeddings=514, type_vocab_size=1, pad_token_id=1, bos_token_id=0, eos_token_id=2,
    num_labels=2)).save_pretrained(MODEL)

with open(os.path.join(CODE, 'sst2', 'sst2.json')) as f:
    data = json.load(f)
with open(os.path.join(WORK, 'data.json'), 'w') as f:
    json.dump((data + data)[:103695 + 1048 + 5463], f)      # the program cuts the data at these fixed QNLI sizes

with open(os.path.join(CODE, 'federatedscope', 'llm', 'baseline', 'test_glue.yaml')) as f:
    config = f.read()
for old, new in (('use_gpu: True', 'use_gpu: False'), ('total_round_num: 30', 'total_round_num: 5'),
                 ('client_num: 50', 'client_num: 4'), ('root: sst2/', f'root: {WORK}'),
                 ("type: 'qnli.json@llm'", "type: 'data.json@llm'"),
                 ("type: 'roberta-large@huggingface_llm'", f"type: '{MODEL}@huggingface_llm'"),
                 ('save_to: "roberta-qnli-fed.ckpt"', "save_to: ''"), ('splits: [0.89,0.1,0.01]', 'splits: [0.8,0.1,0.1]'),
                 ('lr: 0.005', 'lr: 0.1')):
    assert config.count(old) == 1, old
    config = config.replace(old, new)
with open(CONFIG, 'w') as f:
    f.write(config + f"\noutdir: '{WORK}/exp_{MODE}'\n")

sys.path.insert(0, CODE)
sys.dont_write_bytecode = True
from federatedscope.llm.trainer.trainer import LLMTrainer  # noqa: E402

train, init, log = LLMTrainer.train, LLMTrainer.__init__, []


def checksum(model, key):
    h = hashlib.sha1()
    for name, p in model.named_parameters():
        if key in name:
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:6]


def logged_train(self, *args, **kwargs):
    model, number = self.ctx.model, self.step_count
    start = checksum(model, 'lora_A'), checksum(model, 'lora_B')
    out = train(self, *args, **kwargs)
    log.append((number, start, (checksum(model, 'lora_A'), checksum(model, 'lora_B')),
                sorted({name.split('.')[-3] for name in out[1]})))
    return out


def fedavg_init(self, *args, **kwargs):
    init(self, *args, **kwargs)
    self.save_mode = False


LLMTrainer.train = logged_train
if MODE == 'fedavg':
    LLMTrainer.__init__ = fedavg_init
sys.argv = ['main.py', '--cfg', CONFIG] + (['federate.share_local_model', 'False'] if MODE == 'parallel' else [])
try:
    runpy.run_path(os.path.join(CODE, 'federatedscope', 'main.py'), run_name='__main__')
finally:
    lines, last = [f'{MODE}: round, client | A and B at the start | A and B at the end | sends'], None
    for number, start, end, sent in log:
        client = 1 if number != last else client + 1
        last = number
        lines.append(f'{number + 1} {client} | {" ".join(start)} | {" ".join(end)} | {" and ".join(sent)}')
    with open(os.path.join(WORK, f'checksums_{MODE}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
