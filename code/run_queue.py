#!/usr/bin/env python3
"""Run experiment commands one after another (one job on the GPU at a time) within a time limit.

Each line of the queue file is a command for a script in this folder that accepts --out and
--time-budget. Runs whose --out file already exists are skipped; a run that pauses (exit code 3)
resumes from its checkpoint the next time the queue is started. Lines starting with # are ignored.

Usage:
  python run_queue.py ../queues/toy_fig2.txt --minutes 9      # run for at most 9 minutes
  python run_queue.py ../queues/toy_fig2.txt --status         # show what is done
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def read_queue(path):
    with open(path) as f:
        lines = [ln.strip() for ln in f]
    return [ln for ln in lines if ln and not ln.startswith('#')]


def out_path(args):
    return os.path.normpath(os.path.join(HERE, args[args.index('--out') + 1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('queue')
    p.add_argument('--minutes', type=float, default=9.0)
    p.add_argument('--status', action='store_true')
    a = p.parse_args()
    cmds = [shlex.split(c) for c in read_queue(a.queue)]
    done = [os.path.exists(out_path(c)) for c in cmds]
    if a.status:
        for c, d in zip(cmds, done):
            print('done ' if d else 'todo ', ' '.join(c))
        print(f'{sum(done)}/{len(cmds)} finished')
        return
    deadline = time.time() + 60 * a.minutes
    for cmd, finished in zip(cmds, done):
        if finished:
            continue
        remaining = deadline - time.time()
        if remaining < 45:
            break
        out = out_path(cmd)
        log_dir = os.path.join(os.path.dirname(out), 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log = os.path.join(log_dir, os.path.basename(out).replace('.json', '.log'))
        print('running', ' '.join(cmd), flush=True)
        with open(log, 'a') as fh:
            rc = subprocess.call([sys.executable] + cmd + ['--time-budget', str(int(remaining - 25))],
                                 cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
        with open(log) as fh:
            tail = fh.read().strip().splitlines()[-1:]
        print(f'  exit {rc}: {tail[0] if tail else ""}', flush=True)
        if rc == 3:  # paused because the time limit was reached
            break
    left = sum(not os.path.exists(out_path(c)) for c in cmds)
    print(f'{len(cmds) - left}/{len(cmds)} finished, {left} left')


if __name__ == '__main__':
    main()
