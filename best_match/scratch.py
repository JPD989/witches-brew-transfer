"""Victims trained from scratch on the poison sets of cross.py (plain t versus (M + delta I)^-1 t).

Victim j is surrogate j's own training run, with the poisons of one poison set added: same initialization (seed of
surrogate j), same batch order and augmentation (the random state surrogate j trained with), same recipe (40 epochs).
    clean j    victim j's run without poisons: does it reproduce surrogate j?   out_scratch/clean_s<j>.json
    victim     poison set d brewed on surrogate s for a target, victim j        out_scratch/s<s>/t<key>/victim_<d>_s<j>.json
j = s: the victim has the initialization and batch order of the surrogate the poisons were brewed on (the clean runs
show that, through the GPU's non-determinism, it still ends at another minimum); j != s: another initialization.
All j = s victims run before the j != s ones.
The poison sets are read from out/ (cross.py's results) and are not changed.

    python -B scratch.py --stop <unix time>
    python -B scratch.py --smoke                # 3 units, one batch each, out_scratch_smoke/
"""
import argparse
import json
import os
import random
import shutil
import socket
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import forest

SUR_SEEDS = [3259618859, 3259618860, 3259618861]     # as in cross.py
TARGETS = [str(2000000100 + i) for i in range(8)]
POISONS = ['t', 'd1.1', 'd3', 'd10', 'ip_t', 'ip_d1.1', 'ip_d3', 'ip_d10']

ap = argparse.ArgumentParser()
ap.add_argument('--stop', type=float, default=float('inf'), help='unix time; no unit starts after stop - 10 min')
ap.add_argument('--smoke', action='store_true')
cli = ap.parse_args()
HERE = Path(__file__).resolve().parent
SRC = HERE / 'out'
OUT = HERE / ('out_scratch_smoke' if cli.smoke else 'out_scratch')
CLAIMS = OUT / 'claims'
CLAIMS.mkdir(parents=True, exist_ok=True)
HOST = socket.gethostname().split('.')[0]
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert cli.smoke or DEV.type == 'cuda', 'the experiment runs on a GPU (only --smoke may run on the CPU)'
SETUP = dict(device=DEV, dtype=torch.float32)
args = forest.options().parse_args([                  # the arguments cross.py trained the surrogates with
    '--net', 'ResNet18-16', '--dataset', 'CIFAR10', '--epochs', '40', '--eps', '16', '--budget', '0.01',
    '--attackiter', '250', '--restarts', '1', '--pbatch', '128', '--vruns', '1', '--poisonkey', TARGETS[0],
    '--data_path', str(HERE / 'data')] + (['--dryrun'] if cli.smoke else []))
S = range(len(SUR_SEEDS))


def log(*a):
    print(time.strftime('%H:%M:%S'), HOST, *a, flush=True)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{HOST}.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def last(stats):
    return {k: v[-1] for k, v in stats.items() if v}


# ---------------------------------------------------------------- units
def units():
    if cli.smoke:
        return [('clean', 0), ('victim', 0, TARGETS[0], 't', 0), ('victim', 0, TARGETS[0], 'ip_d1.1', 1)]
    out = [('clean', j) for j in S]
    for same in (True, False):
        for key in TARGETS:
            out += [('victim', s, key, d, j) for s in S for d in POISONS for j in S if (j == s) == same]
    return out


def output(u):
    if u[0] == 'clean':
        return OUT / f'clean_s{u[1]}.json'
    return OUT / f's{u[1]}' / f't{u[2]}' / f'victim_{u[3]}_s{u[4]}.json'


def claim(u):
    """As in cross.py: the machine that creates the claim directory runs the unit (mkdir is atomic on NFS)."""
    c = CLAIMS / '_'.join(map(str, u))
    if c.exists() and not (c / 'done').exists() and time.time() - c.stat().st_mtime > 2 * 3600:   # died 2 h ago
        shutil.rmtree(c, ignore_errors=True)
    try:
        c.mkdir()
    except FileExistsError:
        return False
    (c / HOST).write_text(f'{os.getpid()} {time.strftime("%H:%M:%S")}')
    return True


# ---------------------------------------------------------------- data and random state
REF = forest.Victim(args, setup=SETUP)               # only for the training settings (batch size, augmentations)
_kettle = {}


def kettle(key):
    if key not in _kettle:
        _kettle.clear()
        args.poisonkey = key
        _kettle[key] = forest.Kettle(args, REF.defs.batch_size, REF.defs.augmentations, setup=SETUP)
    return _kettle[key]


def rng_state():
    return (torch.get_rng_state(), torch.cuda.get_rng_state_all() if DEV.type == 'cuda' else None,
            np.random.get_state(), random.getstate())


def set_rng_state(st):
    torch.set_rng_state(st[0])
    if st[1] is not None:
        torch.cuda.set_rng_state_all(st[1])
    np.random.set_state(st[2])
    random.setstate(st[3])


# cross.py trained each surrogate right after building this kettle, which reseeds everything with the poison key
# 2000000100 (forest's Kettle): this state is where every surrogate's batch order and augmentation started.
kettle(TARGETS[0])
STATE0 = rng_state()


def run(j, k, delta):
    """Surrogate j's training run on the training set of kettle k, with the perturbations delta (None: clean)."""
    args.modelkey = SUR_SEEDS[j]
    v = forest.Victim(args, setup=SETUP)             # the initialization of surrogate j
    args.modelkey = None
    set_rng_state(STATE0)                            # the batch order and augmentation of surrogate j
    t0 = time.time()
    stats = v._iterate(k, delta)                     # what forest's train() and retrain() run
    return v, stats, time.time() - t0


def dist_to_surrogate(v, j):
    """|theta - theta_j| / |theta_j| over the weights, theta_j = surrogate j."""
    sd = torch.load(SRC / f's{j}' / 'surrogate.pt', map_location=DEV)
    a = torch.cat([p.detach().reshape(-1) for p in v.model.parameters()])
    b = torch.cat([sd[n].reshape(-1) for n, _ in v.model.named_parameters()])
    return ((a - b).norm() / b.norm()).item()


def target_batch(k):
    return (torch.stack([d[0] for d in k.targetset]).to(DEV),
            torch.tensor(k.poison_setup['intended_class'], device=DEV))


# ---------------------------------------------------------------- the two kinds of unit
def clean(j):
    v, stats, seconds = run(j, kettle(TARGETS[0]), None)
    v.model.eval()
    targets = {}
    with torch.no_grad():
        for key in TARGETS:
            x, y = target_batch(kettle(key))
            o = v.model(x)
            targets[key] = dict(adv_loss=F.cross_entropy(o, y).item(), predicted=o.argmax(1).tolist(),
                                intended=y.tolist())
    save_json(dict(victim=j, seed=SUR_SEEDS[j], seconds=seconds, host=HOST, dist_to_surrogate=dist_to_surrogate(v, j),
                   targets=targets, **last(stats), history=dict(stats)), output(('clean', j)))


def victim(s, key, d, j):
    k = kettle(key)
    delta = torch.load(SRC / f's{s}' / f't{key}' / f'poison_{d}.pt')
    v, stats, seconds = run(j, k, delta)
    save_json(dict(brewed_on=s, victim=j, same_init=s == j, target=key, poisons=d, seconds=seconds, host=HOST,
                   dist_to_surrogate=dist_to_surrogate(v, j), **last(stats), history=dict(stats)),
              output(('victim', s, key, d, j)))


RUN = dict(clean=clean, victim=victim)

# ---------------------------------------------------------------- the worker loop (as in cross.py)
for c in CLAIMS.iterdir():                              # unfinished claims left by an earlier run of this machine
    if (c / HOST).exists() and not (c / 'done').exists():
        shutil.rmtree(c, ignore_errors=True)
log('worker started; stop at', time.strftime('%H:%M', time.localtime(cli.stop)) if cli.stop < float('inf') else '-')
while True:
    pending = [u for u in units() if not output(u).exists()]
    if not pending:
        log('all units done')
        break
    if time.time() > cli.stop - 600:
        log('stop time reached')
        break
    u = next((u for u in pending if claim(u)), None)
    if u is None:
        time.sleep(30)
        continue
    name = '_'.join(map(str, u))
    log('start', name)
    t0 = time.time()
    try:
        RUN[u[0]](*u[1:])
        log('done', name, f'{time.time() - t0:.0f} s')
        (CLAIMS / name / 'done').write_text(time.strftime('%H:%M:%S'))
    except Exception:                                   # keep the claim, so that no machine repeats a failing unit
        log('FAILED', name)
        traceback.print_exc()
