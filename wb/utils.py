"""Small helpers: seeding, device, logging, json files, timing, statistics."""

import datetime
import json
import os
import random
import socket
import sys
import time

import numpy as np
import torch


def set_random_seed(seed):
    """Seed every random generator exactly like the official code (forest/utils.py).

    The offsets (+1, +4, +6, ...) look strange, but we keep them on purpose: the poison setup
    (target, classes, poison ids) is drawn with numpy right after this call, so using the same
    offsets is what makes `--poisonkey 2000000000` give the same case as in the paper.
    """
    seed = int(seed)
    torch.manual_seed(seed + 1)
    torch.cuda.manual_seed(seed + 2)
    torch.cuda.manual_seed_all(seed + 3)
    np.random.seed(seed + 4)
    torch.cuda.manual_seed_all(seed + 5)
    random.seed(seed + 6)


def get_device(force_cpu=False):
    """Return the GPU if there is one (and print what we are running on)."""
    if torch.cuda.is_available() and not force_cpu:
        device = torch.device('cuda:0')
        torch.backends.cudnn.benchmark = True      # same as the official code (consts.BENCHMARK)
    else:
        device = torch.device('cpu')
    return device


def describe_system(device):
    """One line describing the machine, useful in logs."""
    text = f'host={socket.gethostname()} | torch={torch.__version__} | device={device}'
    if device.type == 'cuda':
        text += f' ({torch.cuda.get_device_name(device)})'
    return text


class Logger:
    """Print to the terminal and to a log file at the same time."""

    def __init__(self, path=None):
        self.file = None
        if path is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.file = open(path, 'a', buffering=1)

    def __call__(self, *messages):
        text = ' '.join(str(m) for m in messages)
        stamp = datetime.datetime.now().strftime('%H:%M:%S')
        line = f'[{stamp}] {text}'
        print(line)
        sys.stdout.flush()
        if self.file is not None:
            self.file.write(line + '\n')

    def close(self):
        if self.file is not None:
            self.file.close()


class Timer:
    """Context manager measuring wall-clock time in seconds."""

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.seconds = time.time() - self.start


def format_seconds(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp_path = path + '.tmp'
    with open(tmp_path, 'w') as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp_path, path)       # atomic: a crash never leaves a half-written file


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(obj):
    """Make numpy / torch scalars json-serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.tolist()
    raise TypeError(f'Cannot serialise {type(obj)}')


def mean_and_standard_error(values):
    """Mean and standard error of the mean (sample std with ddof=1, divided by sqrt(n))."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float('nan'), float('nan')
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))
