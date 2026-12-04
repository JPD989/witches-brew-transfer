"""Shared pieces of scripts/make_report_figures.py and scripts/penalty_table.py: reading the finished cases of an
experiment from results/ (JSON files only) and the plotting defaults.

Files read, for an experiment EXP and a case KEY (results/EXP/case_KEY/):
    summary.json            written when every victim of the case is finished
    brew_info.json          the brewing record (absent for victim-only experiments that reuse another's poisons)
    victims/victim_<i>.json one file per victim
"""
import glob
import json
import math
import os
import re
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RES = 'results'
# The ten target cases of Table 4 of the paper (poison keys), in the order used everywhere.
KEYS = [2000000000, 2100000000, 2110000000, 2111000000, 2111100000, 2111110000, 2111111000, 2111111100,
        2111111110, 2111111111]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def load(path):
    with open(path) as f:
        return json.load(f)


def mean_se(xs):
    """Mean and standard error (ddof = 1) of a list of numbers."""
    xs = list(xs)
    return st.mean(xs), (st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def case_dir(exp, key):
    return os.path.join(RES, exp, f'case_{key}')


def victims(exp, key):
    """Victim records of one case, sorted by victim index."""
    paths = glob.glob(os.path.join(case_dir(exp, key), 'victims', 'victim_*.json'))
    return [load(p) for p in sorted(paths, key=lambda p: int(re.findall(r'(\d+)\.json$', p)[0]))]


def load_exp(exp):
    """{key: case} for the FINISHED cases of `exp` (summary.json present), in the order of KEYS.

    case = dict(key, succ = 100 * poison success read from summary.json, summary, victims = list of victim records).
    """
    out = {}
    for k in KEYS:
        p = os.path.join(case_dir(exp, k), 'summary.json')
        if os.path.exists(p):
            s = load(p)
            out[k] = dict(key=k, succ=100 * s['poison_success'], summary=s, victims=victims(exp, k))
    return out
