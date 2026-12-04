"""Percentage of the work done (weighted by the measured duration of each kind of unit), estimated end, and what
each machine is doing.    python3 progress.py [out directory]"""
import json
import statistics as st
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'out'
N_S, N_T, N_D = 3, 8, 8                    # 4 directions x (cosine, inner-product) loss
MACHINES = max(1, sum(time.time() - f.stat().st_mtime < 1800 for f in OUT.glob('logs/*.log')))  # active workers
KINDS = {  # kind: (number of units, result files, default seconds)
    'train': (N_S, 's*/surrogate.json', 600), 'lanczos': (N_S, 's*/lanczos.json', 300),
    'dirs': (N_S * N_T, 's*/t*/directions.json', 900), 'brew': (N_S * N_T * N_D, 's*/t*/poison_*.json', 150)}


def seconds(path):
    r = json.loads(path.read_text())
    return r['seconds'] if 'seconds' in r else sum(v['seconds'] for v in r.values() if isinstance(v, dict))


total = left = 0
for kind, (n, pattern, default) in KINDS.items():
    files = list(OUT.glob(pattern))
    mean = st.mean(seconds(f) for f in files) if files else default
    total += n * mean
    left += (n - len(files)) * mean
busy = [f"{c.name} ({next(c.iterdir()).name})" for c in sorted((OUT / 'claims').glob('*')) if any(c.iterdir()) and not (c / 'done').exists()] \
    if (OUT / 'claims').exists() else []
print(f"{100 * (1 - left / total):.0f}% done; estimated end {time.strftime('%H:%M', time.localtime(time.time() + left / MACHINES))} "
      f"({left / MACHINES / 3600:.1f} h left with {MACHINES} machines)")
print('running or failed: ' + ('; '.join(busy) if busy else 'nothing'))
