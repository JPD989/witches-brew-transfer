"""Progress of scratch.py: percentage done, estimated end, what is running.    python3 progress_scratch.py [out_scratch]"""
import json
import statistics as st
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'out_scratch'
TOTAL = 3 + 192 * 3                      # 3 clean runs, 192 poison sets x 3 victims (the same-init ones first)
done = list(OUT.glob('clean_s*.json')) + list(OUT.glob('s*/t*/victim_*.json'))
same = sum(f.stem.endswith(f'_s{f.parent.parent.name[1:]}') for f in OUT.glob('s*/t*/victim_*.json'))
mean = st.mean(json.loads(f.read_text())['seconds'] for f in done) + 15 if done else 150   # + loading time
busy = [f"{c.name} ({next(c.iterdir()).name})" for c in sorted((OUT / 'claims').glob('*'))
        if any(c.iterdir()) and not (c / 'done').exists()] if (OUT / 'claims').exists() else []
machines = max(1, len(busy))
left = (TOTAL - len(done)) * mean / machines
print(f"{100 * len(done) / TOTAL:.0f}% done ({len(done)}/{TOTAL}: same-init victims {same}/192); estimated end "
      f"{time.strftime('%H:%M', time.localtime(time.time() + left))} ({left / 3600:.1f} h left with {machines} machines)")
print('running or failed: ' + ('; '.join(busy) if busy else 'nothing'))
