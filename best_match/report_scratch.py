"""Tables of scratch.py (victims trained from scratch) and results_scratch.csv, one row per victim.

    python3 report_scratch.py [out_scratch directory]

D = L(damped) - L(t of the same loss): the target's adversarial loss after training, same target, same victim j,
poisons brewed on the same surrogate s. Negative D = the damped direction wins. Same init: j = s; other init: j != s.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'out_scratch'
SRC = OUT.parent / 'out'
DAMPED = ['d1.1', 'd3', 'd10']
LOSSES = {'': "cosine loss (Witches' Brew)", 'ip_': 'inner-product loss'}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def summary(xs):
    m = st.mean(xs)
    h = T975[len(xs) - 1] * st.stdev(xs) / len(xs) ** .5
    return f"{m:+.3f} [{m - h:+.3f}, {m + h:+.3f}], median {st.median(xs):+.3f}, D < 0 on {sum(x < 0 for x in xs)}/{len(xs)} targets"


clean = {int(f.stem[-1]): json.loads(f.read_text()) for f in OUT.glob('clean_s*.json')}
print('clean runs: victim j | valid acc (surrogate j) | train loss after epoch 1 (surrogate j) | weight distance to '
      'surrogate j | targets predicted as the adversarial class')
for j, c in sorted(clean.items()):
    s = json.loads((SRC / f's{j}' / 'surrogate.json').read_text())
    hits = sum(v['predicted'] == v['intended'] for v in c['targets'].values())
    print(f"{j} | {c['valid_accs']:.4f} ({s['valid_accs']:.4f}) | {c['history']['train_losses'][0]:.4f} "
          f"({s['history']['train_losses'][0]:.4f}) | {c['dist_to_surrogate']:.3f} | {hits}/8")

V = {}
for f in OUT.glob('s[0-9]*/t*/victim_*.json'):
    r = json.loads(f.read_text())
    V[(r['brewed_on'], r['victim'], r['target'], r['poisons'])] = r
rows = []
for (s, j, key, d), r in sorted(V.items()):
    pre = 'ip_' if d.startswith('ip_') else ''
    base, wb = V[(s, j, key, pre + 't')], V[(s, j, key, 't')]
    rows.append(dict(brewed_on=s, victim=j, same_init=s == j, target=key, loss='ip' if pre else 'cos',
                     direction=d[len(pre):], adv_loss=r['target_losses'], success=r['target_accs'] > 0.5,
                     valid_acc=r['valid_accs'], dist_to_surrogate=r['dist_to_surrogate'],
                     clean_adv_loss=clean[j]['targets'][key]['adv_loss'],
                     D_vs_t_same_loss=r['target_losses'] - base['target_losses'],
                     D_vs_witches_brew_t=r['target_losses'] - wb['target_losses']))
with open(OUT.parent / 'results_scratch.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"\n{len(rows)} victims. clean networks: adversarial loss of the targets, mean over the 8 targets and 3 clean runs "
      f"{st.mean(v['adv_loss'] for c in clean.values() for v in c['targets'].values()):.2f}")
print('\npoison set | same init: mean loss, successes of 24 | other init: mean loss, successes of 48 | valid acc | '
      'weight distance to surrogate j')
for pre in LOSSES:
    for d in ['t', *DAMPED]:
        rs = [r for r in rows if r['loss'] == ('ip' if pre else 'cos') and r['direction'] == d]
        a, b = [r for r in rs if r['same_init']], [r for r in rs if not r['same_init']]
        print(f"{pre}{d} | {st.mean(r['adv_loss'] for r in a):.2f}, {sum(r['success'] for r in a)} | "
              f"{st.mean(r['adv_loss'] for r in b):.2f}, {sum(r['success'] for r in b)} | "
              f"{min(r['valid_acc'] for r in rs):.3f}-{max(r['valid_acc'] for r in rs):.3f} | "
              f"{min(r['dist_to_surrogate'] for r in rs):.3f}-{max(r['dist_to_surrogate'] for r in rs):.3f}")

for pre, name in LOSSES.items():
    loss = 'ip' if pre else 'cos'
    print(f"\n==== {name}\n\nadversarial loss after training: mean over targets, successes; rows = brewed on, "
          f"columns = victim")
    for d in ['t', *DAMPED]:
        print(f"\n{pre}{d}")
        for s in range(3):
            print(f"s{s} | " + ' | '.join(
                (lambda rs: f"{st.mean(r['adv_loss'] for r in rs):.3f} {sum(r['success'] for r in rs)}S")(
                    [r for r in rows if (r['loss'], r['direction'], r['brewed_on'], r['victim']) == (loss, d, s, j)])
                for j in range(3)))
    for col, ref in [('D_vs_t_same_loss', f'{pre}t')] + ([('D_vs_witches_brew_t', "Witches' Brew t")] if pre else []):
        print(f"\nD = L({pre}damped) - L({ref}), same target and same victim")
        for d in DAMPED:
            D = [r for r in rows if r['loss'] == loss and r['direction'] == d]
            print(f"\n{pre}{d}: mean D over targets, rows = brewed on, columns = victim")
            for s in range(3):
                print(f"s{s} | " + ' | '.join(f"{st.mean(r[col] for r in D if (r['brewed_on'], r['victim']) == (s, j)):+.3f}"
                                             for j in range(3)))
            for case, same in (('same init', True), ('other init', False)):
                per_target = {}
                for r in D:
                    if r['same_init'] == same:
                        per_target.setdefault(r['target'], []).append(r[col])
                print(f"  {case}: per target, mean over the (brewed on, victim) pairs; over targets: "
                      + summary([st.mean(v) for v in per_target.values()]))
print(f"\none row per victim: {(OUT.parent / 'results_scratch.csv').name}, next to the out_scratch directory")
