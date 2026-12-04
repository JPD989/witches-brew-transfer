"""Tables from out/ (works on a partial run): the surrogates, the directions and the brews.

    python3 report.py [out directory]

Poison sets: Witches' Brew's cosine loss ('t', 'd1.1', 'd3', 'd10') and forest's scalar_product loss -g_P . v / |v|
('ip_t', 'ip_d1.1', ...). The victims trained on these poison sets are reported by report_scratch.py.
"""
import json
import statistics as st
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'out'
DAMPED = ['d1.1', 'd3', 'd10']
LOSSES = {'': 'cosine loss (Witches\' Brew)', 'ip_': 'inner-product loss'}


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


surs = sorted(int(p.name[1:]) for p in OUT.glob('s[0-9]*'))
print('surrogate | seed | valid acc | lambda_min (residual) | lambda_max (residual)')
for s in surs:
    r, lz = read(OUT / f's{s}' / 'surrogate.json'), read(OUT / f's{s}' / 'lanczos.json')
    print(f"s{s} | " + (f"{r['seed']} | {r['valid_accs']:.3f} | " if r else '- | - | ')
          + (f"{lz['lam_min']:.4g} ({lz['res_min']:.1g}) | {lz['lam_max']:.4g} ({lz['res_max']:.1g})" if lz else '- | -'))

print('\nsurrogate | target | direction | delta | CG steps | converged | true residual | cos with t')
for tdir in sorted(OUT.glob('s[0-9]*/t*')):
    info = read(tdir / 'directions.json') or {}
    for d in DAMPED:
        i = info.get(d)
        if i:
            print(f"{tdir.parent.name} | {tdir.name[1:]} | {d} | {i['delta']:.3g} | {i['iters']} | {i['converged']} | "
                  f"{i['true_residual']:.1e} | {i['cos_with_t']:.3f}")

for pre, name in LOSSES.items():
    print(f"\nbrews, {name}: cos(g_P, own direction) | cos(g_P of the {pre}t poisons, same direction) | |g_P| | "
          f"g_P . own direction relative to the {pre}t poisons (the theory's predicted effect) | brew loss")
    for tdir in sorted(OUT.glob('s[0-9]*/t*')):
        ref = read(tdir / f'poison_{pre}t.json')
        for d in ['t', *DAMPED]:
            b = read(tdir / f'poison_{pre}{d}.json')
            if b:
                print(f"{tdir.parent.name} | {tdir.name[1:]} | {pre}{d} | {b['align'][d]['cos']:.3f} | "
                      + (f"{ref['align'][d]['cos']:.3f} | " if ref else '- | ') + f"{b['gP_norm']:.3g} | "
                      + (f"{b['align'][d]['inner'] / ref['align'][d]['inner']:.2f} | " if ref else '- | ')
                      + f"{b['matching_loss']:.3g}")

print("\nbrews, median over the (surrogate, target) pairs: poison set | pairs | cos(g_P, own direction) | "
      "cos(g_P, t) | |g_P|")
brews = {}
for tdir in sorted(OUT.glob('s[0-9]*/t*')):
    info = read(tdir / 'directions.json') or {}
    for pre in LOSSES:
        for d in ['t', *DAMPED]:
            b = read(tdir / f'poison_{pre}{d}.json')
            if b:
                brews.setdefault(pre + d, {})[tdir] = (b['align'][d]['cos'], b['gP_norm'], b['align']['t']['inner'],
                                                       b['align']['t']['cos'], info.get(d, {}).get('cos_with_t'))
for name, bs in brews.items():
    print(f"{name} | {len(bs)} | {st.median(b[0] for b in bs.values()):.2f} | "
          f"{st.median(b[3] for b in bs.values()):.2f} | {st.median(b[1] for b in bs.values()):.3g}")
both = [tdir for tdir in brews.get('t', {}) if tdir in brews.get('ip_t', {})]
if both:
    print(f"g_P . t of the ip_t poisons relative to the t poisons (Witches' Brew), median over {len(both)} pairs: "
          f"{st.median(brews['ip_t'][tdir][2] / brews['t'][tdir][2] for tdir in both):.1f}")
# what the damped brews matched: cos(g_P, t) against cos(g_P, own direction); the sign of the component of g_P along
# the part of the own direction v that is orthogonal to t is the sign of cos(g_P, v) - cos(v, t) cos(g_P, t)
damped = [b for pre in LOSSES for d in DAMPED for b in brews.get(pre + d, {}).values()]
if damped:
    print(f"damped brews closer to t than to their own direction: {sum(b[3] > b[0] for b in damped)} of {len(damped)}")
    known = [b for b in damped if b[4] is not None]
    print("damped brews with a negative component along the part of their own direction orthogonal to t: "
          f"{sum(b[0] - b[4] * b[3] < 0 for b in known)} of {len(known)}")
triples = [(brews['ip_' + d][tdir][3], brews['ip_t'][tdir][3]) for d in DAMPED
           for tdir in brews.get('ip_' + d, {}) if tdir in brews.get('ip_t', {})]
if triples:
    print("damped inner-product brews more aligned with t than the ip_t brew of the same surrogate and target: "
          f"{sum(a > b for a, b in triples)} of {len(triples)}")
