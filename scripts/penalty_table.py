"""Numbers of the report's appendix on victims trained from scratch with an explicit gradient penalty
(table "Victims trained from scratch with the penalty ..." and the paragraphs around it), recomputed from results/.

    python scripts/penalty_table.py                               # print
    python scripts/penalty_table.py --out results/penalty_table.md   # also write it as Markdown

Run from the repository root; CPU only, a few seconds. Reads only JSON files:
results/<experiment>/case_<key>/{summary,config,brew_info}.json and .../victims/victim_<i>.json.

Definitions (as in the report):
  success of a case   fraction of its 8 victims whose final prediction on the target is the intended class
  success of a row    mean over the 10 cases of the per-case success, +- standard error over cases (ddof = 1)
  paired difference   per-case difference of success between two rows (same cases, same victim seeds), mean over the
                      10 cases with a 95 % t-interval: mean +- 2.262 x s.e. (t quantile 0.975, 9 degrees of freedom)
  fooled after 14 ep. victims with target_adv_success > 0.5 at history index 13, i.e. at the end of the 14th epoch,
                      before the first learning-rate drop (and before any penalty)
"""
import argparse
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import KEYS, case_dir, load, mean_se, victims  # noqa: E402

T975_9 = 2.262          # t quantile 0.975 with 9 degrees of freedom
EPOCH14 = 13            # history index of the end of the 14th epoch

# (victim lambda, poisons, experiment, expected run options). The options are checked against config.json:
# grad_penalty = victim penalty; surrogate_grad_penalty = penalty of the surrogate the poisons were brewed on;
# poisons_from = experiment whose poisons are reused.
ROWS = [
    (0, 'Ordinary', 'lr_step_ref',
     dict(grad_penalty=None, surrogate_grad_penalty=None, poisons_from='baseline')),
    (0, 'Penalized surrogate, lambda_s = 0.45', 'adapt_sur_vs_std',
     dict(grad_penalty=None, surrogate_grad_penalty=None, poisons_from='adapt_gpen045_sur')),
    (0.225, 'Ordinary', 'scratch_gpen0225',
     dict(grad_penalty=0.225, surrogate_grad_penalty=None, poisons_from='baseline')),
    (0.45, 'Ordinary', 'scratch_gpen045',
     dict(grad_penalty=0.45, surrogate_grad_penalty=None, poisons_from='baseline')),
    (0.45, 'Penalized surrogate, lambda_s = 0.45', 'adapt_gpen045_sur',
     dict(grad_penalty=0.45, surrogate_grad_penalty=0.45, poisons_from=None)),
    (0.45, 'Penalized surrogate, lambda_s = 0.225', 'adapt_gpen045_sur0225',
     dict(grad_penalty=0.45, surrogate_grad_penalty=0.225, poisons_from=None)),
    (0.45, 'Penalized surrogate, lambda_s = 1', 'adapt_gpen045_sur1',
     dict(grad_penalty=0.45, surrogate_grad_penalty=1.0, poisons_from=None)),
    (1, 'Ordinary', 'scratch_gpen1',
     dict(grad_penalty=1.0, surrogate_grad_penalty=None, poisons_from='baseline')),
    (1, 'Penalized surrogate, lambda_s = 1', 'adapt_gpen1_sur',
     dict(grad_penalty=1.0, surrogate_grad_penalty=1.0, poisons_from=None)),
]
# Paired differences quoted in the appendix: (a, b, what it measures); difference = a - b.
DIFFS = [
    ('scratch_gpen045', 'lr_step_ref', 'penalty 0.45 vs no penalty, ordinary poisons'),
    ('adapt_gpen045_sur', 'scratch_gpen045', 'penalized surrogate vs ordinary poisons, victims 0.45'),
    ('adapt_gpen045_sur', 'lr_step_ref', 'penalized surrogate vs victims 0.45, against ordinary poisons vs no penalty'),
    ('adapt_gpen045_sur0225', 'adapt_gpen045_sur', 'surrogate 0.225 vs 0.45, victims 0.45'),
    ('adapt_gpen045_sur1', 'adapt_gpen045_sur', 'surrogate 1 vs 0.45, victims 0.45'),
    ('adapt_sur_vs_std', 'lr_step_ref', 'poisons of the 0.45 surrogate vs ordinary poisons, victims without penalty'),
]
# Brewing settings stated in the appendix, checked in config.json of every brewing experiment.
BREW_SETTINGS = dict(budget=0.01, eps=16, attackiter=250, restarts=8, loss='similarity', net='ResNet18', epochs=40)


def load_row(exp):
    """Per-case victims of one experiment, with consistency checks against summary.json."""
    cases = {}
    for k in KEYS:
        s = load(os.path.join(case_dir(exp, k), 'summary.json'))
        vs = victims(exp, k)
        if len(vs) != 8 or s['vruns_done'] != 8:
            sys.exit(f'{exp} case {k}: {len(vs)} victims, expected 8')
        succ = st.mean(v['final_target']['adv_success'] for v in vs)
        if abs(succ - s['poison_success']) > 1e-12:
            sys.exit(f'{exp} case {k}: victims give {succ}, summary.json {s["poison_success"]}')
        cases[k] = vs
    return cases


def ci(diffs):
    m, s = mean_se(diffs)
    return m, s, m - T975_9 * s, m + T975_9 * s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='also write the output as Markdown to this file')
    args = ap.parse_args()

    L = []
    p = L.append
    data = {exp: load_row(exp) for _, _, exp, _ in ROWS}
    cfg = {exp: {k: load(os.path.join(case_dir(exp, k), 'config.json'))['args'] for k in KEYS} for _, _, exp, _ in ROWS}

    # ------------------------------------------------------------------ run options
    problems = []
    for lam, pois, exp, want in ROWS:
        for k in KEYS:
            a = cfg[exp][k]
            for opt, val in want.items():
                if a.get(opt) != val:
                    problems.append(f'{exp} case {k}: {opt} = {a.get(opt)!r}, expected {val!r}')
            if lam and a.get('dynamics_from') != 14:
                problems.append(f'{exp} case {k}: dynamics_from = {a.get("dynamics_from")!r}, expected 14')
            if a.get('grad_penalty_follow_lr'):
                problems.append(f'{exp} case {k}: grad_penalty_follow_lr is set')
            if a.get('surrogate_grad_penalty') is not None and a.get('surrogate_dynamics_from') != 14:
                problems.append(f'{exp} case {k}: surrogate_dynamics_from = {a.get("surrogate_dynamics_from")!r}')
            src = a.get('poisons_from')
            brew_args = load(os.path.join(case_dir(src, k), 'config.json'))['args'] if src else a
            for opt, val in BREW_SETTINGS.items():
                if brew_args.get(opt) != val:
                    problems.append(f'{exp} case {k} (poisons of {src or exp}): {opt} = {brew_args.get(opt)!r}')
            if a.get('vruns') != 8 or a.get('epochs') != 40:
                problems.append(f'{exp} case {k}: vruns {a.get("vruns")}, epochs {a.get("epochs")}')

    # learning-rate schedule actually used by the victims: drops after 14, 24 and 35 epochs
    drops = set()
    for exp in data:
        for vs in data[exp].values():
            for v in vs:
                lr = v['history']['lr']
                drops.add((lr[0], tuple(e for e in range(1, len(lr)) if lr[e] < lr[e - 1] * 0.5), len(lr)))
    p('# Victims trained from scratch with an explicit gradient penalty')
    p('')
    p('Recomputed from results/ by `python scripts/penalty_table.py`. Success: mean +- standard error over the 10 '
      'cases of Table 4 of the paper (8 victims per case). Accuracy: mean final validation accuracy of the 80 victims.')
    p('')
    p('## Checks of the setting')
    p('')
    p(f'- run options of every case (victim penalty, surrogate penalty, reused poisons, penalty from '
      f'epoch 14, budget 1 %, eps 16, 250 steps, 8 restarts, cosine loss, 40 epochs, 8 victims): '
      f'{"all as expected" if not problems else f"{len(problems)} PROBLEMS"}')
    for pr in problems:
        p(f'  - {pr}')
    for lr0, d, n in sorted(drops):
        p(f'- victim learning rate: starts at {lr0:g}, divided by 10 at the start of epochs {list(d)} '
          f'(0-based, i.e. after {", ".join(str(x) for x in d)} epochs), {n} epochs')
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from wb.config import TRAIN_DEFAULTS as TD   # the victim recipe (not recorded in config.json)
    steps = {x for exp in data for vs in data[exp].values() for v in vs for x in v['history'].get('dynamics_steps', [])}
    p(f'- victim recipe (wb/config.py): batch size {TD["batch_size"]}, momentum {TD["momentum"]}, '
      f'Nesterov {TD["nesterov"]}, weight decay {TD["weight_decay"]:g}, lr {TD["lr"]:g}; SGD steps per epoch in the '
      f'records of the penalized victims: {sorted(steps)} (50,000 / 128 rounded up = 391)')
    N, B = 50000, TD['batch_size']
    Bp = (N - 1) * B / (N - B)
    p(f'- B = {B}, N = {N}: B\' = (N - 1) B / (N - B) = {Bp:.3f}; kappa = lambda / B\' at lambda = 0.45: '
      f'{0.45 / Bp:.4g}; eta / (4 B\') at eta = 0.01: {0.01 / (4 * Bp):.4g}')

    # victim seeds identical across rows, case by case and index by index
    ref = {k: [v['seed'] for v in data['lr_step_ref'][k]] for k in KEYS}
    same = all([v['seed'] for v in data[exp][k]] == ref[k] for exp in data for k in KEYS)
    idx = all([v['index'] for v in data[exp][k]] == list(range(8)) for exp in data for k in KEYS)
    p(f'- victim seeds identical in all {len(ROWS)} rows, case by case and victim index by victim index: '
      f'{"yes" if same and idx else "NO"} ({len({s for k in KEYS for s in ref[k]})} distinct seeds over 80 victims)')
    p('')

    # ------------------------------------------------------------------ table
    p('## Table')
    p('')
    p('| Victim lambda | Poisons | Experiment | Success (%) | Victims fooled (of 80) | Accuracy (%) '
      '| Fooled after 14 epochs (of 80) |')
    p('|---|---|---|---|---|---|---|')
    per_case = {}
    for lam, pois, exp, _ in ROWS:
        cs = data[exp]
        per_case[exp] = [100 * st.mean(v['final_target']['adv_success'] for v in cs[k]) for k in KEYS]
        m, s = mean_se(per_case[exp])
        fooled = sum(int(v['final_target']['adv_success']) for k in KEYS for v in cs[k])
        acc = 100 * st.mean(v['final_valid_acc'] for k in KEYS for v in cs[k])
        f14 = sum(v['history']['target_adv_success'][EPOCH14] > 0.5 for k in KEYS for v in cs[k])
        p(f'| {lam:g} | {pois} | {exp} | {m:.2f} +- {s:.2f} | {fooled} | {acc:.2f} | {f14} |')
    p('')

    # ------------------------------------------------------------------ paired differences
    p('## Paired differences (a - b, points of success; 95 % t-interval over the 10 cases, t = 2.262)')
    p('')
    p('| a | b | Mean difference | s.e. | 95 % interval | Cases a > b / a < b | Meaning |')
    p('|---|---|---|---|---|---|---|')
    for a, b, what in DIFFS:
        d = [x - y for x, y in zip(per_case[a], per_case[b])]
        m, s, lo, hi = ci(d)
        p(f'| {a} | {b} | {m:+.2f} | {s:.2f} | [{lo:+.2f}, {hi:+.2f}] | '
          f'{sum(x > 0 for x in d)} / {sum(x < 0 for x in d)} | {what} |')
    p('')

    # ------------------------------------------------------------------ brews
    p('## Best alignment loss of the brews (brew_info.json, best_alignment_loss; one brew per case)')
    p('')
    p('| Poisons (experiment that brewed them) | Median | Min | Max |')
    p('|---|---|---|---|')
    brewed = ['baseline'] + [exp for _, _, exp, w in ROWS if w['poisons_from'] is None]
    for exp in brewed:
        bl = [load(os.path.join(case_dir(exp, k), 'brew_info.json'))['best_alignment_loss'] for k in KEYS]
        p(f'| {exp} | {st.median(bl):.4f} | {min(bl):.4f} | {max(bl):.4f} |')
    reuse_ok = all(load(os.path.join(case_dir(exp, k), 'brew_info.json'))['best_alignment_loss']
                   == load(os.path.join(case_dir(w['poisons_from'], k), 'brew_info.json'))['best_alignment_loss']
                   for _, _, exp, w in ROWS if w['poisons_from'] for k in KEYS)
    p('')
    p(f'Rows that reuse poisons carry a copy of the brew record of their source, with the same best alignment loss '
      f'in every case: {"yes" if reuse_ok else "NO"}.')
    p('')

    # ------------------------------------------------------------------ per case
    p('## Victims fooled per case (of 8), final epoch')
    p('')
    p('| Experiment | ' + ' | '.join(str(k) for k in KEYS) + ' |')
    p('|---|' + '---|' * len(KEYS))
    for _, _, exp, _ in ROWS:
        p(f'| {exp} | ' + ' | '.join(str(sum(int(v['final_target']['adv_success']) for v in data[exp][k]))
                                    for k in KEYS) + ' |')
    p('')
    p('## Victims fooled per case (of 8), after 14 epochs')
    p('')
    p('| Experiment | ' + ' | '.join(str(k) for k in KEYS) + ' |')
    p('|---|' + '---|' * len(KEYS))
    for _, _, exp, _ in ROWS:
        p(f'| {exp} | ' + ' | '.join(str(sum(v['history']['target_adv_success'][EPOCH14] > 0.5 for v in data[exp][k]))
                                    for k in KEYS) + ' |')
    p('')

    # cases where the poisons of the penalized surrogates fail against every penalized victim
    pen_sur = [exp for lam, pois, exp, w in ROWS if lam and w['surrogate_grad_penalty']]
    p(f'Cases where the poisons of the penalized surrogates fooled at most 1 of 8 victims in every row with penalized '
      f'victims ({", ".join(pen_sur)}):')
    for k in KEYS:
        counts = [sum(int(v['final_target']['adv_success']) for v in data[exp][k]) for exp in pen_sur]
        if max(counts) <= 1:
            nopen = sum(int(v['final_target']['adv_success']) for v in data['adapt_sur_vs_std'][k])
            p(f'- case {k}: {counts}; the same poisons (adapt_sur_vs_std) against victims without the penalty: '
              f'{nopen} of 8')
    p('')

    text = '\n'.join(L)
    print(text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')
        print(f'\nwritten: {args.out}')
    if problems or not (same and idx and reuse_ok):
        sys.exit(1)


if __name__ == '__main__':
    main()
