"""Collect the results of all cases of one or several experiments into a table.

    python scripts/aggregate.py                       # every experiment found in results/
    python scripts/aggregate.py --names baseline no_diff_aug

As in the paper (Appendix B): for each case, the poison success is the fraction of its victims
that classify the target as the intended class; the reported number is the mean over cases +-
the standard error over cases. We also report the clean validation accuracy of the victims and
the clean controls (the attacker's surrogate, trained without poisons, should NOT be fooled).

Writes results/<name>/per_case.csv and prints a markdown table (also saved to results/summary.md).
"""

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wb.config import PAPER_RESULTS
from wb.utils import load_json, mean_and_standard_error

# which paper number each experiment of scripts/experiments.sh should be compared with
PAPER_REFERENCE = {
    'baseline': 'resnet18_eps16_b1_R8_K1',
    'baseline_R1': None,
    'no_diff_aug': 'resnet18_no_diff_aug',
    'no_aug_anywhere': 'resnet18_no_aug_anywhere',
    'euclidean': 'resnet18_euclidean',
    'steps50': 'resnet18_M50',
    'cw_loss': 'resnet18_cw',
    'convnet_eps32': 'convnet_eps32',
}


def collect(results_dir, name):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, name, 'case_*', 'summary.json'))):
        s = load_json(path)
        if s.get('poison_success') is None:
            continue
        rows.append(s)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results')
    parser.add_argument('--names', nargs='*', default=None)
    args = parser.parse_args()

    names = args.names or sorted(d for d in os.listdir(args.results_dir)
                                 if os.path.isdir(os.path.join(args.results_dir, d)))
    lines = ['| experiment | cases | victims/case | poison success (mean +- SE) | paper | victim val. acc. '
             '| clean surrogate fooled | brew time / case |',
             '|---|---|---|---|---|---|---|---|']
    for name in names:
        rows = collect(args.results_dir, name)
        if not rows:
            continue
        success = [100 * r['poison_success'] for r in rows]
        mean, se = mean_and_standard_error(success)
        acc = [100 * r['victim_valid_acc_mean'] for r in rows]
        fooled = sum(sum(r['clean_control_adv_success']) for r in rows)
        n_controls = sum(len(r['clean_control_adv_success']) for r in rows)
        brew_minutes = sum(r['timings'].get('brewing', 0) for r in rows) / len(rows) / 60
        ref_key = PAPER_REFERENCE.get(name)
        paper = (f'{PAPER_RESULTS[ref_key]["success"]:.2f} +- {PAPER_RESULTS[ref_key]["se"]:.2f}'
                 if ref_key else '-')
        lines.append(f'| {name} | {len(rows)} | {rows[0]["vruns_done"]} | {mean:.2f} +- {se:.2f} | {paper} '
                     f'| {sum(acc) / len(acc):.2f}% | {fooled:.0f}/{n_controls} | {brew_minutes:.1f} min |')

        # per-case csv
        with open(os.path.join(args.results_dir, name, 'per_case.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['poisonkey', 'target_class', 'intended_class', 'target_id', 'victims',
                             'poison_success_%', 'victim_val_acc_%', 'clean_surrogate_fooled', 'best_alignment_loss',
                             'linf'])
            for r in rows:
                writer.writerow([r['poisonkey'], r['target_class'], r['intended_class'], r['target_ids'][0],
                                 r['vruns_done'], f'{100 * r["poison_success"]:.1f}',
                                 f'{100 * r["victim_valid_acc_mean"]:.2f}', r['clean_control_adv_success'],
                                 f'{r["best_alignment_loss"]:.4f}', r['perturbation']['linf']])

        print(f'\n### {name}')
        for r in rows:
            print(f'  case {r["poisonkey"]}: {r["target_class"]:>10} -> {r["intended_class"]:<10} '
                  f'success {100 * r["poison_success"]:5.1f}% over {r["vruns_done"]} victims, '
                  f'val acc {100 * r["victim_valid_acc_mean"]:.2f}%, B* = {r["best_alignment_loss"]:.3f}')

    table = '\n'.join(lines)
    print('\n' + table)
    with open(os.path.join(args.results_dir, 'summary.md'), 'w') as f:
        f.write(table + '\n')


if __name__ == '__main__':
    main()
