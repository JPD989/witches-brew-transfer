"""Plots for one finished case (needs matplotlib).

    python scripts/plot_case.py results/baseline/case_2000000000

Produces <case_dir>/plots.png with
  (a) the alignment loss B during brewing, for every restart (the chosen one in bold),
  (b) the target's cross-entropy w.r.t. the INTENDED class during victim training
      (poisoned victims vs clean victims, if any)  -> the analogue of Fig. 9 (top left),
  (c) the target's probability of the intended class during training.
"""

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wb.utils import load_json


def main(case_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    brew = load_json(os.path.join(case_dir, 'brew_info.json'))
    victims = [load_json(p) for p in sorted(glob.glob(os.path.join(case_dir, 'victims', 'victim_*.json')))]
    clean = [load_json(p) for p in sorted(glob.glob(os.path.join(case_dir, 'victims', 'clean_victim_*.json')))]
    summary_path = os.path.join(case_dir, 'summary.json')
    title = os.path.basename(case_dir)
    if os.path.exists(summary_path):
        s = load_json(summary_path)
        title += f' | {s["target_class"]} -> {s["intended_class"]} | success {100 * s["poison_success"]:.0f}%'

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    for r, h in enumerate(brew['histories']):
        best = r == brew['best_restart']
        ax.plot(h['step'], h['alignment_loss'], lw=2.2 if best else 0.8, alpha=1 if best else 0.5,
                label=f'restart {r + 1}' + (' (kept)' if best else ''))
    ax.set(xlabel='brewing step', ylabel='alignment loss B = 1 - cos', title='(a) brewing')
    ax.legend(fontsize=7)

    for runs, colour, label in [(victims, 'tab:red', 'poisoned victims'), (clean, 'tab:blue', 'clean victims')]:
        for i, v in enumerate(runs):
            h = v['history']
            axes[1].semilogy(h['epoch'], h['target_adv_loss'], color=colour, alpha=0.6, label=label if i == 0 else None)
            axes[2].plot(h['epoch'], [p[0] for p in h['target_prob_intended']], color=colour, alpha=0.6,
                         label=label if i == 0 else None)
    for ax in axes[1:]:
        ax.set_xlabel('epoch')
        ax.legend(fontsize=8)
    if victims:                                   # mark the learning-rate drops (grey dashed lines)
        lrs = victims[0]['history']['lr']
        drops = [e for e in range(1, len(lrs)) if lrs[e] < lrs[e - 1]]
        for ax in axes[1:]:
            for e in drops:
                ax.axvline(e, color='grey', lw=0.8, ls='--')
    axes[1].set(ylabel='CE(target, intended class)', title='(b) adversarial loss of the target (cf. Fig. 9)')
    axes[2].set(ylabel='p(intended class | target)', title='(c) probability of the intended class', ylim=(0, 1))
    fig.suptitle(title)
    fig.tight_layout()
    out = os.path.join(case_dir, 'plots.png')
    fig.savefig(out, dpi=130)
    print(f'saved {out}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Plots of one finished case -> <case_dir>/plots.png')
    ap.add_argument('case_dir', help='e.g. runs/baseline/case_2000000000')
    main(ap.parse_args().case_dir)
