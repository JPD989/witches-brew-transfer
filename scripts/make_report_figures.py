"""The three figures of the report -> reports/figures/, each as .png (220 dpi) and .pdf (vector, for LaTeX).

    python scripts/make_report_figures.py

Run from the repository root; CPU only, a few seconds. Inputs:
  reproduction_overview   results/<experiment>/case_*/summary.json of the 13 reproduced experiments, and the
                          values reported in the paper (written in REPRO below, with the table they come from)
  c2_fig1_correct_guess   defense_anticipation/Graphs/01-correct-transform.csv (20 targets x 3 victim seeds per bar)
  penalty_adaptive        results/<experiment>/case_*/ (summary.json and victims/victim_*.json) of lr_step_ref,
                          scratch_gpen045, adapt_gpen045_sur

The PDFs carry no creation date, so rebuilding them from the same inputs gives the same bytes.

Style: categorical colours in a fixed order (blue, orange, aqua, yellow), a neutral grey for reference series, text in grey
ink (never in the series colour), hairline solid grid, no chart titles (the caption carries them), panel heads 'a', 'b'.
"""
import argparse
import csv
import math
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import load_exp, plt  # noqa: E402  (also sets the Agg backend)

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

OUT = os.path.join('reports', 'figures')
os.makedirs(OUT, exist_ok=True)
PREPROC_DIR = 'defense_anticipation'   # the preprocessing study

# ------------------------------------------------------------------ style
S1, S2, S3, S4, S5 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4'   # blue, orange, aqua, yellow, magenta
REF = '#898781'        # reference series (neutral)
LIGHT = '#c3c2b7'      # paper values, light reference
INK, INK2 = '#0b0b0b', '#52514e'
GRID = '#e1e0d9'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.edgecolor': LIGHT, 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
    'axes.axisbelow': True, 'ytick.major.size': 0, 'xtick.major.size': 3, 'xtick.major.width': 0.6,
    'xtick.minor.size': 0, 'ytick.minor.size': 0,
    'lines.linewidth': 1.5, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
    'legend.frameon': False, 'legend.handlelength': 1.6, 'errorbar.capsize': 0,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04,
})
ERR = dict(ecolor=INK2, elinewidth=0.9, capsize=0)


def head(ax, letter, text):
    """Panel head: bold letter + short descriptor, left-aligned."""
    ax.set_title(f'$\\bf{{{letter}}}$   {text}', loc='left', color=INK, pad=6)


def save(fig, folder, name):
    fig.savefig(os.path.join(folder, name + '.png'), dpi=220)
    fig.savefig(os.path.join(folder, name + '.pdf'), metadata={'CreationDate': None})  # no timestamp: stable bytes
    plt.close(fig)


def se(v):
    return st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0


# ================================================================== reproduction overview
# (experiment, label, paper mean, paper s.e.). Paper values: Tables 1, 2 and 8 of Geiping et al. (2021); the (R, K)
# rows are read off the inset figure of their Section 5.1.
REPRO = [('baseline', 'Baseline (Table 2)', 90.00, 3.87), ('no_diff_aug', 'No diff. augmentation (Table 1)', 32.50, 12.27),
         ('no_aug_anywhere', 'No augmentation anywhere (Table 1)', 100.0, 0.0),
         ('ensemble8_no_diff_aug', '8-model ensemble, no diff. aug. (Table 1)', 78.75, 11.77),
         ('euclidean', 'Euclidean loss (Table 8)', 61.25, 9.75), ('cw_loss', 'Carlini-Wagner loss (Table 8)', 77.50, 9.32),
         ('steps50', 'M = 50 steps (Table 8)', 40.00, 10.87), ('baseline_R1', 'R = 1, K = 1 (Sec. 5.1 inset)', 90.0, 3.9),
         ('inset_R1_K2', 'R = 1, K = 2 (inset)', 95.0, 3.6), ('inset_R1_K4', 'R = 1, K = 4 (inset)', 98.75, 1.2),
         ('inset_R8_K2', 'R = 8, K = 2 (inset)', 98.75, 1.2), ('ensemble4', 'R = 8, K = 4 (inset)', 100.0, 0.0),
         ('convnet_eps32', 'ConvNet, $\\varepsilon$ = 32 (Table 2)', 86.25, 9.43)]
fig, ax = plt.subplots(figsize=(5.8, 3.9))
ax.grid(False); ax.grid(True, axis='x')
for i, (e, lab, pm, ps) in enumerate(REPRO):
    ours = [c['succ'] for c in load_exp(e).values()]
    if len(ours) != 10:
        sys.exit(f'{e}: {len(ours)} finished cases in results/{e}/, expected 10')
    om, os_ = st.mean(ours), se(ours)
    print(f'{e:24s} ours {om:6.2f} +- {os_:5.2f}   paper {pm:6.2f} +- {ps:5.2f}')
    ax.barh(i - 0.17, pm, height=0.3, color=LIGHT, label='paper' if i == 0 else None)
    ax.barh(i + 0.17, om, height=0.3, color=S1, label='ours' if i == 0 else None)
    ax.errorbar(pm, i - 0.17, xerr=ps, fmt='none', **ERR)
    ax.errorbar(om, i + 0.17, xerr=os_, fmt='none', **ERR)
ax.set_yticks(range(len(REPRO)))
ax.set_yticklabels([r[1] for r in REPRO])
ax.tick_params(axis='y', length=0)
ax.invert_yaxis()
ax.set(xlim=(0, 105), xlabel='poison success (%), mean $\\pm$ s.e. over the 10 cases')
ax.set_xticks([0, 25, 50, 75, 100])
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, OUT, 'reproduction_overview')


# ================================================================== preprocessing study: correct guess
def preproc_csv(name):
    with open(os.path.join(PREPROC_DIR, 'Graphs', f'{name}.csv'), newline='') as f:
        return list(csv.DictReader(f))


TNAME = {'identity': 'none', 'resize:24': 'resize', 'jpeg:75': 'JPEG', 'jitter:0.2': 'jitter'}
TRANSFORMS = ['resize:24', 'jpeg:75', 'jitter:0.2']
POLICY = {'training_only': 'victim transforms its training images only',
          'training_and_inference': 'victim transforms training and test images'}

C1 = preproc_csv('01-correct-transform')
METHODS = [('ordinary', REF, 'ordinary poisons'), ('aware_original_target', S1, 'adaptive, aims at the original target'),
           ('aware_transformed_target', S2, 'adaptive, aims at the transformed target')]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
W = 0.25
for ax, (pol, letter) in zip(axes, (('training_only', 'a'), ('training_and_inference', 'b'))):
    ref_line = next(float(r['attack_success_pct']) for r in C1
                    if r['inference_policy'] == pol and r['mark'] == 'reference_line')
    ax.axhline(ref_line, color=INK2, lw=0.8, zorder=1)
    for i, t in enumerate(TRANSFORMS):
        for j, (m, c, lab) in enumerate(METHODS):
            v = next(float(r['attack_success_pct']) for r in C1 if r['inference_policy'] == pol and r['mark'] == 'bar'
                     and r['victim_training_transform'] == t and r['poison_method'] == m)
            x = i + (j - 1) * (W + 0.03)
            ax.bar(x, v, width=W, color=c, zorder=2, label=lab if i == 0 else None)
            ax.text(x, v + 2, f'{v:.0f}', ha='center', fontsize=6.8, color=INK)
    ax.set_xticks(range(len(TRANSFORMS)))
    ax.set_xticklabels([TNAME[t] for t in TRANSFORMS])
    ax.tick_params(axis='x', length=0)
    ax.set(ylim=(0, 100))
    ax.set_yticks([0, 25, 50, 75, 100])
    head(ax, letter, POLICY[pol])
axes[0].text(1.0, 77, 'no preprocessing: 80', ha='center', va='top', fontsize=6.8, color=INK2)
axes[0].set_ylabel('attack success (%)')
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3)
save(fig, OUT, 'c2_fig1_correct_guess')

# ================================================================== explicit gradient penalty: victims from scratch
# Victims with the penalty lambda = 0.45 applied from the first learning-rate drop (epoch 14), against the kinds of
# poisons of the appendix; the first bar is the reference without the penalty. Same victim seeds in every arm.
ARMS = [('lr_step_ref', REF, 'no penalty,\nordinary poisons'), ('scratch_gpen045', S1, 'ordinary\npoisons'),
        ('adapt_gpen045_sur', S3, 'penalized\nsurrogate')]
EPOCHS = 40
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.25))
ax = axes[0]
rng = random.Random(0)   # horizontal jitter of the per-case dots only
curves = []
for i, (e, c, lab) in enumerate(ARMS):
    cases = load_exp(e)
    if len(cases) != 10 or any(len(k['victims']) != 8 for k in cases.values()):
        sys.exit(f'{e}: expected 10 finished cases of 8 victims in results/{e}/')
    v = [k['succ'] for k in cases.values()]
    m, s = st.mean(v), se(v)
    V = [d for k in cases.values() for d in k['victims']]
    fooled = sum(d['final_target']['adv_success'] > 0.5 for d in V)
    print(f'{e:24s} success {m:6.2f} +- {s:5.2f}   victims {fooled}/80')
    ax.bar(i, m, width=0.56, color=c, zorder=2)
    ax.errorbar(i, m, yerr=s, fmt='none', zorder=3, **ERR)
    ax.scatter([i + rng.uniform(-0.17, 0.17) for _ in v], v, s=7, color=INK, alpha=0.45, linewidth=0, zorder=4)
    ax.text(i, max(m + s, max(v)) + 3, f'{m:.0f}', ha='center', fontsize=7.5, color=INK)
    curves.append((c, lab if i == 0 else ' '.join(lab.split()),
                   [100 * st.mean(d['history']['target_adv_success'][t] > 0.5 for d in V) for t in range(EPOCHS)]))
ax.plot([0.65, 2.35], [-23, -23], color=INK2, lw=0.7, clip_on=False)
ax.text(1.5, -26, 'victims with the penalty $\\lambda$ = 0.45', ha='center', fontsize=7, color=INK2, va='top')
ax.set_xticks(range(len(ARMS)))
ax.set_xticklabels([a[2] for a in ARMS], fontsize=7)
ax.tick_params(axis='x', length=0)
ax.set(ylabel='targeted success (%)', ylim=(0, 112))
ax.set_yticks([0, 25, 50, 75, 100])
head(ax, 'a', 'success by kind of poisons (dots: the 10 cases)')
ax = axes[1]
for c, lab, f in curves:
    ax.plot(range(EPOCHS), f, color=c, lw=1.1 if c == REF else 1.5, label=lab)
ax.axvline(14, color=LIGHT, lw=0.7, zorder=0)
ax.text(13.5, 92, 'first drop,\npenalty on', fontsize=7, color=INK2, va='top', ha='right')
ax.set(xlabel='epoch', ylabel='victims that predict $y^{adv}$ (%)', ylim=(0, 100), xlim=(0, EPOCHS - 1))
ax.set_yticks([0, 25, 50, 75, 100])
ax.legend(loc='center right', bbox_to_anchor=(1, 0.44), fontsize=6.8)
head(ax, 'b', 'the 80 victims, epoch by epoch')
save(fig, OUT, 'penalty_adaptive')

print('written:', ', '.join(sorted(f for f in os.listdir(OUT) if f.endswith(('.png', '.pdf')))))
