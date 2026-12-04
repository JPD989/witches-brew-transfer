# Figures of the report

Rebuild them (from the repository root, CPU, a few seconds):

```bash
python scripts/make_report_figures.py
```

Each figure is written as `.pdf` (vector, the file the LaTeX source includes) and `.png` (220 dpi). The PDFs carry
no creation date, so a rebuild from the same inputs gives the same files.

| File | What it shows | Data |
|---|---|---|
| `reproduction_overview` | Appendix "Reproduction of Witches' Brew": poison success of the 13 reproduced CIFAR-10 experiments of Geiping et al. (2021), ours (mean +- s.e. over the 10 cases of their Table 4, 8 victims per case) next to the values they report. | `results/<experiment>/case_*/summary.json` (`poison_success`) for `baseline`, `no_diff_aug`, `no_aug_anywhere`, `ensemble8_no_diff_aug`, `euclidean`, `cw_loss`, `steps50`, `baseline_R1`, `inset_R1_K2`, `inset_R1_K4`, `inset_R8_K2`, `ensemble4`, `convnet_eps32`; the paper's values (their Tables 1, 2, 8 and the inset figure of their Section 5.1) are written in the script. |
| `c2_fig1_correct_guess` | Section on input preprocessing: targeted success with a correct guess of the training transform (resize, JPEG, jitter), for ordinary poisons and for adaptive poisons that aim at the original or at the transformed target; (a) the victim transforms its training images only, (b) also its test images. Horizontal line: ordinary poisons against a victim without preprocessing (80 %). Each bar: 20 targets x 3 victim seeds. | `defense_anticipation/Graphs/01-correct-transform.csv` |
| `penalty_adaptive` | Appendix on victims trained from scratch with an explicit gradient penalty: victims with the penalty lambda = 0.45 applied from the first learning-rate drop (epoch 14), against ordinary poisons and poisons brewed on a penalized surrogate (lambda_s = 0.45); the first arm is the reference without the penalty. Same victim seeds in every arm. (a) Targeted success, mean +- s.e. over the 10 cases (dots: the cases). (b) Percentage of the 80 victims that predict the intended class at each epoch. | `results/<experiment>/case_*/summary.json` and `victims/victim_*.json` for `lr_step_ref`, `scratch_gpen045`, `adapt_gpen045_sur` |

The numbers of the appendix on victims trained with an explicit gradient penalty (its table and the values quoted
in its text) are recomputed by `python scripts/penalty_table.py` (output: `results/penalty_table.md`).
