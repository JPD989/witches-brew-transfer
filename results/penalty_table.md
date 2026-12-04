# Victims trained from scratch with an explicit gradient penalty

Recomputed from results/ by `python scripts/penalty_table.py`. Success: mean +- standard error over the 10 cases of Table 4 of the paper (8 victims per case). Accuracy: mean final validation accuracy of the 80 victims.

## Checks of the setting

- run options of every case (victim penalty, surrogate penalty, reused poisons, penalty from epoch 14, budget 1 %, eps 16, 250 steps, 8 restarts, cosine loss, 40 epochs, 8 victims): all as expected
- victim learning rate: starts at 0.1, divided by 10 at the start of epochs [14, 24, 35] (0-based, i.e. after 14, 24, 35 epochs), 40 epochs
- victim recipe (wb/config.py): batch size 128, momentum 0.9, Nesterov True, weight decay 0.0005, lr 0.1; SGD steps per epoch in the records of the penalized victims: [391] (50,000 / 128 rounded up = 391)
- B = 128, N = 50000: B' = (N - 1) B / (N - B) = 128.326; kappa = lambda / B' at lambda = 0.45: 0.003507; eta / (4 B') at eta = 0.01: 1.948e-05
- victim seeds identical in all 9 rows, case by case and victim index by victim index: yes (80 distinct seeds over 80 victims)

## Table

| Victim lambda | Poisons | Experiment | Success (%) | Victims fooled (of 80) | Accuracy (%) | Fooled after 14 epochs (of 80) |
|---|---|---|---|---|---|---|
| 0 | Ordinary | lr_step_ref | 90.00 +- 3.12 | 72 | 92.10 | 29 |
| 0 | Penalized surrogate, lambda_s = 0.45 | adapt_sur_vs_std | 88.75 +- 6.31 | 71 | 92.04 | 37 |
| 0.225 | Ordinary | scratch_gpen0225 | 46.25 +- 13.44 | 37 | 90.20 | 24 |
| 0.45 | Ordinary | scratch_gpen045 | 10.00 +- 5.20 | 8 | 88.64 | 23 |
| 0.45 | Penalized surrogate, lambda_s = 0.45 | adapt_gpen045_sur | 80.00 +- 10.07 | 64 | 88.62 | 40 |
| 0.45 | Penalized surrogate, lambda_s = 0.225 | adapt_gpen045_sur0225 | 72.50 +- 13.28 | 58 | 88.54 | 42 |
| 0.45 | Penalized surrogate, lambda_s = 1 | adapt_gpen045_sur1 | 82.50 +- 11.81 | 66 | 88.59 | 49 |
| 1 | Ordinary | scratch_gpen1 | 0.00 +- 0.00 | 0 | 85.48 | 26 |
| 1 | Penalized surrogate, lambda_s = 1 | adapt_gpen1_sur | 70.00 +- 12.67 | 56 | 85.48 | 47 |

## Paired differences (a - b, points of success; 95 % t-interval over the 10 cases, t = 2.262)

| a | b | Mean difference | s.e. | 95 % interval | Cases a > b / a < b | Meaning |
|---|---|---|---|---|---|---|
| scratch_gpen045 | lr_step_ref | -80.00 | 5.00 | [-91.31, -68.69] | 0 / 10 | penalty 0.45 vs no penalty, ordinary poisons |
| adapt_gpen045_sur | scratch_gpen045 | +70.00 | 10.24 | [+46.84, +93.16] | 9 / 0 | penalized surrogate vs ordinary poisons, victims 0.45 |
| adapt_gpen045_sur | lr_step_ref | -10.00 | 11.15 | [-35.22, +15.22] | 4 / 3 | penalized surrogate vs victims 0.45, against ordinary poisons vs no penalty |
| adapt_gpen045_sur0225 | adapt_gpen045_sur | -7.50 | 8.37 | [-26.44, +11.44] | 3 / 2 | surrogate 0.225 vs 0.45, victims 0.45 |
| adapt_gpen045_sur1 | adapt_gpen045_sur | +2.50 | 8.70 | [-17.18, +22.18] | 4 / 1 | surrogate 1 vs 0.45, victims 0.45 |
| adapt_sur_vs_std | lr_step_ref | -1.25 | 5.73 | [-14.21, +11.71] | 3 / 1 | poisons of the 0.45 surrogate vs ordinary poisons, victims without penalty |

## Best alignment loss of the brews (brew_info.json, best_alignment_loss; one brew per case)

| Poisons (experiment that brewed them) | Median | Min | Max |
|---|---|---|---|
| baseline | 0.1970 | 0.1569 | 0.2797 |
| adapt_gpen045_sur | 0.0614 | 0.0520 | 0.0834 |
| adapt_gpen045_sur0225 | 0.0678 | 0.0542 | 0.0963 |
| adapt_gpen045_sur1 | 0.0590 | 0.0401 | 0.0711 |
| adapt_gpen1_sur | 0.0570 | 0.0367 | 0.0740 |

Rows that reuse poisons carry a copy of the brew record of their source, with the same best alignment loss in every case: yes.

## Victims fooled per case (of 8), final epoch

| Experiment | 2000000000 | 2100000000 | 2110000000 | 2111000000 | 2111100000 | 2111110000 | 2111111000 | 2111111100 | 2111111110 | 2111111111 |
|---|---|---|---|---|---|---|---|---|---|---|
| lr_step_ref | 8 | 6 | 7 | 7 | 8 | 6 | 7 | 8 | 7 | 8 |
| adapt_sur_vs_std | 8 | 6 | 8 | 7 | 8 | 7 | 8 | 8 | 3 | 8 |
| scratch_gpen0225 | 2 | 2 | 0 | 8 | 8 | 0 | 4 | 8 | 5 | 0 |
| scratch_gpen045 | 0 | 0 | 0 | 2 | 1 | 0 | 1 | 4 | 0 | 0 |
| adapt_gpen045_sur | 0 | 7 | 4 | 7 | 8 | 7 | 8 | 7 | 8 | 8 |
| adapt_gpen045_sur0225 | 1 | 8 | 0 | 8 | 8 | 2 | 8 | 7 | 8 | 8 |
| adapt_gpen045_sur1 | 0 | 8 | 8 | 8 | 8 | 2 | 8 | 8 | 8 | 8 |
| scratch_gpen1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adapt_gpen1_sur | 0 | 8 | 8 | 8 | 8 | 0 | 8 | 5 | 6 | 5 |

## Victims fooled per case (of 8), after 14 epochs

| Experiment | 2000000000 | 2100000000 | 2110000000 | 2111000000 | 2111100000 | 2111110000 | 2111111000 | 2111111100 | 2111111110 | 2111111111 |
|---|---|---|---|---|---|---|---|---|---|---|
| lr_step_ref | 3 | 5 | 0 | 4 | 4 | 0 | 3 | 8 | 2 | 0 |
| adapt_sur_vs_std | 1 | 5 | 3 | 5 | 7 | 1 | 3 | 4 | 2 | 6 |
| scratch_gpen0225 | 3 | 4 | 1 | 4 | 3 | 0 | 4 | 3 | 2 | 0 |
| scratch_gpen045 | 1 | 2 | 0 | 5 | 4 | 0 | 3 | 3 | 4 | 1 |
| adapt_gpen045_sur | 3 | 5 | 1 | 5 | 6 | 3 | 4 | 4 | 2 | 7 |
| adapt_gpen045_sur0225 | 5 | 5 | 0 | 6 | 7 | 2 | 2 | 5 | 3 | 7 |
| adapt_gpen045_sur1 | 4 | 6 | 5 | 4 | 7 | 3 | 4 | 6 | 4 | 6 |
| scratch_gpen1 | 2 | 5 | 0 | 4 | 2 | 0 | 1 | 7 | 4 | 1 |
| adapt_gpen1_sur | 4 | 5 | 6 | 5 | 7 | 3 | 5 | 5 | 1 | 6 |

Cases where the poisons of the penalized surrogates fooled at most 1 of 8 victims in every row with penalized victims (adapt_gpen045_sur, adapt_gpen045_sur0225, adapt_gpen045_sur1, adapt_gpen1_sur):
- case 2000000000: [0, 1, 0, 0]; the same poisons (adapt_sur_vs_std) against victims without the penalty: 8 of 8

