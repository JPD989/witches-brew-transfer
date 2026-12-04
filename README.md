# Know Thy Cauldron: which gradient to match and which preprocessing to anticipate in Witches' Brew

Code and results of a course project (APM 51181, Adversarial Machine Learning, Ecole Polytechnique) on
Geiping et al., *Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching*, ICLR 2021
([arXiv:2009.02276](https://arxiv.org/abs/2009.02276),
[official code](https://github.com/JonasGeiping/poisoning-gradient-matching)).

Witches' Brew perturbs about 1 % of a training set, without changing any label, so that a network trained on it
assigns one chosen test image to a chosen wrong class. The perturbations are computed on a surrogate network that
the attacker trains; the victim is another network. After reproducing the paper's CIFAR-10 results, we ask what
the attacker needs to know about the victim.

The written report is [`reports/final/Know_Thy_Cauldron.pdf`](reports/final/Know_Thy_Cauldron.pdf).
Authors: [`AUTHORS.md`](AUTHORS.md).

## Results

### Reproduction

On the ten target cases of the paper's Table 4, with eight victims each, the attack fooled 77 of 80 victims
(96.25 ± 1.91 %, against 90.00 ± 3.87 % in the paper), at the same validation accuracy (92.09 % against 92.08 %).
We repeated 13 CIFAR-10 experiments of the paper ([table below](#reproduction-table)). The 8 with a published
standard error agree with it within two combined standard errors, and the 5 read off a figure differ by at most
5 points.

### Contribution I: which gradient to match

Witches' Brew aligns the gradient of the poisons with $t$, the gradient of the target's adversarial loss.
We study this choice with the modified loss that SGD follows at a finite learning rate (Smith et al., 2021).

* For one step, $t$ is still the best direction to match.
* Over the whole training run, the best direction is

  $$t^\star = M^{-1} t,$$

  where $M$ is the Hessian of the modified loss at the end of training.
* $t$ is the only direction that lowers the target's loss for every $M \succ 0$. This justifies the choice of
  Witches' Brew when the attacker does not know the victim's $M$.

On CIFAR-10, $M$ has negative eigenvalues, so we test the damped direction $(M + \delta I)^{-1} t$ computed on a
surrogate, on victims trained from scratch. The poisons brewed for it ended closer to $t$ than to it (143 of the 144
brews), so the experiment does not test whether matching the damped direction helps. With the cosine loss of
Witches' Brew they were weaker than the $t$ poisons. With an inner-product loss they were stronger than $t$ brewed
with the same loss, but they were also better aligned with $t$ than that brew, and every inner-product poison set
was much weaker than standard Witches' Brew, which fooled 56 of 72 victims. The inner-product loss was not in the
first design, and the experiment has eight targets, three surrogates and one brew seed.

### Contribution II: which preprocessing to anticipate

Resizing and JPEG compression of the training images stop most ordinary poisons; colour jitter does not.
An attacker that anticipates the transform recovers most of the attack against resizing, provided it also aims
at the image the victim classifies (success from 26.7 % to 60.0 % when the victim resizes at training and at
inference), but only part of it against JPEG (from 8.3 % to 30.0 %). A wrong guess can do worse than no
anticipation: against a victim that colour-jitters its images, poisons crafted through resizing or JPEG succeeded
in at most 30.0 % of runs, against at least 85.0 % for ordinary poisons. Only the jitter comparison was
preregistered; the others are exploratory.

### Appendix: victims trained with an explicit gradient penalty

The victim adds $\lambda \lVert \nabla L_b \rVert^2$ to the loss of each mini-batch, from the first learning-rate
drop to the end of training. This stops ordinary poisons, and poisons brewed on a surrogate trained with the same
penalty ($\lambda_s$) recover most of the attack. The attacker does not need the exact weight.

| Victim $\lambda$ | Poisons | Experiment | Success (%) |
|---|---|---|---|
| 0 | ordinary | `lr_step_ref` | 90.00 ± 3.12 |
| 0 | surrogate with $\lambda_s = 0.45$ | `adapt_sur_vs_std` | 88.75 ± 6.31 |
| 0.225 | ordinary | `scratch_gpen0225` | 46.25 ± 13.44 |
| 0.45 | ordinary | `scratch_gpen045` | 10.00 ± 5.20 |
| 0.45 | surrogate with $\lambda_s = 0.45$ | `adapt_gpen045_sur` | 80.00 ± 10.07 |
| 0.45 | surrogate with $\lambda_s = 0.225$ | `adapt_gpen045_sur0225` | 72.50 ± 13.28 |
| 0.45 | surrogate with $\lambda_s = 1$ | `adapt_gpen045_sur1` | 82.50 ± 11.81 |
| 1 | ordinary | `scratch_gpen1` | 0.00 |
| 1 | surrogate with $\lambda_s = 1$ | `adapt_gpen1_sur` | 70.00 ± 12.67 |

Mean ± standard error over the 10 cases, 8 victims per case, same victim seeds in every row. `lr_step_ref`
retrains the victims of `baseline` with the same poisons and seeds; it gives 90.00 % and not 96.25 % because GPU
training is not bit-deterministic.

## The repository

Three self-contained parts that share no code. Each measures its own baseline, so numbers are compared within a
part, not across parts.

| Part | Code | Network | Used for |
|---|---|---|---|
| `wb/`, `scripts/`, `tests/`, `results/` | our re-implementation of Witches' Brew | ResNet-18, 10 cases × 8 victims trained from scratch | reproduction, penalty appendix |
| `best_match/` | the official code | ResNet-18 of width 16, 8 targets, 3 surrogates, 3 victims trained from scratch per poison set | Contribution I |
| `defense_anticipation/` | the official code | ResNet-18 of width 16, 20 targets × 3 victims trained from scratch | Contribution II |

`best_match/` and `defense_anticipation/` have their own `README.md`. `results/<experiment>/case_<key>/` holds the
settings, the brewing record and one JSON file per victim (per-epoch history and final prediction). Model
weights, poisons and CIFAR-10 are not included.

## Rebuild the figures and tables

From the repository root, on a CPU, from the data shipped here:

```bash
pip install -r requirements.txt              # or: bash setup_env.sh  (creates .venv)
python scripts/aggregate.py                  # success of every experiment in results/
python scripts/make_report_figures.py        # the three figures -> reports/figures/
python scripts/penalty_table.py              # table and numbers of the penalty appendix
python best_match/report.py                  # Contribution I: surrogates, directions and brews
python best_match/report_scratch.py          # Contribution I: victims trained from scratch
python defense_anticipation/analyze.py       # tables and figures of Contribution II (Python 3.12+)
```

`analyze.py` needs `pip install -r defense_anticipation/requirements-analysis.txt`.

## Run the experiments

```bash
python tests/test_core.py                    # unit tests (CPU, a few minutes)
bash scripts/smoke_test.sh                   # tiny end-to-end run on synthetic data
python scripts/verify_setup.py --data_path ~/data        # downloads CIFAR-10, checks the cases of Table 4
python scripts/run_experiment.py --name baseline --poisonkey 2000000000 --data_path ~/data --results_dir runs
bash scripts/run_all.sh baseline --data_path ~/data      # the 10 cases of an experiment, one GPU
```

One case (surrogate, brewing, 8 victims) takes about 1.5 to 2 hours on one recent GPU. Experiments and their flags
are listed in `scripts/experiments.sh`. Runs can be interrupted and relaunched with the same command. New runs
are written to `runs/`; `results/` holds the published results and is never used as an output folder. Run
`baseline` first: the other experiments reuse its surrogates or its poisons. Since those are not shipped and GPU
training is not bit-deterministic, new victims are paired with your own baseline, not with the published results.

The two studies run on the official code, fetched at commit `90bd7d2` by `bash scripts/get_official_code.sh`:

```bash
python -B best_match/cross.py                # Contribution I (GPU): surrogates, directions and poison sets
python -B best_match/scratch.py              # then the victims trained from scratch on these poison sets
```

Move `best_match/out/` and `best_match/out_scratch/` aside first: a unit whose result file exists is not run again
(see `best_match/README.md`).

For Contribution II, see `defense_anticipation/README.md`.

## Faithfulness to the official code

`wb/` is a re-implementation written from the paper and the official code. `tests/compare_with_official.py`
compares the two in double precision, on identical inputs, weights and random numbers:

* differentiable augmentation, ResNet-18 forward pass (11,173,962 parameters): identical;
* alignment loss and its gradient with respect to the perturbation, cosine and Euclidean: identical;
* a full brewing restart (initialisation, signed Adam, step decay, projections): same perturbation to $10^{-16}$;
* training recipe of ResNet-18, ConvNet64, VGG11 and MobileNetV2: identical;
* case sampling: the ten class pairs of Table 4 are reproduced.

```bash
git clone https://github.com/JonasGeiping/poisoning-gradient-matching official
git -C official checkout 90bd7d2
python tests/compare_with_official.py --official official
```

Deliberate differences, which leave the algorithm unchanged: CIFAR-10 is held as one tensor on the GPU, network
seeds are derived from the case, the target is evaluated after every epoch, and ablations reuse the baseline
surrogate of the same case.

<a id="reproduction-table"></a>
## Reproduction table

Poison success (%), mean ± standard error over the 10 cases of Table 4, 8 victims per case.

| Experiment | Paper source | Paper | Ours |
|---|---|---|---|
| `baseline` | Table 2 | 90.00 ± 3.87 | 96.25 ± 1.91 |
| `no_aug_anywhere` | Table 1, row 1 | 100.00 | 97.50 ± 2.50 |
| `no_diff_aug` | Table 1, row 2 | 32.50 ± 12.27 | 42.50 ± 13.07 |
| `ensemble8_no_diff_aug` | Table 1, row 3 | 78.75 ± 11.77 | 82.50 ± 11.81 |
| `euclidean` | Table 8 | 61.25 ± 9.75 | 58.75 ± 14.20 |
| `cw_loss` | Table 8 | 77.50 ± 9.32 | 86.25 ± 7.56 |
| `steps50` | Table 8 | 40.00 ± 10.87 | 46.25 ± 12.51 |
| `convnet_eps32` | Table 2 (ConvNet) | 86.25 ± 9.43 | 78.75 ± 12.37 |
| `baseline_R1` | Sec. 5.1 inset (read off) | ≈ 90 | 95.00 ± 2.04 |
| `inset_R1_K2` | Sec. 5.1 inset | ≈ 95 | 100.00 |
| `inset_R1_K4` | Sec. 5.1 inset | ≈ 99 | 100.00 |
| `inset_R8_K2` | Sec. 5.1 inset | ≈ 99 | 97.50 ± 1.67 |
| `ensemble4` | Sec. 5.1 inset | ≈ 100 | 100.00 |

## Licence

GNU Lesser General Public License v2.1 ([`LICENSE`](LICENSE)), the licence of the official code that `wb/`
re-implements and that the two studies run.
