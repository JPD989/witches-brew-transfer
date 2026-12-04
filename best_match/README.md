# Plain t versus (M + delta I)^-1 t, on victims trained from scratch

ResNet18-16, CIFAR-10, Witches' Brew. `forest/` is the official code
(https://github.com/JonasGeiping/poisoning-gradient-matching, commit `90bd7d2`) with
`defense_anticipation/Code/forest_changes.patch` (MPS support and DataLoader fixes for macOS, no effect on Linux with
CUDA), and nothing else changed. `cross.py` and `scratch.py` import it from their own folder.

This folder holds the experiment of Contribution I of the report (its Table 2 and Appendix B).

## Design

1. **Surrogates.** 3 clean surrogates, seeds 3259618859, 3259618860 and 3259618861. Recipe: 40 epochs, SGD with
   Nesterov momentum, lr 0.1, weight decay 5e-4.
2. **M_s.** Hessian of the mean cross-entropy at surrogate s on 5,120 fixed training images (no augmentation,
   BatchNorm in eval mode), plus 5e-4 I.
   - lambda_min and lambda_max are computed once per surrogate by Lanczos (100 steps, full reorthogonalization).
3. **Targets.** 8 targets, poison keys 2000000100 to 2000000107, the same for every surrogate.
4. **Directions.** For each (surrogate, target), 4 directions:
   - t, the Witches' Brew target gradient;
   - (M_s + delta I)^-1 t for delta = 1.1, 3 and 10 |lambda_min(M_s)|, by conjugate gradient from 0 until the relative
     residual is at most 1e-4, with at most 500 steps.
5. **Brews.** For each (surrogate, target), one poison set per direction and per loss, 192 poison sets in all:
   - `t`, `d1.1`, `d3`, `d10`: the cosine loss of Witches' Brew, 1 - cos(g_P, v), where v is the direction to match
     (`t` is the unchanged method);
   - `ip_t`, `ip_d1.1`, `ip_d3`, `ip_d10`: the inner-product loss -g_P . v / |v| (forest's `--loss scalar_product`).
     This loss was not in the first design. It was added because the cosine loss ignores the size of the poisons'
     gradient, and the damped poisons brewed with it have smaller gradients than the plain-t poisons (table below).
   - Settings: eps 16/255, 1% budget (500 poisons), 250 steps, 1 restart, brew seed 0.
   - The poisoned images are the same for all 8 poison sets of a (surrogate, target).
   - Each poison set's gradient on its surrogate is compared with all 4 directions (`align` in `poison_<dir>.json`),
     to check the brews at the end.
6. **Victims trained from scratch.** Victim j is surrogate j's own training run with one poison set added:
   - the same initialization (the seed of surrogate j);
   - the same batch order and augmentation: the random state surrogate j trained with, which forest's Kettle set to
     seed 2000000100 right before training;
   - the same recipe: 40 epochs, SGD with Nesterov momentum, lr 0.1, weight decay 5e-4, augmentation.

   Only the 500 perturbations differ between victim j and surrogate j, plus the non-determinism of the GPU
   (`cudnn.benchmark` is on in forest). Every one of the 192 poison sets is trained on by the 3 victims:
   - j = s: the victim has the initialization, batch order and augmentation of the surrogate the poisons were brewed
     on. This was meant to be the setting of the theory, where the victim's clean run ends where M and t were
     computed. The clean runs show that it does not end there (below).
   - j != s: another initialization, as for a real attacker, who does not know the victim's.
7. **Clean runs.** One per j, without poisons. Each one checks whether the run reproduces surrogate j, and gives the
   adversarial loss of all 8 targets on a clean network.
8. **Recorded.** For every victim: the target's adversarial loss, success and validation accuracy after 40 epochs,
   with every epoch's history, and the distance of the final weights to surrogate j, relative to its norm.
9. **Outcome.** D = L(direction) - L(t): the target's adversarial loss after training, for the same target and the
   same victim, with poisons brewed on the same surrogate. It is reported for j = s and for j != s, with the cosine
   and the inner-product loss, and for the inner-product poisons also against the standard Witches' Brew poisons
   (cosine loss, plain t).

## Files

| File | Content |
|---|---|
| `cross.py` | steps 1 to 5: surrogates, Lanczos, directions, brews; writes `out/` |
| `scratch.py` | steps 6 and 7: the clean runs and the victims; reads the poison sets of `out/`, writes `out_scratch/` |
| `report.py` | tables of the surrogates, the directions and the brews, printed from `out/` (saved as `report.txt`) |
| `report_scratch.py` | tables of the clean runs and the victims, printed from `out_scratch/` (saved as `report_scratch.txt`); writes `results_scratch.csv`, one row per victim |
| `progress.py`, `progress_scratch.py` | progress of a run of `cross.py` / `scratch.py` |
| `out/s<s>/` | `surrogate.json`, `lanczos.json`, and per target `t<key>/directions.json` and `t<key>/poison_<set>.json` |
| `out_scratch/` | `clean_s<j>.json`, and `s<s>/t<key>/victim_<set>_s<j>.json` for the poison set brewed on surrogate s and victim j |

The network weights and the poison sets (`.pt` files) are not in the repository.

## Running

- **Rebuilding the tables.** `python3 report.py` and `python3 report_scratch.py` need only the standard library and
  the JSON files shipped here.
- **Getting `forest/`.** It is not in the repository. From the repository root:
  ```bash
  bash scripts/get_official_code.sh
  ```
  It clones the official code at commit `90bd7d2` into `official_code/`, applies
  `defense_anticipation/Code/forest_changes.patch`, and links it as `best_match/forest`.
- **Data.** CIFAR-10 is read from `best_match/data` (forest downloads it there if it is missing).
- **Running again.** Move `out/` and `out_scratch/` aside first: a unit whose result file exists is not run again.
  One or several machines that share this folder each run, in `best_match/`, `python -B cross.py` and, once it has
  finished, `python -B scratch.py` (both need a CUDA GPU; `scratch.py` reads the surrogates and the poison sets that
  `cross.py` wrote).
  - Optionally `--stop <unix time>`: the worker then starts no unit in the last 10 minutes before that time (a unit
    already running is not interrupted).
  - `--smoke` runs a few units on a few batches: `cross.py` into `out_smoke/`, `scratch.py` into
    `out_scratch_smoke/`. The smoke run of `scratch.py` needs the `.pt` files of a full `cross.py` run in `out/`.
    In the smoke run of `cross.py` the smallest eigenvalue comes from a few Lanczos steps only, so the direction
    unit of a surrogate can stop on the assertion "M + delta I is not positive definite"; the worker then waits
    for that unit and has to be interrupted.
- **Work queue.** The machines share it through claim directories in `out/claims` and `out_scratch/claims`. Every
  finished unit is saved atomically. A restarted machine redoes only its interrupted unit and takes the remaining
  ones.
- **Progress.** `python3 progress.py` and `python3 progress_scratch.py` give the percentage done and the estimated
  end.

## Results: surrogates, directions and brews

Every unit of `cross.py` finished: 3 surrogates, 24 direction sets and 192 poison sets. `report.txt` holds the full
tables.

**Surrogates.**

| Surrogate | Validation accuracy | lambda_min | lambda_max |
|---|---|---|---|
| s0 | 0.898 | -0.98 | 88.5 |
| s1 | 0.890 | -1.20 | 101.8 |
| s2 | 0.887 | -1.27 | 87.5 |

Lanczos converged on all three (residual 1e-10 or less).

**Directions.** All 72 conjugate-gradient solves converged:

| delta | CG steps | cos with t |
|---|---|---|
| 1.1 \|lambda_min\| | 64-90 | 0.54-0.81 |
| 3 \|lambda_min\| | 21-26 | 0.72-0.88 |
| 10 \|lambda_min\| | 12-14 | 0.80-0.94 |

**Brews.** Medians over the 24 (surrogate, target) pairs of the cosine between the poisons' gradient g_P and the
direction it is brewed for, of its cosine with plain t, and of |g_P|, all on the brewing surrogate:

| Poison set | cos(g_P, own direction) | cos(g_P, t) | \|g_P\| |
|---|---|---|---|
| t (Witches' Brew) | 0.78 | 0.78 | 9.5 |
| d1.1 | 0.37 | 0.71 | 6.0 |
| d3 | 0.47 | 0.72 | 6.0 |
| d10 | 0.57 | 0.75 | 6.6 |
| ip_t | 0.59 | 0.59 | 101 |
| ip_d1.1 | 0.26 | 0.64 | 63 |
| ip_d3 | 0.35 | 0.65 | 76 |
| ip_d10 | 0.42 | 0.64 | 93 |

- The brews reach the damped directions much less well than plain-t brews reach t, and with a smaller gradient. The
  victims therefore compare the poisons Witches' Brew can produce for each direction, not the directions themselves.
- In 143 of the 144 damped brews, g_P ends closer to plain t than to the direction it was brewed for, and its
  component along the part of that direction orthogonal to t is negative in 136 of them. The experiment therefore
  does not test whether matching (M + delta I)^-1 t helps.
- The damped inner-product brews are more aligned with t than the `ip_t` brew in 67 of the 72 triples of surrogate,
  target and delta.
- With the cosine loss, the damped poison sets align with their own direction better than the plain-t poisons do in
  71 of 72 cases (the exception is s0, target 2000000103, delta = 1.1, with 0.208 against 0.213), but by 0.10 at
  most.
- The inner-product poisons have gradients about 10 times as large as the cosine poisons and are less well aligned
  with their direction.
- The first-order effect of one step at the surrogate's weights, g_P . t, is about 8 times larger for the `ip_t`
  poisons than for the Witches' Brew `t` poisons (median over the 24 pairs).

## Results: victims trained from scratch

All 579 units of `scratch.py` finished, with no failure: 3 clean runs and 576 victims. `report_scratch.txt` holds the
full tables and `results_scratch.csv` has one row per victim.

**Clean runs.** Rerunning a surrogate's seed with its batch order does not reproduce the surrogate. Training losses
already differ after 1 epoch (by 0.001 to 0.018). After 40 epochs, the final weights are 1.23 away from the
surrogate's, relative to their norm, against 1.30 between two different surrogates. Validation accuracy is 0.886 to
0.890, against 0.888 to 0.898 for the surrogates.

The replayed random state is the surrogate's by construction: forest reseeds everything when it builds the Kettle,
and the surrogate's training started right after that. The difference therefore comes from the GPU's non-determinism
(`cudnn.benchmark`), which training at lr 0.1 amplifies, as Lemma 2 (i) of the report allows. A victim trained from
scratch thus ends at another minimum than the attacker's surrogate, even with its initialization and batch order.
The j = s victims test from-scratch training with the surrogate's initialization, not the end-point setting of the
theory.

- No clean network classifies any target as its adversarial class. The mean adversarial loss of the targets on the
  clean runs is 9.94.
- Every victim ends 1.20 to 1.26 away from surrogate j, relative to its norm, whether j = s or not. Validation
  accuracy is 0.882 to 0.897.

**Adversarial loss and successes** (target classified as the adversarial class):

| Poison set | Same init (j = s): mean loss, successes of 24 | Other init (j != s): mean loss, successes of 48 |
|---|---|---|
| t (Witches' Brew) | 0.61, 18 | 0.57, 38 |
| d1.1 | 2.35, 10 | 1.69, 21 |
| d3 | 1.13, 16 | 1.62, 23 |
| d10 | 1.15, 12 | 1.09, 26 |
| ip_t | 6.35, 3 | 6.57, 6 |
| ip_d1.1 | 4.85, 7 | 4.76, 18 |
| ip_d3 | 4.54, 7 | 4.47, 16 |
| ip_d10 | 5.40, 6 | 5.48, 14 |

**D**, mean over the 8 targets with a 95% interval, and the number of targets with D < 0 (negative: the damped
direction gives the stronger poisons):

| Comparison | delta | Same init | Other init |
|---|---|---|---|
| Cosine, against t | 1.1 | +1.74 [+0.33, +3.14], 0/8 | +1.12 [+0.51, +1.73], 0/8 |
| | 3 | +0.52 [-0.65, +1.69], 2/8 | +1.06 [+0.03, +2.09], 0/8 |
| | 10 | +0.54 [-0.07, +1.14], 1/8 | +0.52 [-0.01, +1.06], 1/8 |
| Inner product, against ip_t | 1.1 | -1.50 [-2.65, -0.35], 6/8 | -1.81 [-3.38, -0.23], 7/8 |
| | 3 | -1.81 [-2.79, -0.84], 8/8 | -2.09 [-3.19, -1.00], 8/8 |
| | 10 | -0.95 [-2.06, +0.16], 6/8 | -1.09 [-2.10, -0.08], 7/8 |
| Inner product, against Witches' Brew t | 1.1 | +4.24 [+0.77, +7.71], 1/8 | +4.19 [+0.41, +7.98], 2/8 |
| | 3 | +3.92 [+0.90, +6.94], 0/8 | +3.91 [+0.68, +7.14], 1/8 |
| | 10 | +4.79 [+1.60, +7.97], 1/8 | +4.91 [+1.28, +8.55], 1/8 |

**Summary.**
- On victims trained from scratch, standard Witches' Brew (cosine loss, plain t) gives the strongest poisons: 56 of
  72 victims fooled, against 31 to 39 for the damped directions with the cosine loss and 9 to 25 with the inner-product
  loss.
- With the cosine loss, every damped direction gives weaker poisons than t. The difference is significant for delta =
  1.1 with both initializations, and for delta = 3 with the other initializations.
- With the inner-product loss, the damped directions beat plain t of the same loss, significantly in five of the six
  cases (intervals not corrected for multiple comparisons). But every inner-product poison set is much weaker than
  Witches' Brew (D about +4, significant).
- This advantage cannot be credited to the damped direction. The inner-product loss can be lowered by enlarging g_P
  instead of aligning it: the `ip_t` brew has the largest gradient and the worst alignment with t (0.59), and the
  damped inner-product brews are better aligned with t (0.64-0.65) than it is. Penalizing |g_P|^2 in the loss would
  test whether size replaced aim.
- The same initialization gives no advantage over another one. This matches the clean runs: from scratch, the victim
  ends at another minimum than the surrogate either way.
