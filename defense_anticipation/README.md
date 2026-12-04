# Defense anticipation

This folder contains the completed experiments on anticipating a victim's image preprocessing in Witches' Brew. Read this file first. All 2,880 evaluations in the matching-transform study and all 1,440 evaluations in the crossed-transform study are present and passed the protocol and coverage checks.

The strongest result is that the value of adaptation depends on the victim's actual preprocessing and its inference policy. Resizing-aware poison can be very effective when the guess is correct. Guessing JPEG when the victim resizes loses much of that benefit. The transfer is asymmetric, so the reverse guess has a different outcome.

**How this relates to the paper.** Witches' Brew creates small changes to selected training images so that a model trained on them assigns one chosen test image to the attacker's chosen wrong class. Brewing aligns the parameter gradients of the poisoned training images with the gradient of the desired wrong prediction. The poisoned training labels stay unchanged. Our experiment changes the preprocessing seen during brewing and then trains fresh victim models. [Witches' Brew](https://arxiv.org/html/2009.02276v2)

We write A for the transform the attacker expects and B for the transform the victim actually uses. For every poisoned image, the victim trains on B(x + Δ). The transform acts on the whole image after adding the poison. At inference, the victim receives either the original target x_t or the transformed target B(x_t).

We tested two adaptive brewing objectives. The original-target version matches the target gradient at x_t. The transformed-target version matches it at A(x_t). This distinction matters when A and B differ. In that version, a wrong guess changes both the training transform anticipated during brewing and the target image used in the brewing objective.

**Terms used in the tables.**

- Ordinary poison is brewed with identity preprocessing. The victim can still transform it afterward, giving B(x + Δ_R) during training.
- Adaptive poison is brewed through the attacker's expected preprocessing, A(x + Δ).
- Ordinary, no C is the undefended reference. The poison is ordinary, the victim trains on x + Δ_R, and inference uses original images. The dashed 80% line in graph 1 refers to this setting.
- Attack success rate is the fraction of target–seed evaluations where the attacker's chosen class is the top prediction.
- Intended-label confidence is the mean probability assigned to that class. Confidence and success are separate measurements.
- Clean control accuracy is the overall accuracy of a separate, unpoisoned model under the same training and inference preprocessing. The code excludes the chosen target from this accuracy calculation, leaving 9,999 CIFAR-10 test images for each case.

**The experiment size.** We used 20 distinct target cases and three victim seeds per target. Conditions are paired on target, poison-image selection and victim seed. Each table cell therefore contains 60 target–seed evaluations. The architecture is ResNet18-16 on CIFAR-10. The suffix 16 denotes the base channel width. Victims train for 40 epochs. Brewing uses 250 iterations, one restart, a 1% poison budget and a perturbation bound of 16/255 before preprocessing.

The transforms are antialiased bilinear resizing from 32×32 to 24×24 and back to 32×32, JPEG at quality 75 with 4:2:0 chroma subsampling, and brightness/contrast/saturation jitter of strength 0.2. Jitter factors are fixed for each image. The attacker knows those factors in a correctly guessed jitter condition. JPEG uses the actual codec in every forward pass and an approximate gradient during brewing.

All poisons share one frozen clean brewing model. The crossed study reused the exact saved adaptive perturbations and trained 720 additional victim models. The earlier Mac pilot is separate from these results. Multiple conditions reuse compatible models, and each victim is evaluated on both original and transformed test images.

**When the attacker correctly predicts B.** Every poison cell below shows success rate / mean intended-label confidence. The clean control column measures the victim's normal classification accuracy without poisoning. With no preprocessing at either stage, ordinary poison achieved 80.0% success and 77.2% confidence, while clean control accuracy was 88.92%.

| Victim preprocessing | Transform | Clean control accuracy | Ordinary | Adaptive, original target | Adaptive, transformed target |
|---|---|---:|---:|---:|---:|
| Training only | Resize | 67.15% | 16.7% / 15.5% | 88.3% / 82.9% | 35.0% / 32.5% |
| Training only | JPEG | 86.99% | 8.3% / 8.5% | 21.7% / 22.0% | 21.7% / 20.7% |
| Training only | Jitter | 88.96% | 85.0% / 80.5% | 80.0% / 76.9% | 80.0% / 73.3% |
| Training and inference | Resize | 87.69% | 26.7% / 26.9% | 23.3% / 24.9% | 60.0% / 54.2% |
| Training and inference | JPEG | 85.49% | 8.3% / 8.9% | 16.7% / 22.5% | 30.0% / 29.7% |
| Training and inference | Jitter | 88.69% | 86.7% / 80.1% | 85.0% / 75.7% | 83.3% / 75.8% |

![Attack success with a correct transform guess](Graphs/01-correct-transform.png)

For training-only resizing, ordinary poison succeeded in 10 of 60 runs, while original-target adaptation succeeded in 53 of 60. The paired success gain was 71.7 percentage points, with a 95% bootstrap interval from 56.7 to 85.0. Its confidence gain was positive for all 20 target cases after averaging the three seeds within each target.

When the victim also resized at inference, the preferred brewing target changed. Original-target adaptation achieved 23.3% success, while transformed-target adaptation achieved 60.0%. Against ordinary poison, the latter gained 33.3 success points, with an interval from 16.7 to 50.0. Predicting the transform alone was insufficient here. The brewing target also needed to reflect what the victim would see at inference.

There is a utility cost to consider. Training-only resizing reduced clean control accuracy to 67.15%. Applying resizing at both stages recovered it to 87.69%. The strong attack against training-only resizing therefore occurs in a pipeline that already has a large mismatch between its training images and its inference images.

JPEG reduced ordinary attack success to 8.3% under both inference policies. Adaptation recovered some success. The highest adaptive rate was 21.7% for training-only JPEG and 30.0% when JPEG was also used at inference. JPEG retained the lowest adaptive success rates among the three tested transforms under this brewing recipe.

Fixed jitter offered little protection against ordinary poison, which succeeded in 85.0% or 86.7% of runs. Our predeclared primary comparison was original-target adaptation versus ordinary poison with jitter at training only. Confidence changed by −3.61 percentage points, with a 95% interval from −9.02 to +0.74. Success changed from 85.0% to 80.0%. The larger cohort gives no evidence of the improvement suggested by the small pilot.

![Confidence changes with a correct transform guess](Graphs/04-matched-confidence.png)

**When the attacker guesses the wrong transform.** The next table uses original brewing targets and original images at inference. Only training images are preprocessed by the victim. Bold entries are correct transform guesses. All values are attack success rates.

| Attacker's brewing assumption | Victim uses resize | Victim uses JPEG | Victim uses jitter |
|---|---:|---:|---:|
| Ordinary poison | 16.7% | 8.3% | 85.0% |
| Resize | **88.3%** | 16.7% | 28.3% |
| JPEG | 13.3% | **21.7%** | 26.7% |
| Jitter | 20.0% | 5.0% | **80.0%** |

The JPEG → resize entry is 13.3%, versus 88.3% for resize → resize. That is a loss of 75.0 points, with a paired interval from −88.3 to −60.0. The reverse direction behaves differently. Resize → JPEG achieved 16.7%, versus 21.7% for JPEG → JPEG. Its −5.0-point difference has an interval from −13.3 to +1.7, so this experiment leaves substantial uncertainty about that smaller difference.

A poison specialized for JPEG also transferred poorly to a jitter victim. It reached 26.7%, compared with 80.0% for jitter-aware poison and 85.0% for ordinary poison. Specializing for an incorrect defense can therefore be substantially worse than using ordinary poison.

The following table uses transformed brewing targets and applies the victim's own transform at inference. A poison brewed under guess A uses A(x_t) during brewing. The victim is evaluated on B(x_t).

| Attacker's brewing assumption | Victim uses resize | Victim uses JPEG | Victim uses jitter |
|---|---:|---:|---:|
| Ordinary poison | 26.7% | 8.3% | 86.7% |
| Resize | **60.0%** | 18.3% | 20.0% |
| JPEG | 11.7% | **30.0%** | 20.0% |
| Jitter | 15.0% | 10.0% | **83.3%** |

Here, correctly anticipated resizing reached 60.0% success. JPEG-aware and jitter-aware poisons achieved 11.7% and 15.0% against that same resize victim. Their paired differences from the matching adaptive reference were −48.3 points [−63.3, −33.3] and −45.0 points [−60.0, −31.7].

The complete four-panel figure also includes the two mismatched inference assumptions. It lets you inspect what happens when the attacker brews for an original target but the victim transforms it, or brews for a transformed target but the victim receives the original.

![All combinations of transform guess, brewing target and inference preprocessing](Graphs/02-transfer-matrices.png)

**How to read the uncertainty.** In the next graph, each point compares a wrong guess with the correct transform guess while keeping the victim's training transform, inference policy and original/transformed brewing mode fixed. Negative differences favor the correct guess. In the transformed-target mode, changing the guess also changes the target transform used in the brewing objective.

![Paired changes in success after a wrong transform guess](Graphs/03-wrong-guess-penalty.png)

Every mismatched condition had a lower mean success rate than its corresponding matched adaptive reference. Several intervals include zero, so the strength of the evidence varies by direction. We average the three victim seeds within each target and bootstrap the 20 targets. The 60 evaluations in one cell include repeated runs of the same targets.

The color-jitter confidence comparison was the sole predeclared primary test in the first study. The resizing, JPEG and crossed-transform comparisons are exploratory. Their intervals are unadjusted for multiple comparisons. The conclusions are conditional on this architecture, these transform settings, one brewing model and the selected targets. The experiment measures transfers between these three exact transforms. Sensitivity to JPEG quality, resize size or independently sampled jitter factors would require additional measurements.

**Why the inference policy matters.** The paper's gradient-matching idea gives a local explanation. A small training update in the direction of the poisoned-data gradient changes the target's intended-label loss according to the inner product of that training gradient and the target gradient. B changes the training input, and the inference transform changes the target input. Matching the gradient at the deployed input is therefore the objective implied by the attack. The eventual success rate also depends on how that alignment transfers from the fixed brewing model through victim training.

For an attacker, the results show a benefit to identifying both the training transform and the inference policy. They also show a cost to over-specializing when that prediction is wrong. For a defender, success against ordinary poison can overstate protection when the attacker knows the pipeline. Among these settings, JPEG retained more protection after adaptation, and fixed jitter retained normal classification accuracy while offering little protection against this attack.

**Files in this folder.**

| Location | Contents |
|---|---|
| Graphs | Four figures in PNG for reading and SVG for reuse in a report |
| Tables/all_evaluations.csv | All 4,320 evaluation records, with explicit guessed, training and inference transforms and a checkpoint path |
| Tables/checkpoint_index.csv | One record per model checkpoint (1,732), including its SHA-256 hash, epoch, seed and training transform |
| Tables/matched_conditions.csv | The complete matching-transform comparison, including the no-training-preprocessing arms |
| Tables/crossed_conditions.csv | All 24 crossed conditions, with success, confidence and paired differences against matching adaptive and ordinary poison |
| Results | Verified reports, coverage records, evaluation JSON/CSV and summaries for each study |
| Protocol | Frozen study plans, software environments, target selections and seeds (the machine-assignment groups are labelled worker-1 to worker-4) |
| Code/Frozen | The worker code of each study, without the official `forest/` package (see below). It is the code that ran, except that `cluster_common.py` had its default login, machine names and domain replaced by placeholders, so its hash no longer matches `release_files` in `Protocol/*/study.json` |
| Code/Tests | Synthetic tests of the transforms and the experiment pipeline (need PyTorch and the official `forest/` package) |
| Code/shared_surrogate.pt | The frozen clean ResNet18-16 brewing model shared by all poisons (2.8 MB) |
| Code/forest_changes.patch | Changes to the official code: MPS support and DataLoader fixes for macOS, no effect on Linux with CUDA |

The labels worker-1 to worker-4 (column `host_group`, folder names in `checkpoint_path`, keys of `assignments`) identify the original assignment groups of target cases; they replace the names of the machines used. Machine-specific material (worker logs, per-machine configurations, machine routing, and the controller that launched and monitored the runs over SSH) is not included. Because of these replacements, the `study_id` of each frozen plan and the `reference_sha256` of the crossed study were recomputed. CSV probability, accuracy and rate columns use fractions from 0 to 1. Multiply by 100 to express them as percentages. Paired differences and intervals in the JSON summaries use the same fractional units.

**Not in this repository.** The full archive (about 10 GB) is kept outside git: the 1,732 victim checkpoints (9.2 GB; final epoch-40 states with weights, optimizer, scheduler, statistics and random-generator state), the 140 poison files (823 MB; 20 ordinary and 120 adaptive), the CIFAR-10 batch files, the per-evaluation JSON files (every row is also in `Results/*/results.json`), and the archive's own hash manifest and check script. The `checkpoint_path` column of `Tables/all_evaluations.csv` points into that archive (with the machine folders relabelled worker-1 to worker-4; `model_path` keeps only the checkpoint file name), and `Tables/checkpoint_index.csv` holds the hashes to check a copy of it.

**Rebuild the tables and figures.** This uses only the saved evaluation records, with NumPy and Matplotlib (Python 3.12+):

```bash
pip install -r requirements-analysis.txt
python analyze.py
```

**Rerun the GPU studies.** This experiment does not use `wb/`. It runs on the official code
(https://github.com/JonasGeiping/poisoning-gradient-matching, commit `90bd7d2`) with `Code/forest_changes.patch`:

```bash
git clone https://github.com/JonasGeiping/poisoning-gradient-matching.git
cd poisoning-gradient-matching
git checkout 90bd7d2
git apply <this folder>/Code/forest_changes.patch
cp <this folder>/Code/Frozen/Transfer/*.py .
cp <this folder>/Code/Tests/*.py tests/
```

The controller that prepared each study session and launched, monitored and collected the runs over SSH is not included: it was specific to the machines used. `cluster_worker.py` runs one assignment group from a prepared session folder. `Code/shared_surrogate.pt` is the exact brewing model file the workers loaded (its hash is under `release_files` in `Protocol/*/study.json`). It was built from the Mac pilot's clean checkpoint, which is not in this repository. The CUDA software environment of the runs is recorded in `Protocol/*/environment_lock.json`.
