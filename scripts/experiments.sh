#!/usr/bin/env bash
# Definition of the experiments (sourced by run_all.sh, run_parallel.sh and run_cases.sh).
#
#   experiment_args NAME  -> prints the extra command-line flags of experiment NAME
#   experiment_reuses_surrogate NAME -> "yes" if the experiment can reuse the clean surrogate
#                                       trained by the 'baseline' experiment for the same case
#
# All experiments use the 10 cases of Table 4 and the paper's defaults unless stated otherwise:
# ResNet-18, eps = 16, budget 1% (500 poisons), R = 8 restarts, M = 250 steps, 8 victims per case.

# Output folder of every run launched through run_all.sh / run_parallel.sh / run_cases.sh (default runs/). Never
# point it to results/: that folder holds the published results, and their poisons / surrogates are not shipped.
WB_RESULTS_DIR="${WB_RESULTS_DIR:-runs}"
PAPER_KEYS="2000000000 2100000000 2110000000 2111000000 2111100000 2111110000 2111111000 2111111100 2111111110 2111111111"

experiment_args () {
  case "$1" in
    # ---------------- the reproduction itself ----------------------------------------------
    baseline)         echo "" ;;                                   # Table 2 (90.00 +- 3.87), Table 1 last row (91.25)
    baseline_R1)      echo "--restarts 1" ;;                       # inset of Sec. 5.1: R=1, K=1 (~90%)
    # ---------------- ablations of the paper -----------------------------------------------
    no_diff_aug)      echo "--no_paugment" ;;                      # Table 1 row 2: 32.50 +- 12.27
    no_aug_anywhere)  echo "--no_paugment --noaugment" ;;          # Table 1 row 1: 100.00 +- 0.00
    euclidean)        echo "--loss SE" ;;                          # Table 8: 61.25 +- 9.75
    steps50)          echo "--attackiter 50" ;;                    # Table 8: 40.00 +- 10.87
    cw_loss)          echo "--target_criterion cw" ;;              # Table 8: 77.50 +- 9.32
    ensemble4)        echo "--ensemble 4" ;;                       # inset of Sec. 5.1 (R=8, K=4): ~1.00
    inset_R1_K4)      echo "--restarts 1 --ensemble 4" ;;          # inset of Sec. 5.1 (R=1, K=4): ~0.99
    inset_R1_K2)      echo "--restarts 1 --ensemble 2" ;;          # inset of Sec. 5.1 (R=1, K=2): ~0.95
    inset_R8_K2)      echo "--ensemble 2" ;;                       # inset of Sec. 5.1 (R=8, K=2): ~0.99
    ensemble8_no_diff_aug) echo "--ensemble 8 --no_paugment" ;;    # Table 1 row 3: 78.75 +- 11.77 (victims WITH
                                                                   # aug.: the printed "x" is taken as a typo, see README)
    convnet_eps32)    echo "--net ConvNet64 --eps 32" ;;           # Table 2 row 1: 86.25 +- 9.43
    # ---------------- natural extensions (not numbers of the paper; defined, not run) ------------
    eps8)             echo "--eps 8" ;;                            # harder threat model
    budget05)         echo "--budget 0.005" ;;                     # 250 poisons
    transfer_vgg11)   echo "--vnet VGG11" ;;                       # brew on ResNet-18, victim VGG11 (cf. Table 3)
    transfer_mobilenet) echo "--vnet MobileNetV2" ;;               # brew on ResNet-18, victim MobileNetV2
    dp_defense)       echo "--gradient_clip 1 --gradient_noise 0.001" ;;   # Fig. 4b style defense
    # ---------------- victims trained from scratch with an explicit gradient penalty (paper schedule; all log the alignment) ----
    # lr_step_ref = baseline again (same poisons, same victim seeds, schedule 0.1, x0.1 at 14/24/35), with the
    # alignment logs: the reference without penalty of the experiments below.
    lr_step_ref)      echo "--log_alignment 20" ;;
    # The penalty lambda |grad L_b|^2 is switched on at the FIRST lr drop (epoch 14): from epoch 0 at lr 0.1 it
    # collapses the network (loss 100-500 in epoch 0, then 10-12 % accuracy, for lambda 0.225 and 0.45).
    scratch_gpen0225) echo "--dynamics_from 14 --grad_penalty 0.225 --log_alignment 20" ;;
    scratch_gpen045)  echo "--dynamics_from 14 --grad_penalty 0.45 --log_alignment 20" ;;
    scratch_gpen1)         echo "--dynamics_from 14 --grad_penalty 1.0 --log_alignment 20" ;;
    # ---------------- ADAPTIVE attacker against the penalty defense ------------------------------------------------------------
    # Victims exactly as scratch_gpen045 (paired: same victim seeds, penalty 0.45 from epoch 14).
    # adapt_gpen045_sur: the attacker brews on a surrogate trained WITH the defense (same seed as the baseline
    # surrogate);
    # adapt_gpen045_sur1 / _sur0225: the surrogate is trained with a WRONG penalty (1.0 / 0.225) against the
    # lambda-0.45 victims;
    # adapt_gpen1_sur: a stronger defense (lambda 1.0, reference scratch_gpen1) against a surrogate trained with it;
    # adapt_sur_vs_std: the poisons of adapt_gpen045_sur against victims WITHOUT the penalty (victims only, paper
    # schedule; paired with lr_step_ref: same victim seeds).
    adapt_gpen045_sur)  echo "--surrogate_grad_penalty 0.45 --surrogate_dynamics_from 14 --dynamics_from 14 --grad_penalty 0.45 --log_alignment 20" ;;
    adapt_gpen045_sur0225) echo "--surrogate_grad_penalty 0.225 --surrogate_dynamics_from 14 --dynamics_from 14 --grad_penalty 0.45 --log_alignment 20" ;;
    adapt_gpen045_sur1)    echo "--surrogate_grad_penalty 1.0 --surrogate_dynamics_from 14 --dynamics_from 14 --grad_penalty 0.45 --log_alignment 20" ;;
    adapt_gpen1_sur)       echo "--surrogate_grad_penalty 1.0 --surrogate_dynamics_from 14 --dynamics_from 14 --grad_penalty 1.0 --log_alignment 20" ;;
    adapt_sur_vs_std)      echo "--log_alignment 20" ;;
    *) echo "UNKNOWN_EXPERIMENT" ;;
  esac
}

experiment_reuses_poisons () {
  # Experiments that change ONLY the victim reuse the poisons of the same case brewed by another experiment
  # (prints its name, passed as --poisons_from; "no" = brew): no brewing, and the comparison is fully paired
  # (same poisons, same victim seeds).
  case "$1" in
    transfer_vgg11|transfer_mobilenet|dp_defense|lr_step_ref|scratch_gpen0225|scratch_gpen045|\
    scratch_gpen1) echo "baseline" ;;
    adapt_sur_vs_std) echo "adapt_gpen045_sur" ;;
    *) echo "no" ;;
  esac
}

experiment_reuses_surrogate () {
  # Experiments that change only the attack (or only the victim) can reuse the baseline's clean
  # ResNet-18 of the same case: this saves one training per case and makes the comparison paired.
  case "$1" in
    baseline_R1|no_diff_aug|euclidean|steps50|cw_loss|eps8|budget05|transfer_vgg11|transfer_mobilenet|\
    dp_defense|ensemble4|inset_R1_K4|inset_R1_K2|inset_R8_K2|ensemble8_no_diff_aug|lr_step_ref|\
    scratch_gpen0225|scratch_gpen045|scratch_gpen1|adapt_sur_vs_std) echo "yes" ;;
    *) echo "no" ;;
  esac
}

surrogate_paths () {
  # surrogate_paths KEY K [SOURCE] -> the K surrogates (of experiment SOURCE, default baseline, under $WB_RESULTS_DIR)
  # an experiment of case KEY brews on: the baseline surrogate of
  # KEY first, then those of the next cases of PAPER_KEYS (cyclically). They are independently trained clean
  # ResNet-18s (same data, different seeds), i.e. an ensemble as in the paper. K = 1 -> the case's own surrogate.
  local key="$1" k="${2:-1}" src="${3:-baseline}" keys i start out=""
  read -r -a keys <<< "$PAPER_KEYS"
  for i in "${!keys[@]}"; do [ "${keys[$i]}" = "$key" ] && start=$i; done
  for ((i = 0; i < k; i++)); do
    out+="${WB_RESULTS_DIR}/${src}/case_${keys[$(( (start + i) % ${#keys[@]} ))]}/clean_model_0.pt "
  done
  echo "$out"
}

experiment_ensemble_size () {
  # number of brewing networks K of an experiment (from its --ensemble flag; 1 if absent)
  local k
  k=$(experiment_args "$1" | sed -n 's/.*--ensemble \([0-9]*\).*/\1/p')
  echo "${k:-1}"
}
