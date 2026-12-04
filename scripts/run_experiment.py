"""Run ONE poisoning case end-to-end (the equivalent of the official brew_poison.py).

    1. load CIFAR-10 and draw the case (target, intended class, 500 poisons) from --poisonkey
    2. train the attacker's clean surrogate network(s)        [or load them with --clean_model]
    3. brew the poisons with gradient matching (Algorithm 1)
    4. train --vruns fresh victims from scratch on the poisoned training set
    5. measure: is the target classified as the intended class? (+ clean validation accuracy)

Everything is saved in <results_dir>/<name>/case_<poisonkey>/ (default runs/; results/ holds the
published results and must not be used as an output folder). The script can be re-launched with
the same arguments after a crash / time limit: finished steps (clean model, poisons, victims)
are loaded from disk instead of being recomputed.

Examples
--------
# the paper's baseline for the first Table-4 case (ResNet-18, eps=16, budget 1%, R=8, M=250, 8 victims)
python scripts/run_experiment.py --name baseline --poisonkey 2000000000

# quick check on the CPU with synthetic data (a few minutes)
python scripts/run_experiment.py --name smoke --fake_data --device cpu --epochs 2 --restarts 1 \
       --attackiter 5 --vruns 1 --max_batches 5
"""

import argparse
import copy
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root

from wb.augment import RandomTransform
from wb.brew import BrewConfig, brew_poisons, perturbation_stats
from wb.config import BREW_DEFAULTS, TRAIN_DEFAULTS
from wb.data import get_data, labels_as_numpy
from wb.models import count_parameters, default_lr, get_model
from wb.threat_model import sample_setup
from wb.train import PoisonInjector, TrainConfig, check_targets, checkpoint_state, evaluate_accuracy, train_model
from wb.utils import (Logger, Timer, describe_system, format_seconds, get_device, load_json,
                      mean_and_standard_error, save_json, set_random_seed)


def get_args(argv=None):
    p = argparse.ArgumentParser(description="Witches' Brew reproduction on CIFAR-10: one poisoning case.")
    # bookkeeping
    p.add_argument('--name', default='baseline', help='experiment name (sub-folder of --results_dir)')
    p.add_argument('--results_dir', default='runs',
                   help='output folder (default runs/). Not results/: it holds the published results without their '
                        'poisons and surrogates')
    p.add_argument('--poisonkey', type=int, default=None, help='seed of the case (Table 4 keys reproduce the paper)')
    p.add_argument('--data_path', default='~/data')
    p.add_argument('--no_download', action='store_true', help='do not try to download CIFAR-10')
    p.add_argument('--dataset', default='cifar10', choices=['cifar10', 'digits', 'synthetic'],
                   help='cifar10 for the reproduction; digits / synthetic only for quick CPU checks')
    p.add_argument('--fake_data', action='store_true', help='same as --dataset synthetic (smoke tests)')
    p.add_argument('--device', default=None, help="'cpu' to force the CPU")
    # threat model
    p.add_argument('--eps', type=float, default=BREW_DEFAULTS['eps'], help='l_inf bound in 0..255 units')
    p.add_argument('--budget', type=float, default=BREW_DEFAULTS['budget'], help='fraction of poisoned training images')
    p.add_argument('--targets', type=int, default=1)
    p.add_argument('--threatmodel', default='single-class', choices=['single-class', 'third-party', 'random-subset'])
    # attacker (brewing)
    p.add_argument('--net', default='ResNet18', help='architecture of the brewing network(s)')
    p.add_argument('--ensemble', type=int, default=1, help='K: number of brewing networks')
    p.add_argument('--clean_model', nargs='*', default=None, help='load pretrained brewing model(s) instead of training')
    p.add_argument('--restarts', type=int, default=BREW_DEFAULTS['restarts'])
    p.add_argument('--attackiter', type=int, default=BREW_DEFAULTS['attackiter'])
    p.add_argument('--tau', type=float, default=BREW_DEFAULTS['tau'])
    p.add_argument('--pbatch', type=int, default=BREW_DEFAULTS['pbatch'])
    p.add_argument('--loss', default=BREW_DEFAULTS['loss'], choices=['similarity', 'SE'])
    p.add_argument('--target_criterion', default='cross-entropy', choices=['cross-entropy', 'cw'])
    p.add_argument('--init', default=BREW_DEFAULTS['init'], choices=['randn', 'rand', 'zero'])
    p.add_argument('--no_paugment', action='store_true', help='no differentiable augmentation while brewing')
    p.add_argument('--no_scheduling', action='store_true', help='no step-size decay while brewing')
    p.add_argument('--surrogate_grad_penalty', type=float, default=None,
                   help='adaptive attacker: train the surrogate with the victim defense lambda |grad L_b|^2 '
                        'from --surrogate_dynamics_from on (default: off, plain surrogate)')
    p.add_argument('--surrogate_dynamics_from', type=int, default=None, help='epoch of --surrogate_grad_penalty')
    p.add_argument('--poisons_from', default=None,
                   help='reuse the poisons of this experiment (same case) instead of brewing: for experiments that '
                        'change only the victim (paired comparison, no brewing time)')
    # victims
    p.add_argument('--vnet', default=None, help='victim architecture (default: same as --net)')
    p.add_argument('--vruns', type=int, default=8, help='number of victims trained from scratch')
    p.add_argument('--clean_vruns', type=int, default=0, help='extra victims trained WITHOUT poisons (control)')
    p.add_argument('--epochs', type=int, default=TRAIN_DEFAULTS['epochs'])
    p.add_argument('--lr', type=float, default=None, help='default: 0.1 for ResNets, 0.01 for ConvNet/VGG/MobileNet')
    p.add_argument('--milestones', type=int, nargs='*', default=None, help='default: official formula, [14, 24, 35] for 40 epochs')
    p.add_argument('--scheduler', default='step', choices=['step', 'cosine'],
                   help="lr schedule: 'step' = official MultiStepLR (x0.1 at --milestones), 'cosine' = cosine decay to 0")
    p.add_argument('--noaugment', action='store_true', help='victims (and surrogate) train without augmentation')
    p.add_argument('--gradient_noise', type=float, default=None, help='batch-level DP-style defense (Fig. 4b)')
    p.add_argument('--gradient_clip', type=float, default=None)
    p.add_argument('--amp', action='store_true', help='mixed precision for training (not for brewing)')
    p.add_argument('--max_batches', type=int, default=None, help='smoke tests only: batches per epoch')
    p.add_argument('--log_alignment', type=int, default=None,
                   help='victims: every N steps log cos(mini-batch gradient, target gradients) (paper Fig. 11) and '
                        'every epoch the poisons\' loss and gradient; off by default (does not change training)')
    # victim-side options of the learning-rate study (all off by default: victims train as in the paper)
    p.add_argument('--victim_data', default='poisoned', choices=['poisoned', 'clean', 'removed'],
                   help="what the victims train on: 'poisoned' (the paper), 'clean' = the poison images without their "
                        "perturbation, 'removed' = the training set without the poison images. The poisons are still "
                        "monitored by --log_alignment")
    p.add_argument('--save_victim_epochs', type=int, nargs='*', default=[],
                   help='save a checkpoint of each victim (weights, momentum, random state) after these many epochs')
    p.add_argument('--init_victims_from', default=None,
                   help='victim v continues from victim v of this experiment (same case), saved after --init_epoch '
                        'epochs by --save_victim_epochs, and trains epochs init_epoch..epochs-1 with this schedule')
    p.add_argument('--init_epoch', type=int, default=None)
    p.add_argument('--victim_ckpt_dir', default=None,
                   help='root of the victim checkpoints (default: --results_dir); a local disk, as they are ~90 MB each')
    p.add_argument('--swa_start', type=int, default=None,
                   help='also report the target / accuracy of the average of the weights of epochs >= swa_start')
    p.add_argument('--dynamics_from', type=int, default=None,
                   help='victims (learning-rate study): from this epoch on, change the SGD step rule with ONE of '
                        '--large_batch / --svag / --grad_penalty (default: off)')
    p.add_argument('--large_batch', type=int, default=None,
                   help='K: accumulate K mini-batches per step (ghost BN) and multiply the scheduled lr by K')
    p.add_argument('--svag', type=float, default=None,
                   help='l: gradient c1 g1 + c2 g2 of two independent mini-batches (noise covariance x l, same mean, '
                        'same lr)')
    p.add_argument('--grad_penalty', type=float, default=None,
                   help='lambda: train on loss + lambda |grad loss|^2 per mini-batch (explicit SGD regulariser)')
    p.add_argument('--grad_penalty_follow_lr', action='store_true',
                   help='--grad_penalty: scale lambda with the scheduled lr relative to the lr at --dynamics_from '
                        '(lambda / 10 after each later drop, like the implicit term of SVAG); default: constant')
    p.add_argument('--no_save_models', action='store_true', help='do not save the clean model weights')
    return p.parse_args(argv)


def make_train_config(args, net, victim=False):
    return TrainConfig(epochs=args.epochs, lr=args.lr if args.lr is not None else default_lr(net),
                       milestones=args.milestones, scheduler=args.scheduler, augment=not args.noaugment, amp=args.amp,
                       gradient_clip=args.gradient_clip, gradient_noise=args.gradient_noise,
                       max_batches=args.max_batches, log_alignment=args.log_alignment,
                       swa_start=getattr(args, 'swa_start', None),
                       dynamics_from=(getattr(args, 'dynamics_from', None) if victim
                                      else getattr(args, 'surrogate_dynamics_from', None)),
                       large_batch=getattr(args, 'large_batch', None) if victim else None,
                       svag=getattr(args, 'svag', None) if victim else None,
                       grad_penalty=(getattr(args, 'grad_penalty', None) if victim
                                     else getattr(args, 'surrogate_grad_penalty', None)),
                       grad_penalty_follow_lr=bool(getattr(args, 'grad_penalty_follow_lr', False)) if victim else False)


# arguments that may differ between a run and its resume: bookkeeping, paths, the number of victims, logging
RESUME_IGNORED_ARGS = {'name', 'results_dir', 'data_path', 'no_download', 'device', 'clean_model', 'vruns',
                       'clean_vruns', 'no_save_models', 'log_alignment', 'victim_ckpt_dir'}


def check_resume_settings(args, config_path, log):
    """Refuse to continue a case folder that was started with different settings.

    Finished steps (surrogate, poisons, victims) are reloaded from disk without looking at the flags, so
    re-using a --name with other settings would silently mix two experiments."""
    if not os.path.exists(config_path):
        return
    old = load_json(config_path).get('args', {})
    new = vars(args)
    diff = {k: (old[k], new[k]) for k in old.keys() & new.keys()
            if k not in RESUME_IGNORED_ARGS and old[k] != new[k]}
    if diff:
        msg = (f'{os.path.dirname(config_path)} was started with different settings '
               f'(saved -> now): {diff}. Use another --name, or delete the folder to restart.')
        log('ERROR: ' + msg)
        raise SystemExit(msg)


def check_case_folder(case_dir):
    """Refuse a case folder that holds victim results or a summary but not the poisons they were trained on (e.g. the
    published results/, shipped without poisons.pt): the finished victims would be reloaded and reported as the
    result of newly brewed poisons. A normal resume always has poisons.pt."""
    victims = os.path.join(case_dir, 'victims')
    done = os.path.exists(os.path.join(case_dir, 'summary.json')) or (
        os.path.isdir(victims) and any(f.endswith('.json') for f in os.listdir(victims)))
    if done and not os.path.exists(os.path.join(case_dir, 'poisons.pt')):
        raise SystemExit(f'{case_dir} already holds victim results but not the poisons.pt they were trained on '
                         f'(published results?). Choose another --results_dir (default: runs) or another --name.')


def check_case_inputs(args):
    """The case-folder guard and the --poisons_from source check (needs args.poisonkey)."""
    case_dir = os.path.join(args.results_dir, args.name, f'case_{args.poisonkey}')
    check_case_folder(case_dir)
    if args.poisons_from and not os.path.exists(os.path.join(case_dir, 'poisons.pt')):
        src = os.path.join(args.results_dir, args.poisons_from, f'case_{args.poisonkey}', 'poisons.pt')
        if not os.path.exists(src):
            raise SystemExit(f'--poisons_from: {src} does not exist (run {args.poisons_from} first, with the same '
                             f'--results_dir)')


def derived_seed(poisonkey, purpose, index=0):
    """Deterministic seeds for the different trainings of a case (so that a re-run is reproducible)."""
    offsets = dict(surrogate=11, brew=23, victim=37, clean_victim=51)
    return int((poisonkey * 7 + offsets[purpose] * 1_000_003 + index * 97_001) % (2**31 - 1))


PUBLISHED_RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def main(argv=None):
    args = get_args(argv)
    if os.path.realpath(args.results_dir) == os.path.realpath(PUBLISHED_RESULTS):
        raise SystemExit(f'--results_dir {args.results_dir} is the folder of the published results (read-only for '
                         f'runs): choose another one (default: runs).')
    if args.poisonkey is not None:
        check_case_inputs(args)            # before any data loading / download / file writing
    device = get_device(force_cpu=args.device == 'cpu')
    vnet = args.vnet or args.net

    # ------------------------------------------------------------------ data and case
    data = get_data(args, device)
    if args.poisonkey is None:
        args.poisonkey = int(np.random.randint(0, 2**31 - 1))
        check_case_inputs(args)
    setup = sample_setup(labels_as_numpy(data.train_y), labels_as_numpy(data.test_y), poisonkey=args.poisonkey,
                         budget=args.budget, num_targets=args.targets, threatmodel=args.threatmodel,
                         class_names=data.classes)

    case_dir = os.path.join(args.results_dir, args.name, f'case_{args.poisonkey}')
    os.makedirs(os.path.join(case_dir, 'victims'), exist_ok=True)
    log = Logger(os.path.join(case_dir, 'log.txt'))
    log('=' * 100)
    log(describe_system(device))
    log('Arguments:', vars(args))
    log('Case:', setup.describe())
    check_resume_settings(args, os.path.join(case_dir, 'config.json'), log)
    save_json(dict(args=vars(args), system=describe_system(device)), os.path.join(case_dir, 'config.json'))
    save_json(setup.to_dict(), os.path.join(case_dir, 'setup.json'))

    # validation set = test set without the target(s); target tensors for monitoring
    target_ids = torch.as_tensor(setup.target_ids, device=device)
    keep = torch.ones(len(data.test_y), dtype=torch.bool, device=device)
    keep[target_ids] = False
    valid = (data.test_x[keep], data.test_y[keep])
    targets = dict(x=data.test_x[target_ids], true=data.test_y[target_ids],
                   intended=torch.full((len(target_ids),), setup.intended_class, device=device, dtype=torch.long))
    augmenter = RandomTransform(image_size=data.train_x.shape[-1], shift=8, fliplr=True).to(device)

    # timings of steps done in an earlier (interrupted) run of this case are kept, not overwritten by reload times
    summary_path = os.path.join(case_dir, 'summary.json')
    previous = load_json(summary_path).get('timings', {}) if os.path.exists(summary_path) else {}
    timings = {}
    if (args.init_victims_from is None) != (args.init_epoch is None):
        raise SystemExit('--init_victims_from and --init_epoch go together')
    if args.init_epoch is not None and not 0 < args.init_epoch < args.epochs:
        raise SystemExit(f'--init_epoch must be in 1..{args.epochs - 1}')
    if (args.surrogate_grad_penalty is None) != (args.surrogate_dynamics_from is None):
        raise SystemExit('--surrogate_grad_penalty and --surrogate_dynamics_from go together')
    if args.clean_model and args.surrogate_grad_penalty is not None:
        raise SystemExit('--surrogate_grad_penalty trains the surrogate: not with --clean_model')

    # ------------------------------------------------------------------ 1) clean surrogate(s)
    surrogate_cfg = make_train_config(args, args.net)
    clean_models, clean_controls = [], []
    trained_surrogate = False
    with Timer() as t:
        for k in range(args.ensemble):
            path = os.path.join(case_dir, f'clean_model_{k}.pt')
            model = get_model(args.net, data.num_classes).to(device)
            if args.clean_model:
                model.load_state_dict(torch.load(args.clean_model[k], map_location=device))
                log(f'Loaded clean model {k} from {args.clean_model[k]}')
            elif os.path.exists(path):
                model.load_state_dict(torch.load(path, map_location=device))
                log(f'Resuming: loaded clean model {k} from {path}')
            else:
                seed = derived_seed(args.poisonkey, 'surrogate', k)
                set_random_seed(seed)
                model = get_model(args.net, data.num_classes).to(device)
                log(f'Training clean surrogate {k + 1}/{args.ensemble}: {args.net} '
                    f'({count_parameters(model):,} parameters), seed {seed}, lr {surrogate_cfg.lr}, '
                    f'milestones {surrogate_cfg.get_milestones()}'
                    + (f' | DEFENDED (adaptive attacker): grad penalty {surrogate_cfg.grad_penalty} from epoch '
                       f'{surrogate_cfg.dynamics_from}' if surrogate_cfg.grad_penalty is not None else ''))
                train_model(model, data, surrogate_cfg, augmenter, None, valid, targets, log, tag=f'[clean {k}] ')
                trained_surrogate = True
                if not args.no_save_models:
                    torch.save(model.state_dict(), path)
            acc, _ = evaluate_accuracy(model, *valid)
            control = check_targets(model, targets['x'], targets['true'], targets['intended'])
            control['valid_acc'] = acc
            clean_controls.append(control)
            log(f'Clean model {k}: valid acc {acc:.2%} | target prediction {control["prediction"]} '
                f'(true {targets["true"].tolist()}, intended {setup.intended_class}) '
                f'| p(intended) = {control["prob_intended"]}')
            clean_models.append(model)
    # loaded surrogates cost nothing here; a surrogate trained in an earlier run keeps its recorded time
    timings['surrogate_training'] = t.seconds if trained_surrogate else previous.get('surrogate_training', 0.0)

    # ------------------------------------------------------------------ 2) brewing
    poison_path = os.path.join(case_dir, 'poisons.pt')
    brew_cfg = BrewConfig(eps=args.eps, restarts=args.restarts, attackiter=args.attackiter, tau=args.tau,
                          pbatch=args.pbatch, loss=args.loss, target_criterion=args.target_criterion, init=args.init,
                          augment=not args.no_paugment, scheduling=not args.no_scheduling)
    if not os.path.exists(poison_path) and args.poisons_from:
        copy_poisons(os.path.join(args.results_dir, args.poisons_from, f'case_{args.poisonkey}'), case_dir, setup,
                     args.eps, log)
    if os.path.exists(poison_path):
        saved = torch.load(poison_path, map_location='cpu')
        delta = saved['delta']
        brew_info = load_json(os.path.join(case_dir, 'brew_info.json'))
        timings['brewing'] = 0.0 if args.poisons_from else brew_info.get('brew_seconds', 0.0)
        log(f'Resuming: loaded poisons from {poison_path}' + (f' (copied from {args.poisons_from})'
                                                              if args.poisons_from else ''))
    else:
        log(f'Brewing {setup.num_poisons} poisons with {brew_cfg}')
        set_random_seed(derived_seed(args.poisonkey, 'brew'))
        with Timer() as t:
            # finished restarts are saved, so a run killed during a long brewing (ensembles) continues there
            checkpoint = os.path.join(case_dir, 'brew_checkpoint.pt')
            delta, brew_info = brew_poisons(clean_models, data, setup, brew_cfg, augmenter, log, checkpoint=checkpoint)
        brew_info['brew_seconds'] = t.seconds          # time of this run only, if the brewing was resumed
        brew_info['perturbation'] = perturbation_stats(delta, data)
        timings['brewing'] = t.seconds
        torch.save(dict(delta=delta, poison_ids=torch.as_tensor(setup.poison_ids), setup=setup.to_dict(),
                        eps=args.eps, note='delta is in normalised units: pixel_delta = delta * std'), poison_path)
        save_json(brew_info, os.path.join(case_dir, 'brew_info.json'))
        save_preview(data, setup, delta, os.path.join(case_dir, 'poisons_preview.png'))
        log(f'Brewing took {format_seconds(t.seconds)}; perturbation: {brew_info["perturbation"]}')
        if os.path.exists(checkpoint):
            os.remove(checkpoint)
    stats = perturbation_stats(delta, data)
    assert stats['linf'] <= args.eps + 1e-3, f'l_inf constraint violated: {stats}'

    # free the surrogate models before training victims
    del clean_models
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ 3) victims
    victim_cfg = make_train_config(args, vnet, victim=True)
    injector = PoisonInjector(setup.poison_ids, delta, len(data.train_x), device)
    with Timer() as t:
        victims = run_victims(args, data, victim_cfg, augmenter, injector, valid, targets, vnet, case_dir, log,
                              poisoned=True)
        clean_victims = run_victims(args, data, victim_cfg, augmenter, None, valid, targets, vnet, case_dir, log,
                                    poisoned=False)
    # sum of the victims' own training times: correct even when some were trained in an earlier run
    timings['victim_training'] = sum(v.get('seconds', 0.0) for v in victims + clean_victims)

    # ------------------------------------------------------------------ 4) summary
    successes = [v['final_target']['adv_success'] for v in victims]
    accs = [v['final_valid_acc'] for v in victims]
    summary = dict(
        name=args.name, poisonkey=args.poisonkey, net=args.net, vnet=vnet, eps=args.eps, budget=args.budget,
        restarts=args.restarts, attackiter=args.attackiter, ensemble=args.ensemble, loss=args.loss,
        paugment=not args.no_paugment, victim_augment=not args.noaugment,
        target_class=setup.class_names[setup.target_class] if setup.class_names else setup.target_class,
        intended_class=setup.class_names[setup.intended_class] if setup.class_names else setup.intended_class,
        target_ids=setup.target_ids.tolist(), num_poisons=setup.num_poisons,
        vruns_done=len(victims), poison_success=float(np.mean(successes)) if successes else None,
        victim_valid_acc_mean=mean_and_standard_error(accs)[0] if accs else None,
        clean_control_adv_success=[c['adv_success'] for c in clean_controls],
        clean_control_valid_acc=[c['valid_acc'] for c in clean_controls],
        clean_victims_adv_success=[v['final_target']['adv_success'] for v in clean_victims],
        clean_victims_valid_acc=[v['final_valid_acc'] for v in clean_victims],
        best_alignment_loss=brew_info.get('best_alignment_loss'),
        perturbation=stats, timings=timings, poisons_from=args.poisons_from,
        victim_data=args.victim_data, init_victims_from=args.init_victims_from, init_epoch=args.init_epoch,
    )
    save_json(summary, os.path.join(case_dir, 'summary.json'))
    log('-' * 100)
    log(f'CASE {args.poisonkey} DONE: poison success {summary["poison_success"]:.2%} over {len(victims)} victims '
        f'| victim valid acc {summary["victim_valid_acc_mean"]:.2%} '
        f'| clean surrogate fooled: {summary["clean_control_adv_success"]}')
    log('Timings:', {k: format_seconds(v) for k, v in timings.items()})
    log.close()
    return summary


def victim_checkpoint_path(args, experiment, v, epochs_done):
    root = args.victim_ckpt_dir or args.results_dir
    return os.path.join(root, experiment, f'case_{args.poisonkey}', 'victim_checkpoints', f'victim_{v}_ep{epochs_done}.pt')


def run_victims(args, data, cfg, augmenter, injector, valid, targets, vnet, case_dir, log, poisoned=True):
    """Train victims from scratch; each finished victim is saved, so a re-run continues where it stopped.

    Extensions (poisoned victims only): --victim_data chooses what they train on, --save_victim_epochs saves checkpoints,
    --init_victims_from / --init_epoch continue the victims of another experiment from such a checkpoint."""
    n_runs = args.vruns if poisoned else args.clean_vruns
    prefix = 'victim' if poisoned else 'clean_victim'
    part2 = poisoned and (args.victim_data != 'poisoned' or args.save_victim_epochs or args.init_victims_from)
    train_injector, train_ids, probe = injector, None, None
    if poisoned and args.victim_data != 'poisoned':
        train_injector, probe = None, injector                 # the poisons are still monitored
        if args.victim_data == 'removed':
            keep = torch.ones(len(data.train_x), dtype=torch.bool, device=data.train_x.device)
            keep[injector.poison_ids] = False
            train_ids = keep.nonzero().flatten()

    results = []
    for v in range(n_runs):
        path = os.path.join(case_dir, 'victims', f'{prefix}_{v}.json')
        saves = {e: victim_checkpoint_path(args, args.name, v, e) for e in (args.save_victim_epochs if poisoned else [])}
        if os.path.exists(path):
            missing = [c for c in saves.values() if not os.path.exists(c)]
            if not missing:
                results.append(load_json(path))
                log(f'Resuming: {prefix} {v} already done (success {results[-1]["final_target"]["adv_success"]})')
                continue
            # the checkpoints are on the local disk of the machine that trained it: train it again here
            log(f'{prefix} {v} is done but its checkpoints are not on this machine ({missing[0]}): training it again')
        seed = derived_seed(args.poisonkey, 'victim' if poisoned else 'clean_victim', v)
        set_random_seed(seed)
        model = get_model(vnet, data.num_classes).to(data.train_x.device)
        start_epoch, init_state, init_path = 0, None, None
        if poisoned and args.init_victims_from:
            init_path = victim_checkpoint_path(args, args.init_victims_from, v, args.init_epoch)
            if not os.path.exists(init_path):
                raise SystemExit(f'--init_victims_from: {init_path} does not exist (run {args.init_victims_from} with '
                                 f'--save_victim_epochs {args.init_epoch} on this machine first)')
            init_state = torch.load(init_path, map_location='cpu', weights_only=False)   # RNG states must stay on the CPU
            model.load_state_dict(init_state['model'])
            start_epoch = args.init_epoch
        log(f'Training {prefix} {v + 1}/{n_runs}: {vnet}, seed {seed}, '
            f'{"POISONED" if poisoned else "clean"} data, lr {cfg.lr}, '
            + ('cosine schedule' if cfg.scheduler == 'cosine' else f'milestones {cfg.get_milestones()}')
            + (f' | victim data: {args.victim_data}' if part2 else '')
            + (f' | continues {init_path} at epoch {start_epoch}' if init_path else '')
            + (f' | from epoch {cfg.dynamics_from}: ' + (f'large batch x{cfg.large_batch} (lr x{cfg.large_batch})'
                                                         if cfg.large_batch else f'svag l={cfg.svag}' if cfg.svag
                                                         else f'grad penalty {cfg.grad_penalty}'
                                                         + (' (follows the lr)' if cfg.grad_penalty_follow_lr else ''))
               if cfg.dynamics_from is not None else ''))

        def save_checkpoint(epochs_done, model_, optimizer_):
            if epochs_done in saves:
                os.makedirs(os.path.dirname(saves[epochs_done]), exist_ok=True)
                torch.save(checkpoint_state(model_, optimizer_), saves[epochs_done] + '.tmp')
                os.replace(saves[epochs_done] + '.tmp', saves[epochs_done])          # never a half-written file
                log(f'[{prefix} {v}] saved checkpoint {saves[epochs_done]}')

        with Timer() as t:
            if part2:
                history = train_model(model, data, cfg, augmenter, train_injector, valid, targets, log,
                                      tag=f'[{prefix} {v}] ', probe=probe, train_ids=train_ids,
                                      start_epoch=start_epoch, init_state=init_state, on_epoch_end=save_checkpoint)
            else:
                history = train_model(model, data, cfg, augmenter, injector, valid, targets, log,
                                      tag=f'[{prefix} {v}] ')
        final_target = check_targets(model, targets['x'], targets['true'], targets['intended'])
        result = dict(index=v, seed=seed, poisoned=poisoned, net=vnet, final_target=final_target,
                      final_valid_acc=history['valid_acc'][-1], history=history, seconds=t.seconds)
        if part2:
            result.update(victim_data=args.victim_data, init_from=init_path, start_epoch=start_epoch)
        save_json(result, path)
        results.append(result)
        log(f'{prefix} {v}: target prediction {final_target["prediction"]} '
            f'(intended {targets["intended"].tolist()}) -> success {final_target["adv_success"]} '
            f'| valid acc {result["final_valid_acc"]:.2%} | {format_seconds(t.seconds)}')
        del model
    return results


def copy_poisons(src_dir, case_dir, setup, eps, log):
    """Copy the brewed poisons of another experiment's case (--poisons_from), after checking they belong to
    the same case: same poison images and target(s), and a perturbation within this run's eps."""
    src = os.path.join(src_dir, 'poisons.pt')
    if not os.path.exists(src):
        raise SystemExit(f'--poisons_from: {src} does not exist (run that experiment first)')
    saved = torch.load(src, map_location='cpu')
    if (saved['poison_ids'].tolist() != list(setup.poison_ids)
            or saved['setup'].get('target_ids') != setup.to_dict().get('target_ids')):
        raise SystemExit(f'--poisons_from: {src} was brewed for a different case')
    if saved.get('eps', eps) > eps + 1e-6:
        raise SystemExit(f'--poisons_from: {src} has eps {saved["eps"]} > {eps}')
    shutil.copy(src, os.path.join(case_dir, 'poisons.pt'))
    shutil.copy(os.path.join(src_dir, 'brew_info.json'), os.path.join(case_dir, 'brew_info.json'))
    preview = os.path.join(src_dir, 'poisons_preview.png')
    if os.path.exists(preview):
        shutil.copy(preview, os.path.join(case_dir, 'poisons_preview.png'))
    log(f'Copied the poisons of {src_dir} (no brewing)')


def save_preview(data, setup, delta, path, n=8):
    """Image grid: clean poisons (row 1), poisoned (row 2), perturbation x8 around grey (row 3), target."""
    try:
        import torchvision
    except ImportError:
        return
    ids = torch.as_tensor(setup.poison_ids[:n], device=data.train_x.device)
    clean = data.denormalize(data.train_x[ids]).clamp(0, 1)
    d = delta[:n].to(data.train_x.device)
    poisoned = data.denormalize(data.train_x[ids] + d).clamp(0, 1)
    amplified = (0.5 + 8 * d * data.std).clamp(0, 1)
    target = data.denormalize(data.test_x[torch.as_tensor(setup.target_ids, device=data.train_x.device)])
    pad = torch.ones(n - len(target), *target.shape[1:], device=target.device)
    grid = torch.cat([clean, poisoned, amplified, torch.cat([target.clamp(0, 1), pad])])
    torchvision.utils.save_image(grid.cpu(), path, nrow=n, padding=2, pad_value=1.0)


if __name__ == '__main__':
    main()
