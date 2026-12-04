"""Numerical comparison of this re-implementation with the official code.

Usage (needs a clone of the official repository; it does NOT need CIFAR-10):
    git clone https://github.com/JonasGeiping/poisoning-gradient-matching official
    python tests/compare_with_official.py --official official

What is compared (same inputs, same weights, same random numbers):
  1. the differentiable augmentation RandomTransform
  2. the ResNet-18 forward pass (official weights copied into our model)
  3. the alignment loss B and its gradient w.r.t. the perturbation
  4. a full brewing restart (several signed-Adam steps with augmentation, decay and projection):
     the final perturbations must be identical
"""

import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wb.augment import RandomTransform
from wb.brew import BrewConfig, _run_trial, alignment_loss, gradient_norm, parameter_gradient
from wb.data import make_fake_cifar10
from wb.models import get_model


def max_diff(a, b):
    return (a - b).abs().max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--official', default='official', help='path to the official repository')
    parser.add_argument('--steps', type=int, default=8)
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.official))
    import forest
    from forest.data.diff_data_augmentation import RandomTransform as OfficialTransform
    from forest.victims.models import get_model as official_get_model
    from forest.witchcoven.witch_matching import WitchGradientMatching

    torch.set_default_dtype(torch.float64)        # double precision: differences should be ~1e-12
    torch.manual_seed(0)
    ok = True

    # ---------------------------------------------------------------- 1) augmentation
    x = torch.randn(16, 3, 32, 32)
    randgen = torch.rand(16, 4)
    ours = RandomTransform(32, shift=8, fliplr=True)(x, randgen=randgen)
    theirs = OfficialTransform(source_size=32, target_size=32, shift=8, fliplr=True, mode='bilinear')(x, randgen=randgen)
    d = max_diff(ours, theirs)
    print(f'[1] augmentation              max |diff| = {d:.2e}')
    ok &= d < 1e-10

    # ---------------------------------------------------------------- 2) ResNet-18
    official_model = official_get_model('ResNet18', 'CIFAR10')
    our_model = get_model('ResNet18')
    missing = our_model.load_state_dict(official_model.state_dict(), strict=True)
    official_model.eval(); our_model.eval()
    d = max_diff(official_model(x), our_model(x))
    n_official = sum(p.numel() for p in official_model.parameters())
    n_ours = sum(p.numel() for p in our_model.parameters())
    print(f'[2] ResNet-18 forward         max |diff| = {d:.2e} | parameters: official {n_official:,}, ours {n_ours:,}')
    ok &= d < 1e-10 and n_official == n_ours

    # the other architectures (Table 2's ConvNet, transfer victims): official weights copied into ours.
    # Parameters are matched in order (the module names differ between implementations), shapes must agree.
    for name in ('ConvNet64', 'ConvNet', 'VGG11', 'MobileNetV2'):
        official_model = official_get_model(name, 'CIFAR10').double()
        our_model = get_model(name).double()
        theirs_sd, ours_sd = list(official_model.state_dict().values()), our_model.state_dict()
        same_shapes = len(theirs_sd) == len(ours_sd) and all(
            t.shape == o.shape for t, o in zip(theirs_sd, ours_sd.values()))
        if same_shapes:
            our_model.load_state_dict(dict(zip(ours_sd.keys(), theirs_sd)), strict=True)
            official_model.eval(); our_model.eval()
            d = max_diff(official_model(x), our_model(x))
        else:
            d = float('inf')
        n_official = sum(p.numel() for p in official_model.parameters())
        n_ours = sum(p.numel() for p in our_model.parameters())
        print(f'[2] {name:12s} forward     max |diff| = {d:.2e} | parameters: official {n_official:,}, ours {n_ours:,}')
        ok &= d < 1e-10 and n_official == n_ours

    # ---------------------------------------------------------------- 3) loss and its gradient
    data = make_fake_cifar10(n_train=600, n_test=100)
    data.train_x, data.test_x = data.train_x.double(), data.test_x.double()
    data.mean, data.std = data.mean.double(), data.std.double()
    poison_x = data.train_x[:20]
    poison_y = data.train_y[:20]
    target_x, intended = data.test_x[:1], torch.tensor([3])

    target_grad = [g.detach() for g in parameter_gradient(our_model, target_x, intended)]
    target_norm = gradient_norm(target_grad)
    delta = (0.01 * torch.randn_like(poison_x)).requires_grad_(True)
    poison_grad = parameter_gradient(our_model, poison_x + delta, poison_y, create_graph=True)
    loss_ours = alignment_loss(poison_grad, target_grad, target_norm, 'similarity')
    grad_ours, = torch.autograd.grad(loss_ours, delta, retain_graph=True)

    official_args = SimpleNamespace(loss='similarity', normreg=0, repel=0, centreg=0, ensemble=1, local_rank=None,
                                    target_criterion='cross-entropy')
    witch = WitchGradientMatching(official_args)
    loss_theirs = witch._passenger_loss(poison_grad, target_grad, None, target_norm)
    grad_theirs, = torch.autograd.grad(loss_theirs, delta)
    # also check against a direct cosine on flattened vectors
    flat_t = torch.cat([g.flatten() for g in target_grad])
    flat_p = torch.cat([g.flatten() for g in poison_grad])
    loss_direct = 1 - torch.nn.functional.cosine_similarity(flat_t, flat_p, dim=0)
    print(f'[3] alignment loss            ours {loss_ours.item():.10f} | official {loss_theirs.item():.10f} '
          f'| direct 1-cos {loss_direct.item():.10f}')
    d = max_diff(grad_ours, grad_theirs)
    print(f'    dB/dDelta                 max |diff| = {d:.2e} (gradient max {grad_ours.abs().max().item():.2e})')
    ok &= abs(loss_ours.item() - loss_theirs.item()) < 1e-10 and d < 1e-10

    # Euclidean variant (eq. 2, Table 8 ablation)
    loss_se = alignment_loss(poison_grad, target_grad, target_norm, 'SE')
    witch_se = WitchGradientMatching(SimpleNamespace(**{**vars(official_args), 'loss': 'SE'}))
    loss_se_theirs = witch_se._passenger_loss(poison_grad, target_grad, None, target_norm)
    print(f'    Euclidean (SE) loss       ours {loss_se.item():.10f} | official {loss_se_theirs.item():.10f}')
    ok &= abs(loss_se.item() - loss_se_theirs.item()) < 1e-10

    # ---------------------------------------------------------------- 4) one full restart
    eps = 16
    eps_norm = data.eps_normalized(eps)
    cfg = BrewConfig(eps=eps, restarts=1, attackiter=args.steps, tau=0.1, pbatch=512, augment=True)
    # The official loop builds a new DataLoader iterator at every step, which consumes the global
    # torch RNG. To feed both implementations the SAME random augmentations, we pre-draw them.
    queue = [torch.rand(len(poison_x), 4) for _ in range(args.steps)]

    class QueuedTransform:
        def __init__(self, transform):
            self.transform, self.k = transform, 0

        def __call__(self, x, randgen=None):
            out = self.transform(x, randgen=queue[self.k])
            self.k += 1
            return out

    augmenter = QueuedTransform(RandomTransform(32, shift=8, fliplr=True))
    torch.manual_seed(123)
    delta_ours, score_ours, _ = _run_trial([our_model], data, poison_x, poison_y, eps_norm, [target_grad],
                                           [target_norm], 0.1, cfg, augmenter, lambda *a: None, 10**9, 0)

    # the official _run_trial, fed with stub kettle / victim objects holding the same tensors
    class StubKettle:
        dm, ds = data.mean, data.std
        augment = QueuedTransform(OfficialTransform(source_size=32, target_size=32, shift=8, fliplr=True,
                                                    mode='bilinear'))
        poison_lookup = {i: i for i in range(len(poison_x))}
        poisonloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(poison_x.clone(), poison_y.clone(), torch.arange(len(poison_x))),
            batch_size=512, shuffle=False)

        def initialize_poison(self):
            init = torch.randn(len(poison_x), 3, 32, 32) * eps / data.std / 255
            return torch.max(torch.min(init, eps / data.std / 255), -eps / data.std / 255)

    class StubVictim:
        def distributed_control(self, inputs, labels, poison_slices, batch_positions):
            return inputs, labels, poison_slices, batch_positions, None

        def compute(self, function, *fargs):
            return function(our_model, torch.nn.CrossEntropyLoss(), None, *fargs)

        def sync_gradients(self, x):
            return x

    official_args = SimpleNamespace(loss='similarity', normreg=0, repel=0, centreg=0, ensemble=1, local_rank=None,
                                    target_criterion='cross-entropy', full_data=False, attackoptim='signAdam',
                                    scheduling=True, attackiter=args.steps, eps=eps, clean_grad=False,
                                    paugment=True, dryrun=False, step=False, pbatch=512, tau=0.1)
    witch = WitchGradientMatching(official_args, setup=dict(device=torch.device('cpu'), dtype=torch.float64))
    witch.tau0 = 0.1
    witch.target_grad, witch.target_gnorm, witch.target_clean_grad = target_grad, target_norm, None
    witch.targets, witch.intended_classes, witch.true_classes = target_x, intended, torch.tensor([5])
    import contextlib, io
    torch.manual_seed(123)
    with contextlib.redirect_stdout(io.StringIO()):
        delta_theirs, score_theirs = witch._run_trial(StubVictim(), StubKettle())
    d = max_diff(delta_ours, delta_theirs.detach())
    print(f'[4] {args.steps} brewing steps         max |diff| of final Delta = {d:.2e} '
          f'| final loss ours {score_ours:.8f}, official {float(score_theirs):.8f}')
    ok &= d < 1e-8

    # ---------------------------------------------------------------- 4b) one full restart with an ensemble
    # K = 2 networks with different weights (Table 1 row 3 and the inset of Sec. 5.1 use K = 4 and 8). The official
    # VictimEnsemble.compute runs the objective on each model with that model's target gradient; each call's
    # backward() accumulates into the same Delta gradient; the step size is tau / K.
    import copy
    second = copy.deepcopy(our_model)
    with torch.no_grad():
        for p in second.parameters():
            p.add_(0.05 * torch.randn_like(p))
    models = [our_model, second]
    grads = [[g.detach() for g in parameter_gradient(m, target_x, intended)] for m in models]
    norms = [gradient_norm(g) for g in grads]
    K = len(models)
    augmenter.k, StubKettle.augment.k = 0, 0
    torch.manual_seed(321)
    delta_ours_k, score_ours_k, _ = _run_trial(models, data, poison_x, poison_y, eps_norm, grads, norms, 0.1 / K, cfg,
                                               augmenter, lambda *a: None, 10**9, 0)

    class StubEnsemble(StubVictim):
        def compute(self, function, *fargs):                 # = forest/victims/victim_ensemble.py, compute()
            outputs = []
            for idx, model in enumerate(models):
                single_arg = [arg[idx] if hasattr(arg, '__iter__') else arg for arg in fargs]
                outputs.append(function(model, torch.nn.CrossEntropyLoss(), None, *single_arg))
            return [np.mean([output[i] for output in outputs]) for i, _ in enumerate(outputs[0])]

    witch_k = WitchGradientMatching(SimpleNamespace(**{**vars(official_args), 'ensemble': K}),
                                    setup=dict(device=torch.device('cpu'), dtype=torch.float64))
    witch_k.tau0 = 0.1 / K                                    # official rule: tau * (pbatch / 512) / ensemble
    witch_k.target_grad, witch_k.target_gnorm, witch_k.target_clean_grad = grads, norms, [None] * K
    witch_k.targets, witch_k.intended_classes, witch_k.true_classes = target_x, intended, torch.tensor([5])
    torch.manual_seed(321)
    with contextlib.redirect_stdout(io.StringIO()):
        delta_theirs_k, score_theirs_k = witch_k._run_trial(StubEnsemble(), StubKettle())
    d = max_diff(delta_ours_k, delta_theirs_k.detach())
    print(f'[4b] {args.steps} steps, ensemble K={K}  max |diff| of final Delta = {d:.2e} '
          f'| final loss ours {score_ours_k:.8f}, official {float(score_theirs_k):.8f}')
    ok &= d < 1e-8

    # ---------------------------------------------------------------- 5) training recipe
    from forest.victims.optimization_strategy import training_strategy
    from forest.victims.training import get_optimizers
    from wb.models import default_lr
    from wb.train import TrainConfig, make_optimizer
    for net in ['ResNet18', 'ConvNet64', 'VGG11', 'MobileNetV2']:
        recipe_args = SimpleNamespace(optimization='conservative', epochs=None, noaugment=False, data_aug='default')
        defs = training_strategy(net, recipe_args)
        model_a, model_b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        opt_a, sched_a = get_optimizers(model_a, recipe_args, defs)
        opt_b, sched_b = make_optimizer(model_b, TrainConfig(lr=default_lr(net)))
        lrs_a, lrs_b = [], []
        for epoch in range(defs.epochs):
            lrs_a.append(opt_a.param_groups[0]['lr']); lrs_b.append(opt_b.param_groups[0]['lr'])
            sched_a.step(); sched_b.step()
        same_hparams = all(opt_a.param_groups[0][k] == opt_b.param_groups[0][k]
                           for k in ['momentum', 'nesterov', 'weight_decay'])
        same_lr = max(abs(a - b) for a, b in zip(lrs_a, lrs_b)) < 1e-15
        drops = [e for e in range(1, defs.epochs) if lrs_b[e] < lrs_b[e - 1]]
        print(f'[5] recipe {net:12s} lr {lrs_b[0]:.3f}, drops at epochs {drops}, batch {defs.batch_size}, '
              f'epochs {defs.epochs} | same as official: {same_hparams and same_lr}')
        ok &= same_hparams and same_lr and defs.batch_size == 128

    print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
