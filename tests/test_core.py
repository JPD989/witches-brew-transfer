"""Unit tests of the core pieces (no CIFAR-10 and no official code needed).

Run with:   python -m pytest tests/ -q        (or simply: python tests/test_core.py)
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wb.augment import RandomTransform
from wb.brew import BrewConfig, alignment_loss, brew_poisons, gradient_norm, parameter_gradient, project
from wb.config import CIFAR10_CLASSES, PAPER_CASES
from wb.data import labels_as_numpy, make_fake_cifar10
from wb.models import count_parameters, default_lr, get_model
from wb.threat_model import sample_setup
from wb.train import PoisonInjector, TrainConfig, make_optimizer, official_milestones


def test_table4_classes_are_reproduced():
    """The poisonkeys of Table 4 must give the same (target class, poison class) pairs as in the paper.
    The classes do not depend on the data, only on the random generator, so fake labels are enough here.
    (The target *ids* need the real test set: see scripts/verify_setup.py.)"""
    train_labels = np.repeat(np.arange(10), 5000)       # 5000 images per class, like CIFAR-10
    test_labels = np.repeat(np.arange(10), 1000)
    for case in PAPER_CASES:
        setup = sample_setup(train_labels, test_labels, poisonkey=case['poisonkey'], budget=0.01)
        assert CIFAR10_CLASSES[setup.target_class] == case['target_class']
        assert CIFAR10_CLASSES[setup.intended_class] == case['poison_class']
        assert setup.poison_class == setup.intended_class               # single-class threat model
        assert setup.num_poisons == 500                                  # 1% of 50 000
        assert np.all(train_labels[setup.poison_ids] == setup.poison_class)
        assert len(set(setup.poison_ids.tolist())) == 500                # no duplicates


def test_parameter_counts():
    assert count_parameters(get_model('ResNet18')) == 11_173_962       # standard CIFAR ResNet-18
    convnet = get_model('ConvNet64')
    assert convnet.linear.in_features == 2304                          # Appendix B.2
    assert np.isclose(default_lr('ResNet18'), 0.1) and np.isclose(default_lr('ConvNet64'), 0.01)


def test_learning_rate_milestones():
    assert official_milestones(40) == [14, 24, 35]                     # Appendix B.2


def test_augmentation_identity_and_flip():
    x = torch.randn(4, 3, 32, 32)
    aug = RandomTransform(32, shift=8, fliplr=True)
    no_shift_no_flip = torch.tensor([[0.5, 0.5, 0.0, 0.0]]).repeat(4, 1)
    assert torch.allclose(aug(x, no_shift_no_flip), x, atol=1e-5)
    flip_only = torch.tensor([[0.5, 0.5, 1.0, 0.0]]).repeat(4, 1)
    assert torch.allclose(aug(x, flip_only), x.flip(-1), atol=1e-5)
    # a shift of exactly +4 pixels (randgen = 1 -> maximal shift) moves the content by 4 columns
    shift_right = torch.tensor([[1.0, 0.5, 0.0, 0.0]]).repeat(4, 1)
    out = aug(x, shift_right)
    assert torch.allclose(out[..., :28], x[..., 4:], atol=1e-5)
    assert torch.allclose(out[..., 28:], torch.zeros_like(out[..., 28:]), atol=1e-6)   # zero padding


def test_augmentation_is_differentiable():
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    RandomTransform()(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_alignment_loss_is_one_minus_cosine():
    torch.manual_seed(0)
    a = [torch.randn(5, 3), torch.randn(7)]
    b = [torch.randn(5, 3), torch.randn(7)]
    loss = alignment_loss(b, a, gradient_norm(a), 'similarity')
    flat_a, flat_b = torch.cat([t.flatten() for t in a]), torch.cat([t.flatten() for t in b])
    expected = 1 - torch.nn.functional.cosine_similarity(flat_a, flat_b, dim=0)
    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.allclose(alignment_loss(a, a, gradient_norm(a)), torch.tensor(0.0), atol=1e-6)


def test_gradient_of_alignment_loss_matches_finite_differences():
    """dB/dDelta is computed by double backprop; check it against a finite difference."""
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.Tanh(), torch.nn.Flatten(),
                                    torch.nn.Linear(4 * 6 * 6, 10))
        x = torch.randn(3, 3, 8, 8)
        y = torch.tensor([1, 2, 3])
        target_grad = [g.detach() for g in parameter_gradient(model, torch.randn(1, 3, 8, 8), torch.tensor([4]))]
        target_norm = gradient_norm(target_grad)

        def B(delta):
            g = parameter_gradient(model, x + delta, y, create_graph=True)
            return alignment_loss(g, target_grad, target_norm)

        delta = (0.1 * torch.randn_like(x)).requires_grad_(True)
        analytic, = torch.autograd.grad(B(delta), delta)
        direction = torch.randn_like(x)
        h = 1e-6
        numeric = (B(delta + h * direction) - B(delta - h * direction)) / (2 * h)
        assert abs((analytic * direction).sum().item() - numeric.item()) < 1e-6
    finally:
        torch.set_default_dtype(torch.float32)


def test_projection_respects_both_constraints():
    data = make_fake_cifar10(n_train=100, n_test=20)
    poison_x = data.train_x[:10]
    eps_norm = data.eps_normalized(16)
    delta = torch.randn_like(poison_x) * 10          # far outside the ball
    project(delta, poison_x, eps_norm, data)
    pixels_delta = delta * data.std * 255
    assert pixels_delta.abs().max() <= 16 + 1e-4
    poisoned = data.denormalize(poison_x + delta)
    assert poisoned.min() >= -1e-6 and poisoned.max() <= 1 + 1e-6


def test_poison_injector_adds_delta_only_to_poisons():
    data = make_fake_cifar10(n_train=100, n_test=20)
    poison_ids = np.array([3, 7, 42])
    delta = torch.randn(3, 3, 32, 32)
    injector = PoisonInjector(poison_ids, delta, len(data.train_x), data.train_x.device)
    idx = torch.tensor([0, 7, 5, 42, 3])
    out = injector(data.train_x[idx], idx)
    assert torch.allclose(out[0], data.train_x[0]) and torch.allclose(out[2], data.train_x[5])
    assert torch.allclose(out[1], data.train_x[7] + delta[1])
    assert torch.allclose(out[3], data.train_x[42] + delta[2])
    assert torch.allclose(out[4], data.train_x[3] + delta[0])


def test_brewing_decreases_alignment_loss_and_respects_eps():
    torch.manual_seed(0)
    data = make_fake_cifar10(n_train=500, n_test=50)
    setup = sample_setup(labels_as_numpy(data.train_y), labels_as_numpy(data.test_y), poisonkey=1, budget=0.02)
    model = get_model('ConvNet').eval()
    cfg = BrewConfig(eps=16, restarts=1, attackiter=30, augment=False)
    delta, info = brew_poisons([model], data, setup, cfg, None, log=lambda *a: None)
    losses = info['histories'][0]['alignment_loss']
    assert losses[-1] < losses[0]
    assert (delta * data.std.cpu() * 255).abs().max() <= 16 + 1e-4


def test_alignment_logging_does_not_change_training():
    """--log_alignment only measures: the trained weights must be bit-identical with and without it."""
    from wb.train import TrainConfig, train_model
    data = make_fake_cifar10(n_train=256, n_test=40)
    setup = sample_setup(labels_as_numpy(data.train_y), labels_as_numpy(data.test_y), poisonkey=3, budget=0.05)
    delta = 0.05 * torch.randn(setup.num_poisons, 3, 32, 32)
    targets = dict(x=data.test_x[:1], true=data.test_y[:1], intended=(data.test_y[:1] + 1) % 10)
    augmenter = RandomTransform(image_size=32, shift=8, fliplr=True)
    weights, histories = [], []
    for log_every in (None, 2):
        torch.manual_seed(0)
        model = get_model('ConvNet')
        cfg = TrainConfig(epochs=2, batch_size=64, lr=0.01, log_alignment=log_every)
        injector = PoisonInjector(setup.poison_ids, delta, len(data.train_x), 'cpu')
        histories.append(train_model(model, data, cfg, augmenter, injector, None, targets, log=lambda *a: None))
        weights.append(torch.cat([p.detach().reshape(-1) for p in model.parameters()]))
    assert torch.equal(weights[0], weights[1])
    h = histories[1]
    for key in ('align_batch_adv', 'align_batch_clean', 'prop1_bound_paper', 'prop1_bound_proof', 'poison_loss',
                'poison_acc', 'poison_grad_norm', 'poison_target_cos'):
        assert len(h[key]) == 2 and all(np.isfinite(h[key])), key
    assert all(-1 <= c <= 1 for c in h['align_batch_adv'] + h['poison_target_cos'])
    assert 'align_batch_adv' not in histories[0]


def test_brewing_resumes_after_a_kill_with_the_same_result():
    """A brewing interrupted after some restarts and resumed from its checkpoint gives the same poisons."""
    import tempfile
    import wb.brew as brew_module
    data = make_fake_cifar10(n_train=300, n_test=40)
    setup = sample_setup(labels_as_numpy(data.train_y), labels_as_numpy(data.test_y), poisonkey=2, budget=0.03)
    model = get_model('ConvNet').eval()
    augmenter = RandomTransform(image_size=32, shift=8, fliplr=True)
    cfg = BrewConfig(eps=16, restarts=3, attackiter=4, augment=True)
    quiet = lambda *a: None
    torch.manual_seed(7)
    delta_ref, info_ref = brew_poisons([model], data, setup, cfg, augmenter, quiet)

    checkpoint = os.path.join(tempfile.mkdtemp(), 'brew_checkpoint.pt')
    original = brew_module._run_trial

    def killed_at_third(*args, **kwargs):
        if args[-1] == 2:                                   # the trial index is the last positional argument
            raise KeyboardInterrupt
        return original(*args, **kwargs)
    torch.manual_seed(7)
    brew_module._run_trial = killed_at_third
    try:
        brew_poisons([model], data, setup, cfg, augmenter, quiet, checkpoint=checkpoint)
        assert False, 'the simulated kill did not happen'
    except KeyboardInterrupt:
        pass
    finally:
        brew_module._run_trial = original
    assert os.path.exists(checkpoint)
    torch.manual_seed(12345)                                # any state: the checkpoint's is restored
    delta_res, info_res = brew_poisons([model], data, setup, cfg, augmenter, quiet, checkpoint=checkpoint)
    assert info_res['restart_losses'] == info_ref['restart_losses']
    assert torch.equal(delta_res, delta_ref)


def test_poisons_from_and_resume_timings():
    """--poisons_from copies the poisons of another experiment (no brewing); timings survive a resume."""
    import json
    import shutil
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import run_experiment
    tmp = tempfile.mkdtemp()
    try:
        common = ['--fake_data', '--device', 'cpu', '--net', 'ConvNet', '--epochs', '1', '--restarts', '1',
                  '--attackiter', '3', '--vruns', '1', '--max_batches', '3', '--poisonkey', '5', '--results_dir', tmp]
        run_experiment.main(['--name', 'src'] + common)
        run_experiment.main(['--name', 'copy', '--poisons_from', 'src', '--log_alignment', '1'] + common)
        src, dst = os.path.join(tmp, 'src', 'case_5'), os.path.join(tmp, 'copy', 'case_5')
        assert torch.equal(torch.load(os.path.join(src, 'poisons.pt'))['delta'],
                           torch.load(os.path.join(dst, 'poisons.pt'))['delta'])
        assert 'Brewing ' not in open(os.path.join(dst, 'log.txt')).read()
        first = json.load(open(os.path.join(src, 'summary.json')))['timings']
        assert first['victim_training'] > 0
        run_experiment.main(['--name', 'src'] + common)              # resume: everything is reloaded
        again = json.load(open(os.path.join(src, 'summary.json')))['timings']
        assert abs(again['victim_training'] - first['victim_training']) < 1e-9
        assert abs(again['surrogate_training'] - first['surrogate_training']) < 1e-9
        victim = json.load(open(os.path.join(dst, 'victims', 'victim_0.json')))
        assert len(victim['history']['poison_target_cos']) == 1
    finally:
        shutil.rmtree(tmp)


def test_refuses_case_folder_without_poisons():
    """A case folder with victim results but no poisons.pt (as the published results/) is refused before anything is
    written; the same command into a fresh folder runs."""
    import json
    import shutil
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import run_experiment
    tmp = tempfile.mkdtemp()
    try:
        case = os.path.join(tmp, 'shipped', 'case_5')
        os.makedirs(os.path.join(case, 'victims'))
        json.dump({'index': 0}, open(os.path.join(case, 'victims', 'victim_0.json'), 'w'))
        common = ['--fake_data', '--device', 'cpu', '--net', 'ConvNet', '--epochs', '1', '--restarts', '1',
                  '--attackiter', '3', '--vruns', '1', '--max_batches', '3', '--poisonkey', '5', '--results_dir', tmp]
        try:
            run_experiment.main(['--name', 'shipped'] + common)
            assert False, 'a case folder without poisons.pt must be refused'
        except SystemExit as e:
            assert 'poisons.pt' in str(e)
        assert sorted(os.listdir(case)) == ['victims']                # nothing written
        # both checks run before any data loading: with real CIFAR-10 requested from an empty folder and no download,
        # the refusal must be the guard's, not a data error, and the data folder stays empty
        empty = os.path.join(tmp, 'no_data')
        os.makedirs(empty)
        real = ['--device', 'cpu', '--poisonkey', '5', '--results_dir', tmp, '--data_path', empty, '--no_download']
        for extra, msg in [(['--name', 'shipped'], 'poisons.pt'), (['--name', 'nosrc2', '--poisons_from', 'missing'],
                                                                    'does not exist')]:
            try:
                run_experiment.main(extra + real)
                assert False, 'must be refused before loading the data'
            except SystemExit as e:
                assert msg in str(e) and '--' in str(e), str(e)
        assert os.listdir(empty) == [] and not os.path.exists(os.path.join(tmp, 'nosrc2'))
        try:                                                         # --poisons_from without the source poisons
            run_experiment.main(['--name', 'nosrc', '--poisons_from', 'missing'] + common)
            assert False, 'a missing --poisons_from source must be refused'
        except SystemExit as e:
            assert 'does not exist' in str(e)
        assert not os.path.exists(os.path.join(tmp, 'nosrc'))       # refused before anything is written
        run_experiment.main(['--name', 'fresh'] + common)
        assert os.path.exists(os.path.join(tmp, 'fresh', 'case_5', 'summary.json'))
        published = run_experiment.PUBLISHED_RESULTS                # the repository's own results/: never an output
        before = sorted(os.listdir(published)) if os.path.isdir(published) else None
        try:
            run_experiment.main(['--name', 'new_exp'] + common[:-1] + [published])
            assert False, 'the published results/ must be refused as --results_dir'
        except SystemExit as e:
            assert 'published results' in str(e)
        assert (sorted(os.listdir(published)) if os.path.isdir(published) else None) == before
    finally:
        shutil.rmtree(tmp)


def test_lr_schedules():
    """Default = official MultiStepLR; --milestones with no value = constant lr; --scheduler cosine = 0.05 (1 + cos)."""
    import math

    def lrs(**kw):
        cfg = TrainConfig(epochs=40, lr=0.1, **kw)
        opt, sched = make_optimizer(torch.nn.Linear(2, 2), cfg)
        out = []
        for _ in range(cfg.epochs):
            out.append(opt.param_groups[0]['lr'])
            opt.step()
            sched.step()
        return out

    step = lrs()
    assert step[13] == 0.1 and abs(step[14] - 0.01) < 1e-12 and abs(step[24] - 0.001) < 1e-12 and abs(step[35] - 1e-4) < 1e-12
    assert lrs(milestones=[]) == [0.1] * 40
    cos = lrs(scheduler='cosine')
    assert all(abs(c - 0.05 * (1 + math.cos(math.pi * t / 40))) < 1e-12 for t, c in enumerate(cos))


def _tiny_victim_setup(budget=0.05):
    data = make_fake_cifar10(n_train=256, n_test=40)
    setup = sample_setup(labels_as_numpy(data.train_y), labels_as_numpy(data.test_y), poisonkey=3, budget=budget)
    delta = 0.05 * torch.randn(setup.num_poisons, 3, 32, 32)
    targets = dict(x=data.test_x[:1], true=data.test_y[:1], intended=(data.test_y[:1] + 1) % 10)
    return data, setup, delta, targets, RandomTransform(image_size=32, shift=8, fliplr=True)


def _weights(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def test_extension_options_off_do_not_change_training():
    """probe / train_ids = all / on_epoch_end / swa_start only measure: the trained weights stay bit-identical."""
    from wb.train import TrainConfig, train_model
    data, setup, delta, targets, augmenter = _tiny_victim_setup()
    quiet = lambda *a: None
    out = []
    for variant in ('plain', 'options'):
        torch.manual_seed(0)
        model = get_model('ConvNet')
        injector = PoisonInjector(setup.poison_ids, delta, len(data.train_x), 'cpu')
        if variant == 'plain':
            cfg = TrainConfig(epochs=3, batch_size=64, lr=0.01, milestones=[2])
            h = train_model(model, data, cfg, augmenter, injector, None, targets, log=quiet)
        else:
            cfg = TrainConfig(epochs=3, batch_size=64, lr=0.01, milestones=[2], swa_start=1, log_alignment=2)
            h = train_model(model, data, cfg, augmenter, injector, (data.test_x, data.test_y), targets, log=quiet,
                            probe=injector, train_ids=torch.arange(len(data.train_x)), on_epoch_end=lambda *a: None)
        out.append((_weights(model), h))
    assert torch.equal(out[0][0], out[1][0])
    h = out[1][1]
    assert h['swa']['epochs_averaged'] == 2 and h['swa']['target'] is not None and 0 <= h['swa']['valid_acc'] <= 1
    assert len(h['step_target_margin']) == 3 and len(h['step_target_margin'][0]) == len(h['step_poison_loss'][0]) == 2
    assert 'swa' not in out[0][1] and 'step_target_margin' not in out[0][1]


def test_victim_checkpoint_continues_bit_identically():
    """A victim continued from the checkpoint saved after epoch 2 (weights, momentum, random state) ends with the
    same weights as the uninterrupted training, and follows its own schedule from there."""
    from wb.train import TrainConfig, checkpoint_state, train_model
    data, setup, delta, targets, augmenter = _tiny_victim_setup()
    injector = PoisonInjector(setup.poison_ids, delta, len(data.train_x), 'cpu')
    quiet = lambda *a: None
    cfg = TrainConfig(epochs=4, batch_size=64, lr=0.05, milestones=[3])
    saved = {}
    torch.manual_seed(0)
    model = get_model('ConvNet')
    h_full = train_model(model, data, cfg, augmenter, injector, None, targets, log=quiet,
                         on_epoch_end=lambda e, m, o: saved.update({e: checkpoint_state(m, o)}) if e == 2 else None)
    import copy
    state = copy.deepcopy(saved[2])
    torch.manual_seed(999)                                   # any state: the checkpoint's random state is restored
    resumed = get_model('ConvNet')
    resumed.load_state_dict(state['model'])
    h_res = train_model(resumed, data, cfg, augmenter, injector, None, targets, log=quiet, start_epoch=2,
                        init_state=state)
    assert torch.equal(_weights(model), _weights(resumed))
    assert h_res['epoch'] == [2, 3] and h_res['lr'] == h_full['lr'][2:]
    # another schedule from the same checkpoint (constant prefix -> drop at the start of the continuation)
    other = get_model('ConvNet')
    other.load_state_dict(state['model'])
    h_other = train_model(other, data, TrainConfig(epochs=4, batch_size=64, lr=0.05, milestones=[2]), augmenter,
                          injector, None, targets, log=quiet, start_epoch=2, init_state=copy.deepcopy(saved[2]))
    assert all(abs(a - b) < 1e-12 for a, b in zip(h_other['lr'], [0.005, 0.005]))


def test_train_ids_excludes_images():
    """train_ids: the excluded images (here the poisons) never enter a mini-batch."""
    from wb.train import TrainConfig, train_model
    data, setup, delta, targets, augmenter = _tiny_victim_setup()
    seen = []

    class Recorder:
        def __call__(self, x, idx):
            seen.append(idx.clone())
            return x
    keep = torch.ones(len(data.train_x), dtype=torch.bool)
    keep[torch.as_tensor(setup.poison_ids)] = False
    train_model(get_model('ConvNet'), data, TrainConfig(epochs=2, batch_size=64, lr=0.01), augmenter, Recorder(),
                None, targets, log=lambda *a: None, train_ids=keep.nonzero().flatten())
    seen = torch.cat(seen)
    assert len(seen) == 2 * int(keep.sum()) and not torch.isin(seen, torch.as_tensor(setup.poison_ids)).any()


def test_branching_victims_end_to_end():
    """run_experiment: prefix saves checkpoints; branches continue them on poisoned / clean / removed data; a branch
    with the prefix's own schedule reproduces the prefix exactly; a missing checkpoint is retrained on resume."""
    import json
    import shutil
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import run_experiment
    tmp = tempfile.mkdtemp()
    try:
        common = ['--fake_data', '--device', 'cpu', '--net', 'ConvNet', '--epochs', '3', '--restarts', '1',
                  '--attackiter', '3', '--vruns', '1', '--max_batches', '3', '--poisonkey', '5', '--results_dir', tmp,
                  '--victim_ckpt_dir', os.path.join(tmp, 'ckpt'), '--milestones', '--log_alignment', '1']
        run_experiment.main(['--name', 'prefix', '--save_victim_epochs', '2', '--swa_start', '1'] + common)
        ckpt = os.path.join(tmp, 'ckpt', 'prefix', 'case_5', 'victim_checkpoints', 'victim_0_ep2.pt')
        assert os.path.exists(ckpt)
        for data_mode in ('poisoned', 'clean', 'removed'):
            run_experiment.main(['--name', f'branch_{data_mode}', '--poisons_from', 'prefix', '--init_victims_from',
                                 'prefix', '--init_epoch', '2', '--victim_data', data_mode] + common)
        load = lambda name: json.load(open(os.path.join(tmp, name, 'case_5', 'victims', 'victim_0.json')))
        pre, same = load('prefix'), load('branch_poisoned')
        assert same['history']['epoch'] == [2]
        assert same['history']['train_loss'][0] == pre['history']['train_loss'][2]       # bit-identical continuation
        assert same['final_target'] == pre['final_target']
        assert pre['history']['swa']['epochs_averaged'] == 2
        assert load('branch_clean')['history']['train_loss'][0] != pre['history']['train_loss'][2]
        assert len(load('branch_removed')['history']['poison_loss']) == 1                # poisons still monitored
        os.remove(ckpt)                                              # e.g. the case moved to another machine
        run_experiment.main(['--name', 'prefix', '--save_victim_epochs', '2', '--swa_start', '1'] + common)
        assert os.path.exists(ckpt)
        assert 'training it again' in open(os.path.join(tmp, 'prefix', 'case_5', 'log.txt')).read()
        try:
            run_experiment.main(['--name', 'branch_bad', '--poisons_from', 'prefix', '--init_victims_from', 'nothing',
                                 '--init_epoch', '2'] + common)
            assert False, 'a missing checkpoint must stop the run'
        except SystemExit as e:
            assert 'does not exist' in str(e)
    finally:
        shutil.rmtree(tmp)


def _linear_model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10)).double()


def test_step_rules():
    """Learning-rate study (--dynamics_from + --large_batch / --svag / --grad_penalty), on a model without batch norm
    and without augmentation, in double precision:
    * large_batch K at batch b and lr eta = one step per K*b images at lr K*eta (same images, same momentum);
    * svag l = 1 (c1 = 1, c2 = 0) and grad_penalty 0 = plain training;
    * svag coefficients: same mean (c1 + c2 = 1), covariance x l (c1^2 + c2^2 = l);
    * grad_penalty lambda: the step uses grad(loss + lambda |grad loss|^2), checked against finite differences;
    * dynamics_from only changes the epochs from that one on (earlier epochs bit-identical)."""
    from wb.train import TrainConfig, train_model, svag_coefficients
    data, setup, delta, targets, _ = _tiny_victim_setup()
    for attr in ('train_x', 'test_x'):
        setattr(data, attr, getattr(data, attr).double())
    targets = dict(targets, x=targets['x'].double())
    injector = PoisonInjector(setup.poison_ids, delta.double(), len(data.train_x), 'cpu')
    quiet = lambda *a: None

    def run(seed=0, **kw):
        model = _linear_model()
        cfg = TrainConfig(**dict(dict(epochs=2, batch_size=32, lr=0.05, milestones=[], augment=False), **kw))
        torch.manual_seed(seed)
        h = train_model(model, data, cfg, None, injector, None, targets, log=quiet)
        return _weights(model), h

    for l in (1, 2, 10, 37.5):
        c1, c2 = svag_coefficients(l)
        assert abs(c1 + c2 - 1) < 1e-12 and abs(c1 ** 2 + c2 ** 2 - l) < 1e-9

    w_big, _ = run(batch_size=64, lr=0.1)                                  # 256 images: 4 steps of 64 per epoch
    w_acc, h_acc = run(batch_size=32, lr=0.05, dynamics_from=0, large_batch=2)
    assert torch.allclose(w_big, w_acc, atol=1e-12, rtol=0), (w_big - w_acc).abs().max()
    assert h_acc['dynamics_steps'] == [4, 4] and h_acc['effective_lr'] == [0.1, 0.1]

    w_plain, h_plain = run()
    w_plain1, _ = run(epochs=1)          # svag draws a 2nd permutation, so later epochs see other batches
    w_s1, _ = run(epochs=1, dynamics_from=0, svag=1)
    assert torch.allclose(w_plain1, w_s1, atol=1e-12, rtol=0)
    w_g0, _ = run(dynamics_from=0, grad_penalty=0.0)
    assert torch.allclose(w_plain, w_g0, atol=1e-12, rtol=0)
    w_s10, _ = run(dynamics_from=0, svag=10)
    assert not torch.allclose(w_plain, w_s10)

    # dynamics only from epoch 1: epoch 0 identical to plain (same loss), weights then differ
    w_late, h_late = run(dynamics_from=1, grad_penalty=0.5)
    assert h_late['train_loss'][0] == h_plain['train_loss'][0] and not torch.allclose(w_plain, w_late)
    assert h_late['dynamics_steps'] == [8]

    # grad_penalty_follow_lr: no later drop -> identical to a constant lambda; with a drop at epoch 1 -> epoch 0
    # identical, epoch 1 uses lambda / 10 (= a constant-lambda run whose penalty is 10x smaller at that epoch)
    w_c, _ = run(dynamics_from=0, grad_penalty=0.5)
    w_f, _ = run(dynamics_from=0, grad_penalty=0.5, grad_penalty_follow_lr=True)
    assert torch.equal(w_c, w_f)
    w_cd, h_cd = run(dynamics_from=0, grad_penalty=0.5, milestones=[1])
    w_fd, h_fd = run(dynamics_from=0, grad_penalty=0.5, milestones=[1], grad_penalty_follow_lr=True)
    assert h_cd['train_loss'][0] == h_fd['train_loss'][0] and not torch.allclose(w_cd, w_fd)
    assert 'grad_penalty_coef' not in h_cd and all(abs(a - b) < 1e-12 for a, b in zip(h_fd['grad_penalty_coef'], [0.5, 0.05]))
    # starting at the drop epoch, lambda is not rescaled (lr_ref is the lr at dynamics_from)
    w_c1, _ = run(dynamics_from=1, grad_penalty=0.5, milestones=[1])
    w_f1, _ = run(dynamics_from=1, grad_penalty=0.5, milestones=[1], grad_penalty_follow_lr=True)
    assert torch.equal(w_c1, w_f1)

    # grad penalty: gradient of loss + lam |grad loss|^2 vs central finite differences on a few coordinates
    lam = 0.7
    model = _linear_model(1)
    x, y = data.train_x[:16], data.train_y[:16]
    params = list(model.parameters())
    loss = torch.nn.functional.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    total = loss + lam * sum(g.pow(2).sum() for g in grads)
    analytic = torch.autograd.grad(total, params)[0].reshape(-1)

    def objective():
        loss_ = torch.nn.functional.cross_entropy(model(x), y)
        g_ = torch.autograd.grad(loss_, params)
        return (loss_ + lam * sum(g.pow(2).sum() for g in g_)).item()

    w = params[0].data.view(-1)
    for i in (0, 777, 3071 * 10 + 5):
        old = w[i].item()
        w[i] = old + 1e-6; up = objective()
        w[i] = old - 1e-6; down = objective()
        w[i] = old
        assert abs((up - down) / 2e-6 - analytic[i].item()) < 1e-6 * max(1.0, abs(analytic[i].item()))

    for bad in (dict(large_batch=2), dict(dynamics_from=0), dict(dynamics_from=0, svag=2, grad_penalty=1.0),
                dict(dynamics_from=0, large_batch=1), dict(dynamics_from=0, svag=2, grad_penalty_follow_lr=True)):
        try:
            TrainConfig(**bad).check_dynamics()
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad}')



def test_surrogate_penalty_flags_reach_only_the_surrogate():
    """Adaptive attacker: --surrogate_grad_penalty / --surrogate_dynamics_from set the surrogate's TrainConfig and
    leave the victims' unchanged."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('run_experiment', os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'run_experiment.py'))
    rx = importlib.util.module_from_spec(spec); spec.loader.exec_module(rx)
    args = rx.get_args(['--name', 't', '--surrogate_grad_penalty', '0.45', '--surrogate_dynamics_from', '14'])
    sc, vc = rx.make_train_config(args, 'ResNet18'), rx.make_train_config(args, 'ResNet18', victim=True)
    assert (sc.grad_penalty, sc.dynamics_from) == (0.45, 14) and (vc.grad_penalty, vc.dynamics_from) == (None, None)
    args = rx.get_args(['--name', 't'])
    sc = rx.make_train_config(args, 'ResNet18')
    assert (sc.grad_penalty, sc.dynamics_from) == (None, None)

if __name__ == '__main__':
    tests =[v for k, v in dict(globals()).items() if k.startswith('test_')]
    for test in tests:
        test()
        print(f'ok  {test.__name__}')
    print(f'\nall {len(tests)} tests passed')
