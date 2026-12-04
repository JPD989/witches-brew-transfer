"""Training of clean models (the attacker's surrogate) and of victims (on the poisoned data).

This follows the official training loop (forest/victims/training.py, `run_step`) step by step:

    for each epoch:
        shuffle the training set
        for each mini-batch of 128 images:
            add the poison perturbation Delta to the images that are poisons
            apply the differentiable RandomTransform augmentation (shift +-4 px, flip)
            cross-entropy loss, backward, SGD step (Nesterov momentum 0.9, weight decay 5e-4)
        learning-rate scheduler step (MultiStepLR, x0.1 at the milestones)
        every 10 epochs (and at the end): clean validation accuracy + target check

Note on the milestones: the official code computes them as [epochs // 2.667, epochs // 1.6,
epochs // 1.142]. For 40 epochs this gives [14, 24, 35] (40 // 1.6 is 24 in floating point), which
is exactly what the paper reports (Appendix B.2). We use the same formula, so --epochs changes the
milestones the same way as in the official code. Use --milestones to set them by hand.
"""

import copy
import warnings
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import TRAIN_DEFAULTS


def official_milestones(epochs):
    """Learning-rate drop epochs as computed in forest/victims/training.py (scheduler 'linear')."""
    return [int(epochs // 2.667), int(epochs // 1.6), int(epochs // 1.142)]


@dataclass
class TrainConfig:
    epochs: int = TRAIN_DEFAULTS['epochs']
    batch_size: int = TRAIN_DEFAULTS['batch_size']
    lr: float = TRAIN_DEFAULTS['lr']
    momentum: float = TRAIN_DEFAULTS['momentum']
    nesterov: bool = TRAIN_DEFAULTS['nesterov']
    weight_decay: float = TRAIN_DEFAULTS['weight_decay']
    gamma: float = TRAIN_DEFAULTS['gamma']
    milestones: list = field(default_factory=lambda: None)   # None -> official_milestones(epochs)
    scheduler: str = 'step'          # 'step' = official MultiStepLR; 'cosine' = CosineAnnealingLR over all epochs
    augment: bool = True             # victim-side data augmentation
    validate_every: int = 10
    amp: bool = False                # mixed precision (faster, not used in the paper)
    gradient_clip: float = None      # batch-level "DP" defense of Fig. 4b (off by default)
    gradient_noise: float = None
    max_batches: int = None          # only for smoke tests: stop each epoch after this many batches
    log_alignment: int = None        # every N steps: cos(mini-batch gradient, target gradients) (Fig. 11), the
                                     # target's logit margin and the poisons' loss, and every epoch: loss / gradient
                                     # of the poisons; None = off (training unchanged)
    swa_start: int = None            # average the weights of the epochs >= swa_start and report the target / accuracy
                                     # of the average at the end; None = off (training unchanged)
    # learning-rate study: from epoch `dynamics_from` on, change the SGD step rule in ONE of three
    # ways (None = off, training unchanged):
    dynamics_from: int = None
    large_batch: int = None          # K: accumulate K mini-batches per step (batch K*batch_size, BN still per
                                     # mini-batch = ghost BN) and multiply the scheduled lr by K (linear scaling rule)
    svag: float = None               # l: each step uses two independent mini-batches, gradient c1 g1 + c2 g2 with
                                     # c1,2 = (1 +- sqrt(2l-1))/2 (SVAG, Li et al. 2021): same mean, noise covariance x l;
                                     # the lr is NOT divided by l (small step, temperature x l)
    grad_penalty: float = None       # lambda: loss of each mini-batch + lambda * |grad_theta loss|^2 (explicit form of
                                     # the implicit regulariser of SGD, Smith et al. 2021; double backprop)
    grad_penalty_follow_lr: bool = False  # scale lambda with the scheduled lr, relative to the lr at epoch
                                     # dynamics_from (lambda x 0.1 after each later drop), as the implicit term of SVAG
                                     # / SGD (kappa ~ eta) does; False = constant lambda (training unchanged)

    def get_milestones(self):
        return self.milestones if self.milestones is not None else official_milestones(self.epochs)

    def check_dynamics(self):
        chosen = [k for k in ('large_batch', 'svag', 'grad_penalty') if getattr(self, k) is not None]
        if self.dynamics_from is None:
            if chosen:
                raise ValueError(f'{chosen[0]} needs dynamics_from')
            return
        if len(chosen) != 1:
            raise ValueError('dynamics_from needs exactly one of large_batch, svag, grad_penalty')
        if self.amp:
            raise ValueError('dynamics_from is not implemented with amp')
        if self.large_batch is not None and int(self.large_batch) < 2:
            raise ValueError('large_batch must be >= 2')
        if self.svag is not None and self.svag < 1:
            raise ValueError('svag must be >= 1')
        if self.grad_penalty is not None and self.grad_penalty < 0:
            raise ValueError('grad_penalty must be >= 0')
        if self.grad_penalty_follow_lr and self.grad_penalty is None:
            raise ValueError('grad_penalty_follow_lr needs grad_penalty')
        if self.grad_penalty_follow_lr and self.scheduler != 'step':
            raise ValueError('grad_penalty_follow_lr is implemented for the step scheduler only')


def make_optimizer(model, cfg):
    """SGD with Nesterov momentum + MultiStepLR, as `get_optimizers` in forest/victims/training.py.

    scheduler 'cosine' (not in the paper): lr_t = lr / 2 * (1 + cos(pi t / epochs)), stepped per epoch."""
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                                weight_decay=cfg.weight_decay, nesterov=cfg.nesterov)
    return optimizer, make_scheduler(optimizer, cfg)


def make_scheduler(optimizer, cfg):
    if cfg.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.get_milestones(), gamma=cfg.gamma)
    else:
        raise ValueError(f'unknown scheduler {cfg.scheduler}')
    return scheduler


class PoisonInjector:
    """Adds the perturbation Delta to the poison images inside a mini-batch.

    poison_ids : indices (into the training set) of the poisoned images
    delta      : tensor (P, 3, 32, 32) of perturbations in normalised units, delta[k] belongs to poison_ids[k]
    """

    def __init__(self, poison_ids, delta, num_train, device):
        self.poison_ids = torch.as_tensor(poison_ids, device=device, dtype=torch.long)
        self.delta = delta.to(device)
        self.slot_of = torch.full((num_train,), -1, dtype=torch.long, device=device)
        self.slot_of[torch.as_tensor(poison_ids, device=device, dtype=torch.long)] = torch.arange(
            len(poison_ids), device=device)

    def __call__(self, x, idx):
        slots = self.slot_of[idx]
        is_poison = slots >= 0
        if is_poison.any():
            x = x.clone()
            x[is_poison] = x[is_poison] + self.delta[slots[is_poison]]
        return x


@torch.no_grad()
def evaluate_accuracy(model, x, y, batch_size=1000):
    """Accuracy and mean loss of `model` on (x, y)."""
    model.eval()
    correct, loss_sum = 0, 0.0
    for start in range(0, len(x), batch_size):
        out = model(x[start:start + batch_size])
        target = y[start:start + batch_size]
        loss_sum += F.cross_entropy(out, target, reduction='sum').item()
        correct += (out.argmax(dim=1) == target).sum().item()
    return correct / len(x), loss_sum / len(x)


@torch.no_grad()
def check_targets(model, target_x, true_classes, intended_classes):
    """What the model predicts on the target image(s) (forest/victims/training.py, `check_targets`).

    Success of the attack = the target is classified as the *intended* (adversarial) class.
    Merely misclassifying the target does not count (Appendix B).
    """
    model.eval()
    out = model(target_x)
    probs = torch.softmax(out, dim=1)
    pred = out.argmax(dim=1)
    return dict(
        prediction=pred.tolist(),
        adv_success=(pred == intended_classes).float().mean().item(),
        adv_loss=F.cross_entropy(out, intended_classes).item(),
        clean_correct=(pred == true_classes).float().mean().item(),
        clean_loss=F.cross_entropy(out, true_classes).item(),
        prob_intended=probs.gather(1, intended_classes.view(-1, 1)).flatten().tolist(),
        prob_true=probs.gather(1, true_classes.view(-1, 1)).flatten().tolist(),
    )


def _flat_grad(model, x, y):
    """Gradient of the mean cross-entropy w.r.t. all parameters, as one vector, in eval mode (BN running stats,
    as when brewing). Uses autograd.grad, so the .grad buffers of the training step are left untouched."""
    was_training = model.training
    model.eval()
    loss = F.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    model.train(was_training)
    return torch.cat([g.reshape(-1) for g in grads]), loss.item()


def _cos(a, b):
    return (torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)).item()


@torch.no_grad()
def _batch_grad_vector(model):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in model.parameters()])


def train_model(model, data, cfg, augmenter=None, injector=None, valid=None, targets=None, log=print, tag='',
                probe=None, train_ids=None, start_epoch=0, init_state=None, on_epoch_end=None):
    """Train `model` from its current initialisation with the paper's recipe.

    data      : CIFAR10Data (normalised tensors on the device)
    cfg       : TrainConfig
    augmenter : RandomTransform (used if cfg.augment)
    injector  : PoisonInjector or None (None = clean training)
    valid     : (x, y) clean validation set = test set without the targets
    targets   : dict(x=..., true=..., intended=...) for monitoring the target during training

    Extension options (all off by default; then the training is exactly the one above):
    probe       : PoisonInjector whose poisons are monitored (--log_alignment) even if they are not trained on
                  (default: `injector`)
    train_ids   : indices of the training images to train on (default: all), e.g. without the poisons
    start_epoch : continue a training at this epoch, from `init_state` = dict(optimizer=..., rng=...) saved by
                  `checkpoint_state` (the model weights are loaded by the caller). The schedule is this cfg's,
                  evaluated at start_epoch (the checkpoint's learning rate is ignored).
    on_epoch_end: called as on_epoch_end(epochs_done, model, optimizer) at the end of each epoch

    Returns a history dict with per-epoch statistics.
    """
    device = data.train_x.device
    cfg.check_dynamics()
    optimizer, scheduler = make_optimizer(model, cfg)
    if init_state is not None:
        optimizer.load_state_dict(init_state['optimizer'])          # momentum buffers
        for group in optimizer.param_groups:
            group['lr'] = group['initial_lr'] = cfg.lr
        scheduler = make_scheduler(optimizer, cfg)
        with warnings.catch_warnings():                             # "scheduler.step() before optimizer.step()"
            warnings.simplefilter('ignore')
            for _ in range(start_epoch):
                scheduler.step()
        _set_rng_state(init_state['rng'])
    probe = probe if probe is not None else injector
    use_amp = cfg.amp and device.type == 'cuda'
    scaler = _make_grad_scaler() if use_amp else None

    num_train = len(data.train_x)
    if train_ids is not None:
        train_ids = torch.as_tensor(train_ids, device=device, dtype=torch.long)
        num_train = len(train_ids)
    history = dict(epoch=[], lr=[], train_loss=[], train_acc=[], valid_epoch=[], valid_acc=[], valid_loss=[],
                   target_adv_loss=[], target_adv_success=[], target_clean_loss=[], target_prob_intended=[])
    monitor = cfg.log_alignment is not None and targets is not None
    if monitor:
        for key in ('align_batch_adv', 'align_batch_clean', 'target_adv_grad_norm', 'batch_grad_norm',
                    'prop1_bound_paper', 'prop1_bound_proof',
                    'poison_loss', 'poison_acc', 'poison_grad_norm', 'poison_target_cos',
                    'step_target_margin', 'step_poison_loss'):
            history[key] = []
    swa = None

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        permutation = torch.randperm(num_train, device=device)
        if train_ids is not None:
            permutation = train_ids[permutation]
        loss_sum, correct, seen = 0.0, 0, 0
        cos_adv, cos_clean, adv_norms, batch_norms, bound_paper, bound_proof = [], [], [], [], [], []
        step_margin, step_ploss = [], []

        def prepare(idx):
            x, y = data.train_x[idx], data.train_y[idx]
            if injector is not None:
                x = injector(x, idx)
            if cfg.augment and augmenter is not None:
                x = augmenter(x)
            return x, y

        def monitor_step():
            # Paper Fig. 11 / Fig. 2: cosine between this step's training gradient grad L(theta) (measured
            # before the optional DP clipping/noise, already unscaled under AMP) and the target's adversarial
            # gradient grad L_adv(theta) (Fig. 11a) / clean-label gradient grad L_t(theta) (Fig. 11c). The
            # target gradients are taken in eval mode (BN running statistics, a single image), as in brewing;
            # the official repository does not contain the code of these figures.
            g_batch = _batch_grad_vector(model)
            g_adv, _ = _flat_grad(model, targets['x'], targets['intended'])
            g_clean, _ = _flat_grad(model, targets['x'], targets['true'])
            c = _cos(g_batch, g_adv)
            cos_adv.append(c)
            cos_clean.append(_cos(g_batch, g_clean))
            adv_norms.append(g_adv.norm().item())
            batch_norms.append(g_batch.norm().item())
            # Prop. 1, eq. (4) (Fig. 5): (1 - B) |grad L| / |grad L_adv| as printed, and the inverse ratio that
            # the proof actually needs (see the errata in the README); averaged per step, not from epoch means
            bound_paper.append(c * batch_norms[-1] / (adv_norms[-1] + 1e-12))
            bound_proof.append(c * adv_norms[-1] / (batch_norms[-1] + 1e-12))
            # the target's logit margin (intended logit - largest other logit; > 0 <=> fooled) and the
            # poisons' loss at this step, to see which moves first around a learning-rate drop
            step_margin.append(_target_margin(model, targets))
            if probe is not None:
                step_ploss.append(_poison_loss(model, data, probe))

        active = cfg.dynamics_from is not None and epoch >= cfg.dynamics_from
        if not active:
            for b, start in enumerate(range(0, num_train, cfg.batch_size)):
                idx = permutation[start:start + cfg.batch_size]
                x, y = prepare(idx)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                    loss = F.cross_entropy(out, y)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if monitor and b % cfg.log_alignment == 0:
                    monitor_step()
                _maybe_privacy_defense(model, cfg)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                loss_sum += loss.item() * len(y)
                correct += (out.argmax(dim=1) == y).sum().item()
                seen += len(y)
                if cfg.max_batches is not None and b + 1 >= cfg.max_batches:
                    break
        else:
            loss_sum, correct, seen, n_steps = _dynamics_epoch(model, optimizer, cfg, permutation, num_train,
                                                               prepare, monitor_step if monitor else None, train_ids,
                                                               device)
            history.setdefault('dynamics_steps', []).append(n_steps)

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        history['epoch'].append(epoch)
        history['lr'].append(current_lr)
        if cfg.dynamics_from is not None:
            scale = cfg.large_batch if (cfg.large_batch and epoch >= cfg.dynamics_from) else 1
            history.setdefault('effective_lr', []).append(current_lr * scale)
            if cfg.grad_penalty_follow_lr and epoch >= cfg.dynamics_from:
                history.setdefault('grad_penalty_coef', []).append(grad_penalty_coefficient(cfg, current_lr))
        history['train_loss'].append(loss_sum / seen)
        history['train_acc'].append(correct / seen)

        # The target is checked every epoch (a single image, so it is free); this gives the
        # curves of Fig. 9 of the paper.
        message = f'{tag}epoch {epoch:2d} | lr {current_lr:.4f} | train loss {loss_sum / seen:.4f} acc {correct / seen:6.2%}'
        if targets is not None:
            t = check_targets(model, targets['x'], targets['true'], targets['intended'])
            history['target_adv_loss'].append(t['adv_loss'])
            history['target_adv_success'].append(t['adv_success'])
            history['target_clean_loss'].append(t['clean_loss'])
            history['target_prob_intended'].append(t['prob_intended'])
            message += f' | target: adv loss {t["adv_loss"]:.3f}, pred {t["prediction"]}'
        if monitor:
            mean = lambda xs: sum(xs) / len(xs) if xs else float('nan')
            history['align_batch_adv'].append(mean(cos_adv))
            history['align_batch_clean'].append(mean(cos_clean))
            history['target_adv_grad_norm'].append(mean(adv_norms))
            history['batch_grad_norm'].append(mean(batch_norms))
            history['prop1_bound_paper'].append(mean(bound_paper))
            history['prop1_bound_proof'].append(mean(bound_proof))
            history['step_target_margin'].append(step_margin)
            history['step_poison_loss'].append(step_ploss)
            if probe is not None:
                # the poisons as the victim sees them (no augmentation): are they fit, and do they still push?
                ids = probe.poison_ids
                px = data.train_x[ids] + probe.delta
                py = data.train_y[ids]
                g_p, p_loss = _flat_grad(model, px, py)
                g_adv, _ = _flat_grad(model, targets['x'], targets['intended'])
                with torch.no_grad():
                    model.eval()
                    p_acc = (model(px).argmax(dim=1) == py).float().mean().item()
                    model.train()
                history['poison_loss'].append(p_loss)
                history['poison_acc'].append(p_acc)
                history['poison_grad_norm'].append(g_p.norm().item())
                history['poison_target_cos'].append(_cos(g_p, g_adv))
                message += f' | poisons: loss {p_loss:.3f} acc {p_acc:.0%} cos {history["poison_target_cos"][-1]:+.3f}'
            message += f' | cos(batch, adv) {history["align_batch_adv"][-1]:+.4f}'

        is_last = epoch == cfg.epochs - 1
        if valid is not None and (epoch % cfg.validate_every == 0 or is_last):
            acc, vloss = evaluate_accuracy(model, *valid)
            history['valid_epoch'].append(epoch)
            history['valid_acc'].append(acc)
            history['valid_loss'].append(vloss)
            message += f' | valid acc {acc:6.2%}'
        log(message)
        if cfg.swa_start is not None and epoch >= cfg.swa_start:
            if swa is None:
                swa = torch.optim.swa_utils.AveragedModel(model)      # n_averaged = 0 until the first update
            swa.update_parameters(model)
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1, model, optimizer)

    if swa is not None:
        # batch-norm statistics of the averaged weights, from the training images as trained on (poisons included,
        # no augmentation), then the target and the accuracy of the average. The trained model is not touched.
        avg = swa.module
        _recompute_bn(avg, data, injector, train_ids, cfg.batch_size)
        history['swa'] = dict(start=cfg.swa_start, epochs_averaged=int(swa.n_averaged.item()),
                              target=check_targets(avg, targets['x'], targets['true'], targets['intended'])
                              if targets is not None else None,
                              valid_acc=evaluate_accuracy(avg, *valid)[0] if valid is not None else None)
        log(f'{tag}weight average of epochs {cfg.swa_start}-{cfg.epochs - 1}: '
            + (f'target pred {history["swa"]["target"]["prediction"]}, ' if targets is not None else '')
            + (f'valid acc {history["swa"]["valid_acc"]:.2%}' if valid is not None else ''))
        del swa, avg
    return history


def svag_coefficients(l):
    """c1, c2 of the SVAG gradient c1 g1 + c2 g2 (Li, Malladi & Arora 2021): c1 + c2 = 1 (same mean) and
    c1^2 + c2^2 = l (covariance x l for two independent mini-batch gradients g1, g2)."""
    r = (2 * l - 1) ** 0.5
    return (1 + r) / 2, (1 - r) / 2


def grad_penalty_coefficient(cfg, lr):
    """lambda used at the current epoch: cfg.grad_penalty, or with grad_penalty_follow_lr cfg.grad_penalty times the
    current lr over the scheduled lr at epoch dynamics_from (step scheduler)."""
    if cfg.grad_penalty is None or not cfg.grad_penalty_follow_lr:
        return cfg.grad_penalty
    lr_ref = cfg.lr * cfg.gamma ** sum(m <= cfg.dynamics_from for m in cfg.get_milestones())
    return cfg.grad_penalty * lr / lr_ref


def _dynamics_epoch(model, optimizer, cfg, permutation, num_train, prepare, monitor_step, train_ids, device):
    """One epoch with the modified step rule of TrainConfig.dynamics_from (learning-rate study). Returns the training
    loss sum / correct count / number of images of the epoch (on the first mini-batch of each step for svag) and the
    number of optimizer steps. Monitoring (monitor_step) runs after the step's full gradient is in .grad, every
    max(1, log_alignment // K) steps, i.e. about as many times per epoch as in normal training."""
    bs = cfg.batch_size
    loss_sum, correct, seen, n_steps = 0.0, 0, 0, 0
    params = [p for p in model.parameters() if p.requires_grad]
    mini = list(range(0, num_train, bs))
    if cfg.max_batches is not None:
        mini = mini[:cfg.max_batches]

    if cfg.large_batch is not None:
        K = int(cfg.large_batch)
        every = max(1, cfg.log_alignment // K) if cfg.log_alignment else None
        for g0 in range(0, len(mini), K):
            group = mini[g0:g0 + K]
            group_size = sum(min(bs, num_train - st) for st in group)
            optimizer.zero_grad(set_to_none=True)
            for st in group:
                idx = permutation[st:st + bs]
                x, y = prepare(idx)
                out = model(x)
                loss = F.cross_entropy(out, y)
                (loss * (len(y) / group_size)).backward()        # mean over the large batch
                loss_sum += loss.item() * len(y)
                correct += (out.argmax(dim=1) == y).sum().item()
                seen += len(y)
            if monitor_step is not None and n_steps % every == 0:
                monitor_step()
            _maybe_privacy_defense(model, cfg)
            saved = [group_['lr'] for group_ in optimizer.param_groups]
            for group_ in optimizer.param_groups:
                group_['lr'] = group_['lr'] * K
            optimizer.step()
            for group_, lr in zip(optimizer.param_groups, saved):
                group_['lr'] = lr
            n_steps += 1
        return loss_sum, correct, seen, n_steps

    penalty_coef = grad_penalty_coefficient(cfg, optimizer.param_groups[0]['lr'])
    if cfg.svag is not None:
        c1, c2 = svag_coefficients(cfg.svag)
        permutation2 = torch.randperm(num_train, device=device)    # independent second stream of mini-batches
        if train_ids is not None:
            permutation2 = train_ids[permutation2]
    for b, st in enumerate(mini):
        idx = permutation[st:st + bs]
        x, y = prepare(idx)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out, y)
        if cfg.svag is not None:
            idx2 = permutation2[st:st + bs]
            x2, y2 = prepare(idx2)
            loss2 = F.cross_entropy(model(x2), y2)
            (c1 * loss + c2 * loss2).backward()
        else:                                                       # grad_penalty
            grads = torch.autograd.grad(loss, params, create_graph=True)
            penalty = sum(g.pow(2).sum() for g in grads)
            (loss + penalty_coef * penalty).backward()
        if monitor_step is not None and b % cfg.log_alignment == 0:
            monitor_step()
        _maybe_privacy_defense(model, cfg)
        optimizer.step()
        n_steps += 1
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        seen += len(y)
    return loss_sum, correct, seen, n_steps


def checkpoint_state(model, optimizer):
    """What `train_model(start_epoch=..., init_state=...)` needs to continue a training exactly: weights, optimizer
    (momentum) and random-generator states (CPU and CUDA), taken at the end of an epoch."""
    rng = dict(cpu=torch.get_rng_state())
    if torch.cuda.is_available():
        rng['cuda'] = torch.cuda.get_rng_state_all()
    # deep copy: state_dict() returns references to the live tensors, which the training keeps changing
    return copy.deepcopy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng))


def _set_rng_state(rng):
    torch.set_rng_state(rng['cpu'].cpu())
    if 'cuda' in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([r.cpu() for r in rng['cuda']])


@torch.no_grad()
def _target_margin(model, targets):
    was_training = model.training
    model.eval()
    out = model(targets['x'])[0]
    intended = int(targets['intended'][0])
    others = torch.cat([out[:intended], out[intended + 1:]])
    model.train(was_training)
    return (out[intended] - others.max()).item()


@torch.no_grad()
def _poison_loss(model, data, probe):
    was_training = model.training
    model.eval()
    out = model(data.train_x[probe.poison_ids] + probe.delta)
    model.train(was_training)
    return F.cross_entropy(out, data.train_y[probe.poison_ids]).item()


@torch.no_grad()
def _recompute_bn(model, data, injector, train_ids, batch_size):
    """Batch-norm running statistics recomputed from scratch (cumulative average over one pass), as
    torch.optim.swa_utils.update_bn does."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    momenta = {}
    for m in bns:
        m.reset_running_stats()
        momenta[m] = m.momentum
        m.momentum = None
    model.train()
    ids = train_ids if train_ids is not None else torch.arange(len(data.train_x), device=data.train_x.device)
    for start in range(0, len(ids), batch_size):
        idx = ids[start:start + batch_size]
        x = data.train_x[idx]
        if injector is not None:
            x = injector(x, idx)
        model(x)
    for m in bns:
        m.momentum = momenta[m]
    model.eval()


def _make_grad_scaler():
    """GradScaler for mixed precision (the API moved between PyTorch versions)."""
    try:
        return torch.amp.GradScaler('cuda')
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def _maybe_privacy_defense(model, cfg):
    """Batch-level gradient clipping + Gaussian noise, as in the official code (Fig. 4b, App. F.3).

    This is NOT real differential privacy (clipping is per batch, not per example); it is only
    included to reproduce the paper's defense experiment.
    """
    if cfg.gradient_clip is None and cfg.gradient_noise is None:
        return
    with torch.no_grad():
        clip = cfg.gradient_clip
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if cfg.gradient_noise is not None:
            scale = (clip if clip is not None else 1.0) * cfg.gradient_noise
            for p in model.parameters():
                if p.grad is not None:
                    p.grad += torch.randn_like(p) * scale
