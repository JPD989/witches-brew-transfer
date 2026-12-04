"""Poison brewing by gradient matching (paper Section 3, Algorithm 1).

Faithful re-implementation of forest/witchcoven/witch_base.py (`_brew`, `_run_trial`,
`_batched_step`) and forest/witchcoven/witch_matching.py (`_passenger_loss`).

Notation (paper)                              Code
-----------------------------------------------------------------------------------
x^t, y^adv     target image, adversarial label  targets['x'], targets['intended']
x_i + Delta_i  poisoned training images         poison_x + delta
theta          parameters of the clean model    model.parameters()  (never updated here)
grad_theta L(F(x^t, theta), y^adv)              target_grad (computed once, fixed)
sum_i grad_theta L(F(x_i + Delta_i), y_i)       poison_grad (recomputed at every step)
B(Delta, theta) = 1 - cos(target_grad, poison_grad)   eq. (3) -> alignment_loss()

One brewing step (repeated M = 250 times, for each of R = 8 restarts):
    1. x = poison images + Delta, then a random differentiable augmentation
    2. poison_grad = d CE(model(x), y) / d theta     with create_graph=True
    3. B = 1 - <target_grad, poison_grad> / (|target_grad| |poison_grad|)
    4. B.backward()  ->  dB/dDelta   (this is the "double backprop" through the gradient)
    5. signed Adam step on Delta, step-size decay, projection onto the l_inf ball and [0,1] pixels
The restart with the smallest final B is kept.
"""

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import BREW_DEFAULTS


@dataclass
class BrewConfig:
    eps: float = BREW_DEFAULTS['eps']                 # l_inf bound in 0..255 units
    restarts: int = BREW_DEFAULTS['restarts']         # R
    attackiter: int = BREW_DEFAULTS['attackiter']     # M
    tau: float = BREW_DEFAULTS['tau']                 # step size of signed Adam
    pbatch: int = BREW_DEFAULTS['pbatch']             # poisons per batch during brewing
    loss: str = BREW_DEFAULTS['loss']                 # 'similarity' (cosine, eq. 3) or 'SE' (Euclidean, eq. 2)
    target_criterion: str = BREW_DEFAULTS['target_criterion']   # 'cross-entropy' or 'cw' (Table 8)
    init: str = BREW_DEFAULTS['init']                 # 'randn', 'rand' or 'zero'
    augment: bool = True                              # differentiable augmentation while brewing (paugment)
    scheduling: bool = True                           # step-size decay at 3/8, 5/8, 7/8 of the steps
    log_every: int = None                             # default: attackiter // 5 (as official)


# --------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------
def cw_loss(outputs, intended_classes, clamp=-100):
    """Carlini-Wagner style loss (forest/utils.py), only used for the Table 8 ablation."""
    top_logits, _ = torch.max(outputs, 1)
    intended_logits = outputs.gather(1, intended_classes.view(-1, 1)).flatten()
    return torch.clamp(top_logits - intended_logits, min=clamp).mean()


def classification_loss(outputs, labels, criterion):
    if criterion in ('cw', 'carlini-wagner'):
        return cw_loss(outputs, labels)
    return F.cross_entropy(outputs, labels)


def parameter_gradient(model, x, labels, criterion='cross-entropy', create_graph=False):
    """Gradient of the (mean) loss w.r.t. ALL parameters of the model, as a tuple of tensors."""
    loss = classification_loss(model(x), labels, criterion)
    return torch.autograd.grad(loss, list(model.parameters()), create_graph=create_graph, retain_graph=create_graph)


def gradient_norm(grads):
    return torch.sqrt(sum(g.detach().pow(2).sum() for g in grads))


def alignment_loss(poison_grad, target_grad, target_norm, kind='similarity'):
    """The matching objective between the poison gradient and the (fixed) target gradient.

    kind='similarity' : B = 1 - <g_t, g_p> / (|g_t| |g_p|)           (eq. 3, the paper's default)
    kind='SE'         : 0.5 |g_t - g_p|^2 / |g_t|                    (eq. 2, Euclidean ablation)

    The sums run over all layers, i.e. the gradients are treated as one long vector.
    Same arithmetic as `_passenger_loss` in forest/witchcoven/witch_matching.py.
    """
    if kind == 'similarity':
        inner = sum((t * p).sum() for t, p in zip(target_grad, poison_grad))
        poison_norm = torch.sqrt(sum(p.pow(2).sum() for p in poison_grad))
        return 1 - inner / (target_norm * poison_norm)
    if kind == 'SE':
        return sum(0.5 * (t - p).pow(2).sum() for t, p in zip(target_grad, poison_grad)) / target_norm
    raise ValueError(f'Unknown matching loss {kind}')


# --------------------------------------------------------------------------------------
# Delta initialisation and projection
# --------------------------------------------------------------------------------------
def initialize_delta(num_poisons, eps_norm, init='randn', shape=(3, 32, 32), device='cpu'):
    """Random start inside the l_inf ball (Kettle.initialize_poison in the official code).

    eps_norm is eps/255/std, of shape (1, 3, 1, 1) (the bound in normalised units, per channel).
    Note: like the official code, the initial point is only clipped to the eps-ball; the
    valid-pixel constraint is enforced after the first update.
    """
    if init == 'zero':
        delta = torch.zeros(num_poisons, *shape, device=device)
    elif init == 'rand':
        delta = (torch.rand(num_poisons, *shape, device=device) - 0.5) * 2 * eps_norm
    elif init == 'randn':
        delta = torch.randn(num_poisons, *shape, device=device) * eps_norm
    else:
        raise ValueError(f'Unknown init {init}')
    return torch.max(torch.min(delta, eps_norm), -eps_norm)


@torch.no_grad()
def project(delta, poison_x, eps_norm, data):
    """Projection onto the constraint set C of eq. (1).

    1) |Delta| <= eps (per pixel and channel)  -> the l_inf ball
    2) poison_x + Delta stays a valid image, i.e. its pixels stay in [0, 1]
    Everything is in normalised units: pixel p in [0,1] corresponds to (p - mean) / std.
    """
    delta.data = torch.max(torch.min(delta, eps_norm), -eps_norm)
    upper = (1 - data.mean) / data.std - poison_x
    lower = -data.mean / data.std - poison_x
    delta.data = torch.max(torch.min(delta, upper), lower)
    return delta


# --------------------------------------------------------------------------------------
# Brewing
# --------------------------------------------------------------------------------------
def brew_poisons(models, data, setup, cfg, augmenter=None, log=print, checkpoint=None):
    """Run Algorithm 1 and return the best perturbation found over the restarts.

    models : list of K clean, trained networks (K = 1 is the paper's default; K > 1 is the
             ensemble variant of Section 3.4). They are only used in eval mode, never updated.
    data   : CIFAR10Data
    setup  : PoisonSetup (target id, intended class, poison ids)
    cfg    : BrewConfig
    checkpoint : optional path. After every restart, the restarts done so far (scores, histories, best Delta)
             and the random-number state are saved there, and a later call with the same path continues after
             the last finished restart; with the restored random state the result is the same as without the
             interruption. Only bookkeeping: the algorithm is unchanged.
    Returns (delta, info): delta is a (P, 3, 32, 32) tensor in normalised units, on the CPU.
    """
    device = data.train_x.device
    poison_ids = torch.as_tensor(setup.poison_ids, device=device)
    poison_x = data.train_x[poison_ids]                  # clean poison images (normalised)
    poison_y = data.train_y[poison_ids]                  # their true labels (= intended class)
    target_ids = torch.as_tensor(setup.target_ids, device=device)
    target_x = data.test_x[target_ids]
    intended = torch.full((len(target_ids),), setup.intended_class, device=device, dtype=torch.long)
    eps_norm = data.eps_normalized(cfg.eps)

    # ---- the target gradients are computed once (one per model) --------------------------
    for model in models:
        model.eval()           # the official code uses eval mode (BN running stats) while brewing
    target_grads, target_norms = [], []
    for model in models:
        grads = [g.detach() for g in parameter_gradient(model, target_x, intended, cfg.target_criterion)]
        target_grads.append(grads)
        target_norms.append(gradient_norm(grads))
    log(f'Target gradient norm(s): {[round(n.item(), 4) for n in target_norms]}')

    # Step size: "rule 2" of the official code for Adam / signAdam
    tau0 = cfg.tau * (cfg.pbatch / 512) / len(models)
    log_every = cfg.log_every or max(cfg.attackiter // 5, 1)

    best_delta, best_score, best_trial, scores, histories = None, float('inf'), None, [], []
    if checkpoint is not None and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        scores, histories = state['scores'], state['histories']
        best_delta, best_score, best_trial = state['best_delta'], state['best_score'], state['best_trial']
        torch.set_rng_state(state['cpu_rng'])
        if state['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        log(f'Resuming the brewing after restart {len(scores)}/{cfg.restarts} (losses so far '
            f'{[round(s, 4) for s in scores]}) from {checkpoint}')
    for trial in range(len(scores), cfg.restarts):
        delta, score, trial_history = _run_trial(models, data, poison_x, poison_y, eps_norm, target_grads,
                                                 target_norms, tau0, cfg, augmenter, log, log_every, trial)
        scores.append(score)
        histories.append(trial_history)
        if score < best_score:
            best_score, best_delta, best_trial = score, delta.detach().cpu().clone(), trial
        log(f'Restart {trial + 1}/{cfg.restarts} finished with alignment loss {score:.4f}')
        if checkpoint is not None and trial + 1 < cfg.restarts:
            torch.save(dict(scores=scores, histories=histories, best_delta=best_delta, best_score=best_score,
                            best_trial=best_trial, cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                       checkpoint + '.tmp')
            os.replace(checkpoint + '.tmp', checkpoint)          # atomic: a kill never leaves a half-written file

    log(f'Selected restart {best_trial + 1} with minimal alignment loss {best_score:.4f} '
        f'(all: {[round(s, 4) for s in scores]})')
    info = dict(best_alignment_loss=best_score, best_restart=best_trial, restart_losses=scores,
                histories=histories, target_grad_norms=[n.item() for n in target_norms], tau0=tau0)
    return best_delta, info


def _run_trial(models, data, poison_x, poison_y, eps_norm, target_grads, target_norms, tau0, cfg,
               augmenter, log, log_every, trial):
    """One restart: M steps of signed Adam on Delta (forest/witchcoven/witch_base.py, `_run_trial`)."""
    num_poisons = len(poison_x)
    delta = initialize_delta(num_poisons, eps_norm, cfg.init, shape=poison_x.shape[1:], device=poison_x.device)
    delta.requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=tau0, weight_decay=0)
    scheduler = None
    if cfg.scheduling:
        M = cfg.attackiter
        # milestones as in the official code: 3/8, 5/8, 7/8 of the steps (93, 156, 218 for M = 250)
        milestones = [int(M // 2.667), int(M // 1.6), int(M // 1.142)]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    history = dict(step=[], alignment_loss=[], poison_acc=[])

    for step in range(cfg.attackiter):
        delta.grad = torch.zeros_like(delta)
        loss_sum, correct, num_batches = 0.0, 0, 0

        # Poisons are processed in batches of `pbatch` (one batch for 500 poisons). The
        # gradient of each batch's own alignment loss is written into delta.grad.
        for start in range(0, num_poisons, cfg.pbatch):
            sl = slice(start, start + cfg.pbatch)
            delta_slice = delta[sl].detach().clone().requires_grad_(True)
            x = poison_x[sl] + delta_slice
            if cfg.augment and augmenter is not None:
                x = augmenter(x)

            batch_loss = 0.0
            for k, (model, target_grad, target_norm) in enumerate(zip(models, target_grads, target_norms)):
                outputs = model(x)
                poison_loss = classification_loss(outputs, poison_y[sl], cfg.target_criterion)
                poison_grad = torch.autograd.grad(poison_loss, list(model.parameters()),
                                                  retain_graph=True, create_graph=True)
                loss = alignment_loss(poison_grad, target_grad, target_norm, cfg.loss)
                # accumulates dB/dDelta into delta_slice.grad (summed over the models of an ensemble);
                # the augmented batch x is shared by all models, so its graph is kept until the last one
                loss.backward(retain_graph=k < len(models) - 1)
                batch_loss += loss.item() / len(models)
                correct += (outputs.argmax(dim=1) == poison_y[sl]).sum().item() / len(models)

            delta.grad[sl] = delta_slice.grad.detach()
            loss_sum += batch_loss
            num_batches += 1

        # signed Adam step + step-size decay + projection
        delta.grad.sign_()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad(set_to_none=False)
        project(delta, poison_x, eps_norm, data)

        mean_loss = loss_sum / num_batches
        history['step'].append(step)
        history['alignment_loss'].append(mean_loss)
        history['poison_acc'].append(correct / num_poisons)
        if step % log_every == 0 or step == cfg.attackiter - 1:
            log(f'  restart {trial + 1} | step {step:3d} | alignment loss B = {mean_loss:.4f} | '
                f'poison clean acc {correct / num_poisons:6.2%} | lr {optimizer.param_groups[0]["lr"]:.2e}')

    # As in the official code, the restart is scored with the (augmented) loss of its last step.
    return delta.detach(), mean_loss, history


@torch.no_grad()
def perturbation_stats(delta, data):
    """Size of the perturbation in 0..255 pixel units (to check the l_inf constraint)."""
    delta_pixels = (delta.to(data.std.device) * data.std) * 255
    return dict(linf=delta_pixels.abs().max().item(), mean_abs=delta_pixels.abs().mean().item())
