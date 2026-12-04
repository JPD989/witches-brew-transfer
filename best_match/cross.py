"""Plain t versus the damped directions (M + delta I)^-1 t: the surrogates, the directions and the poison sets.

ResNet18-16 / CIFAR-10, Witches' Brew (forest, unchanged). Every machine runs this same worker in the shared home
directory. It takes the first unit whose inputs exist and that no other machine has claimed, runs it, saves its result
atomically, and repeats until every unit is done or until 10 min before --stop.

    1. train surrogate s (3 seeds)                               out/s<s>/surrogate.pt
    2. lambda_min, lambda_max of M_s by Lanczos                    out/s<s>/lanczos.json
    then target by target:
    3. directions of (s, target): t, and (M_s + delta I)^-1 t by conjugate gradient for
       delta = 1.1, 3 and 10 |lambda_min(M_s)|                     out/s<s>/t<key>/directions.pt
    4. one poison set per direction, same brew seed                out/s<s>/t<key>/poison_<dir>.pt
       (and the same with forest's scalar_product loss instead of the cosine:   poison_ip_<dir>.pt)
scratch.py then trains victims from scratch on these poison sets.

M_s = Hessian of the mean cross-entropy at surrogate s on 5,120 fixed training images (no augmentation, BatchNorm in
eval mode, as during brewing), plus 5e-4 I for the weight decay.

    python -B cross.py --stop <unix time>
    python -B cross.py --smoke                # every step on a few batches, out_smoke/
"""
import argparse
import json
import math
import os
import shutil
import socket
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

import forest
from forest.utils import set_random_seed
from forest.witchcoven.witch_matching import WitchGradientMatching

SUR_SEEDS = [3259618859, 3259618860, 3259618861]     # surrogates s = 0, 1, 2
TARGETS = [str(2000000100 + i) for i in range(8)]    # the first 8 targets of the defense-anticipation study
DAMPINGS = {'d1.1': 1.1, 'd3': 3.0, 'd10': 10.0}     # delta = this multiple of |lambda_min(M_s)|
DIRS = ['t', *DAMPINGS]
# poison sets: Witches' Brew's cosine loss 1 - cos(g_P, v) ('t', 'd1.1', ...), and, added after the first results,
# forest's scalar_product loss -g_P . v / |v| ('ip_t', 'ip_d1.1', ...), for the same 4 directions v
POISONS = [*DIRS, *(f'ip_{d}' for d in DIRS)]
BREW_SEED, WD = 0, 5e-4
HESS_N, LANCZOS_ITERS, CG_TOL, CG_MAXIT = 5120, 100, 1e-4, 500

ap = argparse.ArgumentParser()
ap.add_argument('--stop', type=float, default=float('inf'), help='unix time; no unit starts after stop - 10 min')
ap.add_argument('--smoke', action='store_true')
cli = ap.parse_args()
OUT = Path(__file__).resolve().parent / ('out_smoke' if cli.smoke else 'out')
if cli.smoke:
    SUR_SEEDS, TARGETS, HESS_N, LANCZOS_ITERS, CG_MAXIT = SUR_SEEDS[:2], TARGETS[:1], 256, 5, 5
CLAIMS = OUT / 'claims'
CLAIMS.mkdir(parents=True, exist_ok=True)
HOST = socket.gethostname().split('.')[0]
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert cli.smoke or DEV.type == 'cuda', 'the experiment runs on a GPU (only --smoke may run on the CPU)'
SETUP = dict(device=DEV, dtype=torch.float32)
args = forest.options().parse_args([
    '--net', 'ResNet18-16', '--dataset', 'CIFAR10', '--epochs', '40', '--eps', '16', '--budget', '0.01',
    '--attackiter', '250', '--restarts', '1', '--pbatch', '128', '--vruns', '1', '--poisonkey', TARGETS[0],
    '--data_path', str(Path(__file__).resolve().parent / 'data')]       # CIFAR-10 in the shared home
    + (['--dryrun'] if cli.smoke else []))
S = range(len(SUR_SEEDS))


def log(*a):
    print(time.strftime('%H:%M:%S'), HOST, *a, flush=True)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{HOST}.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def save_pt(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{HOST}.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def last(stats):
    return {k: v[-1] for k, v in stats.items() if v}


# ---------------------------------------------------------------- units, their outputs and inputs
def units():
    for s in S:
        yield ('train', s)
    for s in S:
        yield ('lanczos', s)
    for key in TARGETS:
        yield from (('dirs', s, key) for s in S)
        yield from (('brew', s, key, d) for s in S for d in POISONS)


def output(u):
    sdir = OUT / f's{u[1]}'
    if u[0] == 'train':
        return sdir / 'surrogate.pt'
    if u[0] == 'lanczos':
        return sdir / 'lanczos.json'
    tdir = sdir / f't{u[2]}'
    if u[0] == 'dirs':
        return tdir / 'directions.pt'
    return tdir / f'poison_{u[3]}.pt'


def inputs(u):
    if u[0] == 'train':
        return []
    if u[0] == 'lanczos':
        return [('train', u[1])]
    if u[0] == 'dirs':
        return [('lanczos', u[1])]
    return [('dirs', u[1], u[2])]


def claim(u):
    """A unit belongs to the machine that creates its claim directory (mkdir is atomic on the NFS server). Claims are
    never removed once the unit is done ('done' file): NFS clients can see a finished unit's output late."""
    c = CLAIMS / '_'.join(map(str, u))
    if c.exists() and not (c / 'done').exists() and time.time() - c.stat().st_mtime > 2 * 3600:   # died 2 h ago
        shutil.rmtree(c, ignore_errors=True)
    try:
        c.mkdir()
    except FileExistsError:
        return False
    (c / HOST).write_text(f'{os.getpid()} {time.strftime("%H:%M:%S")}')
    return True


# ---------------------------------------------------------------- the network, data and M
args.modelkey = SUR_SEEDS[0]
net = forest.Victim(args, setup=SETUP)                # holds the weights of whichever surrogate a unit loads
args.modelkey = None
params = list(net.model.parameters())
shapes = [p.shape for p in params]
_kettle = {}


def kettle(key):
    if key not in _kettle:
        _kettle.clear()
        args.poisonkey = key
        _kettle[key] = forest.Kettle(args, net.defs.batch_size, net.defs.augmentations, setup=SETUP)
    return _kettle[key]


def load(s):
    net.model.load_state_dict(torch.load(OUT / f's{s}' / 'surrogate.pt', map_location=DEV))
    net.model.eval()


def flat(ts):
    return torch.cat([x.reshape(-1) for x in ts])


def unflat(v):
    return [x.view(sh) for x, sh in zip(torch.split(v, [math.prod(sh) for sh in shapes]), shapes)]


def cos(a, b):
    return (a @ b / (a.norm() * b.norm())).item()


_hess = {}


def hvp(v):
    """(M + WD I) v at the weights in net.model."""
    if not _hess:
        trainset = kettle(TARGETS[0]).trainset
        idx = torch.randperm(len(trainset), generator=torch.Generator().manual_seed(0))[:HESS_N].tolist()
        _hess['x'] = torch.stack([trainset[i][0] for i in idx]).to(DEV)
        _hess['y'] = torch.tensor([trainset[i][1] for i in idx], device=DEV)
    out = torch.zeros_like(v)
    for x, y in zip(_hess['x'].split(256), _hess['y'].split(256)):
        g = flat(torch.autograd.grad(F.cross_entropy(net.model(x), y, reduction='sum') / HESS_N, params,
                                     create_graph=True))
        out += flat(torch.autograd.grad(g @ v, params))
    return out + WD * v


def target_batch(k):
    return (torch.stack([d[0] for d in k.targetset]).to(DEV),
            torch.tensor(k.poison_setup['intended_class'], device=DEV))


# ---------------------------------------------------------------- the four kinds of unit
def train(s):
    args.modelkey = SUR_SEEDS[s]
    v = forest.Victim(args, setup=SETUP)
    args.modelkey = None
    t0 = time.time()
    stats = v.train(kettle(TARGETS[0]))           # clean training; the kettle's poisons are not used
    save_json(dict(seed=SUR_SEEDS[s], seconds=time.time() - t0, host=HOST, **last(stats), history=dict(stats)),
              OUT / f's{s}' / 'surrogate.json')
    save_pt(v.model.state_dict(), output(('train', s)))


def lanczos(s):
    load(s)
    n, m, t0 = sum(p.numel() for p in params), LANCZOS_ITERS, time.time()
    V = torch.zeros(m, n, device=DEV)
    v = torch.randn(n, generator=torch.Generator().manual_seed(1)).to(DEV)
    v /= v.norm()
    a, b, hist = [], [], []
    for j in range(m):
        V[j] = v
        w = hvp(v)
        a.append((w @ v).item())
        for _ in range(2):                                    # full reorthogonalization, twice
            w -= V[:j + 1].T @ (V[:j + 1] @ w)
        b.append(w.norm().item())
        v = w / b[-1]
        T = torch.diag(torch.tensor(a, dtype=torch.float64)) \
            + torch.diag(torch.tensor(b[:-1], dtype=torch.float64), 1) \
            + torch.diag(torch.tensor(b[:-1], dtype=torch.float64), -1)
        lam, Q = torch.linalg.eigh(T)
        res = b[-1] * Q[-1].abs()                             # residual norm of each Ritz pair
        hist.append(dict(iter=j + 1, lam_min=lam[0].item(), res_min=res[0].item(),
                         lam_max=lam[-1].item(), res_max=res[-1].item()))
    save_json(dict(hess_n=HESS_N, iters=m, seconds=time.time() - t0, host=HOST, **hist[-1],
                   ritz_smallest=lam[:5].tolist(), ritz_largest=lam[-5:].tolist(), history=hist, alpha=a, beta=b),
              output(('lanczos', s)))


def cg(A, b):
    """Conjugate gradient for A x = b from x = 0, until ||b - A x|| <= CG_TOL ||b|| or CG_MAXIT products."""
    x, r = torch.zeros_like(b), b.clone()
    p, rr, bn, res, snaps = r.clone(), (r @ r).item(), b.norm().item(), [], {}
    for _ in range(CG_MAXIT):
        Ap = A(p)
        pAp = (p @ Ap).item()
        assert pAp > 0, 'M + delta I is not positive definite along a CG direction'
        alpha = rr / pAp
        x += alpha * p
        r -= alpha * Ap
        rr_new = (r @ r).item()
        res.append(math.sqrt(rr_new) / bn)
        for tol in (1e-2, 1e-3):                              # iterates kept to see how much the direction still moves
            if res[-1] <= tol and tol not in snaps:
                snaps[tol] = x.clone()
        if res[-1] <= CG_TOL:
            break
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x, res, snaps


def dirs(s, key):
    load(s)
    k = kettle(key)
    targets, intended = target_batch(k)
    t = flat(net.gradient(targets, intended)[0])
    lz = json.loads(output(('lanczos', s)).read_text())
    with torch.no_grad():
        adv = F.cross_entropy(net.model(targets), intended).item()
    info = dict(target_id=k.target_ids.tolist(), intended_class=[int(c) for c in k.poison_setup['intended_class']],
                target_class=int(k.poison_setup['target_class']), surrogate_adv_loss=adv,
                lam_min=lz['lam_min'], lam_max=lz['lam_max'], t_norm=t.norm().item(), host=HOST)
    out = {'t': t.cpu()}
    for d, mult in DAMPINGS.items():
        delta, t0 = mult * abs(lz['lam_min']), time.time()
        A = lambda v: hvp(v) + delta * v                      # noqa: E731
        x, res, snaps = cg(A, t)
        info[d] = dict(mult=mult, delta=delta, iters=len(res), residuals=res, converged=res[-1] <= CG_TOL,
                       true_residual=((t - A(x)).norm() / t.norm()).item(), cos_with_t=cos(x, t),
                       cos_final_with_iterate_at_residual={str(tol): cos(x, xs) for tol, xs in snaps.items()},
                       norm=x.norm().item(), seconds=time.time() - t0)
        out[d] = x.cpu()
        log(f"  {d}: delta {delta:.3g}, {len(res)} CG steps, residual {res[-1]:.1e}, cos with t {info[d]['cos_with_t']:.3f}")
    save_json(info, output(('dirs', s, key)).with_suffix('.json'))
    save_pt(out, output(('dirs', s, key)))


class WitchDirection(WitchGradientMatching):
    """Witches' Brew with its target gradient replaced by `direction` (None: unchanged Witches' Brew)."""

    def __init__(self, args, setup, t, direction):
        super().__init__(args, setup)
        self.t, self.direction = t, direction

    def _initialize_brew(self, victim, kettle):
        super()._initialize_brew(victim, kettle)
        assert cos(flat(self.target_grad), self.t) > 0.9999, "Witches' Brew computed a different t"
        if self.direction is not None:
            self.target_grad, self.target_gnorm = unflat(self.direction), self.direction.norm()


def brew(s, key, d):
    load(s)
    k = kettle(key)
    D = {name: x.to(DEV) for name, x in torch.load(output(('dirs', s, key))).items()}
    v = d[len('ip_'):] if d.startswith('ip_') else d
    args.loss = 'scalar_product' if d.startswith('ip_') else 'similarity'          # 'similarity' is forest's default
    set_random_seed(BREW_SEED)
    witch, t0 = WitchDirection(args, SETUP, D['t'], None if v == 't' else D[v]), time.time()
    delta = witch.brew(net, k).detach().cpu()
    seconds = time.time() - t0
    # the poisons' gradient on surrogate s (no augmentation, BatchNorm in eval mode) against every direction
    net.model.eval()
    px = torch.stack([p[0] for p in k.poisonset]).to(DEV) + delta.to(DEV)
    py = torch.tensor([p[1] for p in k.poisonset], device=DEV)
    gp = flat(torch.autograd.grad(F.cross_entropy(net.model(px), py), params))
    save_json(dict(brewed_on=s, target=key, direction=d, loss=args.loss, matching_loss=witch.stat_optimal_loss,
                   seconds=seconds,
                   host=HOST, gP_norm=gp.norm().item(),
                   align={d2: dict(cos=cos(gp, x), inner=(gp @ x).item()) for d2, x in D.items()}),
              output(('brew', s, key, d)).with_suffix('.json'))
    save_pt(delta, output(('brew', s, key, d)))


RUN = dict(train=train, lanczos=lanczos, dirs=dirs, brew=brew)

# ---------------------------------------------------------------- the worker loop
for c in CLAIMS.iterdir():                              # unfinished claims left by an earlier run of this machine
    if (c / HOST).exists() and not (c / 'done').exists():
        shutil.rmtree(c, ignore_errors=True)
log('worker started; stop at', time.strftime('%H:%M', time.localtime(cli.stop)) if cli.stop < float('inf') else '-')
while True:
    pending = [u for u in units() if not output(u).exists()]
    if not pending:
        log('all units done')
        break
    if time.time() > cli.stop - 600:
        log('stop time reached')
        break
    u = next((u for u in pending if all(output(i).exists() for i in inputs(u)) and claim(u)), None)
    if u is None:
        time.sleep(30)
        continue
    name = '_'.join(map(str, u))
    log('start', name)
    t0 = time.time()
    try:
        RUN[u[0]](*u[1:])
        log('done', name, f'{time.time() - t0:.0f} s')
        (CLAIMS / name / 'done').write_text(time.strftime('%H:%M:%S'))
    except Exception:                                   # keep the claim, so that no machine repeats a failing unit
        log('FAILED', name)
        traceback.print_exc()
