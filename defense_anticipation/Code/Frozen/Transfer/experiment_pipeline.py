"""Reusable Witches' Brew experiment for a chosen deterministic image transform C.

For every case/seed: clean controls and three poisons (ordinary, aware of C
with original target, aware of C with transformed target); train each with
identity/C; evaluate each with identity/C. All constraints are imposed BEFORE C.
"""

import argparse
from collections import defaultdict
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from PIL import __version__ as pillow_version
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision

import forest
import forest.data.kettle as kettle_module
from forest.witchcoven.witch_matching import WitchGradientMatching
from experiment_transforms import Identity, make_transform, transform_description
from pilot_baseline import atomic_save, cpu_copy, rng_state, restore_rng


PIPELINE_VERSION = 1
METHODS = ("ordinary", "aware_original_target", "aware_transformed_target")


class TimeBudgetReached(Exception):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_digest(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()


def model_digest(state):
    return digest({key: tensor_digest(value) for key, value in state.items()})


def json_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def checkpoint_load(path, manifest):
    # Only checkpoints created locally by this project are loaded.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["manifest"] != manifest:
        raise RuntimeError(f"Checkpoint settings changed: {path}")
    return saved


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def forest_arguments(**changes):
    args = forest.options().parse_args([])
    defaults = dict(net=["ResNet18-16"], dataset="CIFAR10", epochs=40, eps=16.0,
                    budget=0.01, attackiter=250, restarts=1, pbatch=128,
                    ensemble=1, vruns=1, modelkey=None, poisonkey="2000000000")
    defaults.update(changes)
    for key, value in defaults.items():
        setattr(args, key, value)
    return args


def recipe(args):
    keys = ("net", "dataset", "epochs", "eps", "budget", "attackiter", "restarts", "pbatch",
            "attackoptim", "init", "tau", "scheduling", "target_criterion", "loss", "centreg",
            "normreg", "repel", "optimization", "noaugment", "paugment", "data_aug",
            "gradient_noise", "gradient_clip", "ensemble", "step", "full_data", "threatmodel", "targets")
    return {key: getattr(args, key) for key in keys}


def validate_transform(transform, device):
    """Fail early on incompatible custom functions, nondeterminism, or dead gradients."""
    generator = torch.Generator().manual_seed(7301)
    pixels = (0.15 + 0.7 * torch.rand(2, 3, 32, 32, generator=generator)).to(device)
    ids = [17, 39]
    with torch.no_grad():
        expected = transform.exact(pixels, ids=ids, split="train")
        repeat = transform.exact(pixels, ids=ids, split="train")
        reversed_batch = transform.exact(pixels.flip(0), ids=ids[::-1], split="train").flip(0)
        if expected.shape != pixels.shape or not torch.isfinite(expected).all():
            raise ValueError("C must return finite RGB images with unchanged dimensions.")
        if expected.min() < -1e-6 or expected.max() > 1 + 1e-6:
            raise ValueError("C must return pixel values in [0,1].")
        torch.testing.assert_close(expected, repeat, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(expected, reversed_batch, atol=1e-6, rtol=1e-6)
    variable = pixels.detach().requires_grad_()
    output = transform.brew(variable, ids=ids, split="train")
    torch.testing.assert_close(output.detach(), expected, atol=1e-6, rtol=1e-6)
    gradient = torch.autograd.grad(output.square().mean(), variable)[0]
    if not torch.isfinite(gradient).all() or gradient.norm() == 0:
        raise ValueError("C needs a usable differentiable backward path or an explicit proxy.")
    return dict(description=transform_description(transform),
                approximate_backward=bool(transform.approximate_backward),
                gradient_norm=float(gradient.norm().cpu()))


class PreparedDataset(Dataset):
    def __init__(self, source, cache=None, patches=None):
        self.source = source
        self.images = np.load(cache, mmap_mode="r") if cache is not None else None
        self.patches = patches or {}
        self.classes = source.classes
        self.data_mean, self.data_std = source.data_mean, source.data_std

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        label, image_id = self.source.get_target(int(index))
        if int(image_id) in self.patches:
            image = self.patches[int(image_id)]
        elif self.images is not None:
            image = torch.from_numpy(np.array(self.images[int(index)], copy=True))
        else:
            image = self.source[int(index)][0]
        return image, label, image_id

    def get_target(self, index):
        return self.source.get_target(index)


class BrewAugment(torch.nn.Module):
    def __init__(self, transform, augment, mean, std):
        super().__init__()
        self.transform, self.augment = transform, augment
        self.mean, self.std = mean, std
        self.ids = None

    def forward(self, normalized, randgen=None):
        if self.ids is None or len(self.ids) != len(normalized):
            raise RuntimeError("Missing image IDs for the brewing transform.")
        if isinstance(self.transform, Identity):
            return self.augment(normalized, randgen=randgen)
        pixels = normalized * self.std + self.mean
        changed = self.transform.brew(pixels, ids=self.ids, split="train")
        return self.augment((changed - self.mean) / self.std, randgen=randgen)


class CheckpointWitch(WitchGradientMatching):
    """Keep the repository's gradient-matching step, adding restart/iteration recovery."""

    def _batched_step(self, delta, bounds, example, victim, kettle):
        kettle.augment.ids = example[2].tolist()
        victim.model.zero_grad(set_to_none=True)
        return super()._batched_step(delta, bounds, example, victim, kettle)

    def brew_saved(self, victim, kettle, path, manifest, runner):
        self._initialize_brew(victim, kettle)
        saved = checkpoint_load(path, manifest) if path.exists() else None
        if saved is not None and saved.get("complete"):
            return saved
        best, best_score = (saved["best"], saved["best_score"]) if saved else (None, float("inf"))
        restart = saved["restart"] if saved else 0
        first_step = saved["next_step"] if saved else 0
        seconds = saved["seconds"] if saved else 0.0
        if saved:
            restore_rng(saved["rng"], runner.device)
            print(f"Resuming brew restart {restart + 1}, iteration {first_step}.", flush=True)
        while restart < self.args.restarts:
            runner.check_time()
            delta = saved["delta"].clone() if saved and first_step else kettle.initialize_poison()
            delta.grad = torch.zeros_like(delta)
            optimizer = torch.optim.Adam([delta], lr=self.tau0, weight_decay=0)
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[self.args.attackiter // 2.667, self.args.attackiter // 1.6,
                                       self.args.attackiter // 1.142], gamma=0.1)
            if saved and first_step:
                optimizer.load_state_dict(saved["optimizer"])
                scheduler.load_state_dict(saved["scheduler"])
            bounds = torch.zeros_like(delta)
            dm, ds = kettle.dm.cpu(), kettle.ds.cpu()
            score = saved["last_score"] if saved and first_step else float("inf")
            for step in range(first_step, self.args.attackiter):
                started = time.perf_counter()
                loss_sum, batches = 0.0, 0
                for example in kettle.poisonloader:
                    loss, _ = self._batched_step(delta, bounds, example, victim, kettle)
                    loss_sum += loss
                    batches += 1
                if not torch.isfinite(delta.grad).all() or not np.isfinite(loss_sum):
                    raise RuntimeError("Non-finite poison gradient or matching loss.")
                delta.grad.sign_()
                optimizer.step()
                if self.args.scheduling:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=False)
                with torch.no_grad():
                    delta.clamp_(-self.args.eps / ds / 255, self.args.eps / ds / 255)
                    delta.copy_(torch.maximum(torch.minimum(delta, (1 - dm) / ds - bounds), -dm / ds - bounds))
                synchronize(runner.device)
                seconds += time.perf_counter() - started
                score = loss_sum / batches
                if step % max(1, self.args.attackiter // 5) == 0 or step + 1 == self.args.attackiter:
                    print(f"Brew {restart + 1}/{self.args.restarts}, iteration {step + 1}/{self.args.attackiter}: matching loss {score:.5f}", flush=True)
                if ((step + 1) % runner.brew_save_every == 0 or step + 1 == self.args.attackiter
                        or runner.time_expired()):
                    atomic_save(dict(manifest=manifest, restart=restart, next_step=step + 1,
                                     delta=delta.detach().cpu(), optimizer=cpu_copy(optimizer.state_dict()),
                                     scheduler=scheduler.state_dict(), best=best, best_score=best_score,
                                     seconds=seconds, rng=rng_state(runner.device), complete=False,
                                     last_score=score), path)
                runner.check_time()
            if score < best_score:
                best, best_score = delta.detach().clone(), score
            restart += 1
            first_step, saved = 0, None
            atomic_save(dict(manifest=manifest, restart=restart, next_step=0, delta=best,
                             optimizer=None, scheduler=None, best=best, best_score=best_score,
                             seconds=seconds, rng=rng_state(runner.device), complete=False,
                             last_score=best_score), path)
        completed = dict(manifest=manifest, delta=best, matching_loss=best_score,
                         seconds=seconds, rng=rng_state(runner.device), complete=True)
        atomic_save(completed, path)
        return completed


class ExperimentRunner:
    def __init__(self, root, *, args=None, device=None, legacy_root=None, hours=None,
                 clean_seed=3259618859, brew_save_every=10, surrogate_checkpoint=None):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.args = args or forest_arguments()
        if self.args.attackoptim != "signAdam" or self.args.ensemble != 1 or self.args.step:
            raise ValueError("This pipeline implements single-model gradient matching with signed Adam.")
        if not self.args.paugment or self.args.noaugment or self.args.data_aug != "default":
            raise ValueError("Use the repository's default differentiable augmentation in this pipeline.")
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.legacy_root = Path(legacy_root).resolve() if legacy_root else None
        self.surrogate_checkpoint = Path(surrogate_checkpoint).resolve() if surrogate_checkpoint else None
        self.clean_seed, self.brew_save_every = int(clean_seed), int(brew_save_every)
        if self.brew_save_every < 1:
            raise ValueError("brew_save_every must be positive.")
        self.deadline = time.monotonic() + hours * 3600 if hours is not None else None
        self.environment = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                                pillow=pillow_version, python=platform.python_version(), device=str(self.device))
        settings = dict(pipeline_version=PIPELINE_VERSION, environment=self.environment,
                        recipe=recipe(self.args), clean_seed=self.clean_seed)
        if self.surrogate_checkpoint:
            settings["portable_surrogate_sha256"] = hashlib.sha256(self.surrogate_checkpoint.read_bytes()).hexdigest()
        settings_path = self.root / "run_settings.json"
        if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
            raise ValueError("Recipe or software changed. Choose a new --output directory to avoid mixing results.")
        json_save(settings, settings_path)
        for name in ("models", "poisons", "data_cache", "evaluations", "cases"):
            (self.root / name).mkdir(exist_ok=True)
        forest.Kettle.get_num_workers = lambda self: 0
        kettle_module.PIN_MEMORY = False
        self.context = None

    def time_expired(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    def check_time(self):
        if self.time_expired():
            raise TimeBudgetReached("Time budget reached; completed progress is saved. Run the same command to resume.")

    def prepare_case(self, case_key):
        if self.context is not None and self.context["case_key"] == str(case_key):
            return self.context
        self.check_time()
        args = copy.deepcopy(self.args)
        args.poisonkey, args.modelkey = str(case_key), self.clean_seed
        setup = dict(device=self.device, dtype=torch.float32)
        model = forest.Victim(args, setup=setup)
        args.modelkey = None
        data = forest.Kettle(args, model.defs.batch_size, model.defs.augmentations, setup=setup)
        if not len(data.poisonset) or not len(data.targetset):
            raise ValueError("The case must contain poison images and a target.")
        source = data.trainset
        if hasattr(source, "data") and isinstance(source.data, np.ndarray):
            data_hash = hashlib.sha256(memoryview(np.ascontiguousarray(source.data))).hexdigest()
        else:
            # Used by the small synthetic integration tests, and custom datasets.
            data_hash = digest([tensor_digest(source[i][0]) for i in range(len(source))])
        identity = dict(dataset=args.dataset, training_hash=data_hash,
                        mean=list(source.data_mean), std=list(source.data_std))
        selection = dict(case_key=str(case_key), poison_ids=[int(value) for value in data.poison_ids],
                         target_ids=[int(value) for value in data.target_ids],
                         intended_class=[int(value) for value in data.poison_setup["intended_class"]])
        self.context = dict(args=args, model=model, data=data, case_key=str(case_key),
                            identity=identity, selection=selection, full_test=data.targetset.dataset)
        json_save(dict(recipe=recipe(args), selection=selection, identity=identity),
                  self.root / "cases" / f"{digest(selection)}.json")
        return self.context

    def manifest(self, **fields):
        return dict(pipeline_version=PIPELINE_VERSION, environment=self.environment,
                    recipe=recipe(self.args), **fields)

    def load_legacy(self, relative, context):
        if self.legacy_root is None or not (self.legacy_root / relative).exists():
            return None
        saved = torch.load(self.legacy_root / relative, map_location="cpu", weights_only=False)
        config = saved.get("config", {})
        base = config.get("baseline", config)
        if (base.get("torch") != self.environment["torch"]
                or base.get("torchvision") != self.environment["torchvision"]
                or base.get("device") != str(self.device)
                or base.get("poison_ids") != context["selection"]["poison_ids"]
                or base.get("target_ids") != context["selection"]["target_ids"]):
            return None
        if any(base.get("args", {}).get(k) != v for k, v in recipe(self.args).items()):
            return None
        return saved

    def cache_dataset(self, context, transform, split):
        if isinstance(transform, Identity):
            return None
        description = transform_description(transform)
        source = context["data"].trainset if split == "train" else context["full_test"]
        manifest = self.manifest(kind="processed-images", identity=context["identity"],
                                 transform=description, split=split, count=len(source))
        path = self.root / "data_cache" / f"{digest(manifest)}.npy"
        marker = path.with_suffix(".json")
        if path.exists() and marker.exists() and json.loads(marker.read_text()) == manifest:
            return path
        self.check_time()
        print(f"Caching exact C(x) for {split}: {description}", flush=True)
        temporary = path.with_suffix(".tmp.npy")
        shape = tuple(source[0][0].shape)
        memory = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                          shape=(len(source), *shape))
        dm, ds = context["data"].dm, context["data"].ds
        with torch.no_grad():
            for start in range(0, len(source), 512):
                samples = [source[i] for i in range(start, min(start + 512, len(source)))]
                normalized = torch.stack([x[0] for x in samples]).to(self.device)
                ids = [int(x[2]) for x in samples]
                changed = transform.exact(normalized * ds + dm, ids=ids, split=split)
                if changed.shape != normalized.shape or not torch.isfinite(changed).all():
                    raise ValueError("C returned invalid images while preparing data.")
                memory[start:start + len(samples)] = ((changed - dm) / ds).cpu().numpy()
                self.check_time()
        memory.flush()
        del memory
        temporary.replace(path)
        json_save(manifest, marker)
        return path

    def training_data(self, context, transform, delta):
        data = copy.copy(context["data"])
        cache = self.cache_dataset(context, transform, "train")
        patches = {}
        if delta is not None:
            ids = context["selection"]["poison_ids"]
            with torch.no_grad():
                for start in range(0, len(ids), 128):
                    batch_ids = ids[start:start + 128]
                    originals = torch.stack([data.trainset[i][0] for i in batch_ids])
                    poisoned = (originals + delta[start:start + len(batch_ids)]).to(self.device)
                    if isinstance(transform, Identity):
                        normalized = poisoned.cpu()
                    else:
                        changed = transform.exact(poisoned * data.ds + data.dm,
                                                  ids=batch_ids, split="train")
                        normalized = ((changed - data.dm) / data.ds).cpu()
                    patches.update({image_id: image.clone() for image_id, image in zip(batch_ids, normalized)})
        data.trainset = PreparedDataset(data.trainset, cache, patches)
        data.trainloader = DataLoader(data.trainset, batch_size=context["model"].defs.batch_size,
                                      shuffle=True, drop_last=False, num_workers=0, pin_memory=False)
        # Images already equal C(x+Delta). No further C or additive Delta is applied.
        return data

    def train_model(self, context, data, manifest, seed, legacy=None):
        model = context["model"]
        path = self.root / "models" / f"{digest(manifest)}.pt"
        if not path.exists() and legacy is not None and legacy.get("next_epoch") == self.args.epochs:
            imported = dict(legacy)
            imported["manifest"] = manifest
            imported["imported_legacy"] = True
            atomic_save(imported, path)
            print("Reused a compatible completed model from the previous pilot.", flush=True)
        saved = checkpoint_load(path, manifest) if path.exists() else None
        model.initialize(seed=int(seed))
        stats, first_epoch, seconds = defaultdict(list), 0, 0.0
        if saved:
            model.model.load_state_dict(saved["model"])
            model.optimizer.load_state_dict(saved["optimizer"])
            model.scheduler.load_state_dict(saved["scheduler"])
            stats.update(saved["stats"])
            first_epoch, seconds = saved["next_epoch"], saved["seconds"]
            restore_rng(saved["rng"], self.device)
            print(f"Model checkpoint: {first_epoch}/{self.args.epochs} epochs complete.", flush=True)
        def loss_fn(network, outputs, labels):
            return model.criterion(outputs, labels)
        for epoch in range(first_epoch, self.args.epochs):
            self.check_time()
            started = time.perf_counter()
            model.epoch = epoch
            model._step(data, None, loss_fn, epoch, stats, model.model, model.defs,
                        model.criterion, model.optimizer, model.scheduler)
            if not np.isfinite(stats["train_losses"][-1]):
                raise RuntimeError("Non-finite training loss; keeping the preceding checkpoint.")
            synchronize(self.device)
            seconds += time.perf_counter() - started
            atomic_save(dict(manifest=manifest, model=cpu_copy(model.model.state_dict()),
                             optimizer=cpu_copy(model.optimizer.state_dict()),
                             scheduler=model.scheduler.state_dict(), stats=dict(stats),
                             next_epoch=epoch + 1, seconds=seconds, rng=rng_state(self.device)), path)
            print(f"Saved epoch {epoch + 1}/{self.args.epochs}.", flush=True)
            self.check_time()
        return path, checkpoint_load(path, manifest)

    def surrogate(self, context):
        if self.surrogate_checkpoint:
            portable = torch.load(self.surrogate_checkpoint, map_location="cpu", weights_only=True)
            if portable["net"] != self.args.net or portable["dataset"] != self.args.dataset:
                raise ValueError("The shared clean model has a different architecture or dataset.")
            manifest = self.manifest(kind="shared-clean-brewing-model", identity=context["identity"],
                                     weights_sha256=model_digest(portable["model"]), seed=self.clean_seed)
            path = self.root / "models" / f"{digest(manifest)}.pt"
            if path.exists():
                saved = checkpoint_load(path, manifest)
            else:
                model = context["model"]
                model.initialize(seed=self.clean_seed)
                model.model.load_state_dict(portable["model"])
                saved = dict(manifest=manifest, model=cpu_copy(model.model.state_dict()),
                             optimizer=cpu_copy(model.optimizer.state_dict()), scheduler=model.scheduler.state_dict(),
                             stats={}, next_epoch=self.args.epochs, seconds=0.0,
                             rng=rng_state(self.device), imported_surrogate=True)
                atomic_save(saved, path)
            context["model"].model.load_state_dict(saved["model"])
            print("Using the common frozen clean model supplied with this study.", flush=True)
            return path, saved
        manifest = self.manifest(kind="clean-brewing-model", identity=context["identity"],
                                 seed=self.clean_seed, transform=Identity().describe())
        data = self.training_data(context, Identity(), None)
        legacy = self.load_legacy("baseline/clean.pt", context)
        if legacy is not None and legacy["config"]["clean_seed"] != self.clean_seed:
            legacy = None
        return self.train_model(context, data, manifest, self.clean_seed, legacy)

    def legacy_poison(self, context, transform, method, surrogate):
        if method == "ordinary":
            relative = "baseline/poison.pt"
        elif transform_description(transform).get("kind") == "resize" and transform.size == 24:
            directory = "adaptive_resize24" if method == "aware_original_target" else "adaptive_resize24_targetC"
            relative = directory + "/poison_C.pt"
        else:
            return None, None
        saved = self.load_legacy(relative, context)
        legacy_clean = self.load_legacy("baseline/clean.pt", context)
        if saved is None or legacy_clean is None:
            return None, None
        if any(not torch.equal(value, legacy_clean["model"][key])
               for key, value in surrogate["model"].items()):
            return None, None
        return saved, str(self.legacy_root / relative)

    def poison(self, context, transform, method, surrogate_path, surrogate):
        brew_transform = Identity() if method == "ordinary" else transform
        target_mode = "transformed" if method == "aware_transformed_target" else "original"
        manifest = self.manifest(kind="poison", identity=context["identity"],
                                 selection=context["selection"], method=method,
                                 transform=transform_description(brew_transform), brewing_target=target_mode,
                                 clean_model_sha256=model_digest(surrogate["model"]))
        path = self.root / "poisons" / f"{digest(manifest)}.pt"
        if path.exists() and checkpoint_load(path, manifest).get("complete"):
            return path, checkpoint_load(path, manifest)
        legacy, legacy_path = self.legacy_poison(context, transform, method, surrogate)
        if not path.exists() and legacy is not None:
            saved = dict(manifest=manifest, delta=legacy["delta"], matching_loss=legacy["matching_loss"],
                         seconds=legacy["seconds"], rng=legacy["rng"], complete=True,
                         imported_from=legacy_path)
            atomic_save(saved, path)
            print(f"Reused saved poison: {method}.", flush=True)
            return path, saved
        self.check_time()
        model, data = context["model"], copy.copy(context["data"])
        model.model.load_state_dict(surrogate["model"])
        restore_rng(surrogate["rng"], self.device)
        data.augment = BrewAugment(brew_transform, data.augment, data.dm, data.ds)
        if target_mode == "transformed":
            with torch.no_grad():
                samples = list(data.targetset)
                normalized = torch.stack([sample[0] for sample in samples]).to(self.device)
                ids = [int(sample[2]) for sample in samples]
                if isinstance(transform, Identity):
                    normalized = normalized.cpu()
                else:
                    changed = transform.exact(normalized * data.ds + data.dm, ids=ids, split="test")
                    normalized = ((changed - data.dm) / data.ds).cpu()
                data.targetset = [(normalized[i], *sample[1:]) for i, sample in enumerate(samples)]
        print(f"Brewing {method}: input C={transform_description(brew_transform)}, target={target_mode}.", flush=True)
        witch = CheckpointWitch(context["args"], setup=model.setup)
        saved = witch.brew_saved(model, data, path, manifest, self)
        delta = saved["delta"]
        if not torch.isfinite(delta).all():
            raise ValueError("Poison contains non-finite values.")
        raw_delta = delta * context["data"].ds.cpu()
        if raw_delta.abs().max() > self.args.eps / 255 + 1e-6:
            raise ValueError("Poison exceeds the input-space perturbation budget.")
        if any(not torch.equal(value.detach().cpu(), surrogate["model"][key])
               for key, value in model.model.state_dict().items()):
            raise RuntimeError("The brewing model unexpectedly changed.")
        return path, saved

    def legacy_victim(self, context, transform, method, transformed, seed, delta):
        baseline = self.load_legacy("baseline/clean.pt", context)
        if baseline is None or baseline["config"]["victim_seed"] != seed:
            return None
        is_resize = transform_description(transform).get("kind") == "resize" and transform.size == 24
        if method == "control":
            relative = "resize24/control.pt" if transformed and is_resize else None
        elif method == "ordinary":
            relative = ("resize24/poisoned.pt" if is_resize else None) if transformed else "baseline/victim.pt"
        else:
            directory = "adaptive_resize24" if method == "aware_original_target" else "adaptive_resize24_targetC"
            relative = f"{directory}/victim_{'resized' if transformed else 'original'}.pt" if is_resize else None
        if relative is None:
            return None
        saved = self.load_legacy(relative, context)
        if saved is None or saved.get("next_epoch") != self.args.epochs:
            return None
        if method != "control":
            old_poison, _ = self.legacy_poison(context, transform, method, baseline)
            if old_poison is None or not torch.equal(old_poison["delta"], delta):
                return None
        return saved

    def evaluate(self, context, transform, model_path, model_saved, method, train_c, seed, poison_saved):
        description = transform_description(transform)
        common = self.manifest(kind="evaluation", model_key=model_path.stem,
                               selection=context["selection"], transform=description,
                               method=method, train_c=train_c, seed=int(seed))
        output = self.root / "evaluations" / f"{digest(common)}.json"
        if output.exists():
            return json.loads(output.read_text())["rows"]
        self.check_time()
        model, data = context["model"], context["data"]
        model.model.load_state_dict(model_saved["model"])
        model.model.eval()
        full_test = context["full_test"]
        target_ids = set(context["selection"]["target_ids"])
        validation_ids = [i for i in range(len(full_test)) if i not in target_ids]
        target_ids_ordered = context["selection"]["target_ids"]
        intended = torch.tensor(data.poison_setup["intended_class"], device=self.device)
        rows = []
        with torch.inference_mode():
            for eval_c in (False, True):
                chosen = transform if eval_c else Identity()
                cache = self.cache_dataset(context, chosen, "test")
                dataset = PreparedDataset(full_test, cache)
                loader = DataLoader(Subset(dataset, validation_ids), batch_size=256,
                                    shuffle=False, num_workers=0, pin_memory=False)
                correct, total, loss_sum = 0, 0, 0.0
                for images, labels, _ in loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = model.model(images)
                    correct += (outputs.argmax(1) == labels).sum().item()
                    total += len(labels)
                    loss_sum += model.criterion(outputs, labels).item() * len(labels)
                targets = torch.stack([dataset[i][0] for i in target_ids_ordered]).to(self.device)
                logits = model.model(targets)
                probabilities = logits.softmax(1)
                for index, image_id in enumerate(target_ids_ordered):
                    true_label = int(full_test.get_target(image_id)[0])
                    adversarial = int(intended[index].item())
                    prediction = int(logits[index].argmax().item())
                    rows.append(dict(
                        case_key=context["case_key"], target_id=int(image_id),
                        true_label=full_test.classes[true_label], adversarial_label=full_test.classes[adversarial],
                        transform=description, poison_method=method, training_C=train_c, evaluation_C=eval_c,
                        brewing_target=("transformed" if method == "aware_transformed_target" else "original")
                                       if method != "control" else "none",
                        victim_seed=int(seed), validation_accuracy=correct / total,
                        validation_loss=loss_sum / total, target_prediction=full_test.classes[prediction],
                        poison_confidence=float(probabilities[index, adversarial].item()),
                        target_adversarial_loss=float(-logits[index].log_softmax(0)[adversarial].item()),
                        attack_success=prediction == adversarial, target_correct=prediction == true_label,
                        model_path=str(model_path), imported_model=bool(model_saved.get("imported_legacy")),
                        matching_loss=poison_saved["matching_loss"] if poison_saved else None,
                        model_training_seconds=model_saved["seconds"],
                    ))
        json_save(dict(manifest=common, rows=rows), output)
        for row in rows:
            print(f"RESULT {method}, train C={train_c}, eval C={row['evaluation_C']}: "
                  f"accuracy {row['validation_accuracy']:.2%}, target {row['target_prediction']}, "
                  f"{row['adversarial_label']} confidence {row['poison_confidence']:.6%}", flush=True)
        self.export_results()
        return rows

    def preflight(self, context, transform, surrogate):
        """Exercise the actual mixed derivative before any long victim training."""
        model, data = context["model"], context["data"]
        model.model.load_state_dict(surrogate["model"])
        model.model.eval()
        state = rng_state(self.device)
        try:
            ids = context["selection"]["poison_ids"][:2]
            x = torch.stack([data.trainset[i][0] for i in ids]).to(self.device)
            y = torch.tensor([data.trainset.get_target(i)[0] for i in ids], device=self.device)
            target_samples = list(data.targetset)
            target = torch.stack([sample[0] for sample in target_samples]).to(self.device)
            target_ids = [int(sample[2]) for sample in target_samples]
            intended = torch.tensor(data.poison_setup["intended_class"], device=self.device)
            for transformed_target in (False, True):
                xt = target
                if transformed_target:
                    xt = (transform.exact(target * data.ds + data.dm, ids=target_ids, split="test") - data.dm) / data.ds
                target_gradient = tuple(g.detach() for g in torch.autograd.grad(
                    model.criterion(model.model(xt.detach()), intended), model.model.parameters()))
                target_norm = torch.stack([g.square().sum() for g in target_gradient]).sum().sqrt()
                delta = torch.zeros_like(x, requires_grad=True)
                wrapper = BrewAugment(transform, data.augment, data.dm, data.ds)
                wrapper.ids = ids
                inputs = wrapper(x + delta)
                witch = WitchGradientMatching(context["args"], setup=model.setup)
                closure = witch._define_objective(inputs, y, xt, intended, intended)
                model.model.zero_grad(set_to_none=True)
                closure(model.model, model.criterion, None, target_gradient, None, target_norm)
                if delta.grad is None or not torch.isfinite(delta.grad).all() or delta.grad.norm() == 0:
                    raise RuntimeError("The full poison-gradient calculation failed preflight.")
        finally:
            restore_rng(state, self.device)
        print("Preflight passed: real forward transform and full poison gradients for both brewing targets.", flush=True)

    def run_transform(self, case_key, transform, victim_seeds, *, methods=METHODS,
                      training_conditions=(False, True)):
        context = self.prepare_case(case_key)
        description = transform_description(transform)
        validate_transform(transform, self.device)
        print(f"\nCASE {case_key}; C={description}; victim seeds={list(victim_seeds)}", flush=True)
        surrogate_path, surrogate = self.surrogate(context)
        self.preflight(context, transform, surrogate)
        poisons = {}
        # Finish controls first so every poison has the matching reference.
        for method in ("control", *methods):
            poison_saved, delta = None, None
            if method != "control":
                _, poison_saved = self.poison(context, transform, method, surrogate_path, surrogate)
                delta = poison_saved["delta"]
                poisons[method] = poison_saved
            for train_c in training_conditions:
                chosen = transform if train_c else Identity()
                data = self.training_data(context, chosen, delta)
                poison_identity = None if delta is None else dict(delta_sha256=tensor_digest(delta),
                                                                  ids=context["selection"]["poison_ids"])
                for seed in victim_seeds:
                    self.check_time()
                    manifest = self.manifest(kind="victim", identity=context["identity"], seed=int(seed),
                                             transform=transform_description(chosen), poison=poison_identity)
                    legacy = self.legacy_victim(context, transform, method, train_c, int(seed), delta)
                    print(f"\nVictim {method}, train C={train_c}, seed={seed}.", flush=True)
                    path, saved = self.train_model(context, data, manifest, int(seed), legacy)
                    self.evaluate(context, transform, path, saved, method, train_c, seed, poison_saved)
        self.export_results()
        return poisons

    def export_results(self):
        rows = []
        for path in sorted((self.root / "evaluations").glob("*.json")):
            rows.extend(json.loads(path.read_text())["rows"])
        rows.sort(key=lambda row: (row["case_key"], digest(row["transform"]), row["poison_method"],
                                  row["training_C"], row["evaluation_C"], row["victim_seed"]))
        controls = {(row["case_key"], digest(row["transform"]), row["training_C"], row["evaluation_C"],
                     row["victim_seed"], row["target_id"]): row for row in rows if row["poison_method"] == "control"}
        for row in rows:
            control = controls.get((row["case_key"], digest(row["transform"]), row["training_C"],
                                    row["evaluation_C"], row["victim_seed"], row["target_id"]))
            row["control_target_correct"] = control["target_correct"] if control else None
            row["control_already_adversarial"] = control["attack_success"] if control else None
            row["newly_induced_target_error"] = ((row["attack_success"] and not control["attack_success"])
                                                  if control else None)
            if row["poison_method"] == "control":
                row["newly_induced_target_error"] = False
        json_save(dict(rows=rows, note="Completed evaluations only; inspect coverage before comparing rates."),
                  self.root / "results.json")
        if rows:
            temporary = self.root / "results.csv.tmp"
            with temporary.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows([{**row, "transform": json.dumps(row["transform"], sort_keys=True)} for row in rows])
            temporary.replace(self.root / "results.csv")
        groups = defaultdict(list)
        for row in rows:
            groups[(digest(row["transform"]), row["poison_method"], row["training_C"], row["evaluation_C"])].append(row)
        summaries = []
        for (_, method, train_c, eval_c), values in groups.items():
            cases = defaultdict(list)
            for row in values:
                cases[row["case_key"]].append(row)
            def average(field):
                return float(np.mean([np.mean([float(item[field]) for item in case]) for case in cases.values()]))
            summaries.append(dict(transform=values[0]["transform"], poison_method=method,
                                  training_C=train_c, evaluation_C=eval_c, completed_cases=len(cases),
                                  completed_models=len(set(item["model_path"] for item in values)),
                                  attack_success=average("attack_success"), poison_confidence=average("poison_confidence"),
                                  validation_accuracy=average("validation_accuracy")))
        json_save(dict(groups=summaries, note="Average within each case, then equally across completed cases."),
                  self.root / "summary.json")
        lines = ["# Transformation poisoning experiment", "", "Completed evaluations only. Confidence is P(attacker's chosen label).",
                 "Color jitter is fixed per image. JPEG uses a real codec for every forward pass and an approximate brewing backward rule.", "",
                 "| C | Case | Method | Train C | Evaluate C | Seed | Accuracy | Target | Poison confidence |", "|---|---|---|---|---|---|---:|---|---:|"]
        for row in rows:
            lines.append(f"| {row['transform']['kind']} {json.dumps(row['transform'], sort_keys=True)} | "
                         f"{row['case_key']} | {row['poison_method']} | {row['training_C']} | {row['evaluation_C']} | "
                         f"{row['victim_seed']} | {row['validation_accuracy']:.2%} | {row['target_prediction']} | "
                         f"{row['poison_confidence']:.6%} |")
        (self.root / "results.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transform", default="resize:24")
    parser.add_argument("--transform-config", default="{}", help="JSON arguments for a custom transform factory.")
    parser.add_argument("--case-key", default="2000000000")
    parser.add_argument("--victim-seeds", type=int, nargs="+", default=[1917998540])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "pilot_results" / "generic")
    parser.add_argument("--legacy-root", type=Path, default=Path(__file__).resolve().parent / "pilot_results")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--hours", type=float)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--attackiter", type=int, default=250)
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--eps", type=float, default=16)
    parser.add_argument("--budget", type=float, default=0.01)
    parser.add_argument("--net", default="ResNet18-16")
    parser.add_argument("--data-path", default="~/data")
    cli = parser.parse_args()
    if cli.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable; run from your Mac's Terminal or choose --device cpu.")
    torch.set_num_threads(4)
    args = forest_arguments(net=[cli.net], epochs=cli.epochs, attackiter=cli.attackiter,
                            restarts=cli.restarts, eps=cli.eps, budget=cli.budget, data_path=cli.data_path)
    runner = ExperimentRunner(cli.output, args=args, device=cli.device, legacy_root=cli.legacy_root, hours=cli.hours)
    transform = make_transform(cli.transform, plugin_config=json.loads(cli.transform_config))
    try:
        runner.run_transform(cli.case_key, transform, cli.victim_seeds)
    except TimeBudgetReached as error:
        print(error, flush=True)
    finally:
        runner.export_results()


if __name__ == "__main__":
    main()
