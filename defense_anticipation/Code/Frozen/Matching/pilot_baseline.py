"""Run the ordinary MPS baseline, saving completed stages and training epochs.

Run again with the same command to resume. No compression is applied here.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torchvision

import forest
import forest.data.kettle as kettle_module


CLEAN_SEED = 3259618859
VICTIM_SEED = 1917998540


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def rng_state(device):
    state = dict(python=random.getstate(), numpy=np.random.get_state(),
                 torch=torch.get_rng_state())
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state().cpu()
    elif device.type == "cuda":
        state["cuda"] = [value.cpu() for value in torch.cuda.get_rng_state_all()]
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])
    elif device.type == "cuda":
        if "cuda" not in state:
            raise RuntimeError("The checkpoint has no CUDA random state; resume on its original device.")
        torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(path, config):
    # These are this launcher's own local checkpoints, including RNG state.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["config"] != config:
        raise RuntimeError(f"Settings or software changed: {path}. "
                           "Use a different --output folder for a new run.")
    return saved


def train_checkpointed(model, data, delta, path, config):
    stats = defaultdict(list)
    first_epoch, elapsed = 0, 0.0
    if path.exists():
        saved = load_checkpoint(path, config)
        model.model.load_state_dict(saved["model"])
        model.optimizer.load_state_dict(saved["optimizer"])
        model.scheduler.load_state_dict(saved["scheduler"])
        stats.update(saved["stats"])
        first_epoch, elapsed = saved["next_epoch"], saved["seconds"]
        restore_rng(saved["rng"], model.setup["device"])
        print(f"{path.stem}: loaded {first_epoch}/{model.defs.epochs} epochs.", flush=True)

    def loss_fn(network, outputs, labels):
        return model.criterion(outputs, labels)

    for epoch in range(first_epoch, model.defs.epochs):
        start = time.perf_counter()
        model.epoch = epoch
        model._step(data, delta, loss_fn, epoch, stats, model.model,
                    model.defs, model.criterion, model.optimizer, model.scheduler)
        if not np.isfinite(stats["train_losses"][-1]):
            raise RuntimeError("Non-finite training loss; keeping the preceding checkpoint.")
        if model.setup["device"].type == "mps":
            torch.mps.synchronize()
        elapsed += time.perf_counter() - start
        atomic_save(dict(config=config, model=cpu_copy(model.model.state_dict()),
                         optimizer=cpu_copy(model.optimizer.state_dict()),
                         scheduler=model.scheduler.state_dict(), stats=dict(stats),
                         next_epoch=epoch + 1, seconds=elapsed,
                         rng=rng_state(model.setup["device"])), path)
        print(f"Saved {path.stem}: epoch {epoch + 1}/{model.defs.epochs}.", flush=True)
    return dict(stats), elapsed


def run(args, output, device):
    output.mkdir(parents=True, exist_ok=True)
    # Avoid interprocess tensor sharing, the source of the open-file failure.
    forest.Kettle.get_num_workers = lambda self: 0
    kettle_module.PIN_MEMORY = False
    setup = dict(device=device, dtype=torch.float32)
    args.modelkey = CLEAN_SEED
    model = forest.Victim(args, setup=setup)
    args.modelkey = None  # The evaluation victim must use a different initialization.
    data = forest.Kettle(args, model.defs.batch_size, model.defs.augmentations, setup=setup)
    config = dict(format_version=1, args=vars(args).copy(), device=str(device),
                  torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  clean_seed=CLEAN_SEED, victim_seed=VICTIM_SEED,
                  poison_ids=data.poison_ids.tolist(), target_ids=data.target_ids.tolist(),
                  training_images=len(data.trainset), validation_images=len(data.validset))
    print(f"\nDevice: {device}; data-loading workers: 0; compression: none", flush=True)
    print(f"Checkpoints: {output}\n", flush=True)

    print("Stage 1/3: clean training", flush=True)
    clean_stats, clean_seconds = train_checkpointed(
        model, data, None, output / "clean.pt", config)

    poison_path = output / "poison.pt"
    print("\nStage 2/3: ordinary poison brewing", flush=True)
    if poison_path.exists():
        saved = load_checkpoint(poison_path, config)
        delta, matching_loss, brew_seconds = saved["delta"], saved["matching_loss"], saved["seconds"]
        restore_rng(saved["rng"], device)
        print("Loaded the saved poison; skipping brewing.", flush=True)
    else:
        witch = forest.Witch(args, setup=setup)
        start = time.perf_counter()
        delta = witch.brew(model, data).detach().cpu()
        if not torch.isfinite(delta).all() or not np.isfinite(witch.stat_optimal_loss):
            raise RuntimeError("Non-finite poison or matching loss.")
        matching_loss = float(witch.stat_optimal_loss)
        if device.type == "mps":
            torch.mps.synchronize()
        brew_seconds = time.perf_counter() - start
        atomic_save(dict(config=config, delta=delta, matching_loss=matching_loss,
                         seconds=brew_seconds, rng=rng_state(device)), poison_path)
        print("Saved the brewed poison before victim training.", flush=True)

    print("\nStage 3/3: fresh victim training", flush=True)
    model.initialize(seed=VICTIM_SEED)
    victim_stats, victim_seconds = train_checkpointed(
        model, data, delta, output / "victim.pt", config)
    result = dict(config=config, clean=clean_stats, victim=victim_stats,
                  matching_loss=matching_loss,
                  seconds=dict(clean=clean_seconds, brewing=brew_seconds, victim=victim_seconds))
    temporary = output / "results.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output / "results.json")
    print("\nBaseline complete (one target, one victim; no compression).", flush=True)
    print(f"Clean validation accuracy: {clean_stats['valid_accs'][-1]:.2%}")
    print(f"Victim validation accuracy: {victim_stats['valid_accs'][-1]:.2%}")
    print(f"Target classified as frog (attack success): {victim_stats['target_accs'][-1]:.0%}")
    print(f"Target adversarial loss: {victim_stats['target_losses'][-1]:.4f}")
    print(f"Training/brewing/victim seconds: {clean_seconds:.1f} / {brew_seconds:.1f} / {victim_seconds:.1f}")
    print(f"Results saved to {output / 'results.json'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "pilot_results" / "baseline")
    cli = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Run this from your Mac's Terminal in the EA environment.")
    torch.set_num_threads(4)
    args = forest.options().parse_args([
        "--net", "ResNet18-16", "--dataset", "CIFAR10", "--epochs", "40",
        "--eps", "16", "--budget", "0.01", "--poisonkey", "2000000000",
        "--attackiter", "250", "--restarts", "1", "--pbatch", "128", "--vruns", "1",
    ])
    run(args, cli.output.resolve(), torch.device("mps"))


if __name__ == "__main__":
    main()
