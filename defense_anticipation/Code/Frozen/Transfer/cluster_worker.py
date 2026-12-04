"""Remote agent: status/probe use stdlib; work imports the experiment only after the time gate."""

import argparse
import datetime as dt
import fcntl
import getpass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

from cluster_common import file_sha, utc_now, write_json


def load_config(root):
    return json.loads((Path(root) / "worker_config.json").read_text())


def lock_busy(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def occupancy(owner, own_pid=None):
    from cluster_runtime import admission
    return admission(own_pid=own_pid)


def environment(python):
    code = ('import json,sys,torch,torchvision,PIL; from PIL import features; '
            'print("WB_JSON "+json.dumps(dict(python=sys.version.split()[0],torch=str(torch.__version__),'
            'torchvision=str(torchvision.__version__),pillow=PIL.__version__,libjpeg=features.version_codec("jpg"),'
            'cuda=bool(torch.cuda.is_available()),cuda_version=torch.version.cuda,'
            'gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)))')
    result = subprocess.run([python, "-B", "-c", code], capture_output=True, text=True, timeout=90)
    lines = [line[8:] for line in result.stdout.splitlines() if line.startswith("WB_JSON ")]
    if result.returncode or not lines:
        raise RuntimeError(result.stderr.strip() or "Could not inspect the remote Python environment.")
    return json.loads(lines[-1])


def status(root, probe=False):
    root = Path(root)
    config = load_config(root)
    state_path = root / "state" / "worker.json"
    worker = json.loads(state_path.read_text()) if state_path.exists() else dict(state="not_started")
    result = dict(host=os.uname().nodename, running=lock_busy(root / "state/worker.lock"), worker=worker,
                  free_bytes=shutil.disk_usage(root).free, time=utc_now(), study_id=config["study_id"])
    if probe:
        result["occupancy"] = occupancy(config["owner"])
        result["environment"] = environment(config["python"])
    return result


class StorageLow(Exception):
    pass


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class SnapshotWriter:
    """Atomically replace each job's latest full state; history is optional."""

    def __init__(self, output, original_save, callback=None, *, keep_history=False):
        self.output, self.original_save, self.callback = Path(output), original_save, callback
        self.keep_history = keep_history
        self.attempt = uuid.uuid4().hex[:12]
        self.count = 0

    def __call__(self, payload, path):
        path = Path(path)
        if shutil.disk_usage(self.output).free < 2 * 1024 ** 3:
            raise StorageLow("Less than 2 GiB free; the preceding checkpoint is preserved and training stopped.")
        if not self.keep_history:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                self.original_save(payload, temporary)
                with temporary.open("rb") as handle:
                    os.fsync(handle.fileno())
                # Replacement unlinks the old version only after the new file is complete.
                temporary.replace(path)
                sync_directory(path.parent)
            finally:
                temporary.unlink(missing_ok=True)
                temporary.with_suffix(temporary.suffix + ".tmp").unlink(missing_ok=True)
            self.count += 1
            if self.callback:
                self.callback(payload, path, None)
            return
        manifest = payload["manifest"]
        kind = manifest["kind"]
        if "next_epoch" in payload:
            name = f"epoch_{payload['next_epoch']:04d}"
        elif payload.get("complete"):
            name = "complete"
        else:
            name = f"restart_{payload.get('restart', 0):03d}_iteration_{payload.get('next_step', 0):05d}"
        history = self.output / "history" / kind / path.stem / self.attempt / f"{name}.pt"
        history.parent.mkdir(parents=True, exist_ok=True)
        # Write history first. The latest path is never ahead of the saved history.
        self.original_save(payload, history)
        with history.open("rb") as handle:
            os.fsync(handle.fileno())
        sync_directory(history.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            os.link(history, temporary)
        except OSError:
            shutil.copyfile(history, temporary)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
        temporary.replace(path)
        sync_directory(path.parent)
        self.count += 1
        if self.callback:
            self.callback(payload, path, history)


def work(root):
    root = Path(root).resolve()
    config = load_config(root)
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    handle = (state_dir / "worker.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return 0
    state_path = state_dir / "worker.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(jobs={})
    state.setdefault("jobs", {})
    transfer = config.get("transfer")
    if transfer:
        from cluster_transfer import run_pair
        pairs = {f"{brew}→{victim}": (brew, victim) for brew, victim in transfer["pairs"]}
        jobs = [(case, spec) for spec in pairs for case in config["cases"]]
        specs = list(pairs)
        state["assigned_jobs"] = len(jobs)
    else:
        specs = config["transforms"]
        jobs = [(case, spec) for case in config["cases"] for spec in specs]
    state.update(pid=os.getpid(), started=utc_now(), assigned_cases=len(config["cases"]),
                 host=os.uname().nodename, study_id=config["study_id"])
    def update(**fields):
        state.update(fields)
        state["heartbeat"] = utc_now()
        state["completed_cases"] = sum(all(state.get("jobs", {}).get(f"{case}/{c}", {}).get("state") == "complete"
                                               for c in specs) for case in config["cases"])
        if transfer:
            state["completed_jobs"] = sum(job["state"] == "complete" for job in state["jobs"].values())
        write_json(state_path, state)
    earliest = dt.datetime.fromisoformat(config["not_before"])
    if dt.datetime.now(dt.timezone.utc) < earliest:
        update(state="waiting_until_18h", not_before=config["not_before"])
        handle.close()
        return 75
    if transfer:
        from cluster_stop_guard import cutoff_phase, read_json
        schedule = read_json(root / "control/stop_schedule.json", {})
        if schedule.get("study_id") != config["study_id"] or cutoff_phase(schedule) != "armed":
            update(state="waiting_for_cutoff")
            handle.close()
            return 75
    busy = occupancy(config["owner"])
    if busy["busy"]:
        update(state="waiting_for_free_machine", occupancy=busy)
        handle.close()
        return 75
    for relative, expected in config["release_files"].items():
        if file_sha(root / "code" / relative) != expected:
            update(state="failed", error=f"Code or shared model changed: {relative}")
            handle.close()
            return 1
    for relative, expected in config.get("data_files", {}).items():
        if file_sha(Path(config["data_path"]) / "cifar-10-batches-py" / relative) != expected:
            update(state="failed", error=f"Dataset changed or upload is incomplete: {relative}")
            handle.close()
            return 1
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch
    import torchvision
    import PIL
    from PIL import features
    import experiment_pipeline as pipeline
    from experiment_transforms import make_transform
    if config.get("device", "cuda") == "cuda" and not torch.cuda.is_available():
        update(state="failed", error="CUDA is unavailable; CPU training was not started.")
        handle.close()
        return 1
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    actual = dict(python=sys.version.split()[0], torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  pillow=PIL.__version__, libjpeg=features.version_codec("jpg"), cuda_version=torch.version.cuda)
    if config.get("environment_lock") and actual != config["environment_lock"]:
        update(state="failed", error="Software environment differs from the study lock.", environment=actual)
        handle.close()
        return 1
    update(state="running", environment=actual,
           cuda_note="CUDA grid_sample backward may be nondeterministic despite saved RNG states.")
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    last_occupancy = time.monotonic()
    class Runner(pipeline.ExperimentRunner):
        active_method = "control"

        def check_time(self):
            nonlocal last_occupancy
            if stopped:
                raise pipeline.TimeBudgetReached("Stop requested; saved at a checkpoint boundary.")
            if time.monotonic() - last_occupancy > 60:
                last_occupancy = time.monotonic()
                if occupancy(config["owner"], os.getpid())["busy"]:
                    raise pipeline.TimeBudgetReached("Machine became occupied; yielding after a checkpoint.")
            super().check_time()

        def prepare_case(self, case_key):
            context = super().prepare_case(case_key)
            expected = config.get("case_selection", {}).get(str(case_key))
            if expected and context["selection"] != expected:
                raise RuntimeError("The remote target/poison selection differs from the frozen study plan.")
            if config.get("dataset_identity") and context["identity"] != config["dataset_identity"]:
                raise RuntimeError("Dataset bytes or normalization differ from the frozen study plan.")
            return context

        def manifest(self, **fields):
            manifest = super().manifest(**fields)
            if transfer and fields["kind"] == "evaluation":
                manifest["transfer"] = self.transfer_source
            return manifest

        def export_results(self):
            if not transfer:
                super().export_results()

        def poison(self, context, transform, method, *args):
            self.active_method = method
            update(stage=dict(kind="poison", method=method, iteration=0, iterations=self.args.attackiter))
            return super().poison(context, transform, method, *args)

        def train_model(self, context, data, manifest, seed, legacy=None):
            update(stage=dict(kind=manifest["kind"], method=self.active_method, victim_seed=int(seed),
                              training_C=manifest["transform"]["kind"] != "identity"))
            return super().train_model(context, data, manifest, seed, legacy)

    args = pipeline.forest_arguments(**config["recipe_changes"], data_path=config["data_path"])
    output = state_dir / "output"
    def checkpointed(payload, path, history):
        stage = dict(state.get("stage", {}), checkpoint=str(path), history=str(history) if history else None,
                     kind=payload["manifest"]["kind"])
        if "next_epoch" in payload:
            stage.pop("iteration", None)
            stage.update(epoch=payload["next_epoch"], epochs=args.epochs)
        else:
            stage.pop("epoch", None)
            stage.update(iteration=payload.get("next_step", args.attackiter), iterations=args.attackiter,
                         restart=payload.get("restart", 0))
        update(stage=stage)
    output.mkdir(parents=True, exist_ok=True)
    writer = SnapshotWriter(output, pipeline.atomic_save, checkpointed,
                            keep_history=config.get("checkpoint_history", False))
    original_save = pipeline.atomic_save
    original_json_save = pipeline.json_save
    def durable_json_save(value, path):
        # A committed job must not outlive its evaluation files after a reboot.
        if path.parent.name == "data_cache" and path.with_suffix(".npy").exists():
            with path.with_suffix(".npy").open("rb") as cache:
                os.fsync(cache.fileno())
        write_json(path, value)
    pipeline.atomic_save = writer
    pipeline.json_save = durable_json_save
    runner = None
    try:
        runner = Runner(output, args=args, device=config.get("device", "cuda"),
                        surrogate_checkpoint=root / "code" / "shared_surrogate.pt", brew_save_every=1)
        for case, spec in jobs:
            key = f"{case}/{spec}"
            previous = state["jobs"].get(key, {})
            if previous.get("state") == "complete" or previous.get("failures", 0) >= 3:
                continue
            update(case_key=case, transform=spec, state="running")
            runner.active_method = "control"
            state["jobs"][key] = dict(state="running", failures=previous.get("failures", 0))
            update()
            try:
                if transfer:
                    brew, victim = pairs[spec]
                    run_pair(runner, case, brew, victim, config, root / "input")
                else:
                    runner.run_transform(case, make_transform(spec), config["victim_seeds"])
            except pipeline.TimeBudgetReached as error:
                state["jobs"][key]["state"] = "unfinished"
                update(state="yielded", reason=str(error))
                return 75
            except StorageLow as error:
                update(state="storage_low", error=str(error))
                return 75
            except Exception as error:
                count = previous.get("failures", 0) + 1
                state["jobs"][key] = dict(state="failed", failures=count, error=repr(error))
                update(state="retryable_failure", error=traceback.format_exc())
                traceback.print_exc()
                return 1
            else:
                state["jobs"][key] = dict(state="complete", failures=0)
                update()
        failures = [key for key, value in state["jobs"].items() if value.get("state") != "complete"]
        update(state="complete_with_errors" if failures else "complete", stage={}, finished=utc_now())
        return 1 if failures else 0
    except Exception as error:
        update(state="failed", error=traceback.format_exc())
        raise
    finally:
        try:
            if runner is not None:
                runner.export_results()
        finally:
            pipeline.atomic_save = original_save
            pipeline.json_save = original_json_save
            handle.close()


def reset_failures(root):
    path = Path(root) / "state/worker.json"
    with (Path(root) / "state/worker.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Cannot reset failures while a worker is running.")
        if path.exists():
            state = json.loads(path.read_text())
            for job in state.get("jobs", {}).values():
                if job.get("state") != "complete":
                    job.update(state="unfinished", failures=0)
            if state.get("state") != "complete":
                state.update(state="ready_to_resume", error=None, heartbeat=utc_now())
                write_json(path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["work", "status", "probe", "reset-failures"])
    parser.add_argument("--root", type=Path, required=True)
    cli = parser.parse_args()
    if cli.action == "reset-failures":
        reset_failures(cli.root)
        return
    if cli.action == "work":
        try:
            code = work(cli.root)
        except Exception:
            path = cli.root / "state/worker.json"
            state = json.loads(path.read_text()) if path.exists() else {}
            state.update(state="failed", heartbeat=utc_now(), error=traceback.format_exc())
            write_json(path, state)
            traceback.print_exc()
            code = 1
        raise SystemExit(code)
    print("WB_JSON " + json.dumps(status(cli.root, probe=cli.action == "probe")))


if __name__ == "__main__":
    main()
