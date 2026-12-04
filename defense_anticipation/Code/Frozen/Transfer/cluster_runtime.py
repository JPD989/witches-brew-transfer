"""Operational policy for frozen workers: keep running; admit starts by free VRAM.

This wrapper lives outside the frozen source. It changes only resource admission,
not model training, seeds, transforms, optimizers, losses or checkpoint contents.
"""

import argparse
import datetime as dt
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from cluster_stop_guard import find_workers, read_json, save_json, signal_worker


def admission(root=None, own_pid=None):
    root = Path(root) if root is not None else None
    if root and read_json(root / "control/migration_hold.json", {}).get("active"):
        return dict(busy=True, reason="This copy was held for migration.")
    # A running job does not relinquish the GPU just because someone joins it.
    if own_pid is not None:
        return dict(busy=False, policy="continue_running")
    policy = read_json(root / "control/resource_policy.json", {}) if root else {}
    required = int(policy.get("minimum_free_mib", 4096))
    try:
        result = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10, check=True)
        free = float(result.stdout.splitlines()[0].strip())
        return dict(busy=free < required, policy="continue_running", free_gpu_mib=free, minimum_free_mib=required,
                    reason="Waiting for sufficient free GPU memory." if free < required else "Enough GPU memory to start.")
    except Exception as error:
        return dict(busy=True, inspection_error=str(error))


def run_frozen_worker(script, arguments):
    script = Path(script).resolve()
    root = Path(arguments[arguments.index("--root") + 1])
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("_frozen_cluster_worker", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.occupancy = lambda owner, own_pid=None: admission(root, own_pid)
    sys.argv = [str(script), *arguments]
    module.main()


def hold_for_migration(root):
    root = Path(root)
    request = read_json(root / "control/migration_hold.json")
    config = read_json(root / "worker_config.json")
    if not request or request.get("study_id") != config.get("study_id"):
        raise RuntimeError("Migration hold refused: study identity differs.")
    started = time.monotonic()
    signalled = set()
    with (root / "state/worker.lock").open("a+") as handle:
        while True:
            request = read_json(root / "control/migration_hold.json", {})
            if not request.get("active"):
                return
            for info in find_workers(root):
                token = (info["pid"], info["started"])
                if token not in signalled and signal_worker(info, root, signal.SIGTERM):
                    signalled.add(token)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                save_json(root / "control/migration_hold_state.json",
                          dict(pid=os.getpid(), locked=False, time=dt.datetime.now(dt.timezone.utc).isoformat()))
                if time.monotonic() - started > 180:
                    raise RuntimeError("Worker did not stop at a checkpoint; migration was not committed.")
                time.sleep(1)
                continue
            save_json(root / "control/migration_hold_state.json",
                      dict(pid=os.getpid(), locked=True, time=dt.datetime.now(dt.timezone.utc).isoformat()))
            while read_json(root / "control/migration_hold.json", {}).get("active"):
                time.sleep(5)
            return


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "hold":
        parser = argparse.ArgumentParser()
        parser.add_argument("action")
        parser.add_argument("--root", type=Path, required=True)
        args = parser.parse_args()
        hold_for_migration(args.root)
    else:
        run_frozen_worker(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    main()
