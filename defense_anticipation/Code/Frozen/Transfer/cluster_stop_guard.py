"""Independent remote cutoff guard. Never imports torch or starts a training job.

Lives in <study>/control, outside the frozen experiment source. It requests a
checkpoint-boundary stop before the cutoff, and enforces termination at cutoff.
Only this user's processes running this study's exact worker command are eligible.
"""

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import time
import uuid


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def cutoff_phase(schedule, now=None):
    if not schedule:
        return "disabled"
    now = now or now_utc()
    cutoff = dt.datetime.fromisoformat(schedule["stop_at"])
    if cutoff.tzinfo is None:
        raise ValueError("The cutoff must include its timezone.")
    if now >= cutoff:
        return "expired"
    if now >= cutoff - dt.timedelta(seconds=schedule.get("grace_seconds", 120)):
        return "stopping"
    return "armed"


def process_info(pid):
    """Linux PID identity including start time, to reject reused/unrelated PIDs."""
    directory = Path("/proc") / str(int(pid))
    try:
        if directory.stat().st_uid != os.getuid():
            return None
        argv = directory.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        argv = [os.fsdecode(value) for value in argv]
        # Field 22 of /proc/PID/stat; the command in parentheses may contain spaces.
        started = directory.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
        return dict(pid=int(pid), started=started, argv=argv)
    except (OSError, ValueError, IndexError):
        return None


def is_study_worker(info, root):
    if not info:
        return False
    argv = info["argv"]
    script = os.path.realpath(Path(root) / "code/cluster_worker.py")
    for index, argument in enumerate(argv[:-1]):
        if argument.startswith("/") and os.path.realpath(argument) == script and argv[index + 1] == "work":
            try:
                root_index = argv.index("--root", index + 2) + 1
                return os.path.realpath(argv[root_index]) == os.path.realpath(root)
            except (ValueError, IndexError):
                return False
    return False


def find_workers(root):
    if not Path("/proc").is_dir():
        raise RuntimeError("The cutoff guard requires a Linux training host with /proc.")
    workers = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            info = process_info(int(path.name))
            if is_study_worker(info, root):
                workers.append(info)
    return workers


def signal_worker(info, root, signum):
    """Recheck identity; use a PID descriptor where the host supports it."""
    descriptor = None
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            try:
                descriptor = os.pidfd_open(info["pid"])
            except OSError:
                descriptor = None
        current = process_info(info["pid"])
        if (not is_study_worker(current, root) or current["started"] != info["started"]):
            return False
        if descriptor is not None:
            signal.pidfd_send_signal(descriptor, signum)
        else:
            os.kill(info["pid"], signum)
        return True
    except ProcessLookupError:
        return False
    finally:
        if descriptor is not None:
            os.close(descriptor)


def lock_busy(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


class StopGuard:
    def __init__(self, root):
        self.root = Path(root)
        self.terminated = set()
        self.blocker = None

    def close(self):
        if self.blocker is not None:
            self.blocker.close()
            self.blocker = None

    def tick(self, now=None):
        now = now or now_utc()
        config = read_json(self.root / "worker_config.json")
        schedule = read_json(self.root / "control/stop_schedule.json")
        if not config or not schedule or schedule["study_id"] != config["study_id"]:
            raise RuntimeError("Cutoff schedule is missing or belongs to another study.")
        phase = cutoff_phase(schedule, now)
        if phase == "armed":
            self.close()
            self.terminated.clear()
        workers = find_workers(self.root)
        sent = []
        if phase in {"stopping", "expired"}:
            for info in workers:
                key = (info["pid"], info["started"])
                if phase == "expired":
                    if signal_worker(info, self.root, signal.SIGKILL):
                        sent.append(dict(pid=info["pid"], signal="SIGKILL"))
                elif key not in self.terminated:
                    if signal_worker(info, self.root, signal.SIGTERM):
                        self.terminated.add(key)
                        sent.append(dict(pid=info["pid"], signal="SIGTERM"))
            # Once the worker exits, hold its lock until the cutoff is extended.
            # This also prevents an older controller from restarting training.
            if self.blocker is None:
                handle = (self.root / "state/worker.lock").open("a+")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                else:
                    self.blocker = handle
        result = dict(pid=os.getpid(), study_id=config["study_id"], time=now.isoformat(), phase=phase,
                      stop_at=schedule["stop_at"], worker_pids=[info["pid"] for info in workers],
                      launch_blocked=self.blocker is not None, signals=sent)
        save_json(self.root / "control/guard.json", result)
        return result


def run(root):
    root = Path(root)
    (root / "control").mkdir(parents=True, exist_ok=True)
    (root / "state").mkdir(parents=True, exist_ok=True)
    with (root / "control/guard.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        guard = StopGuard(root)
        try:
            while True:
                result = guard.tick()
                # Poll at most once per second near the deadline.
                time.sleep(1 if result["phase"] != "armed" else 5)
        finally:
            guard.close()


def status(root):
    root = Path(root)
    config = read_json(root / "worker_config.json")
    worker = read_json(root / "state/worker.json", dict(state="not_started"))
    guard = read_json(root / "control/guard.json", {})
    schedule = read_json(root / "control/stop_schedule.json")
    phase = cutoff_phase(schedule)
    running = bool(find_workers(root))
    if phase in {"stopping", "expired"} and worker.get("state") != "complete":
        worker = dict(worker, state="stopping_for_08h" if running else "paused_at_cutoff")
    return dict(host=os.uname().nodename, study_id=config["study_id"], running=running, worker=worker,
                time=now_utc().isoformat(), free_bytes=shutil.disk_usage(root).free,
                cutoff=dict(schedule or {}, phase=phase, guard_alive=lock_busy(root / "control/guard.lock"),
                            guard=guard))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "status"])
    parser.add_argument("--root", type=Path, required=True)
    cli = parser.parse_args()
    if cli.action == "run":
        run(cli.root)
    else:
        print("WB_JSON " + json.dumps(status(cli.root)))


if __name__ == "__main__":
    main()
