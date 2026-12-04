"""Standard-library utilities shared by the three local cluster commands."""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parent
DEFAULT_USER = "your-login"
DEFAULT_HOSTS = ["worker-1", "worker-2", "worker-3", "worker-4"]
DEFAULT_KEY = Path.home() / ".ssh" / "witches_cluster_ed25519"


class StudyPlan(dict):
    """Scientific fields stay serializable; runtime placement is stored separately."""

    def __init__(self, value, session):
        super().__init__(value)
        self.session = Path(session)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def hostname(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError(f"Invalid hostname: {value}")
    return value if "." in value else value + ".example.org"


def session_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute() and len(path.parts) == 1:
        path = PROJECT / "cluster_runs" / path
    return path.resolve()


def read_session(value):
    path = session_path(value)
    plan = json.loads((path / "study.json").read_text())
    if object_sha({key: value for key, value in plan.items() if key != "study_id"}) != plan["study_id"]:
        raise ValueError("The frozen study.json was edited. Restore it or prepare a new session.")
    return path, StudyPlan(plan, path)


def physical_host(plan, host):
    logical = hostname(host)
    if logical not in plan.get("hosts", []):
        return logical
    session = getattr(plan, "session", PROJECT / "cluster_runs" / plan.get("name", ""))
    path = session / "host_routes.json"
    if not path.exists():
        return logical
    record = json.loads(path.read_text())
    if record.get("study_id") != plan["study_id"]:
        raise ValueError("Machine routing belongs to a different study.")
    routes = record["routes"]
    if set(routes) - set(plan["hosts"]):
        raise ValueError("Machine routing contains an unknown case group.")
    destinations = [hostname(routes.get(slot, slot)) for slot in plan["hosts"]]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Two case groups cannot run in the same machine folder.")
    return hostname(routes.get(logical, logical))


def timestamp18(value=None):
    if value:
        parsed = dt.datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=ZoneInfo("Europe/Paris"))
    else:
        parsed = dt.datetime.now(ZoneInfo("Europe/Paris")).replace(hour=18, minute=0, second=0, microsecond=0)
    return parsed.isoformat()


def ssh_base(plan, *, batch=True, identity=True):
    args = ["ssh", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2"]
    if batch:
        args += ["-o", "BatchMode=yes"]
    key = Path(plan["identity_file"]).expanduser()
    if identity and key.exists():
        args += ["-i", str(key), "-o", "IdentitiesOnly=yes"]
    return args


def ssh_run(plan, host, command, *, timeout=40, batch=True, input_text=None, check=True):
    arguments = ssh_base(plan, batch=batch)
    arguments += [f"{plan['user']}@{physical_host(plan, host)}", command]
    result = subprocess.run(arguments, input=input_text, text=True, capture_output=batch,
                            timeout=timeout if batch else None)
    if check and result.returncode:
        message = (result.stderr or "SSH command failed").strip()
        raise RuntimeError(f"{host}: {message}")
    return result


def json_output(text):
    lines = [line[len("WB_JSON "):] for line in text.splitlines() if line.startswith("WB_JSON ")]
    if not lines:
        raise ValueError("The remote command did not return a status record.")
    return json.loads(lines[-1])


def remote_root(plan, host):
    return plan["remote_base"] + "/" + plan["name"]


def agent_command(plan, host, action):
    root = remote_root(plan, host)
    command = shlex.join(["python3", root + "/code/cluster_worker.py", action, "--root", root])
    if action == "status":
        guard = root + "/control/cluster_stop_guard.py"
        guarded = shlex.join(["python3", guard, "status", "--root", root])
        return f"if test -f {shlex.quote(guard)}; then {guarded}; else {command}; fi"
    return command


def remote_status(plan, host):
    result = ssh_run(plan, host, agent_command(plan, host, "status"), timeout=30)
    return json_output(result.stdout)


def rsync(plan, host, source, destination, *, pull=False, excludes=(), timeout=1800):
    args = ["rsync", "-a", "--partial-dir=.rsync-partial", "--delay-updates", "-e", shlex.join(ssh_base(plan))]
    for pattern in excludes:
        args += ["--exclude", pattern]
    remote = f"{plan['user']}@{physical_host(plan, host)}:"
    if pull:
        Path(destination).mkdir(parents=True, exist_ok=True)
        args += [remote + shlex.quote(str(source).rstrip("/") + "/"), str(Path(destination)) + "/"]
    else:
        args += [str(Path(source)).rstrip("/") + "/", remote + shlex.quote(str(destination).rstrip("/") + "/")]
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{host}: rsync: {result.stderr.strip()}")


def pull_state(session, plan, host, *, history=False):
    destination = Path(session) / "machines" / hostname(host)
    excluded = ["*.tmp", "*.tmp.npy", "data_cache/", ".~tmp~/", ".rsync-partial/", "worker.lock"]
    if not history:
        excluded.append("history/")
    rsync(plan, host, remote_root(plan, host) + "/state", destination, pull=True, excludes=excluded)
    write_json(destination / "last_download.json", dict(time=utc_now(), include_history=history))
    return destination


def install_keys(plan):
    """Interactive first-time setup. Passwords go to ssh's /dev/tty, never a file."""
    key = Path(plan["identity_file"]).expanduser()
    key.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not key.exists():
        print("Creating a dedicated SSH key. You may protect it with a passphrase.", flush=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-f", str(key), "-C", "witches-course-cluster"], check=True)
    public = Path(str(key) + ".pub")
    if not public.exists():
        raise RuntimeError(f"Public key missing: {public}")
    subprocess.run(["ssh-add", str(key)], check=True)
    script = ('umask 077; mkdir -p "$HOME/.ssh"; touch "$HOME/.ssh/authorized_keys"; '
              'key=$(cat); grep -qxF -- "$key" "$HOME/.ssh/authorized_keys" || '
              'printf "%s\\n" "$key" >> "$HOME/.ssh/authorized_keys"; '
              'chmod 700 "$HOME/.ssh"; chmod 600 "$HOME/.ssh/authorized_keys"')
    for host in plan["hosts"]:
        print(f"\nInstalling public key on {host}; enter your password if asked.", flush=True)
        ssh_run(plan, host, script, batch=False, input_text=public.read_text())
        ssh_run(plan, host, "true")
    print("Password-free reconnect verified. Keep the SSH agent available while the controller runs.", flush=True)


def progress_line(host, status):
    if "connection_error" in status:
        return f"{host:30s} unreachable: {status['connection_error']}"
    worker = status.get("worker", {})
    physical = status.get("host", host)
    label = host if physical == host else f"{host.split('.')[0]} → {physical.split('.')[0]}"
    phase = worker.get("stage", {})
    counter = ""
    if "epoch" in phase:
        counter = f" epoch {phase['epoch']}/{phase.get('epochs', '?')}"
    elif "iteration" in phase:
        counter = f" iteration {phase['iteration']}/{phase.get('iterations', '?')}"
    if "victim_seed" in phase:
        counter += f" seed {phase['victim_seed']} train C={phase.get('training_C')}"
    alive = "live" if status.get("running") else "stopped"
    cutoff = status.get("cutoff", {})
    if cutoff.get("stop_at"):
        local = dt.datetime.fromisoformat(cutoff["stop_at"]).astimezone(ZoneInfo("Europe/Paris"))
        counter += f" cutoff {local:%d/%m %H:%M} Paris"
    jobs = ""
    if "assigned_jobs" in worker:
        jobs = f" jobs {worker.get('completed_jobs', 0)}/{worker['assigned_jobs']}"
    return (f"{label:30s} {worker.get('state', 'not started'):20s} ({alive}) "
            f"cases {worker.get('completed_cases', 0)}/{worker.get('assigned_cases', '?')}{jobs} "
            f"{worker.get('case_key', '')} {worker.get('transform', '')} "
            f"{phase.get('method', '')}{counter}")
