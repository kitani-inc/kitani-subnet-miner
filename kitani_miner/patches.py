"""Signed open-tier connector updates for the installed v0.2.5 runtime."""
import base64
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = "https://raw.githubusercontent.com/kitani-inc/kitani-subnet-miner"
SIGNERS = Path(__file__).with_name("patch_signers")
BUNDLE_NAMESPACE = "kitani-miner-bundle-v2"
BUNDLE_FILES = {"main.py": 256 * 1024, "gpu_work.py": 256 * 1024, "gpu_work.cu": 128 * 1024}
log = logging.getLogger("kitani-miner.patch")
# All other modules, dependencies, wallet code and the supervisor come from the installed package.
ENTRY = """import kitani_miner,runpy,sys
slot=sys.argv.pop(1)
if slot: kitani_miner.__path__.insert(0,slot)
runpy.run_module("kitani_miner.main",run_name="__main__")
"""


def atomic_write(path, data, *, durable=True):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            if durable:
                os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def fetch(path, limit):
    with urlopen(f"{ROOT}/{path}", timeout=15) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversize patch response")
    return data


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0|[1-9]\d{0,3})(?:\.(?:0|[1-9]\d{0,3})){2}", value, re.ASCII):
        raise ValueError("invalid patch version")
    return tuple(map(int, value.split(".")))


def verify_manifest(envelope, signers=SIGNERS, namespace=BUNDLE_NAMESPACE):
    data = json.loads(envelope)
    message = base64.b64decode(data["message"], validate=True)
    with tempfile.NamedTemporaryFile() as sig:
        sig.write(base64.b64decode(data["signature"], validate=True))
        sig.flush()
        subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(signers), "-I", "miner-patches",
                        "-n", namespace, "-s", sig.name], input=message, check=True,
                       capture_output=True, timeout=10)
    return json.loads(message)


def stage(root, manifest, current, cohort):
    target = manifest["version"]
    old, new = version(current), version(target)
    if manifest.get("schema") != 2 or manifest.get("connector_abi") != 2 or new <= old:
        return None
    if new[:2] != old[:2] and new[2] == 0:
        return None
    rollout = manifest["rollout_percent"]
    if type(rollout) is not int or not 0 <= rollout <= 100:
        raise ValueError("invalid rollout")
    if cohort >= rollout or (root / ("attempted-" + target)).exists():
        return None
    commit, files = manifest["commit"], manifest["files"]
    if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("invalid patch reference")
    if (not isinstance(files, dict) or set(files) != set(BUNDLE_FILES)
            or any(not isinstance(d, str) or not re.fullmatch("[0-9a-f]{64}", d) for d in files.values())):
        raise ValueError("invalid patch files")
    slot = root / target
    if slot.exists():
        if (slot.is_symlink() or not slot.is_dir() or {p.name for p in slot.iterdir()} != set(BUNDLE_FILES)
                or any((slot / name).is_symlink() or not (slot / name).is_file()
                       or (slot / name).stat().st_size > limit
                       or hashlib.sha256((slot / name).read_bytes()).hexdigest() != files[name]
                       for name, limit in BUNDLE_FILES.items())):
            raise ValueError("staged release differs from signed bundle")
        return target
    # Rename a complete directory, so a failed download cannot leave a launchable partial release.
    with tempfile.TemporaryDirectory(dir=root, prefix=".staging-") as temp:
        payload = Path(temp) / "payload"
        payload.mkdir(mode=0o700)
        for name, limit in BUNDLE_FILES.items():
            source = fetch(f"{commit}/kitani_miner/{name}", limit)
            if hashlib.sha256(source).hexdigest() != files[name]:
                raise ValueError("patch digest mismatch")
            if name.endswith(".py"):
                compile(source, name, "exec")
            atomic_write(payload / name, source)
        payload.rename(slot)
    return target


def launch(root, status, target, bootstrap, args):
    status.unlink(missing_ok=True)
    slot = "" if target == bootstrap else str(root / target)
    return subprocess.Popen([sys.executable, "-I", "-B", "-c", ENTRY, slot, *args],
                            env={**os.environ, "KITANI_PATCH_STATUS": str(status)})


def health(path, target, field):
    try:
        with path.open() as f:
            fresh = time.time() - os.fstat(f.fileno()).st_mtime < 5
            state = json.load(f)
        return fresh and state.get("version") == target and state.get(field) is True
    except (OSError, ValueError):
        return False


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def supervise(args, bootstrap):
    root = Path(os.environ.get("KITANI_MINER_PATCH_DIR", "~/.local/state/kitani-miner/patches")).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Keep the v1 update pointer and staged single-file connectors out of this runtime.
        root = root / "bundle-v2"
        root.mkdir(mode=0o700, exist_ok=True)
        cohort_file = root / "cohort"
        if not cohort_file.exists():
            atomic_write(cohort_file, str(secrets.randbelow(100)).encode())
        cohort = int(cohort_file.read_text())
        pointer = root / "current"
        current = bootstrap
        if pointer.exists():
            saved = pointer.read_text()
            if version(saved) > version(bootstrap):
                current = saved
        status = root / "health.json"
        child = launch(root, status, current, bootstrap, args)
        # Forward the documented manual drain signal when systemd targets the main PID.
        signal.signal(signal.SIGUSR1, lambda *_: child.send_signal(signal.SIGUSR1))
        def terminate(*_):
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, terminate)
        try:
            next_check = time.monotonic() + random.uniform(15, 120)
            while child.poll() is None:
                time.sleep(1)
                if time.monotonic() < next_check or not health(status, current, "ready"):
                    continue
                next_check = time.monotonic() + random.uniform(1500, 2100)
                try:
                    manifest = verify_manifest(fetch("main/releases/connector-bundle-v2.json", 8192))
                    target = stage(root, manifest, current, cohort)
                except (OSError, ValueError, TypeError, KeyError, SyntaxError, subprocess.SubprocessError) as exc:
                    log.warning("Patch check skipped: %s", exc)
                    continue
                if not target:
                    continue
                require_gpu = health(status, current, "gpu_work_capable")
                log.info("Staged %s. Waiting for all gateways to drain", target)
                child.send_signal(signal.SIGUSR1)
                drain_deadline = time.monotonic() + 600
                while child.poll() is None and time.monotonic() < drain_deadline and not health(status, current, "drained"):
                    time.sleep(1)
                if child.poll() is not None:
                    break
                if not health(status, current, "drained"):
                    child.send_signal(signal.SIGUSR2)
                    log.warning("Drain timed out; resuming current version")
                    continue
                stop(child)
                # A crash or reboot during probation starts the previously committed version.
                atomic_write(root / ("attempted-" + target), b"1")
                child = launch(root, status, target, bootstrap, args)
                deadline = time.monotonic() + 300
                while child.poll() is None and time.monotonic() < deadline:
                    if health(status, target, "ready") and (not require_gpu or health(status, target, "gpu_work_capable")):
                        atomic_write(pointer, target.encode())
                        current = target
                        log.info("Patch %s admitted on all configured gateways", target)
                        break
                    time.sleep(1)
                if current != target:
                    log.error("Patch %s failed admission; restoring %s", target, current)
                    if child.poll() is None:
                        child.send_signal(signal.SIGUSR1)
                        rollback_deadline = time.monotonic() + 120
                        while child.poll() is None and time.monotonic() < rollback_deadline and not health(status, target, "drained"):
                            time.sleep(1)
                    stop(child)
                    child = launch(root, status, current, bootstrap, args)
            return child.wait()
        finally:
            stop(child)
