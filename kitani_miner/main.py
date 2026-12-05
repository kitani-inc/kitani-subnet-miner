"""Kitani miner. Outbound websocket only: no open ports, the gateway never connects in."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import re
import shutil
import threading
import secrets
import signal
import sys
from contextlib import suppress
import subprocess

import httpx
import websockets

from .tee import attestation_frame

log = logging.getLogger("kitani-miner")
VERSION = "0.2.5"
OFFICIAL_GATEWAY = "wss://subnet.kitani.ai/v1/subnet/miner"


_GPU_SDK_LOCK = threading.Lock()


class EvidenceUnavailable(RuntimeError):
    """A bounded diagnostic code, never a hardware identity or eligibility verdict."""


def _corelib_unavailable_reason():
    # Inspect NVIDIA's architecture field only for troubleshooting. Never use it as proof.
    try:
        result = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True, text=True,
                                timeout=5, check=True)
        arch = re.findall(r"<product_architecture>([^<]+)</product_architecture>", result.stdout)
        if arch and all(a in {"Maxwell", "Pascal", "Volta", "Turing", "Ampere", "Ada Lovelace", "Hopper"} for a in arch):
            return "corelib_unsupported_arch"
    except (OSError, subprocess.SubprocessError):
        pass
    return "corelib_missing"


def _open_nvml_evidence(nonce_hex: str) -> list:
    """Collect wire-format evidence for remote verification of an open session."""
    from nv_attestation_sdk import attestation
    client = attestation.Attestation()
    client.reset()
    client.set_name("kitani-miner")
    client.set_nonce(nonce_hex)
    client.add_verifier(attestation.Devices.GPU, attestation.Environment.REMOTE, "", "")
    evidence = client.get_evidence()
    if not evidence:
        raise RuntimeError("no GPU evidence (is CC mode on?)")
    return evidence


def open_gpu_evidence(nonce_hex: str) -> list:
    """Open pilot only. Operators can select NVIDIA's non-CC Blackwell collector."""
    if not re.fullmatch(r"[a-f0-9]{64}", nonce_hex):
        raise ValueError("invalid gateway nonce")
    source = os.environ.get("KITANI_OPEN_GPU_SOURCE", "auto")
    if source not in {"auto", "corelib", "nvml"}:
        raise EvidenceUnavailable("invalid_collector")
    if source != "corelib":
        try:
            with _GPU_SDK_LOCK:
                return _open_nvml_evidence(nonce_hex)
        except Exception:
            if source == "nvml":
                raise EvidenceUnavailable("nvml_unavailable")
    if not shutil.which("nvattest"):
        raise EvidenceUnavailable(_corelib_unavailable_reason())
    try:
        result = subprocess.run(
            ["nvattest", "collect-evidence", "--gpu-evidence-source=corelib",
             "--gpu-architecture=blackwell", "--format=json", f"--nonce={nonce_hex}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=True, timeout=20,
        )
    except subprocess.TimeoutExpired:
        raise EvidenceUnavailable("corelib_timeout")
    except (OSError, subprocess.CalledProcessError):
        raise EvidenceUnavailable("corelib_failed")
    report = json.loads(result.stdout)
    items = report.get("evidences", [])
    if report.get("result_code") != 0:
        raise EvidenceUnavailable("corelib_failed")
    if len(items) != 1:
        raise EvidenceUnavailable("multiple_reports" if len(items) > 1 else "no_report")
    item = items[0]
    if item.get("nonce", "").lower() != nonce_hex or not item.get("certificate") or not item.get("evidence"):
        raise EvidenceUnavailable("invalid_report")
    if item.get("arch") != "BLACKWELL":
        raise EvidenceUnavailable("invalid_report")
    return [{"arch": item["arch"], "certificate": item["certificate"], "evidence": item["evidence"]}]


def open_gpu_frame(nonce: str) -> dict:
    try:
        evidence = open_gpu_evidence(nonce)
        if len(evidence) == 1:
            return {"type": "open_gpu_evidence", "evidence": evidence}
        reason = "multiple_reports" if evidence else "no_report"
    except EvidenceUnavailable as exc:
        reason = str(exc)
    except Exception:
        reason = "collector_failed"
    return {"type": "open_gpu_evidence", "evidence": [], "reason": reason}


def detect_gpu_class() -> str:
    """First GPU's name from nvidia-smi, normalised: 'NVIDIA GeForce RTX 5090' -> 'rtx5090'."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return ""
    return gpu_class_of(out[0]) if out else ""


def gpu_class_of(name: str) -> str:
    n = re.sub(r"\b(nvidia|geforce)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "", n)[:40]


def hello_message(nonce: str, hotkey: str, session_key: str, models: list[dict], tier: str = "private") -> str:
    # JSON.stringify equivalent: no spaces, key order as given.
    digest = hashlib.sha256(json.dumps(models, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    return f"kitani-subnet/v1/hello|{nonce}|{hotkey}|{session_key}|{digest}|{tier}"


def split_concurrency(models: dict[str, int], n: int) -> list[dict[str, int]]:
    """Divide each model's slots across n gateway connections so the GPU is never oversubscribed.
    Every connection gets at least one slot per model."""
    return [{m: max(1, c // n + (1 if i < c % n else 0)) for m, c in models.items()} for i in range(n)]


class Miner:
    def __init__(self, keypair, gateway_ws: str, upstream: str, models: dict[str, int], tee: bool = True,
                 gpu: bool = True, upstream_key: str = "", attest=attestation_frame, tier: str = "private",
                 ca_file: str | None = None, upstream_models: dict[str, str] | None = None,
                 upstream_ca: str | None = None, gpu_class: str = "", open_gpu_pilot: bool = False):
        self.keypair, self.url, self.upstream = keypair, gateway_ws, upstream.rstrip("/")
        self.models = [{"id": m, "max_concurrency": c} for m, c in models.items()]
        self.tee, self.gpu, self.attest, self.tier = tee, gpu, attest, tier
        self.open_gpu_pilot = open_gpu_pilot
        self.gpu_class = gpu_class
        self.ssl = None
        if ca_file:
            import ssl
            self.ssl = ssl.create_default_context(cafile=ca_file)
        self.headers = {"authorization": f"Bearer {upstream_key}"} if upstream_key else {}
        # Subnet model id -> the name the local server serves it under (vLLM --served-model-name).
        self.upstream_models = upstream_models or {}
        self.upstream_verify = upstream_ca or True
        self.tasks: dict[str, asyncio.Task] = {}
        self.drain_requested = asyncio.Event()
        self.resume = asyncio.Event()
        self.managed = bool(os.environ.get("KITANI_PATCH_STATUS"))
        self.admitted: asyncio.Future | None = None
        self.patch_ready = False
        self.patch_drained = False

    async def run_once(self):
        session_key = secrets.token_hex(32)
        self.admitted = asyncio.get_running_loop().create_future()
        extra = {"ssl": self.ssl} if self.ssl and self.url.startswith("wss://") else {}
        async with websockets.connect(self.url, max_size=4_000_000, ping_interval=30, **extra) as ws, \
                httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), headers=self.headers, verify=self.upstream_verify) as http:
            send_lock = asyncio.Lock()

            async def send(frame):
                async with send_lock:
                    await ws.send(json.dumps(frame, separators=(",", ":")))

            supports_drain = False
            pilot_task = None
            next_gpu_challenge = 0.0

            async def report_gpu(nonce):
                frame = await asyncio.to_thread(open_gpu_frame, nonce)
                if "reason" in frame:
                    log.warning("Open GPU evidence unavailable (%s); continuing to serve", frame["reason"])
                await send(frame)


            async def drain_when_requested():
                admission = await self.admitted
                while True:
                    await self.drain_requested.wait()
                    if admission.get("type") == "admit" and supports_drain:
                        await send({"type": "drain"})
                    else:
                        log.warning("%s does not support draining; wait for a maintenance window", self.url)
                    if not self.managed:
                        return
                    await self.resume.wait()
                    # A resumed connection with a drain already in flight will park and reconnect.
                    if supports_drain:
                        return

            watcher = asyncio.create_task(drain_when_requested())
            try:
                async for raw in ws:
                    f = json.loads(raw)
                    t = f.get("type")
                    if t == "challenge":
                        supports_drain = "drain" in f.get("features", [])
                        recommended = f.get("recommended_version", "")
                        if isinstance(recommended, str) and re.fullmatch(r"\d{1,4}\.\d{1,4}\.\d{1,4}", recommended) and tuple(map(int, recommended.split("."))) > tuple(map(int, VERSION.split("."))):
                            log.info("Miner update available: %s (installed %s)", recommended, VERSION)
                        if f.get("tee") and not self.tee and self.tier == "private":
                            raise RuntimeError("gateway requires TEE attestation for the private tier; use --tier open")
                        if self.tier == "open" and not f.get("open_tier"):
                            raise RuntimeError("this gateway does not accept open-tier miners")
                        hk = self.keypair.ss58_address
                        sig = self.keypair.sign(hello_message(f["nonce"], hk, session_key, self.models, self.tier).encode())
                        await send({"type": "hello", "hotkey": hk, "session_key": session_key, "models": self.models, "tier": self.tier,
                                    **({"open_gpu_pilot": True, "open_gpu_refresh": True} if self.open_gpu_pilot else {}),
                                    "version": VERSION, "signature": sig.hex(), "gpu_class": self.gpu_class})
                    elif t == "open_gpu_challenge":
                        if (self.open_gpu_pilot and self.tier == "open" and self.url.startswith("wss://")
                                and self.admitted.done() and (pilot_task is None or pilot_task.done())
                                and asyncio.get_running_loop().time() >= next_gpu_challenge
                                and self.admitted.result().get("models") == [f.get("model")]
                                and isinstance(f.get("nonce"), str) and re.fullmatch("[a-f0-9]{64}", f["nonce"])):
                            next_gpu_challenge = asyncio.get_running_loop().time() + 60
                            pilot_task = asyncio.create_task(report_gpu(f["nonce"]))
                    elif t == "attest":
                        await send(await asyncio.to_thread(self.attest, f["nonce"], session_key, self.gpu))
                    elif t == "admit":
                        log.info("admitted for %s", f.get("models"))
                        self.patch_ready = supports_drain and set(f.get("models", [])) == {m["id"] for m in self.models}
                        if not self.admitted.done():
                            self.admitted.set_result(f)
                    elif t == "draining":
                        log.info("%s draining: %s active", self.url, f.get("active"))
                        if self.managed and type(f.get("active")) is int and f["active"] == 0:
                            # The gateway stopped assigning work. Finish local stream cleanup,
                            # then close and park this connection until switched or resumed.
                            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)
                            return {"type": "parked"}
                    elif t == "deny":
                        log.error("denied: %s", f.get("reason"))
                        if not self.admitted.done():
                            self.admitted.set_result(f)
                        return f
                    elif t == "serve":
                        self.tasks[f["id"]] = asyncio.create_task(self.serve(http, send, f["id"], f["body"]))
                    elif t == "cancel":
                        task = self.tasks.pop(f.get("id"), None)
                        if task:
                            task.cancel()
                    elif t == "ping":
                        await send({"type": "pong"})
            finally:
                self.patch_ready = self.patch_drained = False
                if pilot_task is not None:
                    pilot_task.cancel()
                    await asyncio.gather(pilot_task, return_exceptions=True)
                watcher.cancel()
                with suppress(asyncio.CancelledError, OSError, websockets.ConnectionClosed):
                    await watcher
                tasks = list(self.tasks.values())
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self.tasks.clear()

    async def serve(self, http: httpx.AsyncClient, send, sid: str, body: dict):
        try:
            if body.get("model") in self.upstream_models:
                body = {**body, "model": self.upstream_models[body["model"]]}
            async with http.stream("POST", self.upstream + "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    await send({"type": "error", "id": sid, "message": f"upstream_{r.status_code}"})
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        await send({"type": "chunk", "id": sid, "data": json.loads(data)})
                    except json.JSONDecodeError:
                        continue
            await send({"type": "done", "id": sid})
        except asyncio.CancelledError:
            pass
        except Exception as e:
            try:
                await send({"type": "error", "id": sid, "message": type(e).__name__})
            except Exception:
                pass
        finally:
            self.tasks.pop(sid, None)

    async def run_forever(self):
        delay = 1.0
        while True:
            try:
                result = await self.run_once()
                if result and result.get("type") == "parked":
                    self.patch_drained = True
                    await self.resume.wait()
                    self.patch_drained = False
                delay = 1.0
            except Exception as e:
                log.warning("connection ended: %s", e)
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 60)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--check-open-gpu", action="store_true", help="test local evidence collection with a fresh nonce")
    a.add_argument("--version", action="version", version=VERSION)
    a.add_argument("--open-gpu-pilot", action="store_true", help="share NVIDIA GPU attestation evidence with the configured gateway for the open-ZDR pilot")
    a.add_argument("--auto-update", action="store_true", help="accepted for compatibility; signed patches are automatic on open-tier Linux")
    a.add_argument("--wallet", default="default")
    a.add_argument("--hotkey", default="default")
    a.add_argument("--gateway", action="append",
                   help="gateway websocket URL; repeat to connect to several gateway instances (HA). "
                        "Each model's concurrency is split across them")
    a.add_argument("--upstream", default="http://127.0.0.1:8000", help="local vLLM OpenAI server")
    a.add_argument("--model", action="append", help="model_id=max_concurrency, repeatable")
    a.add_argument("--tier", choices=["private", "open"], default="private",
                   help="private: TEE-attested (TDX + NVIDIA CC). open: any GPU, model-verified and spot-checked")
    a.add_argument("--no-tee", action="store_true", help="development gateways only")
    a.add_argument("--no-gpu-evidence", action="store_true")
    a.add_argument("--gpu-class", help="GPU model reported to the gateway (default: from nvidia-smi, e.g. rtx5090)")
    a.add_argument("--ca-file", help="trust this CA for the gateway's TLS certificate (private deployments)")
    a.add_argument("--upstream-model", action="append", default=[],
                   help="model_id=served_name when the local server uses another name, repeatable")
    a.add_argument("--upstream-ca", help="trust this CA for the local server's TLS certificate")
    args = a.parse_args()
    if args.check_open_gpu:
        frame = open_gpu_frame(secrets.token_hex(32))
        print(json.dumps({"collected": bool(frame["evidence"]), "reason": frame.get("reason")}))
        return 0 if frame["evidence"] else 1
    if not args.model:
        a.error("--model is required for serving")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.open_gpu_pilot and (args.tier != "open" or len(args.model) != 1):
        a.error("--open-gpu-pilot requires open tier and exactly one model")
    managed_platform = args.tier == "open" and sys.platform == "linux"
    if args.auto_update and not managed_platform:
        a.error("--auto-update requires an open-tier Linux miner")
    if managed_platform and not os.environ.get("KITANI_PATCH_STATUS"):
        from .patches import supervise
        child_args = [arg for arg in sys.argv[1:] if arg != "--auto-update"]
        # This full bootstrap enrolls eligible installations. Older supervisors
        # only replace main.py and preserve the operator's original evidence choice.
        gateways = args.gateway or [OFFICIAL_GATEWAY]
        if (len(args.model) == 1 and all(url == OFFICIAL_GATEWAY for url in gateways)
                and not args.no_gpu_evidence and not args.open_gpu_pilot):
            child_args.append("--open-gpu-pilot")
        if not args.auto_update and "KITANI_MINER_PATCH_DIR" not in os.environ:
            # Separate services under the same Unix user must never share a supervisor lock.
            from pathlib import Path
            service = json.dumps([args.wallet, args.hotkey, sorted(gateways), args.upstream, sorted(args.model)])
            instance = hashlib.sha256(service.encode()).hexdigest()[:20]
            os.environ["KITANI_MINER_PATCH_DIR"] = str(Path.home() / ".local/state/kitani-miner/services" / instance)
        log.info("Signed connector updates enabled")
        return supervise(child_args, VERSION)
    models = {m.split("=")[0]: int(m.split("=")[1]) if "=" in m else 8 for m in args.model}
    gateways = args.gateway or ["wss://subnet.kitani.ai/v1/subnet/miner"]
    from bittensor_wallet import Wallet
    kp = Wallet(name=args.wallet, hotkey=args.hotkey).hotkey
    miners = [Miner(kp, url, args.upstream, share, tee=not (args.no_tee or args.tier == "open"),
                    gpu=not args.no_gpu_evidence, tier=args.tier, open_gpu_pilot=args.open_gpu_pilot, gpu_class=args.gpu_class or detect_gpu_class(), ca_file=args.ca_file,
                    upstream_key=os.environ.get("KITANI_MINER_UPSTREAM_KEY", ""),
                    upstream_models=dict(m.split("=", 1) for m in args.upstream_model), upstream_ca=args.upstream_ca)
              for url, share in zip(gateways, split_concurrency(models, len(gateways)))]

    async def run_all():
        if hasattr(signal, "SIGUSR1"):
            def drain():
                for miner in miners:
                    miner.resume.clear()
                    miner.drain_requested.set()
            asyncio.get_running_loop().add_signal_handler(signal.SIGUSR1, drain)
        if os.environ.get("KITANI_PATCH_STATUS"):
            def resume():
                for miner in miners:
                    miner.drain_requested.clear()
                    miner.resume.set()
            asyncio.get_running_loop().add_signal_handler(signal.SIGUSR2, resume)
        async def report_health():
            from pathlib import Path
            from .patches import atomic_write
            status = Path(os.environ["KITANI_PATCH_STATUS"])
            while True:
                atomic_write(status, json.dumps({
                    "version": VERSION, "ready": all(m.patch_ready for m in miners),
                    "drained": all(m.patch_drained and not m.tasks for m in miners),
                }).encode(), durable=False)
                await asyncio.sleep(1)
        workers = [m.run_forever() for m in miners]
        if os.environ.get("KITANI_PATCH_STATUS"):
            workers.append(report_health())
        await asyncio.gather(*workers)
    asyncio.run(run_all())


if __name__ == "__main__":
    raise SystemExit(main())
