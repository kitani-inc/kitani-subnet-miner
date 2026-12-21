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
VERSION = "0.2.8"
OFFICIAL_GATEWAY = "wss://subnet.kitani.ai/v1/subnet/miner"


# Only constants cross the socket. vLLM error messages may echo prompts,
# headers or tool arguments. Never forward the body or a dynamic field path.
_REJECTION_PARAMS = frozenset("""
    max_tokens max_completion_tokens top_logprobs logprobs temperature top_p top_k min_p
    presence_penalty frequency_penalty repetition_penalty reasoning_effort tools tool_choice
    response_format structured_outputs messages stop n seed stream_options parallel_tool_calls
""".split())


def _classify_400(data):
    if not isinstance(data, dict):
        return {}
    error = data.get("error", data)
    if not isinstance(error, dict):
        return {}
    detail = data.get("detail")
    field = error.get("param")
    message = error.get("message")
    if isinstance(detail, list) and len(detail) == 1 and isinstance(detail[0], dict):
        item = detail[0]
        loc = item.get("loc")
        if isinstance(loc, list) and len(loc) >= 2 and loc[0] == "body":
            field = loc[1]
            message = item.get("msg")
    text = message[:512].lower() if isinstance(message, str) else ""
    param = field if isinstance(field, str) and field in _REJECTION_PARAMS else "unknown"
    if param == "unknown" and field is None:
        match = re.match(r"^(?:unsupported (?:qwen4 )?|invalid (?:value for )?|requested |\x60|')?([a-z_]+)\b", text)
        if match and match[1] in _REJECTION_PARAMS:
            param = match[1]
    if error.get("code") == "context_length_exceeded" or "maximum context length" in text or "max model length" in text:
        reason = "context_length"
    elif "logprobs" in text and any(w in text for w in ("maximum", "at most", "exceed", "greater than")):
        reason = "logprobs_limit"
        if param == "unknown":
            param = "top_logprobs" if "top_logprobs" in text else "logprobs"
    elif param == "unknown":
        return {}
    elif "schema" in text:
        reason = "invalid_schema"
    elif "unsupported" in text or "not supported" in text:
        reason = "unsupported"
    elif "required" in text or "missing" in text:
        reason = "missing_required"
    elif any(w in text for w in ("at most", "greater than", "less than", "range", "between", "at least")):
        reason = "out_of_range"
    else:
        reason = "invalid_parameter"
    return {"reason": reason, "parameter": param}


async def _rejection_400(response):
    try:
        async with asyncio.timeout(0.5):
            raw = bytearray()
            async for block in response.aiter_bytes(chunk_size=4096):
                if len(raw) + len(block) > 16384:
                    return {}
                raw.extend(block)
            return _classify_400(json.loads(raw))
    except Exception:
        # Even malformed, oversized or stalled bodies remain ordinary 400s.
        return {}


_GPU_SDK_LOCK = threading.Lock()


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
        raise ValueError("invalid open GPU collector")
    if source != "corelib":
        try:
            with _GPU_SDK_LOCK:
                return _open_nvml_evidence(nonce_hex)
        except Exception:
            if source == "nvml" or not shutil.which("nvattest"):
                raise
    result = subprocess.run(
        ["nvattest", "collect-evidence", "--gpu-evidence-source=corelib",
         "--gpu-architecture=blackwell", "--format=json", f"--nonce={nonce_hex}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        check=True, timeout=20,
    )
    report = json.loads(result.stdout)
    items = report.get("evidences", [])
    if report.get("result_code") != 0 or len(items) != 1:
        return []
    item = items[0]
    if item.get("nonce", "").lower() != nonce_hex or not item.get("certificate") or not item.get("evidence"):
        return []
    if item.get("arch") != "BLACKWELL":
        return []
    return [{"arch": item["arch"], "certificate": item["certificate"], "evidence": item["evidence"]}]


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


DEEPSEEK_1214 = "openuncensored/deepseek-v4.1-flash-uncensored"


def deepseek_limit(data: dict, served: str) -> int:
    rows = [m for m in data["data"] if m.get("id") == served]
    limit = rows[0].get("max_model_len") if len(rows) == 1 else None
    if type(limit) is not int or not 1 <= limit <= 1048576:
        raise ValueError("Missing or invalid DeepSeek pilot context limit")
    return limit


def declared_devices(worker, enabled, features, models):
    if enabled:
        return len(worker.devices)
    if ("ds1214_devices_v1" in features and len(models) == 1 and models[0]["id"] == DEEPSEEK_1214
            and getattr(worker, "requested_devices", None)):
        # An explicit device assignment is signed and SSH-checked independently of CUDA work readiness.
        return len(worker.requested_devices)
    return None


def hello_message(nonce: str, hotkey: str, session_key: str, models: list[dict], tier: str = "private", gpu_work_v1: bool = False, gpu_work_devices: int | None = None, serving_probe_v1: bool = False) -> str:
    # JSON.stringify equivalent: no spaces, key order as given.
    digest = hashlib.sha256(json.dumps(models, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    message = f"kitani-subnet/v1/hello|{nonce}|{hotkey}|{session_key}|{digest}|{tier}"
    if gpu_work_v1:
        message += "|gpu_work_v1"
    if gpu_work_devices is not None:
        message += f"|{gpu_work_devices}"
    if serving_probe_v1:
        message += "|serving_probe_v1"
    return message


def split_concurrency(models: dict[str, int], n: int) -> list[dict[str, int]]:
    """Divide each model's slots across n gateway connections so the GPU is never oversubscribed.
    Every connection gets at least one slot per model."""
    return [{m: max(1, c // n + (1 if i < c % n else 0)) for m, c in models.items()} for i in range(n)]


class Miner:
    def __init__(self, keypair, gateway_ws: str, upstream: str, models: dict[str, int], tee: bool = True,
                 gpu: bool = True, upstream_key: str = "", attest=attestation_frame, tier: str = "private",
                 ca_file: str | None = None, upstream_models: dict[str, str] | None = None,
                 upstream_ca: str | None = None, gpu_class: str = "", open_gpu_pilot: bool = False, gpu_work=None):
        self.keypair, self.url, self.upstream = keypair, gateway_ws, upstream.rstrip("/")
        self.models = [{"id": m, "max_concurrency": c} for m, c in models.items()]
        self.tee, self.gpu, self.attest, self.tier = tee, gpu, attest, tier
        self.open_gpu_pilot = open_gpu_pilot
        self.gpu_work = gpu_work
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
        self.peers = [self]
        self.probes = {}  # sid -> (model, originating WebSocket send)
        self.probe_notices = set()
        self.drain_requested = asyncio.Event()
        self.resume = asyncio.Event()
        self.managed = bool(os.environ.get("KITANI_PATCH_STATUS"))
        self.admitted: asyncio.Future | None = None
        self.patch_ready = False
        self.patch_drained = False

    def stop_serving_probes(self):
        for sid, (_, send) in list(self.probes.items()):
            self.probes.pop(sid)
            task = self.tasks.get(sid)
            if task is None or task.done():
                continue
            task.cancel()
            # An HA peer may be slow to read. Dispatch the customer immediately.
            notice = asyncio.create_task(self.probe_error(send, sid, "capacity_probe_preempted"))
            self.probe_notices.add(notice)
            notice.add_done_callback(self.probe_notices.discard)

    @staticmethod
    async def probe_error(send, sid, reason):
        with suppress(OSError, websockets.ConnectionClosed):
            await send({"type": "error", "id": sid, "message": reason})

    async def dispatch_serve(self, http, send, frame, probe_enabled):
        sid, body = frame["id"], frame["body"]
        if sid in self.tasks:
            return
        if frame.get("capacity_probe") is True:
            if not probe_enabled:
                await self.probe_error(send, sid, "capacity_probe_unavailable")
                return
            model = body.get("model")
            limit = next((m["max_concurrency"] for m in self.models if m["id"] == model), 0)
            busy = any(p.drain_requested.is_set() or p.tasks.keys() - p.probes.keys() for p in self.peers)
            if busy or sum(m == model for m, _ in self.probes.values()) >= limit:
                await self.probe_error(send, sid, "capacity_probe_busy")
                return
            self.probes[sid] = model, send
        else:
            for peer in self.peers:
                peer.stop_serving_probes()
        if self.gpu_work is not None:
            self.gpu_work.interrupt()
        task = self.tasks[sid] = asyncio.create_task(self.serve(http, send, sid, body))

        def finished(done):
            if self.tasks.get(sid) is done:
                self.tasks.pop(sid)
                self.probes.pop(sid, None)
        task.add_done_callback(finished)

    async def refresh_context_limits(self, http):
        # Sign a fresh snapshot on each connection, including upstream aliases.
        for offer in self.models:
            offer.pop("max_model_len", None)
        try:
            response = await http.get(self.upstream + "/v1/models", timeout=5)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or not isinstance(data.get("data"), list) or not all(
                isinstance(row, dict) for row in data["data"]
            ):
                raise ValueError("Invalid model catalog")
        except (httpx.HTTPError, ValueError, UnicodeError):
            if any(m["id"] == DEEPSEEK_1214 for m in self.models):
                raise
            log.warning("Context limits unavailable from /v1/models")
            return
        for offer in self.models:
            model = offer["id"]
            served = self.upstream_models.get(model, model)
            if model == DEEPSEEK_1214:
                offer["max_model_len"] = deepseek_limit(data, served)
                continue
            rows = [row for row in data["data"] if row.get("id") == served]
            limit = rows[0].get("max_model_len") if len(rows) == 1 else None
            if type(limit) is int and 0 < limit <= 2**53 - 1:
                offer["max_model_len"] = limit
            else:
                log.warning("No unique valid max_model_len for %s", model)

    async def run_once(self):
        session_key = secrets.token_hex(32)
        self.admitted = asyncio.get_running_loop().create_future()
        extra = {"ssl": self.ssl} if self.ssl and self.url.startswith("wss://") else {}
        async with websockets.connect(self.url, max_size=4_000_000, ping_interval=30, **extra) as ws, \
                httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), headers=self.headers, verify=self.upstream_verify) as http:
            await self.refresh_context_limits(http)
            send_lock = asyncio.Lock()

            async def send(frame):
                async with send_lock:
                    await ws.send(json.dumps(frame, separators=(",", ":")))

            work_session = None
            if self.gpu_work is not None:
                from .gpu_work import Session, permitted_gateway
                if permitted_gateway(self.url):
                    work_session = Session(self.gpu_work, send)
            reconnect_for_gpu = False
            gpu_upgrade_task = None
            supports_drain = False
            probe_enabled = False

            async def negotiate_late_gpu(warmup):
                nonlocal reconnect_for_gpu
                await asyncio.shield(warmup)
                if not self.gpu_work.ready:
                    return
                admission = await asyncio.shield(self.admitted)
                if admission.get("type") == "admit" and not self.drain_requested.is_set():
                    # Reconnect once with a signed GPU capability after finishing every paid stream.
                    reconnect_for_gpu = True
                    await send({"type": "drain"})
            pilot_task = None
            next_gpu_challenge = 0.0

            async def report_gpu(nonce):
                try:
                    evidence = await asyncio.to_thread(open_gpu_evidence, nonce)
                except Exception as exc:
                    log.warning("Open GPU pilot evidence unavailable (%s); continuing to serve", type(exc).__name__)
                    evidence = []
                await send({"type": "open_gpu_evidence", "evidence": evidence if len(evidence) == 1 else []})


            async def drain_when_requested():
                admission = await self.admitted
                while True:
                    await self.drain_requested.wait()
                    self.stop_serving_probes()
                    if work_session and work_session.nonce is not None:
                        self.gpu_work.interrupt(work_session.nonce)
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
                        probe_enabled = self.tier == "open" and "serving_probe_v1" in f.get("features", [])
                        recommended = f.get("recommended_version", "")
                        if isinstance(recommended, str) and re.fullmatch(r"\d{1,4}\.\d{1,4}\.\d{1,4}", recommended) and tuple(map(int, recommended.split("."))) > tuple(map(int, VERSION.split("."))):
                            log.info("Miner update available: %s (installed %s)", recommended, VERSION)
                        if f.get("tee") and not self.tee and self.tier == "private":
                            raise RuntimeError("gateway requires TEE attestation for the private tier; use --tier open")
                        if self.tier == "open" and not f.get("open_tier"):
                            raise RuntimeError("this gateway does not accept open-tier miners")
                        hk = self.keypair.ss58_address
                        work_enabled = (work_session is not None and "gpu_work_v1" in f.get("features", [])
                                        and await self.gpu_work.ensure_ready())
                        if work_session:
                            work_session.enabled = work_enabled
                            if (not work_enabled and supports_drain and "gpu_work_v1" in f.get("features", [])
                                    and self.gpu_work.warmup is not None and not self.gpu_work.warmup.done()
                                    and gpu_upgrade_task is None):
                                gpu_upgrade_task = asyncio.create_task(negotiate_late_gpu(self.gpu_work.warmup))
                        work_devices = declared_devices(self.gpu_work, work_enabled, f.get("features", []), self.models)
                        sig = self.keypair.sign(hello_message(f["nonce"], hk, session_key, self.models, self.tier, work_enabled, work_devices, probe_enabled).encode())
                        await send({"type": "hello", "hotkey": hk, "session_key": session_key, "models": self.models, "tier": self.tier,
                                    **({"open_gpu_pilot": True, "open_gpu_refresh": True} if self.open_gpu_pilot else {}),
                                    **({"serving_probe_v1": True} if probe_enabled else {}),
                                    **({"gpu_work_v1": True} if work_enabled else {}),
                                    **({"gpu_work_devices": work_devices} if work_devices is not None else {}),
                                    "version": VERSION, "signature": sig.hex(), "gpu_class": self.gpu_class})
                    elif t == "open_gpu_challenge":
                        if (self.open_gpu_pilot and self.tier == "open" and self.url.startswith("wss://")
                                and self.admitted.done() and (pilot_task is None or pilot_task.done())
                                and asyncio.get_running_loop().time() >= next_gpu_challenge
                                and self.admitted.result().get("models") == [f.get("model")]
                                and isinstance(f.get("nonce"), str) and re.fullmatch("[a-f0-9]{64}", f["nonce"])):
                            next_gpu_challenge = asyncio.get_running_loop().time() + 60
                            pilot_task = asyncio.create_task(report_gpu(f["nonce"]))
                    elif t in ("gpu_work_challenge", "gpu_work_open", "gpu_work_cancel"):
                        if work_session and work_session.enabled and self.admitted.done() and self.admitted.result().get("type") == "admit":
                            await work_session.handle(f)
                    elif t == "attest":
                        await send(await asyncio.to_thread(self.attest, f["nonce"], session_key, self.gpu))
                    elif t == "admit":
                        log.info("admitted for %s", f.get("models"))
                        self.patch_ready = supports_drain and set(f.get("models", [])) == {m["id"] for m in self.models}
                        if not self.admitted.done():
                            self.admitted.set_result(f)
                    elif t == "draining":
                        self.stop_serving_probes()
                        if work_session and work_session.nonce is not None:
                            self.gpu_work.interrupt(work_session.nonce)
                        log.info("%s draining: %s active", self.url, f.get("active"))
                        if (reconnect_for_gpu and not self.drain_requested.is_set()
                                and type(f.get("active")) is int and f["active"] == 0):
                            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)
                            return {"type": "gpu_work_ready"}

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
                        await self.dispatch_serve(http, send, f, probe_enabled and self.admitted.done() and self.admitted.result().get("type") == "admit")
                    elif t == "cancel":
                        task = self.tasks.get(f.get("id"))
                        self.probes.pop(f.get("id"), None)
                        if task:
                            task.cancel()
                    elif t == "ping":
                        await send({"type": "pong"})
            finally:
                if gpu_upgrade_task is not None:
                    gpu_upgrade_task.cancel()
                    await asyncio.gather(gpu_upgrade_task, return_exceptions=True)
                if work_session:
                    await work_session.close()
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
                self.probes.clear()
                notices = list(self.probe_notices)
                for notice in notices:
                    notice.cancel()
                await asyncio.gather(*notices, return_exceptions=True)
                self.probe_notices.clear()

    async def serve(self, http: httpx.AsyncClient, send, sid: str, body: dict):
        try:
            if body.get("model") in self.upstream_models:
                body = {**body, "model": self.upstream_models[body["model"]]}
            async with http.stream("POST", self.upstream + "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    labels = await _rejection_400(r) if r.status_code == 400 else {}
                    await send({"type": "error", "id": sid, "message": f"upstream_{r.status_code}", **labels})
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
    a.add_argument("--version", action="version", version=VERSION)
    a.add_argument("--open-gpu-pilot", action="store_true", help="share NVIDIA GPU attestation evidence with the configured gateway for the open-ZDR pilot")
    a.add_argument("--auto-update", action="store_true", help="accepted for compatibility; signed patches are automatic on open-tier Linux")
    a.add_argument("--gpu-work-devices", metavar="INDICES", help="use these assigned CUDA-visible indices for GPU work (e.g. 0,1); open tier discovers assigned devices by default")
    a.add_argument("--wallet", default="default")
    a.add_argument("--hotkey", default="default")
    a.add_argument("--gateway", action="append",
                   help="gateway websocket URL; repeat to connect to several gateway instances (HA). "
                        "Each model's concurrency is split across them")
    a.add_argument("--upstream", default="http://127.0.0.1:8000", help="local vLLM OpenAI server")
    a.add_argument("--model", action="append", required=True, help="model_id=max_concurrency, repeatable")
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.open_gpu_pilot and (args.tier != "open" or len(args.model) != 1):
        a.error("--open-gpu-pilot requires open tier and exactly one model")
    # Older signed-patch installations may only receive this file.
    if not os.environ.get("KITANI_PATCH_STATUS") and all(url == OFFICIAL_GATEWAY for url in (args.gateway or [OFFICIAL_GATEWAY])):
        try:
            from .roster import report
        except ImportError:
            pass
        else:
            report({model.partition("=")[0] for model in args.model}, stream=sys.stderr)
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
    gpu_work = None
    if args.gpu_work_devices is not None or (args.tier == "open" and sys.platform == "linux"):
        try:
            from .gpu_work import release_worker
        except ImportError:
            # A connector-only patch cannot supply CUDA libraries or the release's packaged kernels.
            log.info("GPU work needs the full v0.2.5 miner installation")
        else:
            try:
                gpu_work = release_worker(args.gpu_work_devices)
            except ValueError as exc:
                a.error(str(exc))
    from bittensor_wallet import Wallet
    kp = Wallet(name=args.wallet, hotkey=args.hotkey).hotkey
    miners = [Miner(kp, url, args.upstream, share, tee=not (args.no_tee or args.tier == "open"),
                    gpu=not args.no_gpu_evidence, tier=args.tier, gpu_work=gpu_work, open_gpu_pilot=args.open_gpu_pilot, gpu_class=args.gpu_class or detect_gpu_class(), ca_file=args.ca_file,
                    upstream_key=os.environ.get("KITANI_MINER_UPSTREAM_KEY", ""),
                    upstream_models=dict(m.split("=", 1) for m in args.upstream_model), upstream_ca=args.upstream_ca)
              for url, share in zip(gateways, split_concurrency(models, len(gateways)))]

    for miner in miners:
        miner.peers = miners

    async def run_all():
        if gpu_work is not None:
            gpu_work.idle = lambda: all(not m.tasks and not m.drain_requested.is_set() for m in miners)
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
                    "gpu_work_capable": bool(gpu_work and gpu_work.ready),
                }).encode(), durable=False)
                await asyncio.sleep(1)
        workers = [m.run_forever() for m in miners]
        if os.environ.get("KITANI_PATCH_STATUS"):
            workers.append(report_health())
        try:
            await asyncio.gather(*workers)
        finally:
            if gpu_work is not None:
                await gpu_work.close()
    asyncio.run(run_all())


if __name__ == "__main__":
    raise SystemExit(main())
