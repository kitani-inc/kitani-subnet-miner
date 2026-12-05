import asyncio
import base64
import hashlib
import json
import os
import threading
from types import SimpleNamespace

import pytest
import websockets

from kitani_miner import gpu_work as work
from kitani_miner.main import Miner


def challenge(**extra):
    return {"type":"gpu_work_challenge", "v":1, "nonce":"19"*32, "dimension":work.DIMENSION,
            "batch":work.BATCH, "work_ms":work.WORK_MS, "max_products":work.MAX_PRODUCTS, **extra}


def test_gpu_work_is_bounded_and_requires_explicit_devices():
    assert work.devices_arg("2,0") == (2, 0)
    for value in ["", "*", "0,0", "0, 1", "01", "-1", "100"]:
        with pytest.raises(ValueError):
            work.devices_arg(value)
    assert work.permitted_gateway("wss://gateway.example")
    assert work.permitted_gateway("ws://127.0.0.1:8080")
    assert not work.permitted_gateway("ws://remote.example")
    for batch in [32,48,64]:
        assert work._valid_challenge(challenge(batch=batch))
    for key, value in [("work_ms", 400000), ("dimension", 8192), ("max_products", 40000),
                       ("batch",0), ("nonce","../"), ("v",True), ("type","other")]:
        assert not work._valid_challenge(challenge(**{key:value}))


def fake_product(_, index, *, batch=None, stop=None):
    n = work.DIMENSION
    raw = b"".join(bytes([r+index])*n*2 for r in range(n))
    tree = [bytes(32) for _ in range(2*n)]
    for r in range(n):
        tree[n+r] = hashlib.sha256(raw[r*n*2:(r+1)*n*2]).digest()
    for node in reversed(range(1,n)):
        tree[node] = hashlib.sha256(tree[2*node]+tree[2*node+1]).digest()
    return raw, b"".join(tree)


def fixture_worker(monkeypatch, product=fake_product):
    monkeypatch.setattr(work, "DIMENSION", 32)
    monkeypatch.setattr(work, "MAX_PRODUCTS", 3)
    monkeypatch.setattr(work, "_host_free", lambda: 4*1024**3)
    worker = work.Worker((0,))
    worker.backends = [SimpleNamespace(product=product)]
    worker.ready = True
    return worker


def test_trial_openings_and_one_use(monkeypatch):
    async def run():
        w = fixture_worker(monkeypatch)
        frame = challenge()
        result = await w.commit(frame)
        assert len(result["roots"]) == 3
        assert list(w.open_rows({"type":"gpu_work_open", "nonce":"other", "rows":[[0,1]]*3})) == []
        assert list(w.open_rows({"type":"gpu_work_open", "nonce":frame["nonce"], "rows":[[0,0]]*3})) == []
        w.interrupt("66"*32)
        openings = list(w.open_rows({"type":"gpu_work_open", "nonce":frame["nonce"], "rows":[[0,9]]*3}))
        assert len(openings) == 6
        for opened in openings:
            r = opened["row"]
            digest = hashlib.sha256(base64.b64decode(opened["data"])).digest()
            for sibling in opened["path"]:
                peer = bytes.fromhex(sibling)
                digest = hashlib.sha256(peer+digest if r % 2 else digest+peer).digest()
                r //= 2
            assert digest.hex() == result["roots"][opened["product"]]
        assert w.products == [] and w.nonce is None
        assert await w.commit(challenge(nonce="22"*32)) is None
    asyncio.run(run())


def test_cancel_linearizes_threads_and_releases_unopened_results(monkeypatch):
    async def run():
        started, release = threading.Event(), threading.Event()
        def product(nonce, index, *, batch=None, stop=None):
            started.set()
            assert release.wait(2)
            return fake_product(nonce, index)
        w = fixture_worker(monkeypatch, product)
        task = asyncio.create_task(w.commit(challenge()))
        assert await asyncio.to_thread(started.wait, 2)
        assert w.busy and await w.commit(challenge(nonce="22"*32)) is None
        w.interrupt("19"*32)
        release.set()
        assert await task is None
        for _ in range(100):
            if not w.busy:
                break
            await asyncio.sleep(0.002)
        assert not w.busy and not w.products
    asyncio.run(run())


def test_commits_on_deadline_while_late_gpu_kernel_drains(monkeypatch):
    async def run():
        late, release = threading.Event(), threading.Event()
        def product(nonce, index, **kwargs):
            if index == 1:
                late.set()
                assert release.wait(2)
            return fake_product(nonce, index)
        w = fixture_worker(monkeypatch, product)
        monkeypatch.setattr(work, "WORK_MS", 65)
        try:
            result = await asyncio.wait_for(w.commit(challenge()), 0.5)
            assert late.is_set() and w.busy and len(result["roots"]) == 1
            release.set()
            for _ in range(100):
                if not w.busy:
                    break
                await asyncio.sleep(0.002)
            assert not w.busy and len(w.products) == 1
        finally:
            release.set()
            w.interrupt()
    asyncio.run(run())


@pytest.mark.parametrize("features,opted", [(["gpu_work_v1"], True), ([], True), (["gpu_work_v1"], False)])
def test_negotiated_signed_work_count_and_live_websocket(monkeypatch, features, opted):
    async def run():
        w = fixture_worker(monkeypatch)
        signed = []
        wallet = SimpleNamespace(ss58_address="fixture", sign=lambda m:signed.append(m) or bytes(64))
        enabled = bool(opted and features)
        async def gateway(ws):
            await ws.send(json.dumps({"type":"challenge","nonce":"hello","open_tier":True,"features":features}))
            hello = json.loads(await ws.recv())
            assert hello.get("gpu_work_v1",False) == enabled
            assert hello.get("gpu_work_devices") == (1 if enabled else None)
            assert signed[0].endswith(b"|open|gpu_work_v1|1" if enabled else b"|open")
            await ws.send(json.dumps({"type":"admit","models":["model"]}))
            await ws.send(json.dumps(challenge()))
            if enabled:
                committed = json.loads(await ws.recv())
                assert committed["type"] == "gpu_work_commit"
                await ws.send(json.dumps({"type":"gpu_work_open","nonce":"19"*32,"rows":[[0,1]]*3}))
                frames = [json.loads(await ws.recv()) for _ in range(6)]
                assert [f["product"] for f in frames] == [0,0,1,1,2,2]
            await ws.send(json.dumps({"type":"ping"}))
            assert json.loads(await ws.recv()) == {"type":"pong"}
            await ws.send(json.dumps({"type":"deny","reason":"done"}))
        async with websockets.serve(gateway, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            m = Miner(wallet, f"ws://127.0.0.1:{port}", "http://unused", {"model":1},
                      tee=False,tier="open",gpu_work=w if opted else None)
            result = await asyncio.wait_for(m.run_once(), 4)
            assert result["reason"] == "done"
    asyncio.run(run())


def test_customer_dispatch_interrupts_trial_without_blocking_socket(monkeypatch):
    async def run():
        started, released = threading.Event(), threading.Event()
        def product(nonce, index, *, stop, **kwargs):
            started.set()
            assert stop.wait(2)
            released.set()
            return None
        worker = fixture_worker(monkeypatch, product)

        class ServingMiner(Miner):
            async def serve(self, http, send, sid, body):
                assert worker.stop.is_set()
                await send({"type":"done", "id":sid})
                self.tasks.pop(sid, None)

        async def gateway(ws):
            await ws.send(json.dumps({"type":"challenge","nonce":"test","open_tier":True,"features":["gpu_work_v1"]}))
            await ws.recv()
            await ws.send(json.dumps({"type":"admit","models":["model"]}))
            await ws.send(json.dumps(challenge()))
            assert await asyncio.to_thread(started.wait, 2)
            await ws.send(json.dumps({"type":"gpu_work_cancel","nonce":"ff"*32}))
            await ws.send(json.dumps({"type":"ping"}))
            assert json.loads(await ws.recv())["type"] == "pong"
            assert not released.is_set()
            await ws.send(json.dumps({"type":"serve","id":"job","body":{"model":"model"}}))
            while True:
                frame = json.loads(await ws.recv())
                if frame["type"] == "done":
                    break
                assert frame["type"] == "gpu_work_unavailable"
            assert await asyncio.to_thread(released.wait, 2)
            await ws.send(json.dumps({"type":"deny","reason":"done"}))

        async with websockets.serve(gateway, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            wallet = SimpleNamespace(ss58_address="fixture", sign=lambda m:bytes(64))
            m = ServingMiner(wallet, f"ws://127.0.0.1:{port}", "http://unused", {"model":1},
                             tee=False, tier="open", gpu_work=worker)
            assert (await asyncio.wait_for(m.run_once(),4))["reason"] == "done"
    asyncio.run(run())


@pytest.mark.skipif("KITANI_GPU_WORK_TEST_DEVICE" not in os.environ, reason="requires an operator-selected CUDA device")
def test_exact_cuda_and_merkle_vector():
    async def run():
        devices = work.devices_arg(os.environ["KITANI_GPU_WORK_TEST_DEVICE"])
        w = work.Worker(devices)
        assert await w.prepare()
        for device in devices:
            backend = next(b for b in w.backends if b.device == device)
            rows, tree = await asyncio.to_thread(backend.product, bytes(range(32)), 0, batch=32)
            start = (17*2048+23)*2
            assert int.from_bytes(rows[start:start+2], "little", signed=True) == 16222
            assert tree[32:64].hex() == "f471063e4b23582d0ebeef7d8fcf677752e62d4912a4e5289744bd3494050db4"
    asyncio.run(run())


@pytest.mark.parametrize("fs_type", ["cgroup", "cgroup2"])
def test_host_memory_budget_obeys_nested_container_limits(tmp_path, fs_type):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemAvailable: 4096 kB\n")
    mount = tmp_path / "groups"
    leaf = mount / "worker"
    leaf.mkdir(parents=True)
    if fs_type == "cgroup2":
        maximum, usage, options = "memory.max", "memory.current", "rw"
        member = "0::/tenant/worker"
    else:
        maximum, usage, options = "memory.limit_in_bytes", "memory.usage_in_bytes", "rw,memory"
        member = "5:memory:/tenant/worker"
    (proc / "self/cgroup").write_text(member + "\n")
    (proc / "self/mountinfo").write_text(f"32 21 0:14 /tenant {mount} rw - {fs_type} none {options}\n")
    (leaf / maximum).write_text("max" if fs_type == "cgroup2" else str(2**60))
    (leaf / usage).write_text("100")
    (mount / maximum).write_text("2048")
    (mount / usage).write_text("1000")
    assert work._host_free(proc) == 1048
    (mount / usage).unlink()
    assert work._host_free(proc) == 0


def test_later_device_initialization_failure_releases_earlier_cuda_modules(monkeypatch):
    import sys
    closed = []
    class Backend:
        def __init__(self, torch, i):
            if i:
                raise RuntimeError("selected device unsupported")
            self.device = i
        def close(self):
            closed.append(self.device)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda:True, mem_get_info=lambda i:(1024**3, 2*1024**3))))
    monkeypatch.setattr(work, "_host_free", lambda: 2*1024**3)
    monkeypatch.setattr(work, "_CudaDevice", Backend)
    w = work.Worker((0,1))
    assert not asyncio.run(w.prepare()) and not w.ready
    assert closed == [0,0]


def test_global_unified_root_uses_host_ram_but_delegated_or_hidden_root_declines(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self/ns").mkdir(parents=True)
    (proc / "meminfo").write_text("MemAvailable: 4096 kB\n")
    (proc / "self/cgroup").write_text("0::/\n")
    mount = tmp_path / "unified"
    mount.mkdir()
    (mount / "cgroup.controllers").write_text("cpu io memory pids\n")
    (proc / "self/mountinfo").write_text(f"32 21 0:14 / {mount} rw - cgroup2 none rw\n")
    namespace = proc / "self/ns/cgroup"
    namespace.symlink_to("cgroup:[4026531835]")
    assert work._host_free(proc) == 4096*1024
    namespace.unlink()
    namespace.symlink_to("cgroup:[4026532929]")
    assert work._host_free(proc) == 0
    namespace.unlink()
    assert work._host_free(proc) == 0


def test_device_discovery_obeys_visibility_without_pytorch(monkeypatch):
    import ctypes
    import sys

    calls = []
    class Driver:
        def cuInit(self, _):
            calls.append("init")
            return 0
        def cuDeviceGetCount(self, output):
            ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 2
            return 0
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(work.ct, "CDLL", lambda library: Driver() if library == "libcuda.so.1" else None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(work, "_in_gpu_container", lambda: False)
    assert work.discover_devices() == ()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-id1,GPU-id0")
    assert work.discover_devices() == (0, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert work.discover_devices() == ()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "none")
    assert work.discover_devices() == ()
    assert calls == ["init", "init"]
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES")
    monkeypatch.setattr(work, "_driver_device_count", lambda: 1)
    assert work.discover_devices() == (0,)
    monkeypatch.setattr(work, "_driver_device_count", lambda: 2)
    monkeypatch.setattr(work, "_in_gpu_container", lambda: True)
    assert work.discover_devices() == (0, 1)


def test_auto_warmup_skips_one_busy_device_and_missing_runtime(monkeypatch):
    import sys
    class Device:
        def __init__(self, torch, i): self.torch, self.device = torch, i
        def product(self, *_, **kwargs): pass
        def close(self): pass
    monkeypatch.setattr(work, "_CudaDevice", Device)
    monkeypatch.setattr(work, "_host_free", lambda: 2*1024**3)
    monkeypatch.setattr(work, "discover_devices", lambda: (0, 1))
    monkeypatch.setattr(work, "_cuda_mask_disabled", lambda env: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, mem_get_info=lambda i: ((1024**3 if i else 0), 1024**3), empty_cache=lambda: None)))
    async def check():
        w = work.release_worker(None)
        assert await asyncio.gather(w.ensure_ready(), w.ensure_ready()) == [True, True]
        assert w.devices == (1,)
        await w.close()
        monkeypatch.setitem(sys.modules, "torch", None)
        assert not await work.release_worker(None).ensure_ready()
    asyncio.run(check())
