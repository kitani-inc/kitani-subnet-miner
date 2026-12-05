import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
import websockets

from kitani_miner import main


def fresh_miner(url="ws://127.0.0.1:1", worker=None, tier="open", slots=2):
    wallet = SimpleNamespace(ss58_address="fixture", sign=lambda data: hashlib.sha256(data).digest())
    return main.Miner(wallet, url, "http://unused", {"model": slots}, tier=tier, gpu_work=worker)


def frame(sid, probe=False):
    return {"type": "serve", "id": sid, "body": {"model": "model"}, **({"capacity_probe": True} if probe else {})}


@pytest.mark.parametrize(("features", "tier", "expected"), [
    (["drain"], "open", False), (["serving_probe_v1", "gpu_work_v1"], "open", True),
    (["serving_probe_v1"], "private", False),
])
def test_serving_probe_hello_and_legacy_admission(features, tier, expected):
    async def run():
        hellos, errors = [], []

        async def gateway(ws):
            await ws.send(json.dumps({"type": "challenge", "nonce": "n", "open_tier": True, "features": features}))
            hello = json.loads(await ws.recv())
            hellos.append(hello)
            await ws.send(json.dumps({"type": "admit", "models": ["model"]}))
            await ws.send(json.dumps(frame("synthetic", True)))
            errors.append(json.loads(await ws.recv()))
            await ws.send(json.dumps(frame("paid")))
            errors.append(json.loads(await ws.recv()))
            await ws.send(json.dumps({"type": "deny", "reason": "test finished"}))

        async with websockets.serve(gateway, "127.0.0.1", 0) as srv:
            miner = fresh_miner(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}", tier=tier)

            async def serve(_, send, sid, body):
                await send({"type": "done", "id": sid})

            miner.serve = serve
            await asyncio.wait_for(miner.run_once(), 3)
        hello, = hellos
        assert hello.get("serving_probe_v1", False) is expected
        assert "gpu_work_v1" not in hello
        signed = main.hello_message("n", "fixture", hello["session_key"], miner.models, tier)
        if expected:
            signed += "|serving_probe_v1"
        assert hello["signature"] == hashlib.sha256(signed.encode()).hexdigest()
        assert errors == [
            {"type": "done", "id": "synthetic"} if expected else
            {"type": "error", "id": "synthetic", "message": "capacity_probe_unavailable"},
            {"type": "done", "id": "paid"},
        ]

    asyncio.run(run())


def test_customer_preempts_only_diagnostics_across_gateway_connections():
    async def run():
        peers = [fresh_miner(slots=1), fresh_miner(slots=2)]
        responses = [[], []]
        gates = {}

        async def serve(_, send, sid, body):
            await gates.setdefault(sid, asyncio.Event()).wait()
            await send({"type": "done", "id": sid})

        async def send0(f):
            responses[0].append(f)

        async def send1(f):
            responses[1].append(f)

        for miner in peers:
            miner.peers, miner.serve = peers, serve
        await peers[0].dispatch_serve(None, send0, frame("probe0", True), True)
        await peers[0].dispatch_serve(None, send0, frame("excess", True), True)
        await peers[1].dispatch_serve(None, send1, frame("probe1", True), True)
        await asyncio.sleep(0)
        probetasks = [p.tasks.copy() for p in peers]
        await peers[1].dispatch_serve(None, send1, frame("paid1"), True)
        await peers[0].dispatch_serve(None, send0, frame("paid0"), True)
        await peers[0].dispatch_serve(None, send0, frame("probe_during_paid", True), True)
        await asyncio.sleep(0)
        for tasks in probetasks:
            assert all(t.cancelled() for t in tasks.values())
        for sid in ["paid0", "paid1"]:
            gates[sid].set()
        await asyncio.gather(peers[0].tasks["paid0"], peers[1].tasks["paid1"])
        assert responses[1] == [{"type": "error", "id": "probe1", "message": "capacity_probe_preempted"},
                                {"type": "done", "id": "paid1"}]
        assert {tuple(f.values()) for f in responses[0]} == {
            ("error", "excess", "capacity_probe_busy"), ("error", "probe0", "capacity_probe_preempted"),
            ("error", "probe_during_paid", "capacity_probe_busy"), ("done", "paid0")}
        assert all(not m.tasks and not m.probes for m in peers)
        peers[1].drain_requested.set()
        await peers[0].dispatch_serve(None, send0, frame("draining", True), True)
        assert responses[0][-1]["message"] == "capacity_probe_busy"

    asyncio.run(run())


def test_slow_gpu_warmup_drains_then_negotiates_without_dropping_paid_stream():
    from kitani_miner import gpu_work

    async def run():
        worker = gpu_work.Worker((0,))
        warmed, serving, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
        worker.warmup = asyncio.create_task(warmed.wait())

        async def initially_slow():
            return worker.ready

        worker.ensure_ready = initially_slow
        hellos, seen = [], []

        async def gateway(ws):
            await ws.send(json.dumps({"type": "challenge", "nonce": "n", "open_tier": True,
                                      "features": ["drain", "gpu_work_v1", "serving_probe_v1"]}))
            hello = json.loads(await ws.recv())
            hellos.append(hello)
            await ws.send(json.dumps({"type": "admit", "models": ["model"]}))
            if len(hellos) == 1:
                await ws.send(json.dumps(frame("paid")))
                await serving.wait()
                worker.ready = True
                warmed.set()
                seen.append(json.loads(await ws.recv()))
                await ws.send(json.dumps({"type": "draining", "active": 1}))
                finish.set()
                seen.append(json.loads(await ws.recv()))
                await ws.send(json.dumps({"type": "draining", "active": 0}))
            else:
                await ws.send(json.dumps({"type": "deny", "reason": "test finished"}))

        async with websockets.serve(gateway, "127.0.0.1", 0) as srv:
            m = fresh_miner(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}", worker)

            async def serve(_, send, sid, body):
                serving.set()
                await finish.wait()
                await send({"type": "done", "id": sid})

            m.serve = serve
            assert await asyncio.wait_for(m.run_once(), 3) == {"type": "gpu_work_ready"}
            await asyncio.wait_for(m.run_once(), 3)
        assert seen == [{"type": "drain"}, {"type": "done", "id": "paid"}]
        assert "gpu_work_v1" not in hellos[0] and hellos[1]["gpu_work_devices"] == 1
        hello = hellos[1]
        signed = main.hello_message("n", "fixture", hello["session_key"], m.models, "open")
        assert hello["signature"] == hashlib.sha256((signed + "|gpu_work_v1|1|serving_probe_v1").encode()).hexdigest()

    asyncio.run(run())
