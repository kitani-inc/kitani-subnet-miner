import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from kitani_miner import patches


def manifest(source=b"# fixture"):
    return dict(version="0.2.6", schema=2, connector_abi=2, rollout_percent=5, commit="a"*40,
                files={name:hashlib.sha256(source).hexdigest() for name in patches.BUNDLE_FILES})


def test_signed_manifest_and_tampering(tmp_path):
    key = tmp_path / "fixture"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key), "-N", ""], check=True)
    signers = tmp_path / "allowed"
    signers.write_text("miner-patches " + key.with_suffix(".pub").read_text())
    msg = json.dumps(manifest()).encode()
    sig = subprocess.check_output(["ssh-keygen", "-Y", "sign", "-f", str(key),
                                   "-n", patches.BUNDLE_NAMESPACE], input=msg)
    def envelope(data):
        return json.dumps(dict(message=base64.b64encode(data).decode(), signature=base64.b64encode(sig).decode()))
    assert patches.verify_manifest(envelope(msg), signers) == manifest()
    with pytest.raises(subprocess.CalledProcessError):
        patches.verify_manifest(envelope(msg + b" "), signers)
    with pytest.raises(subprocess.CalledProcessError):
        patches.verify_manifest(envelope(msg))
    with pytest.raises(subprocess.CalledProcessError):
        patches.verify_manifest(envelope(msg), signers, "kitani-miner-patch-v1")


def test_rollout_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "fetch", lambda *_: b"# fixture")
    m = manifest()
    for newer in ["0.3.0", "0.2.5", "0.2.0"]:
        assert patches.stage(tmp_path, dict(m, version=newer), "0.2.5", 0) is None
    assert patches.stage(tmp_path, m, "0.2.5", 5) is None
    with pytest.raises(ValueError, match="digest"):
        patches.stage(tmp_path, dict(m, files={**m["files"], "gpu_work.cu":"0"*64}), "0.2.5", 4)
    assert not list(tmp_path.iterdir())
    for bad in [{"../extra": "0"*64, **m["files"]}, {"main.py": "0"*64}]:
        with pytest.raises(ValueError, match="invalid patch files"):
            patches.stage(tmp_path, dict(m, files=bad), "0.2.5", 4)
    assert patches.stage(tmp_path, m, "0.2.5", 4) == "0.2.6"
    assert patches.stage(tmp_path, m, "0.2.5", 4) == "0.2.6"
    assert {p.name:p.read_bytes() for p in (tmp_path / "0.2.6").iterdir()} == {name:b"# fixture" for name in patches.BUNDLE_FILES}
    (tmp_path / "0.2.6/gpu_work.cu").write_text("different")
    with pytest.raises(ValueError, match="differs"):
        patches.stage(tmp_path, m, "0.2.5", 4)
    (tmp_path / "attempted-0.2.6").touch()
    assert patches.stage(tmp_path, m, "0.2.5", 4) is None


@pytest.mark.parametrize(("admitted", "had_gpu", "still_gpu"), [(True,False,False), (True,True,True), (False,False,False), (True,True,False)])
def test_supervisor_commits_or_restores(tmp_path, monkeypatch, admitted, had_gpu, still_gpu):
    monkeypatch.setenv("KITANI_MINER_PATCH_DIR", str(tmp_path))
    monkeypatch.setattr(patches.random, "uniform", lambda *_: 0)
    monkeypatch.setattr(patches.signal, "signal", lambda *_: None)
    clock = [0]
    monkeypatch.setattr(patches.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(patches.time, "sleep", lambda _: clock.__setitem__(0, clock[0]+1))
    monkeypatch.setattr(patches, "fetch", lambda *_: b"# fixture")
    monkeypatch.setattr(patches, "verify_manifest", lambda _: dict(manifest(), rollout_percent=100))
    launched = []
    class Child:
        stopped = False
        drained = False
        def poll(self):
            return 0 if self.stopped or clock[0] > 450 else None
        def wait(self, **_):
            return 0
        def terminate(self):
            self.stopped = True
        def send_signal(self, sig):
            self.drained = True
    def launch(_root, _status, target, *_):
        child = Child()
        launched.append((target, child))
        return child
    monkeypatch.setattr(patches, "launch", launch)
    def health(_path, target, field):
        if field == "drained": return launched[-1][1].drained
        if field == "gpu_work_capable": return had_gpu if target == "0.2.5" else still_gpu
        return target == "0.2.5" or admitted
    monkeypatch.setattr(patches, "health", health)
    assert patches.supervise([], "0.2.5") == 0
    assert launched[0][1].drained
    state = tmp_path / "bundle-v2"
    if admitted and (not had_gpu or still_gpu):
        assert (state / "current").read_text() == "0.2.6"
        assert len(launched) == 2
    else:
        assert [v for v, _ in launched] == ["0.2.5", "0.2.6", "0.2.5"]
        assert not (state / "current").exists()
    assert (state / "attempted-0.2.6").exists()


def test_release_channel_signature():
    channel = Path(__file__).parents[1] / "releases/patch.json"
    if channel.exists():
        assert patches.verify_manifest(channel.read_bytes(), namespace="kitani-miner-patch-v1")["schema"] == 1


def test_managed_session_parks_until_resume(monkeypatch, tmp_path):
    import asyncio
    import websockets
    from kitani_miner.main import Miner

    class Wallet:
        ss58_address = "fixture"
        def sign(self, _):
            return bytes(64)

    async def exercise():
        seen = asyncio.Event()
        reconnected = asyncio.Event()
        let_finish = asyncio.Event()
        count = 0
        async def gateway(ws):
            nonlocal count
            count += 1
            await ws.send(json.dumps(dict(type="challenge", nonce="fixture", open_tier=True, features=["drain"])))
            await ws.recv()
            await ws.send(json.dumps(dict(type="admit", models=["a"] if count == 1 else ["a", "b"])))
            if count == 1:
                await ws.send(json.dumps(dict(type="ping")))
                assert json.loads(await ws.recv())["type"] == "pong"
                seen.set()
                assert json.loads(await ws.recv())["type"] == "drain"
                await ws.send(json.dumps(dict(type="draining", active=1)))
                await let_finish.wait()
                await ws.send(json.dumps(dict(type="draining", active=0)))
                await ws.wait_closed()
            else:
                await ws.send(json.dumps(dict(type="ping")))
                await ws.recv()
                reconnected.set()
                await ws.wait_closed()

        async with websockets.serve(gateway, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            miner = Miner(Wallet(), f"ws://127.0.0.1:{port}", "http://localhost", {"a":1,"b":1}, tier="open")
            task = asyncio.create_task(miner.run_forever())
            try:
                await seen.wait()
                assert not miner.patch_ready
                miner.drain_requested.set()
                assert not miner.patch_drained
                let_finish.set()
                while not miner.patch_drained:
                    await asyncio.sleep(0.01)
                assert count == 1
                miner.drain_requested.clear()
                miner.resume.set()
                await reconnected.wait()
                assert miner.patch_ready
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    monkeypatch.setenv("KITANI_PATCH_STATUS", str(tmp_path / "health"))
    asyncio.run(asyncio.wait_for(exercise(), timeout=8))


def test_compatible_patch_across_minor(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "fetch", lambda *_: b"# fixture")
    candidate = dict(manifest(), version="0.3.1")
    assert patches.stage(tmp_path, dict(candidate, connector_abi=1), "0.2.5", 0) is None
    assert patches.stage(tmp_path, candidate, "0.2.5", 0) == "0.3.1"
    assert patches.stage(tmp_path, dict(candidate,version="0.3.0"), "0.2.2", 0) is None
