import hashlib
import json

from kitani_miner.main import hello_message, split_concurrency
from kitani_miner.tee import report_data


def test_split_concurrency():
    assert split_concurrency({"a": 8, "b": 3}, 2) == [{"a": 4, "b": 2}, {"a": 4, "b": 1}]
    assert split_concurrency({"a": 1}, 3) == [{"a": 1}, {"a": 1}, {"a": 1}]
    assert sum(d["a"] for d in split_concurrency({"a": 10}, 3)) == 10


def test_hello_message_matches_gateway_format():
    models = [{"id": "m/ü", "max_concurrency": 2}]
    digest = hashlib.sha256('[{"id":"m/ü","max_concurrency":2}]'.encode()).hexdigest()   # JSON.stringify output
    assert hello_message("n", "hk", "sk", models, "open") == f"kitani-subnet/v1/hello|n|hk|sk|{digest}|open"
    assert hello_message("n", "hk", "sk", models).endswith("|private")


def test_report_data_layout():
    rd = report_data("nonce", "key")
    assert len(rd) == 64 and rd[32:] == bytes(32)
    assert rd[:32] == hashlib.sha256(b"kitani-subnet/v1/attest|nonce|key").digest()


def test_tdx_quote_via_configfs_tsm(tmp_path, monkeypatch):
    # Simulate the kernel: writing inblob makes outblob available. Real configfs does this itself.
    import os
    from kitani_miner import tee
    real_mkdir = os.mkdir

    def fake_mkdir(path, *a):
        real_mkdir(path, *a)
        open(os.path.join(path, "provider"), "w").write("tdx_guest\n")
    monkeypatch.setattr(tee.os, "mkdir", fake_mkdir)
    real_rmdir = os.rmdir
    def configfs_rmdir(path):                               # configfs removes its generated files itself
        for name in os.listdir(path):
            os.unlink(os.path.join(path, name))
        real_rmdir(path)
    monkeypatch.setattr(tee.os, "rmdir", configfs_rmdir)
    real_open = open

    def fake_open(path, mode="r", *a, **k):
        f = real_open(path, mode, *a, **k)
        if path.endswith("inblob") and "w" in mode:
            orig = f.write
            def write(data):
                real_open(path.replace("inblob", "outblob"), "wb").write(b"QUOTE" + data)
                return orig(data)
            f.write = write
        return f
    monkeypatch.setattr("builtins.open", fake_open)
    data = report_data("n", "k")
    assert tee.tdx_quote(data, str(tmp_path)) == b"QUOTE" + data
    assert os.listdir(tmp_path) == []            # entry removed afterwards


def test_check_reports_missing_tee(tmp_path):
    from kitani_miner.check import checks
    results = {name: ok for name, ok, _ in checks("http://127.0.0.1:1", str(tmp_path / "nope"))}
    assert results["configfs-tsm present"] is False and results["TDX quote"] is False
    assert results["vLLM reachable"] is False


def test_upstream_model_alias_and_frames():
    import asyncio, json, httpx
    from kitani_miner.main import Miner
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text='data: {"model":"GLM-5.3-Flash-Uncensored-NVFP4","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')

    m = Miner(None, "wss://x", "http://up", {"z-ai/glm-5.3-flash-uncensored": 4}, tee=False, tier="open",
              upstream_models={"z-ai/glm-5.3-flash-uncensored": "GLM-5.3-Flash-Uncensored-NVFP4"})
    frames = []

    async def send(f):
        frames.append(f)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await m.serve(http, send, "s1", {"model": "z-ai/glm-5.3-flash-uncensored", "messages": []})
            await m.serve(http, send, "s2", {"model": "other/model", "messages": []})
    asyncio.run(go())
    assert seen["body"]["model"] == "other/model"   # unmapped ids pass through unchanged
    assert [f["type"] for f in frames if f["id"] == "s1"] == ["chunk", "done"]
    assert frames[0]["data"]["choices"][0]["delta"]["content"] == "hi"


def test_upstream_alias_is_sent_upstream():
    import asyncio, json, httpx
    from kitani_miner.main import Miner
    seen = []
    m = Miner(None, "wss://x", "http://up", {"qwen/qwen3.8-27b-uncensored": 4}, tee=False, tier="open",
              upstream_models={"qwen/qwen3.8-27b-uncensored": "Qwen3.8-27B-Uncensored-NVFP4"})

    def handler(request):
        seen.append(json.loads(request.content)["model"])
        return httpx.Response(200, text="data: [DONE]\n\n")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await m.serve(http, lambda f: asyncio.sleep(0), "s", {"model": "qwen/qwen3.8-27b-uncensored", "messages": []})
    asyncio.run(go())
    assert seen == ["Qwen3.8-27B-Uncensored-NVFP4"]


def test_gpu_class_is_normalised():
    from kitani_miner.main import gpu_class_of
    assert gpu_class_of("NVIDIA GeForce RTX 5090") == "rtx5090"
    assert gpu_class_of("NVIDIA B200") == "b200"


def test_release_version_and_update_notice(caplog):
    import asyncio
    import logging
    import pathlib
    import tomllib
    import websockets
    from kitani_miner.main import Miner, VERSION
    assert tomllib.loads((pathlib.Path(__file__).parents[1] / 'pyproject.toml').read_text())['project']['version'] == VERSION

    class Wallet:
        ss58_address = 'fixture'
        def sign(self, _):
            return bytes(64)

    async def run():
        async def gateway(ws):
            await ws.send(json.dumps(dict(type='challenge', nonce='test', open_tier=True,
                                          recommended_version='9.0.0', features=['drain'])))
            assert json.loads(await ws.recv())['version'] == VERSION
            await ws.send(json.dumps(dict(type='admit', models=['fixture'])))
            assert json.loads(await ws.recv()) == {'type': 'drain'}
            await ws.send(json.dumps(dict(type='draining', active=0)))

        async with websockets.serve(gateway, '127.0.0.1', 0) as server:
            port = server.sockets[0].getsockname()[1]
            miner = Miner(Wallet(), f'ws://127.0.0.1:{port}', 'http://localhost', {'fixture': 1}, tier='open')
            miner.drain_requested.set()
            await asyncio.wait_for(miner.run_once(), 5)
    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    assert 'Miner update available: 9.0.0' in caplog.text
    assert 'draining: 0 active' in caplog.text


def test_open_gpu_pilot_is_opt_in_and_single_use(monkeypatch):
    import asyncio
    import websockets
    from kitani_miner import main

    calls = []
    monkeypatch.setattr(main, 'open_gpu_evidence', lambda nonce: calls.append(nonce) or [{'fixture': True}])
    class Wallet:
        ss58_address = 'fixture'
        def sign(self, _): return bytes(64)

    connect = websockets.connect
    async def exercise(opt_in):
        async def gateway(ws):
            await ws.send(json.dumps(dict(type='challenge', nonce='fixture', open_tier=True)))
            hello = json.loads(await ws.recv())
            assert hello.get('open_gpu_pilot', False) == opt_in
            await ws.send(json.dumps(dict(type='admit', models=['m'])))
            for model in ('wrong', 'm', 'm'):
                await ws.send(json.dumps(dict(type='open_gpu_challenge', nonce='f'*64, model=model)))
            if opt_in:
                assert json.loads(await ws.recv()) == {'type':'open_gpu_evidence', 'evidence':[{'fixture':True}]}
        async with websockets.serve(gateway,'127.0.0.1',0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(main.websockets,'connect',lambda *_a,**kw:connect(f'ws://127.0.0.1:{port}',**kw))
            miner = main.Miner(Wallet(),'wss://gateway','http://localhost',{'m':1},tier='open',open_gpu_pilot=opt_in)
            await asyncio.wait_for(miner.run_once(),5)
    asyncio.run(exercise(False))
    assert not calls
    asyncio.run(exercise(True))
    assert calls == ['f'*64]

def test_full_linux_bootstrap_enables_updates_and_scopes_gpu_pilot(monkeypatch):
    import sys
    from kitani_miner import main, patches
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("KITANI_PATCH_STATUS", raising=False)
    monkeypatch.setenv("KITANI_MINER_PATCH_DIR", "/unused-in-test")
    from kitani_miner import roster
    calls = []
    monkeypatch.setattr(roster, "report", lambda models, stream: calls.append(models))
    launches = []
    monkeypatch.setattr(patches, "supervise", lambda args, version: launches.append(args))
    for extra, pilot in [([], True), (["--auto-update"], True), (["--no-gpu-evidence"], False),
                         (["--model", "other=1"], False), (["--gateway", "wss://example.org"], False)]:
        monkeypatch.setattr(sys, "argv", ["kitani-miner", "--tier", "open", "--model", "model=1", *extra])
        main.main()
        assert ("--open-gpu-pilot" in launches[-1]) == pilot
        assert "--auto-update" not in launches[-1]
    assert calls == [{"model"}, {"model"}, {"model"}, {"model", "other"}]

def test_managed_child_skips_supervisor(monkeypatch):
    import sys
    import types
    import pytest
    from kitani_miner import main, patches
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("KITANI_PATCH_STATUS", "/test/health.json")
    monkeypatch.setattr(sys, "argv", ["kitani-miner", "--tier", "open", "--model", "model=1"])
    monkeypatch.setattr(patches, "supervise", lambda *_: pytest.fail("nested supervisor"))
    class ReachedWallet(Exception):
        pass
    def wallet(**_):
        raise ReachedWallet
    monkeypatch.setitem(sys.modules, "bittensor_wallet", types.SimpleNamespace(Wallet=wallet))
    with pytest.raises(ReachedWallet):
        main.main()


def test_deepseek_context():
    import pytest
    from kitani_miner.main import deepseek_limit
    for n in (8192, 131072, 1048576):
        assert deepseek_limit({"data": [{"id": "target", "max_model_len": n}]}, "target") == n
    for n in (0, 1048577, None, True, "131072"):
        with pytest.raises(ValueError):
            deepseek_limit({"data": [{"id": "target", "max_model_len": n}]}, "target")
    with pytest.raises(ValueError):
        deepseek_limit({"data": [{"id": "wrong", "max_model_len": 131072}]}, "target")


def test_deepseek_manifest():
    from pathlib import Path
    from runpy import run_path
    FILES = run_path(str(Path(__file__).parents[1] / "scripts/deepseek1214.py"))["FILES"]
    assert len([f for f in FILES if f.endswith(".safetensors")]) == 48
    assert all(f.startswith("model-") and len(h) == 64 for f,h in FILES.items() if f.endswith(".safetensors"))
    assert {f for f in FILES if not f.endswith(".safetensors")} == {
        "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json"}


def test_deepseek_smoke_protocol():
    import httpx
    from pathlib import Path
    from runpy import run_path
    check = run_path(str(Path(__file__).parents[1] / "scripts/smoke1214.py"))["check"]

    def respond(req):
        body = json.loads(req.content)
        assert req.url.path == "/v1/chat/completions"
        assert "authorization" not in req.headers
        m = {"content": "391"}
        if body.get("tools"):
            m = {"tool_calls": [{"function": {"name": "lookup", "arguments": '{"city":"Paris"}'}}]}
        if body["chat_template_kwargs"]["thinking"]:
            m["reasoning"] = "test"
        c = {"delta" if body["stream"] else "message": m, "logprobs": {"content": [{"top_logprobs": [{}]*5}]}}
        data = {"choices": [c], "usage": {"completion_tokens": 5}}
        if body["stream"]:
            return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=data)

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://127.0.0.1:8000") as client:
        for case in ("chat", "tools", "reasoning"):
            for stream in (True, False):
                check(client, case, "test", stream)


def test_pilot_card_selection(tmp_path):
    import os
    import subprocess
    from pathlib import Path
    script = Path(__file__).parents[1] / "scripts/serve1214.sh"
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\ni=0\nwhile [ "$i" -lt "$NUM" ]; do echo "NVIDIA RTX PRO 6000 Blackwell, 97000"; i=$((i+1)); done\n')
    smi.chmod(0o755)
    # Supply a synthetic MemAvailable even on CI runners with little RAM.
    awk = tmp_path / "awk"
    awk.write_text("""#!/bin/sh
if [ "$2" = /proc/meminfo ]; then
  echo "MemAvailable: 400000000 kB" | /usr/bin/awk "$1"
else
  exec /usr/bin/awk "$@"
fi
""")
    awk.chmod(0o755)
    for n in [2,4,6,8]:
        env = dict(os.environ, PATH=str(tmp_path)+":"+os.environ["PATH"], NUM=str(n))
        r = subprocess.run(["bash", str(script), "--check-only"], env=env, capture_output=True, text=True)
        assert (r.returncode == 0) == (n in (4,8))
        if n in (4,8):
            assert ("-tp4.yaml" in r.stdout) == (n == 4)


def test_deepseek_runbook_devices():
    import subprocess
    from pathlib import Path

    doc = (Path(__file__).parents[1] / "DEEPSEEK1214.md").read_text()
    snippet = doc.split("```bash\n")[-1].split("```")[0]
    for count in (2, 4, 6, 8):
        uuids = [f"GPU-{i}" for i in range(count)]
        stubs = """
MODEL=deepseek
nvidia-smi() { printf '%s\\n' %s; }
kitani-miner-hardware() { echo "$@"; }
kitani-miner() { echo "$@"; }
""" % ("%s", " ".join(uuids))
        result = subprocess.run(["bash", "-c", stubs + snippet], capture_output=True, text=True)
        if count not in (4, 8):
            assert result.returncode != 0 and not result.stdout
            continue
        assert result.returncode == 0
        registration, miner = result.stdout.splitlines()
        assert registration.split(" --gpu ")[1:] == uuids
        devices = ",".join(map(str, range(count)))
        assert miner.endswith(f"--gpu-work-devices {devices} --model deepseek={count}")


def test_deepseek_device_count_signed_without_advertising_work_readiness():
    from types import SimpleNamespace
    from kitani_miner.main import DEEPSEEK_1214, declared_devices
    worker = SimpleNamespace(requested_devices=(0, 1, 2, 3), devices=())
    models = [{"id": DEEPSEEK_1214, "max_concurrency": 2}]
    features = ["ds1214_devices_v1"]
    count = declared_devices(worker, False, features, models)
    assert count == 4
    assert declared_devices(worker, False, [], models) is None
    assert declared_devices(None, False, features, models) is None
    assert declared_devices(worker, False, features, [{"id": "other"}]) is None
    signed = hello_message("n", "hk", "sk", models, "open", False, count, True)
    assert signed.endswith("|open|4|serving_probe_v1")
    assert "gpu_work_v1" not in signed


def test_400_frames_never_echo_values_paths_or_error_text():
    import asyncio, httpx
    from kitani_miner.main import Miner
    cases = [
        ({"error": {"param":"tools","message":"Invalid schema PRIVATE"}}, "invalid_schema", "tools"),
        ({"message":"This model's maximum context length is 30000. PRIVATE"}, "context_length","unknown"),
        ({"message":"Requested top_logprobs exceeds maximum PRIVATE"}, "logprobs_limit","top_logprobs"),
        ({"detail":[{"loc":["body","temperature","PRIVATE"],"msg":"must be between 0 and 2","input":"PRIVATE"}]}, "out_of_range","temperature"),
        ({"error":{"param":"PRIVATE","message":"PRIVATE"}},None,None),
        ({"error":{"param":["tools"],"message":"PRIVATE"}},None,None),
        ({"message":"Unsupported Qwen4 reasoning_effort PRIVATE"}, "unsupported","reasoning_effort"),
        ({"message":"PRIVATE"*3000,"param":"temperature"},None,None),
        ("not json PRIVATE",None,None),
    ]
    frames=[]
    async def send(f):
        frames.append(f)
    async def run():
        m=Miner(None,"wss://x","http://up",{"m":1},tee=False,tier="open")
        for data,reason,param in cases:
            def handler(request):
                return httpx.Response(400,json=data) if isinstance(data,dict) else httpx.Response(400,text=data)
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                await m.serve(http,send,"s1",{"model":"m","messages":[{"content":"PRIVATE"}]})
            expected={"type":"error","id":"s1","message":"upstream_400"}
            if reason:
                expected.update(reason=reason,parameter=param)
            assert frames[-1]==expected
    asyncio.run(run())
    assert "PRIVATE" not in json.dumps(frames)
