import json
from types import SimpleNamespace

from kitani_miner import main


def test_corelib_projects_nonce_bound_evidence_without_elevating(monkeypatch):
    monkeypatch.setattr(main.shutil, "which", lambda _: "/usr/bin/nvattest")
    nonce = "ab" * 32
    item = {"arch": "BLACKWELL", "nonce": nonce.upper(), "certificate": "cert", "evidence": "report"}
    result = {"result_code": 0, "evidences": [item]}
    def collect(cmd, **kwargs):
        assert cmd[0] == "nvattest" and f"--nonce={nonce}" in cmd
        assert kwargs["timeout"] == 20
        return SimpleNamespace(stdout=json.dumps(result))
    monkeypatch.setenv("KITANI_OPEN_GPU_SOURCE", "corelib")
    monkeypatch.setattr(main.subprocess, "run", collect)
    assert main.open_gpu_evidence(nonce) == [{"arch":"BLACKWELL", "certificate":"cert", "evidence":"report"}]
    result["evidences"].append(item)
    assert main.open_gpu_frame(nonce)["reason"] == "multiple_reports"
    result["evidences"].pop()
    item["nonce"] = "00" * 32
    assert main.open_gpu_frame(nonce)["reason"] == "invalid_report"


def test_unavailable_nvml_falls_back_only_when_collector_is_installed(monkeypatch):
    import pytest
    monkeypatch.delenv("KITANI_OPEN_GPU_SOURCE", raising=False)
    def unavailable(_nonce):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(main, "_open_nvml_evidence", unavailable)
    monkeypatch.setattr(main.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError):
        main.open_gpu_evidence("ab"*32)
    monkeypatch.setattr(main.shutil, "which", lambda _: "/usr/bin/nvattest")
    monkeypatch.setattr(main.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout='{"result_code":1}'))
    assert main.open_gpu_frame("ab"*32)["reason"] == "corelib_failed"


def test_diagnostic_classification_is_not_device_evidence(monkeypatch):
    monkeypatch.setenv("KITANI_OPEN_GPU_SOURCE", "corelib")
    monkeypatch.setattr(main.shutil, "which", lambda _: None)
    for arch, reason in [("Ampere", "corelib_unsupported_arch"), ("Blackwell", "corelib_missing")]:
        monkeypatch.setattr(main.subprocess, "run", lambda *a, **kw: SimpleNamespace(
            stdout=f"<product_architecture>{arch}</product_architecture>"))
        assert main.open_gpu_frame("ab"*32) == {"type":"open_gpu_evidence", "reason":reason, "evidence":[]}
