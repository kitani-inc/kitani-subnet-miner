import asyncio
from types import SimpleNamespace
import httpx
import pytest
from kitani_miner.main import Miner, DEEPSEEK_1214


def test_context_per_model_reconnect_and_alias():
    miner = SimpleNamespace(upstream="http://local", upstream_models={"qwen": "alias"},
                            models=[{"id": m} for m in ("qwen", "glm", "other", "ambiguous")])
    async def refresh(data):
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=data))
        async with httpx.AsyncClient(transport=transport) as client:
            await Miner.refresh_context_limits(miner, client)
    asyncio.run(refresh({"data": [{"id": name, "max_model_len": n} for name, n in
                                  [("alias", 177408), ("glm", 9000), ("other", True),
                                   ("ambiguous", 123), ("ambiguous", 456)]]}))
    assert [m.get("max_model_len") for m in miner.models] == [177408, 9000, None, None]
    asyncio.run(refresh({"data": []}))
    assert all("max_model_len" not in m for m in miner.models)
    miner.models.append({"id": DEEPSEEK_1214})
    for bad in [{}, {"data": []}, {"data": [{"id": DEEPSEEK_1214, "max_model_len": 1048577}]}]:
        with pytest.raises(ValueError):
            asyncio.run(refresh(bad))
