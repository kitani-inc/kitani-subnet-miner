import io

from kitani_miner import roster


def test_distinguishes_provisional_and_published_counts():
    model = dict(model="qwen", primary=3, filledPrimary=1, reserve=1, filledReserve=1)
    plan = dict(epoch=123, models=[model])
    state = dict(active=None, upcoming=None, preview=plan, preview_frozen=False)
    text = "\n".join(roster.describe(state))
    assert "Previous payout formula" in text and "Provisional preview" in text
    assert "2 primary and 0 reserve" in text
    state.update(upcoming=plan, preview_frozen=True)
    assert "\n".join(roster.describe(state)).count("qwen:") == 1


def test_unavailable_is_unknown(monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError()
    monkeypatch.setattr(roster, "urlopen", offline)
    output = io.StringIO()
    assert roster.report(stream=output) == 1
    assert "unavailable" in output.getvalue()
