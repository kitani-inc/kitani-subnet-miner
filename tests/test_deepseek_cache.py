from pathlib import Path


def test_deepseek_reports_prefix_cache_usage_on_both_profiles():
    configs = Path(__file__).resolve().parents[1] / "configs"
    for suffix in ("", "-tp4"):
        profile = configs / f"deepseek-v4.1-flash-1214-uncensored{suffix}.yaml"
        lines = profile.read_text().splitlines()
        for option in ("enable-prefix-caching", "enable-prompt-tokens-details"):
            assert [s for s in lines if s.startswith(option + ":")] == [option + ": true"]
