"""Read the public SN132 capacity roster before choosing a model or registering."""
import argparse
import json
import sys
from urllib.error import URLError
from urllib.request import urlopen

PAGE = "https://subnet.kitani.ai/#roster"
API = "https://subnet.kitani.ai/v1/subnet/leaderboard?view=capacity"


def describe(data, models=()):
    active = data["active"]
    preview = data["preview"]
    if not (preview or active or data["upcoming"]):
        raise ValueError("No roster snapshot available")
    lines = ["Paid roster active." if active else "Previous payout formula still applies."]
    plans = [
        ("Current assignment", active),
        ("Published next assignment", data["upcoming"]),
        ("Published assignment" if data["preview_frozen"] else "Provisional preview", preview),
    ]
    seen = set()
    for label, plan in plans:
        if not plan or plan["epoch"] in seen:
            continue
        seen.add(plan["epoch"])
        lines.append(f"{label} (epoch {plan['epoch']})")
        for row in plan["models"]:
            if models and row["model"] not in models:
                continue
            lines.append(f"  {row['model']}: {row['primary'] - row['filledPrimary']} primary and "
                         f"{row['reserve'] - row['filledReserve']} reserve positions unfilled")
    lines.append(f"Unfilled counts do not reserve a place. Check your hotkey and term dates: {PAGE}")
    return lines


def report(models=(), stream=None):
    stream = stream or sys.stdout
    try:
        with urlopen(API, timeout=3) as response:
            lines = describe(json.load(response), models)
    except (OSError, URLError, ValueError, TypeError, KeyError) as error:
        print(f"SN132 roster unavailable ({type(error).__name__}). Check {PAGE}", file=stream)
        return 1
    print("\n".join(lines), file=stream, flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="show only this exact subnet model ID (repeatable)")
    return report(parser.parse_args().model)


if __name__ == "__main__":
    sys.exit(main())
