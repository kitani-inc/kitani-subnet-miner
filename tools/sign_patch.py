"""Sign a reviewed connector-only patch from a tested commit. Run at the repo root."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib

def git(*args):
    return subprocess.check_output(["git", *args])

def project(ref):
    return tomllib.loads(git("show", ref + ":pyproject.toml").decode())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", required=True, type=Path)
    p.add_argument("--commit", required=True)
    p.add_argument("--percent", required=True, type=int, choices=range(101), metavar="0..100")
    p.add_argument("--bundle", action="store_true", help="publish to the v0.2.5+ multi-file channel")
    args = p.parse_args()
    commit = git("rev-parse", "--verify", args.commit + "^{commit}").decode().strip()
    config = project(commit)
    target = config["project"].pop("version")
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,3})\.(?:0|[1-9][0-9]{0,3})\.[1-9][0-9]{0,3}", target):
        p.error("target must be a patch release, such as 0.3.1")
    baseline_tag = "v0.2.5" if args.bundle else "v0.2.2"
    baseline = project(baseline_tag)
    baseline["project"].pop("version")
    changed = set(git("diff", "--name-only", baseline_tag, commit, "--", "kitani_miner").decode().splitlines())
    files = ("main.py", "gpu_work.py", "gpu_work.cu") if args.bundle else ("main.py",)
    if config != baseline or changed - {"kitani_miner/" + name for name in files}:
        p.error("dependency, supervisor or helper changes require a manual release")
    source = git("show", commit + ":kitani_miner/main.py")
    versions = [node.value.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                and any(isinstance(v, ast.Name) and v.id == "VERSION" for v in node.targets)
                and isinstance(node.value, ast.Constant)]
    if versions != [target]:
        p.error("source and package version differ")
    manifest = dict(version=target, commit=commit, rollout_percent=args.percent)
    if args.bundle:
        digests = {name: hashlib.sha256(git("show", f"{commit}:kitani_miner/{name}")).hexdigest() for name in files}
        manifest.update(schema=2, connector_abi=2, files=digests)
    else:
        manifest.update(schema=1, connector_abi=1, sha256=hashlib.sha256(source).hexdigest())
    message = json.dumps(manifest).encode()
    namespace = "kitani-miner-bundle-v2" if args.bundle else "kitani-miner-patch-v1"
    signature = subprocess.check_output(["ssh-keygen", "-Y", "sign", "-f", str(args.key),
                                         "-n", namespace], input=message)
    envelope = {k: base64.b64encode(v).decode() for k, v in [("message", message), ("signature", signature)]}
    contents = json.dumps(envelope, indent=2) + "\n"
    if args.bundle:
        Path("releases/connector-bundle-v2.json").write_text(contents)
    else:
        Path("releases/compatible-patch.json").write_text(contents)
        if target.startswith("0.2."):
            Path("releases/patch.json").write_text(contents)

if __name__ == "__main__":
    main()
