#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
image=vllm/vllm-openai:v0.34.0-x86_64@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
cards=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits |
  awk -F, '/RTX PRO 6000/ && $2+0 >= 90000 && $2+0 <= 99000 {n++} END {if (NR!=n || (n!=4 && n!=8)) exit 1; print n}') ||
  { echo "Need four or eight RTX PRO 6000 96 GB devices" >&2; exit 1; }
config=/configs/deepseek-v4.1-flash-1214-uncensored.yaml
if [[ $cards == 4 ]]; then
  config=/configs/deepseek-v4.1-flash-1214-uncensored-tp4.yaml
  awk '/^MemAvailable:/ {ok=$2 >= 268435456} END {exit !ok}' /proc/meminfo ||
    { echo "TP4 needs at least 256 GiB currently available for pinned tables and overhead" >&2; exit 1; }
fi
echo "TP$cards using $config"
if [[ ${1:-} == --check-only ]]; then exit 0; fi
python scripts/deepseek1214.py /srv/kitani/1214
docker run --rm --gpus all -v /srv/kitani/1214:/model:ro -e HF_HUB_OFFLINE=1 -e PILOT_GPUS="$cards" --entrypoint python "$image" -c '
import os, torch, vllm
from vllm import ModelRegistry
assert vllm.__version__.split("+")[0] == "0.34.0"
assert torch.version.cuda == "13.0", torch.version.cuda
assert "DeepseekV41ForCausalLM" in ModelRegistry.get_supported_archs()
assert torch.cuda.device_count()==int(os.environ["PILOT_GPUS"])
root = "/model"
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
msgs = [{"role":"user","content":"Hello"}]
def render(**opts):
    return t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **opts)
plain = render(reasoning_effort="none")
assert plain != render(reasoning_effort="low", thinking=True)
assert "lookup" in render(reasoning_effort="none", tools=[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}])'
exec docker run -d --name kitani-ds1214 --gpus all --shm-size=32g --ulimit memlock=-1:-1 \
  -p 127.0.0.1:8000:8000 -e HF_HUB_OFFLINE=1 \
  -v /srv/kitani/1214:/model:ro -v "$PWD/configs:/configs:ro" \
  "$image" --config "$config"
