#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
image=vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits |
  awk -F, '/RTX PRO 6000/ && $2+0 >= 90000 && $2+0 <= 99000 {n++} END {exit !(NR==8 && n==8)}' ||
  { echo "Need exactly eight RTX PRO 6000 96 GB devices" >&2; exit 1; }
python scripts/deepseek1214.py /srv/kitani/1214
docker run --rm --gpus all -v /srv/kitani/1214:/model:ro -e HF_HUB_OFFLINE=1 --entrypoint python "$image" -c '
import torch, vllm
from vllm import ModelRegistry
assert vllm.__version__.startswith("0.33.0")
assert "DeepseekV41ForCausalLM" in ModelRegistry.get_supported_archs()
assert torch.cuda.device_count()==8
root = "/model"
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
msgs = [{"role":"user","content":"Hello"}]
def render(**opts):
    return t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **opts)
plain = render(reasoning_effort="none")
assert plain != render(reasoning_effort="low", thinking=True)
assert "lookup" in render(reasoning_effort="none", tools=[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}])'
exec docker run -d --name kitani-ds1214 --gpus all --shm-size=32g \
  -p 127.0.0.1:8000:8000 -e HF_HUB_OFFLINE=1 \
  -v /srv/kitani/1214:/model:ro -v "$PWD/configs:/configs:ro" \
  "$image" --config /configs/deepseek-v4.1-flash-1214-uncensored.yaml
