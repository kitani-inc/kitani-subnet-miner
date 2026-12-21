# DeepSeek V4.1 Flash 1214 Open tier

Use [OpenUncensored's MIT release](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/fd9ada7b1790658c30f1b930e5bcff3ca2d0a409). Retain the upstream license notices. This revision has a 48-shard FP8/MXFP4 checkpoint (~510 GB). The index omits edit.safetensors. Do not apply that edit separately.

### Before renting

Check [live launch status and online miners](https://subnet.kitani.ai/#deepseek). After hardware and model verification, eligible funded requests can earn traffic emissions. Provisional requests earn nothing. Capacity also requires a passing gateway load test and a paid roster position. The gateway needs a different operator on a different IP with the same GPU count to verify the test. A four-card host cannot verify an eight-card host.

The first independent pass starts one seven-day window for everyone. For Open rosters prepared during that week, the entry threshold drops from 100 to 50 qualifying paid requests. Capacity credits on those rosters vest after 24 outage-free hours instead of 72. There are up to 12 Open units across two primaries and one reserve. Each position is limited to four proven units. Other checks still apply. No seat, traffic volume or payout is guaranteed.

Rent one Linux x86-64 host with four or eight 96 GB RTX PRO 6000 Blackwell GPUs, fast peer links, at least 512 GiB host RAM (prefer 1 TiB), at least 600 GB free local NVMe for the checkpoint plus Docker storage, CUDA 13 compatible driver, NVIDIA Container Toolkit, Docker and Python 3.12. Check connectivity with nvidia-smi topo -m. TP4 requires CUDA UVA and pinned host RAM. The two Engram tables with scales total 202,758,032,400 bytes. About 307.5 GB of serialized weights remain before runtime allocations and KV cache. Verify actual memory and performance before accepting traffic. Use an isolated machine with no other workloads. No other models need an image change.

## Start on the host

From this checkout, as the miner operator with Docker access, using a fresh data directory:

```bash
sudo install -d -m 0750 -o "$USER" /srv/kitani
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[gpu-work]' huggingface_hub
bash scripts/serve1214.sh
docker logs -f kitani-ds1214
```

The script checks card count, runs `python scripts/deepseek1214.py /srv/kitani/1214` (also usable alone), verifies file hashes, checks the native model registry and starts vLLM v0.34.0 (x86-64, CUDA 13.0.2) by digest with TP4 or TP8 selected automatically. Only safetensors and the exact config, tokenizer, template and index are mounted read-only. The container runs offline. No Hub credentials or checkpoint Python files are needed. If a kernel, parser or model fails, stop the rollout and retain logs. Do not enable remote code.

Both TP4 and TP8 enable prefix caching and report cache hits in `usage.prompt_tokens_details.cached_tokens`. Existing miners must restart vLLM with the updated profile during a maintenance window to report hits. For a local check, send the same long synthetic prompt twice to the same worker and inspect the second response's usage. A cache miss is valid. Kitani excludes ZDR requests from cached-token billing.

Once ready, stop following the logs and run:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models | jq '.data[]|{id,max_model_len}'
docker logs kitani-ds1214 2>&1 | grep -Ei 'KV cache|maximum concurrency'
nvidia-smi --query-gpu=name,memory.free,memory.used --format=csv
python scripts/smoke1214.py
```

Record KV tokens, preemptions and per-device free memory at startup and during the long test. The script checks normal chat, parsed tools and reasoning in both modes, then a roughly 129k-token retrieval. Pass `--long-tokens N` to size the retrieval prompt, and `--long-only` to skip the short checks. TTFT and approximate decode speed use streamed deltas. The total-token cap is 1048576, the model's native YaRN limit. Raising or lowering it requires updating the miner limit, the hub guard, the API catalog and their tests together. Vision remains unverified.

1M check on 4x RTX PRO 6000 (TP4, fp8 KV, `max-num-batched-tokens: 4096`), 2026-12-19. vLLM reported 2,196,413 KV tokens, a maximum concurrency of 2.09x at 1M, and no preemptions. All four retrievals passed:

| Prompt tokens | Cached | TTFT |
|---|---|---|
| 256,020 | 0 | 18.0 s |
| 512,020 | 256,000 | 19.1 s |
| 1,030,020 | 512,000 | 45.7 s |
| 1,030,020 | 0 (cold) | 78.5 s |

```bash
python scripts/smoke1214.py --long-only --long-tokens 1030000
```

These were single-request runs and do not measure concurrent load.

## Join SN132 after gateway calibration

Use an existing registered hotkey on Finney. If you need to register it, run `btcli subnet register --netuid 132 --wallet.name "$WALLET" --wallet.hotkey "$HOTKEY"` on your wallet machine and review the fee. Only the named hotkey belongs on the GPU machine. The gateway checks registered hardware automatically. Wait for SSH verification and check the hardware result on the status page. Never share wallet secrets.

```bash
export WALLET=kitani-miner HOTKEY=deepseek
export MODEL=openuncensored/deepseek-v4.1-flash-uncensored
read -rp 'Public SSH host IP: ' HOST
id kitani-check || sudo useradd --create-home --groups video kitani-check
sudo install -d -m 0700 -o kitani-check -g kitani-check /home/kitani-check/.ssh
kitani-miner-hardware info
```

Review the checker hash and sources. Install only the exact restricted authorized_keys line printed by info for kitani-check, with file mode 0600 and ownership kitani-check. Permit SSH only from approved checker sources for that login. Leave port 8000 private. With the default SSH port and all four or eight cards assigned:

```bash
uuids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader) || exit 1
gpu_args=()
while read -r uuid; do
  [[ -n $uuid ]] || continue
  gpu_args+=(--gpu "$uuid")
done <<< "$uuids"
N=$(( ${#gpu_args[@]} / 2 ))
[[ $N == 4 || $N == 8 ]] || { echo "Expected 4 or 8 GPUs, found $N" >&2; exit 1; }
kitani-miner-hardware register --wallet "$WALLET" --hotkey "$HOTKEY" --host "$HOST" --port 22 --user kitani-check --inference-port 8000 "${gpu_args[@]}" || exit 1
kitani-miner --tier open --wallet "$WALLET" --hotkey "$HOTKEY" --upstream http://127.0.0.1:8000 --gpu-work-devices "$(seq 0 $((N-1)) | paste -sd, -)" --model "$MODEL=$N"
```

If SSH passes but the signed device count is missing, update the miner package from this checkout and restart only the connector with the explicit device indices above. A CUDA work warmup failure no longer suppresses the signed assignment.

Verify admission, a passing SSH result and the load-test verdict. Start with one stream per GPU. Witnesses must use the same card count. A lone operator cannot witness itself. See the gateway mining guide. After publication run `python scripts/smoke1214.py --paid-api` from the same host with KITANI_API_KEY supplied via your secret store. This makes seven billable requests to https://api.kitani.ai/v1/chat/completions and uses only the local tokenizer for sizing.
