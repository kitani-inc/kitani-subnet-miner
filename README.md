# Kitani subnet miner

Mine on the **Kitani Bittensor subnet (netuid 132)**. You run a model with vLLM, and `kitani-miner`
connects it to the Kitani gateway. The gateway sends you paid customer requests from
[api.kitani.ai](https://kitani.ai). The inference connection is outbound. Hardware verification uses a separate restricted SSH login.

**Before renting a GPU or registering a hotkey**, [check the live roster](https://subnet.kitani.ai/#roster). It shows the primary and reserve positions still unfilled for each model. Published assignments last 24 hours. A provisional count can change while miners qualify. Look up your public hotkey to see your assignment and progress toward the 100 funded requests required for selection.

From this checkout, run `python3 kitani_miner/roster.py` before installing anything. A full install of this revision adds `kitani-miner-roster` and shows the counts for your selected models automatically on startup against the official gateway. Existing miners can use the web page without restarting. Follow the [SSH hardware registration instructions](https://github.com/kitani-inc/kitani-subnet/blob/main/docs/HARDWARE.md) and [verify your coldkey and sign the operator agreement](https://provider.kitani.ai/#zdr) to qualify for capacity rewards.

- Gateway: `wss://subnet.kitani.ai/v1/subnet/miner`
- Validators: [kitani-subnet-validator](https://github.com/kitani-inc/kitani-subnet-validator)
- Full protocol and gateway source: [kitani-subnet](https://github.com/kitani-inc/kitani-subnet)

## Why am I getting no requests?

The gateway routes zero-data-retention (ZDR) requests to admitted miners with ZDR enabled for their hotkey. Kitani reviews your identity once per coldkey. You can use that verification for each of your registered SN132 hotkeys.

1. Open [Your miner in the provider portal](https://provider.kitani.ai/#account) and sign in with the coldkey that owns your miner.
2. If your coldkey needs verification, open the ZDR application, sign the operator agreement and submit the identity check for review.
3. Once approved, return to **Your miner**, accept the hotkey management terms if prompted, and turn on **ZDR** for each hotkey you want to use.

New hotkeys start with ZDR off. Previously enabled hotkeys with a confirmed registered owner keep their setting. You can turn a hotkey off at any time to stop new ZDR requests. Enabled hotkeys still need model admission and available capacity.

What the agreement requires, in short:

- No logging or storing of prompts or responses anywhere: keep vLLM request logging off
  (`enable-log-requests: false`) and run no proxy, tracing or observability tool that records
  content. Request metadata (timestamps, token counts, latency, errors) is fine.
- Never read, share or train on prompts or responses.
- Run only the published model, revision and config, on the host you declared.
- Report any incident within 24 hours.

A breach means removal from ZDR routing, zero weight, and the damages set out in the agreement.

## 1. What you need

| | Open tier (launch) | Private tier (later) |
|---|---|---|
| Hardware | Any NVIDIA GPU that runs the model (NVFP4 needs Blackwell, e.g. B200, RTX PRO 6000, RTX 5090) | Intel TDX host + H100/H200/B200 in confidential-computing mode |
| You run | Your own vLLM + `kitani-miner` | The released Kitani confidential-VM image ([tee-image/](tee-image/)) |
| Traffic | Requests from customers who allow non-TEE serving | All customers |
| Can you see prompts? | Yes; customers are told | No |

At launch the gateway accepts **open-tier miners only**.

You also need Python 3.12+, `btcli`, and some TAO to register a hotkey.

## 2. Register a hotkey

```bash
pip install bittensor-cli
btcli wallet new_coldkey --wallet.name miner
btcli wallet new_hotkey  --wallet.name miner --wallet.hotkey default
btcli subnet register --netuid 132 --wallet.name miner --wallet.hotkey default
```

Use **one hotkey per miner process**. To run several GPUs or models, create a hotkey for each one
(`--wallet.hotkey gpu2`, ...) and register each of them.

## 3. Serve a model with vLLM

Use exactly these weights, revisions and vLLM version. Anything else fails the model test at
admission and the spot checks afterwards.

| Model id (`--served-model-name`) | Hugging Face repo @ revision | Extra flags |
|---|---|---|
| `z-ai/glm-5.3-flash-uncensored` | `dealignai/GLM-5.3-Flash-UNCENSORED-NVFP4` @ `745aac2ff0f10acf961f396df3f9418598aa7327` | `--reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice` |
| `qwen/qwen3.8-27b-uncensored` | `orcarouter/Qwen3.8-27B-Uncensored-NVFP4` @ `8d4383a4105f9a53adae560fd34c3afca9fb84ac` | Use [`configs/qwen3.8-27b-uncensored.yaml`](configs/qwen3.8-27b-uncensored.yaml) (below) |
| `qwen/qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B-FP8` @ `7e689cc8aa1658cac9c3186dacd502852f312385` | Docker image `vllm/vllm-openai:qwen4` pinned by digest, with [`configs/qwen4-35b-a3b.yaml`](configs/qwen4-35b-a3b.yaml) (below) |
| `qwen/qwen4-35b-a3b-uncensored` | `kitaniai/Qwen4-35B-A3B-Uncensored-NVFP4` @ `1f035c5491ca519bee0a4d1df515883cd082c9bc` | Same vLLM Qwen4 image as Qwen4, with [`configs/qwen4-35b-a3b-uncensored.yaml`](configs/qwen4-35b-a3b-uncensored.yaml) (below) |
| `openuncensored/deepseek-v4.1-flash-uncensored` | `OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored` @ `fd9ada7b1790658c30f1b930e5bcff3ca2d0a409` | Open tier. [Launch terms and setup](DEEPSEEK1214.md). 4× or 8× RTX PRO 6000 96 GB, TP4 with host embeddings or TP8, 600 GB free disk. |
| `qwen/qwen4-35b-a3b-abliterated` | `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` @ `41c3a9479477acd87ee12abe0c6f113db1c97471` | Same vLLM Qwen4 image as Qwen4, with [`configs/qwen4-35b-a3b-abliterated.yaml`](configs/qwen4-35b-a3b-abliterated.yaml) (below) |

```bash
pip install vllm==0.27.1
vllm serve dealignai/GLM-5.3-Flash-UNCENSORED-NVFP4 \
  --revision 745aac2ff0f10acf961f396df3f9418598aa7327 \
  --served-model-name z-ai/glm-5.3-flash-uncensored \
  --host 127.0.0.1 --port 8000 --max-logprobs 20 --enable-prompt-tokens-details \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```

### Qwen4: use vLLM's Qwen4 image and the reference config

Qwen4 support is not in a vLLM release yet, so it runs from vLLM's `qwen4` image, pinned by digest so
every miner runs the same build (the tag moves). Download the weights, then:

```bash
docker run --gpus all --privileged --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v "$PWD/configs:/configs:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  --config /configs/qwen4-35b-a3b.yaml
```

Then run the miner with `--model qwen/qwen4-35b-a3b=<max concurrent requests>`. Notes:
- Tested target: Blackwell data-centre GPUs (B200/B300). On RTX PRO 6000 the NVFP4 KV cache may not
  start; report it on Discord rather than changing the config, because a different config fails the model test.
- Reasoning is off by default (`reasoning_effort: off`); customers turn it on per request.
- The first miner to pass the sanity checks becomes the reference for this model, so run the config unchanged.

### Qwen4 Uncensored: same vLLM image, its own config

Kitani's uncensored NVFP4 build runs on the same pinned vLLM Qwen4 image as Qwen4:

```bash
docker run -d --name qwen4u --gpus all --privileged --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v "$PWD/configs:/configs:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  --config /configs/qwen4-35b-a3b-uncensored.yaml
```

Then run the miner with `--model qwen/qwen4-35b-a3b-uncensored=<max concurrent requests>`. Needs a Blackwell
GPU for NVFP4 weights. If vLLM fails to load the checkpoint, post the log on Discord instead of editing the config.

### Qwen4 Abliterated: same image and settings as Qwen4

An abliterated (refusal-removed) FP8 fine-tune of `Qwen/Qwen4-35B-A3B-FP8`. It runs on the same pinned
vLLM Qwen4 image with the same settings as Qwen4; only the weights differ:

```bash
docker run -d --name qwen4a --gpus all --privileged --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v "$PWD/configs:/configs:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  --config /configs/qwen4-35b-a3b-abliterated.yaml
```

Then run the miner with `--model qwen/qwen4-35b-a3b-abliterated=<max concurrent requests>`. The weights are
60 GB of FP8, so plan for an 80 GB+ GPU, as for Qwen4.

### Qwen: use the reference config

Qwen must run with the exact config of the reference deployment, in
[`configs/qwen3.8-27b-uncensored.yaml`](configs/qwen3.8-27b-uncensored.yaml), and with
**transformers 5.15.0** (vLLM 0.27.1 allows newer, but 5.25+ loads the model through a different
processor and fails the model test):

```bash
pip install vllm==0.27.1 "transformers==5.15.0"
vllm serve --config configs/qwen3.8-27b-uncensored.yaml
```

Two settings in it matter most. Without them the model test fails even on the right weights:
- `default-chat-template-kwargs: {enable_thinking: false}`. Otherwise the model writes reasoning
  first and scores top1 = 0.
- `hf-overrides` (YaRN rope scaling). It changes every logit, so keep it even with a short context.

`max-model-len: -1` lets vLLM pick the longest context your GPU fits, so the same file works on
an RTX 5090 or a B200. `gpu-memory-utilization` and `max-num-seqs` can be tuned too; none of these
affect the test. You should not need `--limit-mm-per-prompt` with transformers 5.15.0.

Rules:
- Bind vLLM to `127.0.0.1`. Only the miner on the same machine should reach it.
- Keep the model's bundled chat template (no `--chat-template` override).
- `--max-logprobs` must be at least 5. The gateway asks for logprobs on every request, and a reply
  without them counts as cheating. Don't put a proxy in front that strips them.

Check it works:

```bash
curl -s http://127.0.0.1:8000/v1/models
```

## 4. Install and run the miner

```bash
python -m pip install "kitani-miner[gpu-work] @ git+https://github.com/kitani-inc/kitani-subnet-miner.git@558344fdb795e79a45c423cbb154136063177302"
kitani-miner-roster
kitani-miner --tier open --wallet miner --hotkey default \
  --upstream http://127.0.0.1:8000 \
  --model z-ai/glm-5.3-flash-uncensored=16
```

`--model <id>=<n>` sets how many requests at once you accept for that model. Set it to what your GPU
can really sustain: timeouts and errors send traffic to other miners.

Within a minute or so the log shows `admitted` with the model list. If it shows `deny`, see
[Troubleshooting](#7-troubleshooting).

Other options:

| Flag / env | Use |
|---|---|
| `--upstream-model <id>=<served name>` | Your server serves the model under another name |
| `--upstream-ca ca.pem` | Your model server uses HTTPS with a private CA |
| `KITANI_MINER_UPSTREAM_KEY=...` | Your model server needs an API key |
| `--gpu-class rtx5090` | GPU model reported to the gateway; detected from `nvidia-smi` by default |
| `--gateway wss://...` (repeatable) | Connect to several gateways; concurrency is split between them |

### Keep it running (systemd)

```ini
# /etc/systemd/system/kitani-miner.service
[Unit]
Description=Kitani subnet miner
After=network-online.target
Wants=network-online.target

[Service]
User=miner
ExecStart=/home/miner/.local/bin/kitani-miner --tier open --wallet miner --hotkey default --upstream http://127.0.0.1:8000 --model z-ai/glm-5.3-flash-uncensored=16
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now kitani-miner
journalctl -u kitani-miner -f
```

### Docker

Build from the same checkout used above on a CUDA 13.0-compatible NVIDIA host with the NVIDIA Container Toolkit installed. The open-tier image installs the GPU runtime with the connector. The example assigns host GPUs 0 and 1. Set this to the devices allocated to your service. Wallet files must be readable by the container user (UID 10003).

```bash
docker build -t kitani-miner:0.2.5 .
docker run -d --restart=always --network host --gpus '"device=0,1"' \
  -v ~/.bittensor:/home/miner/.bittensor:ro \
  -v kitani-miner-state:/home/miner/.local/state \
  kitani-miner:0.2.5 --tier open --wallet miner --hotkey default \
  --upstream http://127.0.0.1:8000 --model z-ai/glm-5.3-flash-uncensored=16
```

## 5. How you are scored

The gateway scores each epoch (about 72 minutes). The capacity budget is 75% and the funded usage budget is 25%. Eligible usage rewards are also capped at 70% of funded customer spend. In an active roster epoch, primary and reserve assignments can earn capacity rewards. Eligible miners outside the roster can earn usage rewards for funded overflow requests.

The gateway publishes daily assignments at least 24 hours ahead. The previous capacity formula stays in effect whenever the published roster lacks coverage across all five models. See the [selection and payout rules](https://github.com/kitani-inc/kitani-subnet/blob/main/docs/PAID-CAPACITY.md).

Usage is counted by the gateway with the model's own tokenizer. Whatever your server reports is ignored.

## 6. What gets you zeroed

Any of these zeroes you for the epoch, and the gateway stops sending you that model until you
reconnect and pass the model test again:

- Failing the model test (token-spread fingerprint) at admission or at a re-check.
- A spot check confirmed against Kitani's reference GPU or by two independent verifiers. Spot
  checks re-run real customer requests on other miners and compare the token distributions.
- Answering without the logprobs the gateway asked for.
- Returning wrong results when you are the verifier.
- Private tier: failing attestation.

Test requests look exactly like customer requests, so serve everything with the real model.

Batching shifts NVFP4 numerics a little, so a periodic re-check that fails while you are busy is
retried once with your model idle (the gateway pauses new traffic to it for up to two minutes).
Only a failure on an idle miner removes the model.

## 7. Troubleshooting

| `deny` reason | Meaning |
|---|---|
| `not_registered` | Hotkey not registered on netuid 132, or the registry has not synced yet (retry in a minute) |
| `bad_signature` | Wrong hotkey, or a modified client |
| `no_verified_models` | The model failed the model test (wrong weights, revision, quantisation or vLLM version) or isn't a launch model |
| `open_tier_disabled` | This gateway is not accepting open-tier miners |
| `missing_logprobs` | Your server returned text without logprobs |
| `spot_check_failed` | A spot check confirmed you were not running the real model |
| `replaced` | Another process connected with the same hotkey |
| `frame_too_large` | A message over 256 KB; check for a proxy rewriting the stream |
| `gateway_restarting` | Normal during upgrades; the miner reconnects automatically |

Admitted but few or no requests? Check your hotkey’s ZDR switch and model availability; see
[Why am I getting no requests?](#why-am-i-getting-no-requests).

## Tests

```bash
pip install -e '.[test]' && pytest -q
```

## Rolling upgrade to 0.2.0

Upgrade one miner at a time. Record the previous commit or container image digest first. The wallet, registration, vLLM service and model weights can be reused. Version 0.1.0 requires a quiet maintenance window for its first restart. **Only send SIGUSR1 to a running 0.2.0 or newer miner** on a gateway advertising drain support. On a systemd installation use `sudo systemctl kill --kill-whom=main --signal=SIGUSR1 kitani-miner`. Wait for a fresh “draining: 0 active” log from every configured gateway. Restart the miner to resume.

In the miner service user's Python environment:

```sh
python -m pip install --upgrade "kitani-miner @ git+https://github.com/kitani-inc/kitani-subnet-miner.git@v0.2.0"
kitani-miner --version
sudo systemctl restart kitani-miner
journalctl -u kitani-miner -f
```

Confirm that all your expected models are admitted again. Docker operators can build the miner image from the same release tag and recreate only the miner container, retaining its wallet mount and arguments. To roll back, reinstall the recorded commit or restore the previous image and restart. On connection, 0.2.0 compares the gateway's recommended version with its installed version and logs when an upgrade is available. Updates require operator installation.

## Automatic connector patches (open tier, Linux)

On open-tier Linux the signed updater polls automatically on installations of v0.2.3 and later. Earlier installations with an enabled updater can also receive compatible releases. Each service polls on its own schedule, drains in-flight traffic, tests admission on the new connector and rolls back a failed update.

| Installed updater | v0.2.5 delivery | Supported checks |
| --- | --- | --- |
| Existing signed single-file updater | Automatic connector patch through the existing feed | Synthetic inference comparisons with customer priority. The installed dependencies stay in place. |
| Full v0.2.5 installation | Signed connector bundles for subsequent compatible patches | Inference comparisons and the native GPU benchmark when the assigned CUDA devices and runtime are available. |

The gateway checks the capabilities negotiated by each connection. A miner may run v0.2.5 and serve inference normally while native CUDA work is unavailable. During observation, missing GPU results and older versions carry no emission penalty.

Install the full release to enable native CUDA work where supported. See the GPU work section below for runtime and container installation. After a manual installation, use the existing drain procedure before restarting the connector. Keep its persistent patch directory on a volume when running Docker.

The full v0.2.5 bootstrap fetches `releases/connector-bundle-v2.json`. It verifies the signed manifest and each file digest before staging the connector and GPU worker together. The allowlist contains `main.py`, `gpu_work.py` and `gpu_work.cu`. Wallet code, drivers, dependencies and the supervisor need a full installation to change. A failed candidate is rolled back if admission fails or a previously available GPU worker fails to become ready. All configured gateways must support draining. Older bootstraps keep their original single-file channels and rollback behavior.

By default patch state is stored under `~/.local/state/kitani-miner/services`. If you set `KITANI_MINER_PATCH_DIR`, give each service a separate persistent directory owned by its service user. The v2 bootstrap keeps its release slots and pointer in the `bundle-v2` subdirectory. The standalone `--version` command reports the installed bootstrap version. The gateway sees the active connector version.

### Publishing compatible updates

Tag and test an immutable full release. For the full v0.2.5+ bootstrap, run `python tools/sign_patch.py --bundle --commit <release-commit> --key <private-key-path> --percent 5` and publish the signed v2 manifest after review. Verify admissions before widening the rollout. For a legacy-compatible release, sign a commit that only changes the connector entry point and package version over the compatible runtime, using the same command without `--bundle`. The separate signing checks and feeds prevent new dependencies from being sent to an old installation.

### Open-ZDR GPU diagnostics

A full v0.2.3 installation on open-tier Linux enables GPU diagnostics for a single configured model using the official Kitani gateway. After admission, a ZDR-approved miner can receive a fresh challenge. The connector sends NVIDIA evidence to the Kitani attestor for verification through NVIDIA NRAS. Install the GPU extra on compatible NVIDIA systems (`kitani-miner[gpu]` in the tagged install command). Missing SDKs, unsupported hardware, verification failures and timeouts leave the open session serving. Multiple configured models do not participate. Existing private-tier checks still apply.

An older supervisor receiving a connector-only update retains its previous GPU consent and feed. Install the full v0.2.4 package once to adopt the new defaults. Only compatible signed connector changes ship automatically; dependencies and supervisor changes require a package upgrade.

### Non-CC Blackwell evidence for the open GPU pilot

Participating open miners collect NVIDIA evidence locally. If the standard collector fails and NVIDIA's `nvattest` is already installed, the miner tries Corelib using the gateway's fresh nonce. Operators can select `KITANI_OPEN_GPU_SOURCE=corelib` or `nvml` explicitly. Corelib requires supported Blackwell hardware and device access in the rental environment. The miner never invokes sudo. An unsupported card, missing tool or denied device access reports unavailable and the miner continues serving. The private-tier attestation requirements remain separate.

### GPU work trials in v0.2.5

A gateway advertising `gpu_work_v1` can measure how much fresh matrix work an open-tier miner completes in a common three-second window. The connector signs the number of CUDA devices it successfully warmed and proves sampled numerical results. GPU model, partitioning, contention and system load affect throughput. Distinct MIG partitions can share one physical GPU, and the protocol permits delegated computation. The diagnostic device count comes from the connector.

Install the full release with the `gpu-work` extra as shown in section 4, or run `python -m pip install '.[gpu-work]'` from the release checkout. The wheel contains the Python worker and CUDA kernel source. The worker compiles the packaged kernels locally with NVRTC. The connector environment needs Linux, Python 3.12 or newer, a compatible NVIDIA driver, CUDA-enabled PyTorch 2.12.0, NumPy 2.5.4 and CUDA 13.0 NVRTC. Installing the Linux PyTorch wheel with pip supplies the CUDA user-space runtime and compiler libraries. Mount the selected devices and host driver into the connector if the model server runs elsewhere. Validation used RTX A6000 (sm86), driver 580.126.09, CUDA 13.0, PyTorch 2.12.0+cu130 and Python 3.12.3. [PyTorch release builds](https://pytorch.org/get-started/previous-versions/)

The open-tier connector automatically discovers visible devices through the CUDA driver. The default selects a single visible bare-metal device, or the devices assigned by a container or `CUDA_VISIBLE_DEVICES`. On a bare-metal host exposing several GPUs, set the service's `CUDA_VISIBLE_DEVICES` to its assigned ordinals, GPU UUIDs or MIG identifiers. Set visibility at the scheduler or container boundary on shared hosts. To select a subset explicitly, add `--gpu-work-devices 0,1`. These indices are relative to the visible set, so a mask of `2,4` makes logical 0 and 1 refer to host ordinals 2 and 4. A missing runtime, empty device assignment, insufficient memory or failed warmup leaves ordinary serving available. A slow successful warmup on a drain-capable gateway finishes active streams before reconnecting to advertise the signed capability. GPU work uses TLS, with numeric loopback WebSockets supported for local tests. [NVIDIA container device assignment](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

Open-tier miners also negotiate `serving_probe_v1` when a gateway offers it. A marked synthetic request runs on the existing model upstream while customer slots are idle. A customer request on any gateway connection preempts these diagnostics. Compatible older bootstraps can receive this feature in a signed connector-only update using their existing dependencies. The numerical CUDA worker requires the full package and local runtime.

The worker starts only when the connector has no active inference requests on any of its gateway connections. The gateway chooses the same batch size for all miners in a wave. Two independent low-priority streams can use each selected GPU when there is sufficient device memory. The worker starts at most one trial per minute per process. A new customer job, drain, cancellation or disconnect stops scheduling probe work. A sub-batch already submitted to CUDA can finish. The worker sends only the contiguous prefix completed by the deadline and holds host-side openings for at most 22 seconds. Its retained-proof budget is at most 1.125 GiB and at most a quarter of detected available host memory. The guard reads Linux memory availability and the process’s cgroup v1 or v2 memory limits, including ancestors. Unreadable or low headroom disables the trial or ends it early. After the last kernel drains, the connector releases unused PyTorch allocator scratch for other processes.

To check the CUDA arithmetic and Merkle commitment locally, run the following on an assigned, idle GPU from this checkout with pytest installed. The test computes the full 2048 × 2048 output and compares a signed element and the full root with an independent CPU reference.

```sh
KITANI_GPU_WORK_TEST_DEVICE=0 python -m pytest -q tests/test_gpu_work.py -k exact_cuda
```
