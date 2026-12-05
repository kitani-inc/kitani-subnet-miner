# Kitani subnet miner

Mine on the **Kitani Bittensor subnet (netuid 132)**. You run a model with vLLM, and `kitani-miner`
connects it to the Kitani gateway. The gateway sends you paid customer requests from
[api.kitani.ai](https://kitani.ai). You earn emissions for the paid traffic you serve, your uptime and
your verification work. The miner only dials out, so you never need an open port.

- Gateway: `wss://subnet.kitani.ai/v1/subnet/miner`
- Validators: [kitani-subnet-validator](https://github.com/kitani-inc/kitani-subnet-validator)
- Full protocol and gateway source: [kitani-subnet](https://github.com/kitani-inc/kitani-subnet)

## Why am I getting no requests?

Most customer traffic on the Kitani API requires zero data retention (ZDR). The gateway sends
those requests only to hotkeys Kitani has approved for ZDR. Without approval you are admitted and
counted for uptime, but you only receive the smaller share of traffic from customers who allow
open-tier serving, so you may see few or no requests.

To apply:

1. Run your miner until the log shows `admitted`.
2. Open the [ZDR application in the provider portal](https://provider.kitani.ai/#zdr), verify your hotkey, and fill in your operator details.
3. Sign the ZDR Operator Agreement and complete the identity check in the portal, then submit your application for review.

Once approved, your hotkey is eligible for ZDR requests for the models it serves.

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
pip install "kitani-miner @ git+https://github.com/kitani-inc/kitani-subnet-miner"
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

```bash
docker build -t kitani-miner .
docker run -d --restart=always --network host \
  -v ~/.bittensor:/home/miner/.bittensor:ro \
  kitani-miner --tier open --wallet miner --hotkey default \
  --upstream http://127.0.0.1:8000 --model z-ai/glm-5.3-flash-uncensored=16
```

## 5. How you are scored

Every epoch (about 72 minutes) the gateway computes your weight:

- **65%**: your share of the paid traffic served, in USD actually charged to customers.
- **30%**: uptime (regular liveness checks).
- **5%**: verification work (re-running other miners' requests as a spot-check verifier).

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

Admitted but few or no requests? Your hotkey is probably not approved for ZDR traffic yet; see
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

Install the bootstrap once in the Python environment used by your miner service:

```sh
python -m pip install --upgrade "kitani-miner @ git+https://github.com/kitani-inc/kitani-subnet-miner.git@v0.2.4"
kitani-miner --version
```

On open-tier Linux, v0.2.3 starts the signed updater automatically. Existing service arguments still work. Drain, then restart only the connector after installing. The supervisor needs OpenSSH's `ssh-keygen -Y verify`, HTTPS access to raw.githubusercontent.com, and a writable private state directory owned by the service user. For Docker, build the new image and persist the patch directory in a volume. Private-tier confidential images continue to use their measured image release process.

The supervisor checks approximately every 30 minutes. It accepts explicitly signed, compatible patches to the Python connector. Gateway admission verifies your upstream models before the supervisor commits a patch. All configured gateways must admit every configured model and support draining. The supervisor stages the patch while serving, drains the old connections, and restarts only the connector. It resumes the old client if draining takes over ten minutes. A candidate has five minutes to pass admission. On failure the supervisor allows up to two minutes for a rollback drain, returns to the previous version and skips the failed release on subsequent checks. Interrupted trials also revert on restart. The supervisor records patch messages in the miner service log.

Automatic services use a per-service directory under `~/.local/state/kitani-miner/services`. Services explicitly using the legacy `--auto-update` flag retain `~/.local/state/kitani-miner/patches`. Set `KITANI_MINER_PATCH_DIR` to a different persistent path for each independent miner service. The installed command's `--version` reports the bootstrap version. The active connector reports its own version to the gateway. If several miners share a Unix user, configure a distinct writable patch directory for each service before upgrading. Dependency changes, wallet changes, new collection of operator data, model weights, GPU software and private images require a separate manual upgrade.

### Publishing an eligible patch

Review the diff for compatibility and data collection, test the packaged connector against the gateway, and wait for release CI to pass. Assign a new patch version in main.py and pyproject.toml. Push the tested commit and immutable version tag first. From a trusted maintainer machine use `python tools/sign_patch.py --commit <full-commit> --key <private-key-path> --percent 5`, review the generated releases/patch.json and publish the generated manifests on main. Keep the signing key offline between releases and back it up securely. After checking canary admissions and rollback logs, rerun with 100 and publish the signed manifest. Use 0 to stop new installations. Previously attempted failed versions need a new patch number. Signing-key rotation requires a manual bootstrap release.

### Open-ZDR GPU diagnostics

A full v0.2.3 installation on open-tier Linux enables GPU diagnostics for a single configured model using the official Kitani gateway. After admission, a ZDR-approved miner can receive a fresh challenge. The connector sends NVIDIA evidence to the Kitani attestor for verification through NVIDIA NRAS. Install the GPU extra on compatible NVIDIA systems (`kitani-miner[gpu]` in the tagged install command). Missing SDKs, unsupported hardware, verification failures and timeouts leave the open session serving. Multiple configured models do not participate. Existing private-tier checks still apply.

An older supervisor receiving a connector-only update retains its previous GPU consent and feed. Install the full v0.2.4 package once to adopt the new defaults. Only compatible signed connector changes ship automatically; dependencies and supervisor changes require a package upgrade.

### Non-CC Blackwell evidence for the open GPU pilot

Participating open miners collect NVIDIA evidence locally. If the standard collector fails and NVIDIA's `nvattest` is already installed, the miner tries Corelib using the gateway's fresh nonce. Operators can select `KITANI_OPEN_GPU_SOURCE=corelib` or `nvml` explicitly. Corelib requires supported Blackwell hardware and device access in the rental environment. The miner never invokes sudo. An unsupported card, missing tool or denied device access reports unavailable and the miner continues serving. The private-tier attestation requirements remain separate.

v0.2.5 adds `kitani-miner --check-open-gpu` to test collection locally with a fresh nonce. It prints whether a report was collected and a diagnostic reason if unavailable. A successful collection still requires gateway verification. On a two-card RTX A6000 Ampere rental with CC off, neither card returned a report, and the local check reported `corelib_unsupported_arch`. A similarly named RTX PRO 6000 Blackwell is a different GPU. The gateway can log the miner-reported reason separately from its verified outcome.
