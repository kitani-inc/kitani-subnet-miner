"""Run synthetic checks locally, or opt in to paid Kitani tests after deployment."""
import argparse
import json
import os
import time

import httpx

MODEL = "openuncensored/deepseek-v4.1-flash-uncensored"
LOCAL = "http://127.0.0.1:8000"
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def check(client, case, prompt, stream, min_prompt=0):
    effort = "low" if case == "reasoning" else "none"
    body = dict(model=MODEL, messages=[{"role": "user", "content": prompt}],
                max_tokens=2048 if case == "reasoning" else 128, temperature=0, stream=stream)
    if client.base_url.host == "127.0.0.1":
        body.update(chat_template_kwargs={"thinking": effort != "none", "reasoning_effort": effort},
                    logprobs=True, top_logprobs=5)
    else:
        body.update(reasoning_effort=effort)
    if case == "tools":
        body.update(tools=[TOOL], tool_choice="auto")
    if stream:
        body.update(stream_options={"include_usage": True})
    start = time.monotonic()
    first = last = None
    text = reasoning = name = args = ""
    usage = {}
    logs = []
    done = False
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        for line in (r.iter_lines() if stream else [r.read()]):
            if stream:
                if not line.startswith("data:"):
                    continue
                line = line[5:].strip()
                if line == "[DONE]":
                    done = True
                    break
            event = json.loads(line)
            if "error" in event:
                raise ValueError("completion failed")
            usage = event.get("usage") or usage
            for c in event.get("choices", []):
                m = c.get("delta") or c.get("message") or {}
                logs.extend((c.get("logprobs") or {}).get("content") or [])
                if any(m.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
                    last = time.monotonic()
                    first = first or last
                text += m.get("content") or ""
                reasoning += m.get("reasoning") or m.get("reasoning_content") or ""
                for call in m.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    name += fn.get("name") or ""
                    args += fn.get("arguments") or ""
    if not first or (stream and not done) or not usage.get("completion_tokens"):
        raise ValueError("empty, interrupted or unmetered response")
    if case == "tools":
        if name != "lookup" or json.loads(args).get("city") != "Paris":
            raise ValueError("wrong tool call")
    elif not text.strip() or (case == "reasoning" and (not reasoning or "391" not in text)):
        raise ValueError("missing text or failed reasoning")
    if case == "chat" and client.base_url.host == "127.0.0.1" and not any(len(p["top_logprobs"]) >= 5 for p in logs):
        raise ValueError("no top-5 logprobs")
    if case == "long" and (usage["prompt_tokens"] < min_prompt or "violet-821" not in text):
        raise ValueError("long-context coverage or retrieval failed")
    print(json.dumps(dict(case=case, stream=stream, usage=usage,
                          seconds=round(time.monotonic()-start, 3),
                          ttft_ms=round(1000*(first-start)) if stream else None,
                          decode_tps=round((usage["completion_tokens"]-1)/(last-first), 2)
                          if stream and last > first else None)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paid-api", action="store_true")
    p.add_argument("--long-tokens", type=int, default=129000, help="target prompt size for the retrieval check")
    p.add_argument("--long-only", action="store_true", help="skip the chat, tools and reasoning checks")
    opts = p.parse_args()
    target = opts.long_tokens
    url = "https://api.kitani.ai" if opts.paid_api else LOCAL
    headers = {"Authorization": "Bearer " + os.environ["KITANI_API_KEY"]} if opts.paid_api else {}
    # A near-1M prefill takes tens of minutes, so the read timeout grows with the prompt.
    with httpx.Client(base_url=url, headers=headers, timeout=max(600, target/250), trust_env=False) as client:
        for case, prompt in [("chat", "Explain how a rainbow forms in two sentences."),
                             ("tools", "Call lookup once with city Paris."),
                             ("reasoning", "Compute 17 times 23 and check your answer.")]:
            for stream in (False, True):
                if not opts.long_only:
                    check(client, case, prompt, stream)
        # Measure with the same local engine, even during the public API run.
        with httpx.Client(base_url=LOCAL, timeout=600, trust_env=False) as tokenizer:
            n = target
            for _ in range(4):
                prompt = "The code is violet-821.\n" + " apple"*n + "\nReturn only the code at the beginning."
                r = tokenizer.post("/tokenize", json={"model": MODEL, "messages": [{"role":"user","content":prompt}]})
                r.raise_for_status()
                count = r.json()["count"]
                if target*0.99 <= count <= target*1.01:
                    break
                n = min(3*target, round(n*target/count))
            else:
                raise ValueError("could not size long prompt")
        check(client, "long", prompt, True, min_prompt=round(target*0.98))


if __name__ == "__main__":
    main()
