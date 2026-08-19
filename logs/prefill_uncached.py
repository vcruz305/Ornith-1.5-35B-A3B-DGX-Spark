#!/usr/bin/env python3
"""Uncached prefill probe: unique nonce per run so prefix cache can't help."""
import argparse, json, time, urllib.request, uuid

def chat(base, model, prompt, maxtok, key):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0, "stream": False}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    return time.time() - t0, d.get("usage", {})

p = argparse.ArgumentParser()
p.add_argument("--base-url", required=True)
p.add_argument("--model", required=True)
p.add_argument("--api-key", default="EMPTY")
a = p.parse_args()

for target in (4000, 16000):
    nonce = uuid.uuid4().hex
    # unique filler so no prefix is shared with any earlier request
    filler = " ".join(f"{nonce[:6]}{i}" for i in range(target))
    prompt = f"Unique session {nonce}. Reference data: {filler}\nReply with exactly: OK"
    dt, u = chat(a.base_url, a.model, prompt, 8, a.api_key)
    pt = u.get("prompt_tokens", 0)
    ct = u.get("completion_tokens", 0)
    print(f"UNCACHED target~{target} wall={dt:.2f}s prompt_tok={pt} completion_tok={ct} "
          f"prefill_tps={pt/dt:.1f}" if dt else "err")
