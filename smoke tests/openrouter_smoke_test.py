"""
OpenRouter smoke test
---------------------
Checks three things before you build the agent:
  1. Your API key is valid and has credit / limits you expect.
  2. The model answers reliably (success rate + latency over several runs).
  3. Tool calling works end-to-end (model requests a tool -> you return a
     result -> model gives a final answer). Your agent loop depends on this.

Setup:
    pip install requests python-dotenv
    Create a file called .env next to this script containing one line:
        OPENROUTER_API_KEY=sk-or-...
    Add .env to your .gitignore so the key never reaches GitHub.

Run:
    python openrouter_smoke_test.py
    python openrouter_smoke_test.py --model openai/gpt-4o-mini --runs 10
"""

import argparse
import json
import os
import statistics
import sys
import time

import requests
from dotenv import load_dotenv

BASE_URL = "https://openrouter.ai/api/v1"
TIMEOUT_S = 60  # fail loudly instead of hanging (the problem you had with Gemini)


def make_headers(key: str) -> dict:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-Title": "King data-analysis agent (smoke test)",  # optional attribution
    }


def check_key(key: str) -> None:
    """GET /key returns usage, limit and free-tier status for this key."""
    r = requests.get(f"{BASE_URL}/key", headers=make_headers(key), timeout=15)
    print(f"\n[1] Key check: HTTP {r.status_code}")
    if not r.ok:
        print(r.text)
        sys.exit("Key check failed - fix the key before continuing.")
    print(json.dumps(r.json().get("data", r.json()), indent=2))


def chat(key: str, model: str, messages: list, tools: list | None = None):
    body = {"model": model, "messages": messages}
    if tools:
        body["tools"] = tools
    start = time.perf_counter()
    r = requests.post(
        f"{BASE_URL}/chat/completions",
        headers=make_headers(key),
        json=body,
        timeout=TIMEOUT_S,
    )
    elapsed = time.perf_counter() - start
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    # OpenRouter can report errors in the body, so check both status and body.
    if not r.ok or "error" in data or not data.get("choices"):
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return data, elapsed


def reliability_test(key: str, model: str, runs: int) -> bool:
    print(f"\n[2] Reliability: {runs} requests to {model}")
    latencies, failures = [], []
    for i in range(1, runs + 1):
        try:
            data, dt = chat(key, model, [{"role": "user", "content": "Reply with exactly: pong"}])
            reply = data["choices"][0]["message"]["content"]
            latencies.append(dt)
            print(f"  run {i:>2}: OK   {dt:5.2f}s  -> {reply!r}")
        except (requests.exceptions.RequestException, RuntimeError, ValueError) as e:
            failures.append(str(e))
            print(f"  run {i:>2}: FAIL {type(e).__name__}: {e}")
        time.sleep(1)  # be polite to rate limits

    success_rate = len(latencies) / runs
    print(f"\n  Success rate: {success_rate:.0%}")
    if latencies:
        print(f"  Latency: median {statistics.median(latencies):.2f}s, "
              f"max {max(latencies):.2f}s")
    return success_rate >= 0.9


def tool_calling_test(key: str, model: str) -> bool:
    """One full agent-loop round trip with a fake tool."""
    print(f"\n[3] Tool calling round trip with {model}")
    tools = [{
        "type": "function",
        "function": {
            "name": "count_rows",
            "description": "Return the number of rows in a database table.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string", "description": "Table name"}},
                "required": ["table"],
            },
        },
    }]
    messages = [
        {"role": "system", "content": "You are a data analyst. Use tools to answer."},
        {"role": "user", "content": "How many rows are in the sales table?"},
    ]

    try:
        data, _ = chat(key, model, messages, tools)
    except Exception as e:
        print(f"  FAIL on first call: {e}")
        return False

    msg = data["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if not calls:
        print("  FAIL: model answered without calling the tool:", msg.get("content"))
        return False

    call = calls[0]
    args = json.loads(call["function"]["arguments"])
    print(f"  Model requested: {call['function']['name']}({args})  id={call['id']}")

    # Your code would run the real tool here. We fake the result.
    messages.append(msg)  # the assistant turn containing tool_calls
    messages.append({
        "role": "tool",
        "tool_call_id": call["id"],  # Chat Completions name for the course's call_id
        "content": json.dumps({"table": args.get("table"), "rows": 1234}),
    })

    try:
        data, _ = chat(key, model, messages, tools)
    except Exception as e:
        print(f"  FAIL on follow-up call: {e}")
        return False

    final = data["choices"][0]["message"].get("content")
    print(f"  Final answer: {final!r}")
    ok = bool(final) and "1234" in final.replace(",", "")
    print("  PASS" if ok else "  FAIL: final answer did not use the tool result")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai/gpt-4o-mini")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    load_dotenv()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY not found. Put it in a .env file.")

    check_key(key)
    reliable = reliability_test(key, args.model, args.runs)
    tools_ok = tool_calling_test(key, args.model)

    print("\n=== Summary ===")
    print(f"  Reliable (>=90% success): {'YES' if reliable else 'NO'}")
    print(f"  Tool calling works:       {'YES' if tools_ok else 'NO'}")
    print("  Ready to build the agent." if reliable and tools_ok
          else "  Try another model before building.")


if __name__ == "__main__":
    main()
