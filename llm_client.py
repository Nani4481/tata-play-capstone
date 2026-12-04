import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MODEL_NAME = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, headers=None):
    """Send chat messages to mock_llm or a live endpoint with 429 retry and error handling."""
    live_mode = os.environ.get("LLM_MODE", "").lower() == "live"
    target_url = url or (LIVE_URL if live_mode else mock_llm.URL)

    if headers is not None:
        req_headers = dict(headers)
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "offline-mock-key") if live_mode else "offline-mock-key"
        req_headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    post_fn = requests.post if live_mode else mock_llm.post

    for attempt in range(4):
        resp = post_fn(target_url, headers=req_headers, json=payload, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                print("Note: response truncated because finish_reason is 'length'.")
            return choice["message"]["content"]
        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
        if resp.status_code == 429 and attempt < 3:
            time.sleep(BASE_DELAY * (2 ** attempt))
            continue
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")

    raise RuntimeError("HTTP 429: Exceeded maximum retries.")


def run_demos():
    """Run and print the four required mock_llm client demonstrations."""
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], headers={"Content-Type": "application/json"})
    except RuntimeError as exc:
        print("Demo 1a (401 no auth):", exc)

    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], url="https://openrouter.ai/api/v1/wrong")
    except RuntimeError as exc:
        print("Demo 1a (404 wrong URL):", exc)

    mock_llm.reset()
    truncated = call_llm([{"role": "user", "content": "Tell me about Tata Play."}], max_tokens=3)
    print("Demo 1b (max_tokens=3):", repr(truncated))

    mock_llm.reset()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print("Demo 1c (no memory):", no_mem)
    print("Demo 1c (with memory):", with_mem)

    mock_llm.reset()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    total_calls = mock_llm._state["calls"]
    print(f"Demo 1d (30 calls): total post calls = {total_calls}, recovered 429s = {total_calls - 30}")


if __name__ == "__main__":
    run_demos()