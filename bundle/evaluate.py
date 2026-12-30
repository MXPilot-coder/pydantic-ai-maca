"""Evaluate the Transformers/MACA chat service across its public HTTP contract."""

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TIMEOUT_SECONDS = 60
PROMPTS = (
    ("arithmetic", "What is 3 + 4? Answer with only the number.", 8),
    ("english", "Write one short sentence about a lighthouse.", 24),
    ("chinese", "用一句简短的话描述冬天的雪。", 24),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(base_url, route, body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    return urlopen(Request(base_url + route, data=data, headers=headers), timeout=TIMEOUT_SECONDS)


def read_json(base_url, route, body=None):
    with request(base_url, route, body) as response:
        require(response.status == 200, f"Unexpected HTTP {response.status} from {route}")
        return json.load(response)


def health_check(base_url):
    info = read_json(base_url, "/health")
    gpu = info["gpu"]
    require(info["ready"] is True, "Service is not ready")
    require(info["model"] == MODEL and info["revision"] == REVISION, "Unexpected model or revision")
    require(
        isinstance(gpu["name"], str) and bool(gpu["name"].strip())
        and isinstance(gpu["maca"], str) and bool(gpu["maca"].strip()),
        "Missing GPU or MACA runtime identity",
    )
    memory = gpu["visible_memory_bytes"]
    require(type(memory) is int and memory > 0, "Missing positive GPU-visible memory")
    require(gpu.get("model_device") == "cuda:0", "Model placement is not on GPU 0")
    require(gpu.get("model_dtype") == "torch.float16", "Model parameters are not FP16")
    return {"model": MODEL, "revision": REVISION, "gpu": gpu}


def model_check(base_url):
    models = read_json(base_url, "/v1/models")
    model_ids = [entry["id"] for entry in models["data"]]
    require(MODEL in model_ids, "Expected model absent from /v1/models")
    return {"model_ids": model_ids}


def completion(base_url, body):
    started = time.perf_counter()
    response = read_json(base_url, "/v1/chat/completions", body)
    elapsed_ms = (time.perf_counter() - started) * 1000
    choice = response["choices"][0]
    message = choice["message"]
    text = message["content"]
    require(isinstance(text, str) and bool(text.strip()), "Empty chat completion")
    require(message.get("role") == "assistant", "Expected assistant message role")
    reason = choice["finish_reason"]
    require(reason in ("stop", "length"), f"Invalid completion finish reason {reason!r}")
    usage = response["usage"]
    counts = [usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")]
    require(all(type(count) is int and count > 0 for count in counts), "Missing positive token counts")
    prompt_tokens, completion_tokens, total_tokens = counts
    require(prompt_tokens + completion_tokens == total_tokens, "Inconsistent token counts")
    require(completion_tokens <= body["max_tokens"], "Completion exceeded requested token limit")
    return text, reason, usage, elapsed_ms


def sse_data(response):
    """Read SSE data fields without treating TCP packet boundaries as event boundaries."""
    buffer = []
    for line in response:
        line = line.decode("utf-8").rstrip("\r\n")
        if not line:
            if buffer:
                yield "\n".join(buffer)
                buffer.clear()
        elif line.startswith("data:"):
            buffer.append(line[5:].removeprefix(" "))
    require(not buffer, "Stream ended with an unterminated SSE event")


def stream_completion(base_url, body):
    started = time.perf_counter()
    pieces = []
    first_delta_ms = None
    finish_reason = None
    done = False
    with request(base_url, "/v1/chat/completions", {**body, "stream": True}) as response:
        require(response.status == 200, f"Unexpected stream HTTP {response.status}")
        require(response.headers.get_content_type() == "text/event-stream", "Expected SSE content type")
        for data in sse_data(response):
            if data == "[DONE]":
                done = True
                break
            for choice in json.loads(data)["choices"]:
                delta = choice["delta"].get("content")
                if delta:
                    require(isinstance(delta, str) and finish_reason is None, "Invalid SSE text delta")
                    if first_delta_ms is None:
                        first_delta_ms = (time.perf_counter() - started) * 1000
                    pieces.append(delta)
                reason = choice.get("finish_reason")
                if reason is not None:
                    require(finish_reason is None, "Repeated SSE finish reason")
                    finish_reason = reason
    require(done and pieces, "Stream did not deliver text and a [DONE] event")
    require(finish_reason in ("stop", "length"), "Missing valid SSE finish reason")
    return "".join(pieces), finish_reason, first_delta_ms, (time.perf_counter() - started) * 1000


def chat_check(base_url, case_id, prompt, max_tokens):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    text, reason, usage, completion_ms = completion(base_url, body)
    streamed, stream_reason, first_delta_ms, stream_ms = stream_completion(base_url, body)
    require(text == streamed, "Greedy non-streaming and streaming outputs differ")
    require(reason == stream_reason, "Greedy non-streaming and streaming finish reasons differ")
    if case_id == "arithmetic":
        require(
            re.fullmatch(r"(?:the answer is\s+)?7[.!]?", text.strip(), re.IGNORECASE),
            "Arithmetic check expected 7",
        )
    return {
        "prompt": prompt,
        "completion": text,
        "finish_reason": reason,
        "usage": usage,
        "greedy_stream_match": True,
        "timings_ms": {
            "non_stream_total": round(completion_ms, 3),
            "stream_first_text_delta": round(first_delta_ms, 3),
            "stream_total": round(stream_ms, 3),
        },
    }


def rejection_check(base_url, body_changes, expected_statuses):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say hello."}],
        "temperature": 0,
        "max_tokens": 8,
        **body_changes,
    }
    try:
        with request(base_url, "/v1/chat/completions", body) as response:
            raise ValueError(f"Invalid request was accepted with HTTP {response.status}")
    except HTTPError as error:
        with error:
            require(error.code in expected_statuses, f"Unexpected rejection HTTP {error.code}")
            payload = json.load(error)
            require(isinstance(payload.get("error"), dict), "Missing structured API error")
            require(bool(payload["error"].get("message")), "API error has no message")
            return {"status_code": error.code, "error": payload["error"]}


def evaluate(base_url):
    checks = {}

    def record(name, check, *args):
        try:
            checks[name] = {"passed": True, **check(base_url, *args)}
        except (ValueError, URLError, OSError, KeyError, IndexError, TypeError, AttributeError) as error:
            checks[name] = {"passed": False, "error": f"{type(error).__name__}: {error}"}

    record("health", health_check)
    record("models", model_check)
    for case_id, prompt, max_tokens in PROMPTS:
        record(case_id, chat_check, case_id, prompt, max_tokens)
    record("invalid_model", rejection_check, {"model": "invalid-model"}, (400, 404))
    record("invalid_messages", rejection_check, {"messages": []}, (400, 422))
    return {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "passed": all(check["passed"] for check in checks.values()),
        "checks": checks,
        "timings_scope": "Client-observed wall time. Single requests, no CUDA baseline.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Service origin, e.g. http://127.0.0.1:8080")
    parser.add_argument("--out", required=True, type=Path, help="JSON report path")
    args = parser.parse_args()
    report = evaluate(args.base_url.rstrip("/"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, check in report["checks"].items():
        print(f"{'PASS' if check['passed'] else 'FAIL'} {name}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
