"""Loopback chat-completions service for a local Qwen snapshot on MetaX MACA."""

import argparse
import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
import json
from pathlib import Path
import time
from uuid import uuid4


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MAX_BODY_BYTES = 65536
MAX_INPUT_TOKENS = 2048
MAX_OUTPUT_TOKENS = 128


class RequestError(Exception):
    """A request violates the pilot's limits or supported API contract."""


def parse_chat(body):
    if not isinstance(body, dict):
        raise RequestError("Request body must be a JSON object.")
    if body.get("model") != MODEL:
        raise RequestError(f"model must be {MODEL}.")
    for option in ("tools", "tool_choice", "functions", "function_call", "response_format", "stop", "logprobs", "top_logprobs", "logit_bias"):
        if body.get(option) is not None:
            raise RequestError(f"{option} is not supported by this adapter.")
    if body.get("n", 1) != 1:
        raise RequestError("Only one choice is supported.")
    temperature = body.get("temperature", 0)
    if isinstance(temperature, bool) or temperature != 0:
        raise RequestError("Only greedy generation (temperature 0) is supported.")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise RequestError("Provide only one completion token limit.")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 32))
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS:
        raise RequestError(f"Completion token limit must be an integer from 1 to {MAX_OUTPUT_TOKENS}.")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestError("stream must be a boolean.")
    stream_options = body.get("stream_options")
    if stream_options is not None and (
        not stream
        or not isinstance(stream_options, dict)
        or stream_options.keys() - {"include_usage"}
        or not isinstance(stream_options.get("include_usage", False), bool)
    ):
        raise RequestError("Only stream_options.include_usage is supported for streaming requests.")
    include_usage = bool(stream_options and stream_options.get("include_usage"))
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 32:
        raise RequestError("messages must contain from 1 to 32 messages.")
    normalized = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise RequestError("Each message requires a system, user, or assistant role.")
        content = message.get("content")
        if not isinstance(content, str):
            raise RequestError("Only text message content is supported.")
        normalized.append({"role": message["role"], "content": content})
    return normalized, max_tokens, stream, include_usage


class Engine:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            raise RuntimeError("A MetaX GPU visible to mcPyTorch is required.")
        properties = torch.cuda.get_device_properties(0)
        if "metax" not in properties.name.lower() or "metax" not in str(torch.__version__).lower():
            raise RuntimeError("Device 0 must be a MetaX GPU with mcPyTorch.")
        for maca_version_file in (Path("/opt/maca/Version.txt"), Path("/opt/maca/version.txt")):
            if maca_version_file.is_file():
                maca = maca_version_file.read_text(encoding="utf-8").strip().removeprefix("Version:").strip()
                if maca:
                    break
        else:
            raise RuntimeError("Cannot identify the installed MACA SDK version.")
        self.torch = torch
        self.text_streamer = TextStreamer
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float16, attn_implementation="eager",
        ).to("cuda:0").eval()
        if self.model.config.model_type != "qwen2":
            raise RuntimeError("Snapshot is not a Qwen2 model.")
        parameter = next(self.model.parameters())
        if parameter.device.type != "cuda" or parameter.dtype != torch.float16:
            raise RuntimeError("Model parameters must reside on the MetaX GPU in FP16.")
        self.gpu = {
            "name": properties.name,
            "maca": maca,
            "visible_memory_bytes": int(properties.total_memory),
            "model_device": str(parameter.device),
            "model_dtype": str(parameter.dtype),
            "torch_version": str(torch.__version__),
            "transformers_version": version("transformers"),
        }
        self.generation_config = copy.deepcopy(self.model.generation_config)
        self.generation_config.do_sample = False
        self.generation_config.temperature = 1.0
        self.generation_config.top_p = 1.0
        self.generation_config.top_k = 50
        self.generation_config.use_cache = True
        self.torch.cuda.synchronize()

    def encode(self, messages):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
        if inputs["input_ids"].shape[1] > MAX_INPUT_TOKENS:
            raise RequestError(f"Chat template exceeds {MAX_INPUT_TOKENS} input tokens.")
        return inputs.to("cuda:0")

    def generate(self, inputs, max_tokens, on_text=None):
        streamer = None
        if on_text is not None:
            class CallbackStreamer(self.text_streamer):
                def on_finalized_text(self, text, stream_end=False):
                    if text:
                        on_text(text)

            streamer = CallbackStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_tokens, generation_config=self.generation_config, streamer=streamer,
            )
        input_count = inputs["input_ids"].shape[1]
        tokens = output[0, input_count:].tolist()
        text = self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        end_tokens = self.generation_config.eos_token_id
        if isinstance(end_tokens, int):
            end_tokens = [end_tokens]
        reached_eos = bool(tokens and end_tokens and tokens[-1] in end_tokens)
        reason = "stop" if reached_eos or len(tokens) < max_tokens else "length"
        usage = {"prompt_tokens": input_count, "completion_tokens": len(tokens), "total_tokens": input_count + len(tokens)}
        return text, reason, usage


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, format, *args):
        # Avoid putting client request data in service logs.
        pass

    def json_response(self, status, value):
        content = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def error_response(self, status, message, code):
        error_type = "server_error" if status >= 500 else "invalid_request_error"
        self.json_response(status, {"error": {"message": message, "type": error_type, "code": code}})

    def do_GET(self):
        if self.path == "/health":
            self.json_response(200, {"ready": True, "gpu": self.server.engine.gpu, "model": MODEL, "revision": REVISION})
        elif self.path == "/v1/models":
            self.json_response(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "Qwen"}]})
        else:
            self.error_response(404, "Unknown endpoint.", "not_found")

    def read_chat(self):
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            raise RequestError("Send JSON with a Content-Length header.")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as error:
            raise RequestError("Content-Length must be an integer.") from error
        if not 1 <= length <= MAX_BODY_BYTES:
            raise RequestError(f"Request body must be between 1 and {MAX_BODY_BYTES} bytes.")
        try:
            return parse_chat(json.loads(self.rfile.read(length)))
        except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
            raise RequestError("Malformed JSON request body.") from error

    def stream_chat(self, engine, inputs, max_tokens, completion, include_usage):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def write_event(value):
            data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        base = {**completion, "object": "chat.completion.chunk"}

        def chunk(delta, reason=None):
            usage = {"usage": None} if include_usage else {}
            write_event({**base, **usage, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

        try:
            chunk({"role": "assistant"})
            _, reason, usage = engine.generate(inputs, max_tokens, lambda text: chunk({"content": text}))
            chunk({}, reason)
            if include_usage:
                write_event({**base, "choices": [], "usage": usage})
            write_event("[DONE]")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except RuntimeError:
            write_event({"error": {"message": "MetaX generation failed.", "type": "server_error", "code": "generation_failed"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.error_response(404, "Unknown endpoint.", "not_found")
            return
        engine = self.server.engine
        try:
            messages, max_tokens, stream, include_usage = self.read_chat()
            inputs = engine.encode(messages)
        except RequestError as error:
            self.error_response(400, str(error), "invalid_request")
            return
        except TimeoutError:
            return
        except RuntimeError:
            self.error_response(500, "MetaX input preparation failed.", "input_preparation_failed")
            return
        completion = {"id": "chatcmpl-" + uuid4().hex, "created": int(time.time()), "model": MODEL}
        if stream:
            self.stream_chat(engine, inputs, max_tokens, completion, include_usage)
            return
        try:
            content, reason, usage = engine.generate(inputs, max_tokens)
        except RuntimeError:
            self.error_response(500, "MetaX generation failed.", "generation_failed")
            return
        self.json_response(200, {
            **completion, "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": reason}],
            "usage": usage,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18085)
    arguments = parser.parse_args()
    model_dir = arguments.model_dir.resolve(strict=True)
    if not model_dir.is_dir():
        parser.error("--model-dir must be an existing directory")
    with HTTPServer(("127.0.0.1", arguments.port), Handler) as server:
        server.engine = Engine(str(model_dir))
        print(json.dumps({"ready": True, "host": "127.0.0.1", "port": server.server_port,
                          "model": MODEL, "revision": REVISION, "gpu": server.engine.gpu}), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
