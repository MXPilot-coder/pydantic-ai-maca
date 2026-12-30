"""Exercise a pinned inference client against a real loopback C500 service."""

import argparse
import asyncio
import json
from importlib.metadata import version
import os
from pathlib import Path
import re
import subprocess
import sys

from evaluate import health_check, require
from run_trial import MANIFEST, ready_address, verify_snapshot


VERSIONS = {"openai": "1.109.1", "langchain-openai": "0.3.35", "instructor": "1.11.3",
            "pydantic-ai-slim": "1.0.0", "openai-agents": "0.3.3"}
TEXT_PROMPT = "What is 3 + 4? Answer with only the number."
JSON_PROMPT = "What is 3 + 4? Return a JSON object with exactly one integer field called answer."
KEY = "mxpilot-loopback"


def number_seven(text):
    require(isinstance(text, str) and re.fullmatch(r"\s*7\s*\.?\s*", text), "Unexpected arithmetic answer")
    return text.strip()


def message(prompt):
    return [{"role": "user", "content": prompt}]


def check_tokens(usage):
    require(usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0 and
            usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "Invalid usage accounting")
    return usage


def openai_checks(endpoint, model):
    from openai import BadRequestError, OpenAI

    with OpenAI(base_url=endpoint, api_key=KEY, timeout=30, max_retries=0) as client:
        listed = [item.id for item in client.models.list().data]
        require(listed == [model], "SDK did not enumerate the expected model")
        inputs = dict(model=model, messages=message(TEXT_PROMPT), temperature=0, max_tokens=12)
        result = client.chat.completions.create(**inputs)
        answer = number_seven(result.choices[0].message.content)
        with client.chat.completions.create(**inputs, stream=True, stream_options={"include_usage": True}) as stream:
            chunks = list(stream)
        deltas = [choice.delta.content for item in chunks for choice in item.choices if choice.delta.content]
        usage = [item.usage.model_dump() for item in chunks if item.usage]
        require(number_seven("".join(deltas)) == answer and len(usage) == 1, "SDK streaming parity failed")
        check_tokens(usage[0])
        try:
            client.chat.completions.create(**{**inputs, "model": "missing-model"})
        except BadRequestError as error:
            require(error.status_code == 400, "Unexpected error response")
        else:
            raise ValueError("Unknown model was accepted")
    return {"model_list": {"models": listed}, "chat": {"answer": answer},
            "stream": {"content_deltas": len(deltas), "usage": usage[0]}, "invalid_model": {"http_status": 400}}


def langchain_checks(endpoint, model):
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    client = ChatOpenAI(model=model, base_url=endpoint, api_key=KEY, temperature=0, max_tokens=12,
                        timeout=30, max_retries=0, stream_usage=True)
    request = [HumanMessage(content=TEXT_PROMPT)]
    response = client.invoke(request)
    answer = number_seven(response.content)
    chunks = list(client.stream(request))
    text = "".join(chunk.content for chunk in chunks if isinstance(chunk.content, str))
    require(number_seven(text) == answer and len(chunks) > 1, "LangChain message stream differed")
    usage = [chunk.usage_metadata for chunk in chunks if chunk.usage_metadata]
    require(len(usage) == 1, "Missing LangChain stream usage metadata")
    check_tokens({"prompt_tokens": usage[0]["input_tokens"], "completion_tokens": usage[0]["output_tokens"],
                  "total_tokens": usage[0]["total_tokens"]})
    return {"chat": {"answer": answer}, "stream": {"chunks": len(chunks)}, "usage": usage[0]}


def instructor_checks(endpoint, model):
    import instructor
    from openai import OpenAI
    from pydantic import BaseModel, ConfigDict, ValidationError

    class Answer(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        answer: int

    with OpenAI(base_url=endpoint, api_key=KEY, timeout=30, max_retries=0) as client:
        typed = instructor.from_openai(client, mode=instructor.Mode.MD_JSON)
        result, completion = typed.chat.completions.create_with_completion(
            model=model, messages=message(JSON_PROMPT), response_model=Answer, temperature=0,
            max_tokens=64, max_retries=1)
        require(isinstance(result, Answer) and result.answer == 7, "Instructor parsed an incorrect result")
        usage = check_tokens(completion.usage.model_dump())
        try:
            Answer.model_validate({"answer": "7"})
        except ValidationError:
            pass
        else:
            raise ValueError("Typed output accepted a string for an integer")
    return {"typed_output": result.model_dump(), "usage": usage, "schema_rejects_string": {"rejected": True}}


async def pydantic_checks(endpoint, model):
    from openai import AsyncOpenAI
    from pydantic import BaseModel, ConfigDict
    from pydantic_ai import Agent, PromptedOutput
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

    class Answer(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        answer: int

    async with AsyncOpenAI(base_url=endpoint, api_key=KEY, timeout=30, max_retries=0) as client:
        local = OpenAIChatModel(model, provider=OpenAIProvider(openai_client=client),
                                profile=OpenAIModelProfile(supports_json_object_output=False))
        agent = Agent(local, output_type=PromptedOutput(Answer), retries=0,
                      model_settings={"temperature": 0, "max_tokens": 64})
        result = await agent.run(JSON_PROMPT)
        usage = result.usage()
        require(isinstance(result.output, Answer) and result.output.answer == 7, "Pydantic AI output differed")
        require(usage.requests == 1 and usage.input_tokens > 0 and usage.output_tokens > 0, "Unexpected agent usage")
        require(any(item.kind == "response" for item in result.all_messages()), "No model response in the run trace")
    return {"typed_output": result.output.model_dump(), "usage": {"requests": usage.requests,
             "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
            "trace": {"messages": len(result.all_messages())}}


async def agent_checks(endpoint, model):
    from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, RunConfig, Runner
    from openai import AsyncOpenAI

    async with AsyncOpenAI(base_url=endpoint, api_key=KEY, timeout=30, max_retries=0) as client:
        agent = Agent(name="Arithmetic", instructions="Answer the arithmetic problem with only its number.",
                      model=OpenAIChatCompletionsModel(model=model, openai_client=client),
                      model_settings=ModelSettings(temperature=0, max_tokens=12))
        result = await Runner.run(agent, TEXT_PROMPT, max_turns=1, run_config=RunConfig(tracing_disabled=True))
        answer = number_seven(result.final_output)
        usage = result.context_wrapper.usage
        require(len(result.raw_responses) == 1 and len(result.new_items) > 0, "Runner did not retain its model turn")
        require(usage.requests == 1 and usage.input_tokens > 0 and usage.output_tokens > 0, "Invalid runner usage")
    return {"chat": {"answer": answer}, "trace": {"model_turns": len(result.raw_responses), "items": len(result.new_items)},
            "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}}


CHECKS = {"openai": openai_checks, "langchain-openai": langchain_checks, "instructor": instructor_checks,
          "pydantic-ai-slim": pydantic_checks, "openai-agents": agent_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, choices=tuple(VERSIONS))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    require(version(args.project) == VERSIONS[args.project], "Client package version differs from the pin")
    verify_snapshot(args.model_dir, json.loads(MANIFEST.read_text(encoding="utf-8")))
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MACA_HOME="/opt/maca", MACA_PATH="/opt/maca")
    log = args.out / "service.log"
    with log.open("wb") as output:
        server = subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve.py")),
                                   "--model-dir", str(args.model_dir.resolve()), "--port", "0"],
                                  stdout=output, stderr=subprocess.STDOUT, env=env)
        try:
            url = ready_address(server, log, 120)
            health = health_check(url)
            gpu = health["gpu"]
            require(gpu["name"] == "MetaX C500" and gpu["maca"] == "3.3.0.15" and
                    gpu["torch_version"] == "2.8.0+metax3.3.0.2" and gpu["transformers_version"] == "4.57.3",
                    "Unexpected GPU runtime")
            evidence = CHECKS[args.project](url + "/v1", health["model"])
            if asyncio.iscoroutine(evidence):
                evidence = asyncio.run(evidence)
            state = subprocess.check_output(["mx-smi", "--show-process"], text=True, timeout=10)
            process = re.search(rf"^\|\s*0\s+{server.pid}\s+.+?\s+(\d+)\s*\|", state, re.M)
            require(bool(process) and int(process[1]) > 0, "C500 did not report memory for the service PID")
            evidence["gpu_execution"] = {"model_device": gpu["model_device"], "allocated_mib": int(process[1])}
            report = {"passed": True, "device": gpu["name"], "maca_version": gpu["maca"],
                      "visible_vram_bytes": gpu["visible_memory_bytes"], "framework": gpu["torch_version"],
                      "project": args.project, "package_version": VERSIONS[args.project], "transport": "http_loopback",
                      "model": health["model"], "model_revision": health["revision"],
                      "checks": {key: {**value, "passed": True} for key, value in evidence.items()}}
            (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
