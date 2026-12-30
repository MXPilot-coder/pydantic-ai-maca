# Pydantic AI 1.0.0 在沐曦 C500 上的实测

客户端在主机上访问回环 OpenAI 兼容服务，后端由 C500 上的 Qwen2.5 执行推理。验收覆盖 Chat Completions 子集及以下用例。

使用 MACA 3.3.0.15、mcPyTorch 2.8.0 和 Transformers 4.57.3。按模型清单准备固定快照到 `./model`。本次记录覆盖正确性。

```sh
python download_model.py ./model
bash install-harness.sh.txt ./runtime pydantic-ai-slim python
MACA_HOME=/opt/maca MACA_PATH=/opt/maca HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/runtime/packages" python evaluate_harness.py --project pydantic-ai-slim --model-dir ./model --out ./trial
```

- `typed_output` · 验证客户端将生成结果解析为预期整数。
- `usage` · 核验实测 token 用量。
- `trace` · Harness 记录本次模型调用。
- `gpu_execution` · 通过 mx-smi 核验本次推理进程的显存用量。
