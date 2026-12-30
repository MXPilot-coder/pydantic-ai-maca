"""Run one bounded inference service trial on a MetaX node and save evidence."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "model-manifest.json"
SCRIPT_NAMES = ("serve.py", "evaluate.py", "run_trial.py", MANIFEST.name)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return {"sha256": sha.hexdigest(), "bytes": path.stat().st_size}


def verify_snapshot(model_dir, manifest):
    for item in manifest["files"]:
        name = item["path"]
        if Path(name).name != name:
            raise ValueError("Model manifest paths must be plain filenames")
        if digest(model_dir / name) != {"sha256": item["sha256"], "bytes": item["bytes"]}:
            raise ValueError(f"Model snapshot failed SHA-256 or size verification for {name}")


def ready_address(process, log, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                info = json.loads(line)
            except ValueError:
                continue
            if info.get("ready") is True and info.get("host") == "127.0.0.1":
                return f"http://127.0.0.1:{int(info['port'])}"
        if process.poll() is not None:
            raise RuntimeError(f"Service exited before readiness ({process.returncode})")
        time.sleep(0.25)
    raise TimeoutError("Service readiness exceeded its time limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = {
        "schema_version": 1,
        "task_id": "transformers-maca-serving",
        "attempt_id": out.name,
        "started_at": now(),
        "provenance": "direct_ssh",
        "model": manifest["model"],
        "revision": manifest["revision"],
        "sources": {name: digest(ROOT / name) for name in SCRIPT_NAMES},
        "checks": {},
        "performance": {"status": "not_measured", "reason": "No comparable CUDA baseline"},
        "image_digest": None,
    }
    service_log = out / "service.log"
    result = out / "evaluation.json"
    evaluation_log = out / "evaluation.log"
    stage = "model_snapshot"
    process = None
    try:
        verify_snapshot(args.model_dir, manifest)
        report["checks"][stage] = "passed"
        print("PASS model_snapshot", flush=True)
        stage = "service_start"
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        with service_log.open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "serve.py"), "--model-dir", str(args.model_dir.resolve()), "--port", "0"],
                stdout=log, stderr=subprocess.STDOUT, env=env,
            )
            address = ready_address(process, service_log, 120)
            report["checks"][stage] = "passed"
            print("PASS service_start", flush=True)
            stage = "http_evaluation"
            with evaluation_log.open("wb") as evaluator:
                check = subprocess.run(
                    [sys.executable, str(ROOT / "evaluate.py"), "--base-url", address, "--out", str(result)],
                    stdout=evaluator, stderr=subprocess.STDOUT, timeout=180,
                )
            print(evaluation_log.read_text(encoding="utf-8", errors="replace"), end="", flush=True)
            report["checks"][stage] = "passed" if check.returncode == 0 else "failed"
            report["outcome"] = "success" if check.returncode == 0 else "partial"
    except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as error:
        report["checks"][stage] = "failed"
        report["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
        report["outcome"] = "failed"
        print(f"FAIL {stage}: {error}", flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        report["finished_at"] = now()
        report["artifacts"] = {
            path.name: digest(path) for path in (service_log, result, evaluation_log) if path.is_file()
        }
        (out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["outcome"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
