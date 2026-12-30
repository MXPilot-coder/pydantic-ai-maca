"""Fetch and verify the exact Qwen2.5 snapshot used in the HTTP trial."""

import argparse
import json
from pathlib import Path
import subprocess

from run_trial import MANIFEST, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mirror", default="https://hf-mirror.com",
                        choices=("https://huggingface.co", "https://hf-mirror.com"))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    prefix = f"{args.mirror}/{manifest['model']}/resolve/{manifest['revision']}"
    args.directory.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        name = entry["path"]
        if Path(name).name != name:
            raise ValueError("Unexpected snapshot path")
        expected = {"sha256": entry["sha256"], "bytes": entry["bytes"]}
        target = args.directory / name
        if target.is_file() and digest(target) == expected:
            continue
        pending = target.with_suffix(target.suffix + ".part")
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                        "--connect-timeout", "15", "--max-time", "750", "-o", str(pending), f"{prefix}/{name}"],
                       check=True)
        if digest(pending) != expected:
            raise ValueError(f"Incorrect snapshot file {name}")
        pending.replace(target)


if __name__ == "__main__":
    main()
