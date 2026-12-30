#!/usr/bin/env bash
set -euo pipefail

target=${1:?Target directory required}
project=${2:?Project required}
python=${3:-python}
dependencies=()
case "$project" in
    openai) requirement=openai==1.109.1; hash=6bcaf57086cf59159b8e27447e4e7dd019db5d29a438072fbd49c290c7e65315 ;;
    langchain-openai) requirement=langchain-openai==0.3.35; hash=76d5707e6e81fd461d33964ad618bd326cb661a1975cef7c1cb0703576bdada5 ;;
    instructor) requirement=instructor==1.11.3; hash=9ecd7a3780a045506165debad2ddcc4a30e1057f06997973185f356b0a42c6e3 ;;
    pydantic-ai-slim)
        requirement=pydantic-ai-slim==1.0.0
        hash=451084a8902aa613af8f4848935ddf65c80a5869edc2c59192c0c839a7f18946
        dependencies=('opentelemetry-api==1.37.0' 'griffe==1.14.0')
        ;;
    openai-agents) requirement=openai-agents==0.3.3; hash=aa2c74e010b923c09f166e63a51fae8c850c62df8581b84bafcbe5bd208d1505 ;;
    *) exit 2 ;;
esac

mkdir -p "$target/wheels"
printf '%s --hash=sha256:%s\n' "$requirement" "$hash" > "$target/requirements.txt"
"$python" -m pip --isolated download --disable-pip-version-check --no-deps --require-hashes --only-binary=:all: \
    --dest "$target/wheels" -r "$target/requirements.txt"
"$python" -m pip --isolated install --disable-pip-version-check --only-binary=:all: --target "$target/packages" \
    'openai==1.109.1' "${dependencies[@]}" "$target/wheels/"*.whl
