#!/usr/bin/env bash
# Install pinned OneJev runtime patched with baselabs/elephant-1 serve.patch
# into the UHeM virtual environment without modifying locked dependencies.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="${1:-${SCRIPT_DIR}/.venv/bin/python}"
ONEJEV_DIR="${2:-${SCRIPT_DIR}/.onejev}"
ONEJEV_COMMIT="81ce62f1597c91e46767d4d02d6ac2e18534fe94"

if [ ! -d "${ONEJEV_DIR}/.git" ]; then
  git clone -q https://github.com/OmniJev/OneJev.git "${ONEJEV_DIR}"
fi

git -C "${ONEJEV_DIR}" fetch -q origin "${ONEJEV_COMMIT}" || true
git -C "${ONEJEV_DIR}" checkout -q -f "${ONEJEV_COMMIT}"
git -C "${ONEJEV_DIR}" clean -fdq

PATCH_PATH="$("${VENV_PYTHON}" -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("baselabs/elephant-1", "serve.patch"))')"
git -C "${ONEJEV_DIR}" apply "${PATCH_PATH}"

uv pip install --python "${VENV_PYTHON}" --no-deps --reinstall "${ONEJEV_DIR}"
