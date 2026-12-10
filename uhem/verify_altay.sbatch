#!/bin/bash
#SBATCH --job-name=zlm_verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
WORKDIR="/YEREL/${USER}_${SLURM_JOB_ID}"
mkdir -p "${WORKDIR}/cache/uv" "${WORKDIR}/cache/hf" "${WORKDIR}/scratch"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export UV_CACHE_DIR="${WORKDIR}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${HOME}/.local/share/uv/python"
export HF_HOME="${WORKDIR}/cache/hf"
export UV_LINK_MODE=copy
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"

echo "=== NODE & GPU ==="
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h /YEREL
uv --version

echo "=== STATIC ZLM-PREP CHECK ==="
"${HOME}/ZLM/bin/zlm-prep" --version
"${HOME}/ZLM/bin/zlm-prep" --help | head -n 10

echo "=== UV SYNC & ONEJEV INSTALL ==="
if [ ! -x "${HOME}/ZLM/uhem/.venv/bin/python" ]; then
  uv sync --directory "${HOME}/ZLM/uhem" --frozen
  bash "${HOME}/ZLM/uhem/install_onejev.sh" "${HOME}/ZLM/uhem/.venv/bin/python" "${WORKDIR}/onejev"
else
  echo "Using existing ${HOME}/ZLM/uhem/.venv"
fi

echo "=== ARI DISK USAGE ==="
du -sh "${HOME}" "${HOME}/ZLM" "${HOME}/ZLM/uhem/.venv" "${UV_PYTHON_INSTALL_DIR}"

echo "=== GPU KERNEL & NETWORK VERIFICATION ==="
"${HOME}/ZLM/uhem/.venv/bin/python" "${HOME}/ZLM/uhem/verify_altay.py" "${WORKDIR}"
