#!/bin/bash
#SBATCH --job-name=zlm_stage6
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=core40q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
ulimit -n 4096 || true

export PATH="${HOME}/.local/bin:${PATH}"
if [[ -d /YEREL ]]; then
  BASE_SCRATCH="/YEREL"
else
  BASE_SCRATCH="/dev/shm"
fi
WORKDIR="${BASE_SCRATCH}/${USER}_${SLURM_JOB_ID}"
mkdir -p \
  "${WORKDIR}/cache/hf" \
  "${WORKDIR}/scratch" \
  "${WORKDIR}/tok_work" \
  "${WORKDIR}/tokenizer"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=true

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage6_${SLURM_JOB_ID}"
mkdir -p "${LOG_DIR}"

echo "=== JOB INFO ==="
hostname
nproc
df -h "${BASE_SCRATCH}"

echo "=== STAGE 6: SAMPLE 7.5GB CLEAN SCORED CORPUS + TRAIN V2 65K BPE TOKENIZER ==="
"${PY}" "${REPO_ROOT}/scripts/train_tokenizer_v2.py" sample-and-train \
  --repo-id "137N/zlm-turkish-pretrain" \
  --clean-prefix "clean" \
  --scores-prefix "scores" \
  --tokenizer-prefix "tokenizer" \
  --report-prefix "reports/tokenizer" \
  --work-dir "${WORKDIR}/tok_work" \
  --output-dir "${WORKDIR}/tokenizer" \
  --vocab-size 65536 \
  --train-bytes 7500000000 \
  --val-bytes 100000000 \
  --min-quality 2.5 \
  --max-nsfw-prob 0.20 \
  --exclude-genres commercial other_unclear \
  --seed 137 \
  --download-workers 4 \
  --max-rate-mbps 800 \
  --upload \
  --public

cp \
  "${WORKDIR}/tokenizer/tokenizer_report.json" \
  "${WORKDIR}/tokenizer/tokenizer_report.md" \
  "${WORKDIR}/tokenizer/sample_report.json" \
  "${LOG_DIR}/"

echo "STAGE_6_COMPLETED"
