#!/bin/bash
#SBATCH --job-name=zlm_stage6_5
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=core40q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --time=06:00:00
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
  "${WORKDIR}/tok_work"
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
LOG_DIR="${HOME}/ZLM/logs/stage6_5_${SLURM_JOB_ID}"
mkdir -p "${LOG_DIR}"

echo "=== JOB INFO ==="
hostname
nproc
df -h "${BASE_SCRATCH}"

echo "=== STAGE 6.5: STREAMING UINT16 TOKENIZATION (1A + 2A + 3A) ==="
"${PY}" "${REPO_ROOT}/scripts/tokenize_corpus_v2.py" stream-tokenize \
  --repo-id "137N/zlm-turkish-pretrain" \
  --clean-prefix "clean" \
  --scores-prefix "scores" \
  --tokenizer-file "tokenizer/tokenizer.json" \
  --tokens-prefix "tokens_v2" \
  --report-prefix "reports/tokens_v2" \
  --work-dir "${WORKDIR}/tok_work" \
  --min-quality 2.50 \
  --max-nsfw-prob 0.25 \
  --commercial-min-quality 2.80 \
  --exclude-genres other_unclear \
  --cooldown-min-quality 3.20 \
  --val-ratio 0.0012 \
  --shard-bytes 268435456 \
  --chunk-files 25 \
  --prefetch-depth 2 \
  --download-workers 4 \
  --max-rate-mbps 800 \
  --upload-workers 4 \
  --upload-batch-shards 8 \
  --seed 137 \
  --public

cp \
  "${WORKDIR}/tok_work/report/tokenization_report.json" \
  "${WORKDIR}/tok_work/report/tokenization_report.md" \
  "${LOG_DIR}/"

echo "STAGE_6_5_COMPLETED"
