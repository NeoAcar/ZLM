#!/bin/bash
#SBATCH --job-name=zlm_stage5_5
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
  "${WORKDIR}/curate_work"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage5_5_${SLURM_JOB_ID}"
mkdir -p "${LOG_DIR}"

echo "=== JOB INFO ==="
hostname
nproc
df -h "${BASE_SCRATCH}"

echo "=== STAGE 5.5: STREAMING CURATION (curated/ + filtered_out/ -> full) ==="
"${PY}" "${REPO_ROOT}/scripts/curate_corpus_hf.py" stream-curate \
  --repo-id "137N/zlm-turkish-pretrain" \
  --clean-prefix "clean" \
  --scores-prefix "scores" \
  --curated-prefix "curated" \
  --filtered-prefix "filtered_out" \
  --report-prefix "reports/curation" \
  --work-dir "${WORKDIR}/curate_work" \
  --min-quality 2.50 \
  --max-nsfw-prob 0.25 \
  --commercial-min-quality 2.80 \
  --exclude-genres other_unclear \
  --row-group-size 1000 \
  --chunk-files 25 \
  --prefetch-depth 2 \
  --workers 16 \
  --download-workers 4 \
  --max-rate-mbps 800 \
  --upload-workers 4 \
  --update-readme \
  --public

cp \
  "${WORKDIR}/curate_work/report/curation_report.json" \
  "${WORKDIR}/curate_work/report/curation_report.md" \
  "${WORKDIR}/curate_work/README.md" \
  "${LOG_DIR}/"

echo "STAGE_5_5_COMPLETED"
