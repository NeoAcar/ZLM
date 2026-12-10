#!/bin/bash
#SBATCH --job-name=zlm_stage5
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100x4q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --time=04:00:00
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
  "${WORKDIR}/student_model" \
  "${WORKDIR}/stream_work"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false
export TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage5_${SLURM_JOB_ID}"
mkdir -p "${LOG_DIR}"

run_with_retry() {
  local max_attempts="$1"
  shift
  local attempt=1
  while true; do
    local rc=0
    "$@" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
      return 0
    fi
    echo "[retry] WARN attempt=${attempt}/${max_attempts} exit=${rc} cmd=$*" >&2
    if [[ "${attempt}" -ge "${max_attempts}" ]]; then
      return "${rc}"
    fi
    sleep $((15 * attempt))
    attempt=$((attempt + 1))
  done
}

echo "=== JOB INFO ==="
hostname
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h "${BASE_SCRATCH}"

echo "=== DOWNLOAD TRAINED STUDENT MODEL (800 Mbps IPv4) ==="
run_with_retry 5 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "137N/zlm-turkish-pretrain" \
  --repo-type dataset \
  --allow-pattern "student_model/*" \
  --allow-pattern "student_model/*/*" \
  --output-dir "${WORKDIR}/student_download" \
  --cache-dir "${WORKDIR}/cache/dl_student" \
  --workers 4 \
  --max-rate-mbps 800
rm -rf "${WORKDIR}/student_model"
mv "${WORKDIR}/student_download/student_model" "${WORKDIR}/student_model"
rm -rf "${WORKDIR}/student_download"

echo "=== STAGE 5: 3-LANE STREAMING 4x A100 CORPUS SCORING ==="
"${PY}" "${REPO_ROOT}/scripts/score_corpus_modernbert.py" stream-score \
  --repo-id "137N/zlm-turkish-pretrain" \
  --clean-prefix "clean" \
  --scores-prefix "scores" \
  --report-prefix "reports/corpus_scores" \
  --work-dir "${WORKDIR}/stream_work" \
  --model-dir "${WORKDIR}/student_model" \
  --chunk-files 50 \
  --prefetch-depth 2 \
  --world-size 4 \
  --token-budget 131072 \
  --max-batch-docs 2048 \
  --tok-workers 12 \
  --attn-impl flash_attention_2 \
  --compile \
  --download-workers 4 \
  --batch-timeout 900 \
  --download-retries 5 \
  --max-rate-mbps 800 \
  --upload-batch-size 50 \
  --upload-workers 4 \
  --public

cp \
  "${WORKDIR}/stream_work/report/corpus_scores_report.json" \
  "${WORKDIR}/stream_work/report/corpus_scores_report.md" \
  "${WORKDIR}/stream_work/streaming_score_summary.json" \
  "${LOG_DIR}/"

echo "STAGE_5_COMPLETED"
