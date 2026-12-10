#!/bin/bash
#SBATCH --job-name=zlm_stage7_abl
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100x4q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --time=07:30:00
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
  "${WORKDIR}/data" \
  "${WORKDIR}/results"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy
export PYTHONUNBUFFERED=1

PY="${HOME}/ZLM/uhem/.venv/bin/python"
TORCHRUN="${HOME}/ZLM/uhem/.venv/bin/torchrun"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage7_abl_${SLURM_JOB_ID}"
mkdir -p "${LOG_DIR}"

TOTAL_TOKENS="${ZLM_ABL_TOKENS:-1500000000}"

echo "=== JOB INFO ==="
hostname
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h "${BASE_SCRATCH}"
echo "TOTAL_TOKENS=${TOTAL_TOKENS}"

echo "=== PREPARE ABLATION DATA ==="
"${PY}" "${REPO_ROOT}/scripts/run_stage7_ablations.py" prepare-data \
  --repo-id "137N/zlm-tokens-v2" \
  --output-dir "${WORKDIR}/data" \
  --min-train-tokens "${TOTAL_TOKENS}" \
  --download-workers 4 \
  --max-rate-mbps 800

run_wave() {
  local pids=()
  local gpu=0
  for name in "$@"; do
    echo "[wave] launching ${name} on GPU ${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${REPO_ROOT}/scripts/run_stage7_ablations.py" run-one \
      --name "${name}" \
      --data-dir "${WORKDIR}/data" \
      --output-dir "${WORKDIR}/results" \
      --total-tokens "${TOTAL_TOKENS}" \
      --global-batch-tokens 262144 \
      --micro-batch-blocks 8 \
      --seq-len 4096 \
      --muon-lr 0.002 \
      --adamw-lr 0.001 \
      --eval-every 500 \
      --eval-blocks 128 \
      --final-eval-blocks 512 \
      --log-every 100 \
      > "${LOG_DIR}/${name}.log" 2>&1 &
    pids+=($!)
    gpu=$((gpu + 1))
  done
  for pid in "${pids[@]}"; do
    wait "${pid}"
  done
}

echo "=== WAVE 1 (4 GPUs IN PARALLEL) ==="
run_wave baseline gated_attn value_residual mtp_k1
cp "${WORKDIR}/results/"*.json "${LOG_DIR}/"

echo "=== WAVE 2 (3 GPUs IN PARALLEL) ==="
run_wave nope_3to1 partial_rope_50 canon_conv4
cp "${WORKDIR}/results/"*.json "${LOG_DIR}/"

echo "=== SELECT WINNERS ==="
"${PY}" "${REPO_ROOT}/scripts/run_stage7_ablations.py" select-winners \
  --results-dir "${WORKDIR}/results"

echo "=== WAVE 3 (4x A100 DDP COMBINED VALIDATION) ==="
"${TORCHRUN}" --standalone --nproc_per_node=4 \
  "${REPO_ROOT}/scripts/run_stage7_ablations.py" run-one \
  --name combined \
  --winners-json "${WORKDIR}/results/winners.json" \
  --data-dir "${WORKDIR}/data" \
  --output-dir "${WORKDIR}/results" \
  --total-tokens "${TOTAL_TOKENS}" \
  --global-batch-tokens 262144 \
  --micro-batch-blocks 8 \
  --seq-len 4096 \
  --muon-lr 0.002 \
  --adamw-lr 0.001 \
  --eval-every 500 \
  --eval-blocks 128 \
  --final-eval-blocks 512 \
  --log-every 100 \
  > "${LOG_DIR}/combined.log" 2>&1

cp "${WORKDIR}/results/"*.json "${WORKDIR}/results/"*.md "${LOG_DIR}/"
cat "${LOG_DIR}/ablation_summary.md"
echo "STAGE_7_ABLATIONS_COMPLETED"
