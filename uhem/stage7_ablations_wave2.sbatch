#!/bin/bash
#SBATCH --job-name=zlm_stage7_w2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100x4q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --time=06:30:00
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
  "${WORKDIR}/cache/inductor" \
  "${WORKDIR}/cache/triton" \
  "${WORKDIR}/scratch" \
  "${WORKDIR}/data"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export TORCHINDUCTOR_CACHE_DIR="${WORKDIR}/cache/inductor"
export TRITON_CACHE_DIR="${WORKDIR}/cache/triton"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy
export PYTHONUNBUFFERED=1

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage7_abl_w2_${SLURM_JOB_ID}"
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

VARIANTS=(nope_3to1 canon_conv4 vr_mtp gated_vr_mtp)
pids=()
for gpu in 0 1 2 3; do
  name="${VARIANTS[$gpu]}"
  echo "[wave2] launching ${name} on GPU ${gpu} (compile + mb=16 + chunk=8192)"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${REPO_ROOT}/scripts/run_stage7_ablations.py" run-one \
    --name "${name}" \
    --data-dir "${WORKDIR}/data" \
    --output-dir "${LOG_DIR}" \
    --total-tokens "${TOTAL_TOKENS}" \
    --global-batch-tokens 262144 \
    --micro-batch-blocks 16 \
    --chunk-tokens 8192 \
    --compile \
    --seq-len 4096 \
    --muon-lr 0.002 \
    --adamw-lr 0.001 \
    --eval-every 500 \
    --eval-blocks 128 \
    --final-eval-blocks 512 \
    --log-every 100 \
    > "${LOG_DIR}/${name}.log" 2>&1 &
  pids+=($!)
done

for pid in "${pids[@]}"; do
  wait "${pid}"
done

echo "STAGE_7_WAVE2_COMPLETED"
