#!/bin/bash
#SBATCH --job-name=zlm_bench_1b
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --time=05:00:00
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
WORKDIR="${BASE_SCRATCH}/${USER}_bench_${SLURM_JOB_ID}"
mkdir -p "${WORKDIR}/scratch" "${WORKDIR}/runs"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export PYTHONUNBUFFERED=1

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"
QUEUE_DIR="${REPO_ROOT}/bench_queue"
REF_DIR="${REPO_ROOT}/bench_ref"
mkdir -p "${QUEUE_DIR}" "${REF_DIR}"

if [[ ! -f "${REF_DIR}/model_v2.py" ]]; then
  cp "${REPO_ROOT}/scripts/model_v2.py" "${REF_DIR}/model_v2.py"
fi

echo "=== BENCH WORKER INFO ==="
hostname
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h "${BASE_SCRATCH}"
echo "QUEUE_DIR=${QUEUE_DIR}"
echo "REF_MODEL=${REF_DIR}/model_v2.py"

"${PY}" "${REPO_ROOT}/scripts/altay_bench_worker.py" \
  --queue-dir "${QUEUE_DIR}" \
  --bench-script "${REPO_ROOT}/scripts/bench_zlm_1b.py" \
  --ref-model "${REF_DIR}/model_v2.py" \
  --scratch-root "${WORKDIR}/runs" \
  --python-exe "${PY}" \
  --device cuda:0 \
  --poll-interval 0.5
