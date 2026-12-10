#!/bin/bash
#SBATCH --job-name=zlm_bench4a
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:25:00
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
  "${WORKDIR}/corpus" \
  "${WORKDIR}/elephant-1"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"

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

echo "=== DOWNLOAD TEST SHARD AND ELEPHANT-1 (800 Mbps IPv4) ==="
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "137N/zlm-turkish-pretrain" \
  --repo-type dataset \
  --allow-pattern "teacher_sample/test/*.parquet" \
  --output-dir "${WORKDIR}/corpus" \
  --cache-dir "${WORKDIR}/cache/dl_teacher" \
  --workers 4 \
  --max-rate-mbps 800
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "baselabs/elephant-1" \
  --repo-type model \
  --output-dir "${WORKDIR}/elephant-1" \
  --cache-dir "${WORKDIR}/cache/dl_elephant" \
  --workers 4 \
  --batch-timeout 1200 \
  --max-rate-mbps 800

echo "=== PRE-WARM ELEPHANT-1 KERNELS ON SINGLE GPU ==="
prewarm_elephant_kernels() {
  CUDA_VISIBLE_DEVICES=0 "${PY}" - <<PY
from qev.engine import DecisionEngine

eng = DecisionEngine("${WORKDIR}/elephant-1", device="cuda:0")
print(f"PREWARM_OK model_type={eng.info.model_type} fork_mode={eng.info.fork_mode}", flush=True)
PY
}
run_with_retry 3 prewarm_elephant_kernels

TEST_PARQUET="$(ls "${WORKDIR}/corpus/teacher_sample/test/"*.parquet | head -n 1)"
echo "TEST_PARQUET=${TEST_PARQUET}"

echo "=== BENCHMARK SWEEP (512 DOCS) ==="
TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=16 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
  "${PY}" "${REPO_ROOT}/scripts/bench_elephant_teacher.py" \
  --input-parquet "${TEST_PARQUET}" \
  --model-path "${WORKDIR}/elephant-1" \
  --device "cuda:0" \
  --docs 512 \
  --max-tokens 512 \
  --verify-docs 8 \
  --tol 0.03 \
  --variants "baseline:full:32,baseline:compact:32,slot_fastcache:compact:32,slot_fastcache:compact:64,slot_fastcache:compact:96,slot_fastcache:compact:128"

echo "=== ISOLATED STRESS TEST: slot_fastcache:compact:160 ==="
TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=16 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
  "${PY}" "${REPO_ROOT}/scripts/bench_elephant_teacher.py" \
  --input-parquet "${TEST_PARQUET}" \
  --model-path "${WORKDIR}/elephant-1" \
  --device "cuda:0" \
  --docs 512 \
  --max-tokens 512 \
  --verify-docs 8 \
  --tol 0.03 \
  --variants "slot_fastcache:compact:160" || echo "VARIANT_FAILED: slot_fastcache:compact:160"

echo "=== ISOLATED COMPILE TEST: compile:compact:64 ==="
TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=16 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
  "${PY}" "${REPO_ROOT}/scripts/bench_elephant_teacher.py" \
  --input-parquet "${TEST_PARQUET}" \
  --model-path "${WORKDIR}/elephant-1" \
  --device "cuda:0" \
  --docs 512 \
  --max-tokens 512 \
  --verify-docs 8 \
  --tol 0.03 \
  --variants "compile:compact:64" || echo "VARIANT_FAILED: compile:compact:64"

echo "BENCH_COMPLETED"
