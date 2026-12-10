#!/bin/bash
#SBATCH --job-name=zlm_stage4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100x4q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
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
  "${WORKDIR}/cache/wandb" \
  "${WORKDIR}/wandb" \
  "${WORKDIR}/scratch" \
  "${WORKDIR}/corpus" \
  "${WORKDIR}/elephant-1" \
  "${WORKDIR}/modernbert-tr-base" \
  "${WORKDIR}/student_model"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false
export WANDB_DIR="${WORKDIR}/wandb"
export WANDB_CACHE_DIR="${WORKDIR}/cache/wandb"
export WANDB_MODE="online"

PY="${HOME}/ZLM/uhem/.venv/bin/python"
TORCHRUN="${HOME}/ZLM/uhem/.venv/bin/torchrun"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage4_${SLURM_JOB_ID}"
TEACHER_LABELS_DIR="${REPO_ROOT}/checkpoints/teacher_labels"
mkdir -p "${LOG_DIR}" "${TEACHER_LABELS_DIR}"
find "${TEACHER_LABELS_DIR}" -name '*.parquet.partial' -delete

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

echo "=== DOWNLOAD TEACHER SAMPLE, ELEPHANT-1, AND MODERNBERT-TR-BASE (800 Mbps IPv4) ==="
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "137N/zlm-turkish-pretrain" \
  --repo-type dataset \
  --allow-pattern "teacher_sample/*.parquet" \
  --allow-pattern "teacher_sample/*/*.parquet" \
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
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "ytu-ce-cosmos/modernbert-tr-base" \
  --repo-type model \
  --output-dir "${WORKDIR}/modernbert-tr-base" \
  --cache-dir "${WORKDIR}/cache/dl_modernbert" \
  --workers 4 \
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

echo "=== STAGE 4A: 4-GPU ELEPHANT-1 TEACHER LABELING ==="
pids=()
for r in 0 1 2 3; do
  TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=16 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="${r}" "${PY}" "${REPO_ROOT}/scripts/label_teacher_elephant.py" \
    --input-dir "${WORKDIR}/corpus/teacher_sample" \
    --output-dir "${TEACHER_LABELS_DIR}" \
    --model-path "${WORKDIR}/elephant-1" \
    --device "cuda:0" \
    --rank "${r}" \
    --world-size 4 \
    --batch-size 32 \
    --max-tokens 512 \
    --verify-docs 8 \
    --tol 0.03 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "${pid}"
done

rm -rf "${WORKDIR}/elephant-1"
du -sh "${TEACHER_LABELS_DIR}"
run_with_retry 5 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${TEACHER_LABELS_DIR}" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "teacher_labels" \
  --batch-size 50 \
  --workers 8 \
  --public

echo "=== STAGE 4B: 4-GPU MODERNBERT-TR STUDENT TRAINING + L-BFGS CALIBRATION ==="
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "${TORCHRUN}" --standalone --nproc_per_node=4 "${REPO_ROOT}/scripts/train_student_modernbert.py" \
  --sample-dir "${WORKDIR}/corpus/teacher_sample" \
  --labels-dir "${TEACHER_LABELS_DIR}" \
  --output-dir "${WORKDIR}/student_model" \
  --base-model "${WORKDIR}/modernbert-tr-base" \
  --attn-impl flash_attention_2 \
  --max-tokens 512 \
  --head-hidden-dim 512 \
  --dropout 0.1 \
  --per-device-batch 128 \
  --global-batch 512 \
  --head-warmup-epochs 0.15 \
  --head-warmup-lr 5e-4 \
  --epochs 3.0 \
  --top-lr 3e-5 \
  --head-lr 1.5e-4 \
  --llrd 0.95 \
  --warmup-ratio 0.05 \
  --weight-decay 0.01 \
  --grad-clip 1.0 \
  --tok-workers 16 \
  --seed 137 \
  --wandb-project "zlm-labeler"

rm -rf \
  "${WORKDIR}/student_model/_tok_cache" \
  "${WORKDIR}/corpus/teacher_sample" \
  "${WORKDIR}/modernbert-tr-base"
cp \
  "${WORKDIR}/student_model/eval_report.json" \
  "${WORKDIR}/student_model/eval_report.md" \
  "${WORKDIR}/student_model/calibration.json" \
  "${WORKDIR}/student_model/student_config.json" \
  "${LOG_DIR}/"

run_with_retry 5 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/student_model" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "student_model" \
  --batch-size 50 \
  --workers 8 \
  --public

rm -rf "${TEACHER_LABELS_DIR}"
echo "STAGE_4_COMPLETED"
