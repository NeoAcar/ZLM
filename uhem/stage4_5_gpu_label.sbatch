#!/bin/bash
#SBATCH --job-name=zlm_stage4_5
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100x4q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
# Draft --time limit: confirm against measured HF speeds and obtain user approval before submission.
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
WORKDIR="/YEREL/${USER}_${SLURM_JOB_ID}"
mkdir -p \
  "${WORKDIR}/cache/hf" \
  "${WORKDIR}/scratch" \
  "${WORKDIR}/corpus" \
  "${WORKDIR}/elephant-1" \
  "${WORKDIR}/teacher_labels" \
  "${WORKDIR}/student_model" \
  "${WORKDIR}/scores" \
  "${WORKDIR}/corpus_scores_report"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false

PY="${HOME}/ZLM/uhem/.venv/bin/python"
TORCHRUN="${HOME}/ZLM/uhem/.venv/bin/torchrun"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage4_5_${SLURM_JOB_ID}"
mkdir -p "${LOG_DIR}"

echo "=== JOB INFO ==="
hostname
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h /YEREL

echo "=== DOWNLOAD TEACHER SAMPLE & ELEPHANT-1 ==="
"${PY}" - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="137N/zlm-turkish-pretrain",
    repo_type="dataset",
    allow_patterns=["teacher_sample/*.parquet", "teacher_sample/*/*.parquet"],
    local_dir="${WORKDIR}/corpus",
    max_workers=16,
)
snapshot_download(
    repo_id="baselabs/elephant-1",
    repo_type="model",
    local_dir="${WORKDIR}/elephant-1",
    max_workers=8,
)
PY

echo "=== STAGE 4A: 4-GPU ELEPHANT-1 TEACHER LABELING ==="
pids=()
for r in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${r}" "${PY}" "${REPO_ROOT}/scripts/label_teacher_elephant.py" \
    --input-dir "${WORKDIR}/corpus/teacher_sample" \
    --output-dir "${WORKDIR}/teacher_labels" \
    --model-path "${WORKDIR}/elephant-1" \
    --device "cuda:0" \
    --rank "${r}" \
    --world-size 4 \
    --batch-size 16 \
    --max-tokens 512 \
    --verify-docs 8 \
    --tol 0.03 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "${pid}"
done

rm -rf "${WORKDIR}/elephant-1"
"${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/teacher_labels" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "teacher_labels" \
  --batch-size 50 \
  --workers 8

echo "=== STAGE 4B: 4-GPU MODERNBERT-TR STUDENT TRAINING + L-BFGS CALIBRATION ==="
"${TORCHRUN}" --standalone --nproc_per_node=4 "${REPO_ROOT}/scripts/train_student_modernbert.py" \
  --sample-dir "${WORKDIR}/corpus/teacher_sample" \
  --labels-dir "${WORKDIR}/teacher_labels" \
  --output-dir "${WORKDIR}/student_model" \
  --base-model "ytu-ce-cosmos/modernbert-tr-base" \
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

rm -rf "${WORKDIR}/student_model/_tok_cache" "${WORKDIR}/corpus/teacher_sample" "${WORKDIR}/teacher_labels"
cp "${WORKDIR}/student_model/eval_report.json" "${WORKDIR}/student_model/eval_report.md" \
  "${WORKDIR}/student_model/calibration.json" "${WORKDIR}/student_model/student_config.json" "${LOG_DIR}/"

"${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/student_model" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "student_model" \
  --batch-size 50 \
  --workers 8

echo "=== STAGE 5: DOWNLOAD CLEAN CORPUS & 4-GPU PARALLEL SCORING ==="
"${PY}" - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="137N/zlm-turkish-pretrain",
    repo_type="dataset",
    allow_patterns=["clean/*.parquet"],
    local_dir="${WORKDIR}/corpus",
    max_workers=16,
)
PY

pids=()
for r in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${r}" "${PY}" "${REPO_ROOT}/scripts/score_corpus_modernbert.py" score \
    --input-dir "${WORKDIR}/corpus/clean" \
    --output-dir "${WORKDIR}/scores" \
    --model-dir "${WORKDIR}/student_model" \
    --device "cuda:0" \
    --rank "${r}" \
    --world-size 4 \
    --token-budget 65536 \
    --max-batch-docs 1024 \
    --tok-workers 8 \
    --attn-impl flash_attention_2 \
    --compile &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "${pid}"
done

rm -rf "${WORKDIR}/corpus/clean"

"${PY}" "${REPO_ROOT}/scripts/score_corpus_modernbert.py" report \
  --scores-dir "${WORKDIR}/scores" \
  --report-dir "${WORKDIR}/corpus_scores_report"
cp "${WORKDIR}/corpus_scores_report/corpus_scores_report.json" \
  "${WORKDIR}/corpus_scores_report/corpus_scores_report.md" "${LOG_DIR}/"

"${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/corpus_scores_report" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "reports/corpus_scores" \
  --batch-size 50 \
  --workers 8

"${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/scores" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "scores" \
  --batch-size 50 \
  --workers 8

echo "STAGE_4_5_COMPLETED"
