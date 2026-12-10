#!/bin/bash
#SBATCH --job-name=zlm_smoke4b
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:10:00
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
  "${WORKDIR}/modernbert-tr-base" \
  "${WORKDIR}/student_model" \
  "${WORKDIR}/smoke_stage5/in" \
  "${WORKDIR}/smoke_stage5/out"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false

PY="${HOME}/ZLM/uhem/.venv/bin/python"
REPO_ROOT="${HOME}/ZLM"
TEACHER_LABELS_DIR="${REPO_ROOT}/checkpoints/teacher_labels"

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

echo "=== DOWNLOAD SMALL SUBSET + MODERNBERT-TR-BASE (800 Mbps IPv4) ==="
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "137N/zlm-turkish-pretrain" \
  --repo-type dataset \
  --allow-pattern "teacher_sample/train/shard_00000.parquet" \
  --allow-pattern "teacher_sample/cal/*.parquet" \
  --allow-pattern "teacher_sample/test/*.parquet" \
  --output-dir "${WORKDIR}/corpus" \
  --cache-dir "${WORKDIR}/cache/dl_teacher" \
  --workers 4 \
  --max-rate-mbps 800
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" download-repo \
  --repo-id "ytu-ce-cosmos/modernbert-tr-base" \
  --repo-type model \
  --output-dir "${WORKDIR}/modernbert-tr-base" \
  --cache-dir "${WORKDIR}/cache/dl_modernbert" \
  --workers 4 \
  --max-rate-mbps 800

echo "=== STAGE 4B SMOKE TEST (1x A100, 2048 TRAIN / 512 CAL / 512 TEST, OFFLINE) ==="
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "${PY}" "${REPO_ROOT}/scripts/train_student_modernbert.py" \
  --sample-dir "${WORKDIR}/corpus/teacher_sample" \
  --labels-dir "${TEACHER_LABELS_DIR}" \
  --output-dir "${WORKDIR}/student_model" \
  --base-model "${WORKDIR}/modernbert-tr-base" \
  --attn-impl flash_attention_2 \
  --max-tokens 512 \
  --head-hidden-dim 512 \
  --dropout 0.1 \
  --per-device-batch 64 \
  --global-batch 64 \
  --head-warmup-epochs 0.1 \
  --head-warmup-lr 5e-4 \
  --epochs 0.25 \
  --top-lr 3e-5 \
  --head-lr 1.5e-4 \
  --llrd 0.95 \
  --warmup-ratio 0.05 \
  --weight-decay 0.01 \
  --grad-clip 1.0 \
  --tok-workers 8 \
  --max-train-docs 2048 \
  --max-eval-docs 512 \
  --seed 137

cat "${WORKDIR}/student_model/eval_report.md"

echo "=== STAGE 5 COMPATIBILITY CHECK (FA-2 + torch.compile + 256 DOCS, OFFLINE) ==="
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "${PY}" - <<PY
from pathlib import Path
import sys
import pyarrow.parquet as pq
import torch

sys.path.insert(0, "${REPO_ROOT}/scripts")
import score_corpus_modernbert as scm

test_src = sorted(Path("${WORKDIR}/corpus/teacher_sample/test").glob("*.parquet"))[0]
slice_path = Path("${WORKDIR}/smoke_stage5/in/shard_00000.parquet")
tbl = pq.read_table(test_src).slice(0, 256)
pq.write_table(tbl, slice_path)

dev = torch.device("cuda:0")
model_dir = Path("${WORKDIR}/student_model")
model, cal, tok, max_tok = scm.load_student_model(model_dir, dev, attn_impl="flash_attention_2")
assert not getattr(model.backbone, "use_kernels", True), "use_kernels must be False"
run_model = torch.compile(model, dynamic=True)
pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
n_scored = scm._score_shards_with_loaded_model(
    [slice_path],
    Path("${WORKDIR}/smoke_stage5/out"),
    model_dir,
    run_model,
    cal,
    tok,
    max_tok,
    pad_id,
    dev,
    rank=0,
    token_budget=32768,
    max_batch_docs=256,
    tok_workers=4,
    pool=None,
)
assert n_scored == 256, f"Expected 256 scored docs, got {n_scored}"
print(f"STAGE5_COMPAT_OK scored={n_scored} use_kernels={model.backbone.use_kernels}", flush=True)
PY

echo "SMOKE_4B_AND_5_OK"
