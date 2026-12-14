#!/bin/bash
#SBATCH --job-name=zlm_bilge
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:a100:1
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

RUN_ROOT="${SLURM_SUBMIT_DIR}"
WORKDIR="/YEREL/${USER}_bilge_${SLURM_JOB_ID}"
PY="${HOME}/ZLM/uhem/.venv/bin/python"
STAGE0="${RUN_ROOT}/scripts/stage0_io.py"
PIPELINE="${RUN_ROOT}/scripts/prepare_bilge_pretraining.py"
CORPUS_REPO="137N/zlm-turkish-pretrain"
CORPUS_REV="1618e24b20ba30f5f41ebab5f71753765e97a6fc"
TOKENS_REPO="137N/zlm-tokens-v2"
TOKENS_REV="8c1acb7f906650d1afb6a889477fbcbdce091d7c"
OUTPUT_REPO="137N/zlm-bilge-extension"

test -d /YEREL
mkdir "${WORKDIR}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/cache/hf" "${WORKDIR}/scratch" "${WORKDIR}/reports"
export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export TORCHINDUCTOR_CACHE_DIR="${WORKDIR}/cache/inductor"
export TRITON_CACHE_DIR="${WORKDIR}/cache/triton"
export TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${RUN_ROOT}"

echo "=== PREFLIGHT ==="
"${RUN_ROOT}/zlm-prep" --version
"${PY}" - "${OUTPUT_REPO}" <<'PY'
import sys

from huggingface_hub import HfApi
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("This job requires a BF16 CUDA GPU.")
from flash_attn import flash_attn_varlen_func

api = HfApi()
repo = sys.argv[1]
api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
if api.dataset_info(repo).private:
    api.update_repo_settings(repo, private=False, repo_type="dataset")
if api.dataset_info(repo).private:
    raise RuntimeError("The output dataset repository must be public.")
PY

echo "=== STAGE INPUTS ==="
"${PY}" "${STAGE0}" download-repo \
  --repo-id "${CORPUS_REPO}" --revision "${CORPUS_REV}" \
  --allow-pattern "student_model/*" \
  --output-dir "${WORKDIR}/inputs" --cache-dir "${WORKDIR}/cache/student" \
  --workers 4 --max-rate-mbps 800
"${PY}" "${STAGE0}" download-repo \
  --repo-id "${TOKENS_REPO}" --revision "${TOKENS_REV}" \
  --allow-pattern "tokenizer/tokenizer.json" --allow-pattern "train/manifest.json" \
  --output-dir "${WORKDIR}/base_tokens" --cache-dir "${WORKDIR}/cache/tokenizer" \
  --workers 4 --max-rate-mbps 800
"${PY}" "${RUN_ROOT}/scripts/prepare_benchmarks.py" \
  --output "${WORKDIR}/benchmarks" --staging-dir "${WORKDIR}/bench_raw" --workers 8

"${PY}" - "${CORPUS_REPO}" "${CORPUS_REV}" "${WORKDIR}" <<'PY'
from pathlib import Path
import sys

from scripts.stage0_io import (
    download_repo_files_resilient, list_repo_prefix_files, plan_stream_batches,
)

repo, revision, directory = sys.argv[1:]
work = Path(directory)
files = list_repo_prefix_files(repo, "clean", revision=revision, suffix=".parquet")
if not files:
    raise RuntimeError("The pinned corpus revision has no clean reference shards.")
batches = plan_stream_batches(files, 25)
for index, batch in enumerate(batches, 1):
    print(f"[reference] batch={index}/{len(batches)} files={len(batch)}")
    download_repo_files_resilient(
        repo, batch, work / "inputs", work / "cache/reference", revision=revision,
    )
PY

echo "=== PREPARE BILGEM EXTENSION ==="
"${PY}" "${PIPELINE}" prepare \
  --work-dir "${WORKDIR}/bilge" --reference-clean "${WORKDIR}/inputs/clean" \
  --benchmarks "${WORKDIR}/benchmarks" --zlm-prep "${RUN_ROOT}/zlm-prep" \
  --threads "${SLURM_CPUS_PER_TASK}"

echo "=== SCORE BILGEM EXTENSION ==="
"${PY}" "${PIPELINE}" score \
  --work-dir "${WORKDIR}/bilge" --model-dir "${WORKDIR}/inputs/student_model" --device cuda:0

echo "=== TOKENIZE BILGEM EXTENSION ==="
TOKENIZERS_PARALLELISM=true "${PY}" "${PIPELINE}" tokenize \
  --work-dir "${WORKDIR}/bilge" --tokenizer "${WORKDIR}/base_tokens/tokenizer/tokenizer.json" \
  --base-train-manifest "${WORKDIR}/base_tokens/train/manifest.json"

echo "=== PUBLISH PUBLIC EXTENSION ==="
cp "${WORKDIR}/benchmarks/benchmarks_manifest.json" "${WORKDIR}/reports/"
cp "${WORKDIR}/bilge/clean/stage2-report."{json,md} "${WORKDIR}/reports/"
for source in bilge-math bilge-stories bilge-web; do
  cp "${WORKDIR}/bilge/stage1/${source}/stage1-report.json" \
    "${WORKDIR}/reports/${source}-stage1.json"
done
printf 'reference %s@%s\nbase tokens %s@%s\n' \
  "${CORPUS_REPO}" "${CORPUS_REV}" "${TOKENS_REPO}" "${TOKENS_REV}" > "${WORKDIR}/reports/revisions.txt"
"${PY}" "${STAGE0}" upload \
  --repo-id "${OUTPUT_REPO}" --local-dir "${WORKDIR}/reports" \
  --path-in-repo "runs/${SLURM_JOB_ID}/reports" --batch-size 8 --workers 4
"${PY}" "${STAGE0}" upload \
  --repo-id "${OUTPUT_REPO}" --local-dir "${WORKDIR}/bilge/tokens_v2" \
  --path-in-repo "runs/${SLURM_JOB_ID}/tokens_v2" --batch-size 8 --workers 4

echo "BILGE_PRETRAINING_COMPLETED repo=${OUTPUT_REPO} run=${SLURM_JOB_ID}"
