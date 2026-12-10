#!/bin/bash
#SBATCH --job-name=zlm_stage0_3
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
ulimit -n 4096 || true

export PATH="${HOME}/.local/bin:${PATH}"
WORKDIR="/YEREL/${USER}_${SLURM_JOB_ID}"
mkdir -p \
  "${WORKDIR}/cache/hf" \
  "${WORKDIR}/scratch" \
  "${WORKDIR}/bench_raw" \
  "${WORKDIR}/benchmarks" \
  "${WORKDIR}/raw" \
  "${WORKDIR}/stage1" \
  "${WORKDIR}/dedup_work" \
  "${WORKDIR}/reports"
trap 'rm -rf "${WORKDIR}"' EXIT

export TMPDIR="${WORKDIR}/scratch"
export HF_HOME="${WORKDIR}/cache/hf"
export HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"
export UV_LINK_MODE=copy

PY="${HOME}/ZLM/uhem/.venv/bin/python"
ZLM_PREP="${HOME}/ZLM/bin/zlm-prep"
REPO_ROOT="${HOME}/ZLM"
LOG_DIR="${HOME}/ZLM/logs/stage0_3_${SLURM_JOB_ID}"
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
df -h /YEREL
"${ZLM_PREP}" --version

echo "=== STAGE 0A: PREPARE 14 BENCHMARKS ==="
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/prepare_benchmarks.py" \
  --output "${WORKDIR}/benchmarks" \
  --staging-dir "${WORKDIR}/bench_raw" \
  --workers 8
rm -rf "${WORKDIR}/bench_raw"
cp "${WORKDIR}/benchmarks/benchmarks_manifest.json" "${WORKDIR}/reports/benchmarks_manifest.json"
cp "${WORKDIR}/benchmarks/benchmarks_manifest.json" "${LOG_DIR}/benchmarks_manifest.json"

echo "=== STAGE 0B + 1 UNIFIED STREAMING: finewiki -> academic-theses -> finepdfs -> tascib ==="
"${PY}" "${REPO_ROOT}/scripts/stage0_io.py" stream-clean-all \
  --sources finewiki academic-theses finepdfs tascib \
  --raw-root "${WORKDIR}/raw" \
  --output-root "${WORKDIR}/stage1" \
  --zlm-prep "${ZLM_PREP}" \
  --prefetch-depth 3 \
  --workers 4 \
  --max-rate-mbps 800 \
  --batch-timeout 900 \
  --download-retries 5 \
  --shard-rows 100000 \
  --seed 137 \
  --threads 64

rm -rf "${WORKDIR}/cache/hf/xet"
for source in finewiki academic-theses finepdfs tascib; do
  mkdir -p "${WORKDIR}/reports/stage1_${source}" "${LOG_DIR}/stage1_${source}"
  cp "${WORKDIR}/stage1/${source}/stage1-report.json" "${WORKDIR}/stage1/${source}/stage1-report.md" \
    "${WORKDIR}/reports/stage1_${source}/"
  cp "${WORKDIR}/stage1/${source}/stage1-report.json" "${WORKDIR}/stage1/${source}/stage1-report.md" \
    "${LOG_DIR}/stage1_${source}/"
done

echo "=== STAGE 2 + 3: DEDUP + 13-GRAM DECONTAM + SYNTHETIC PII ==="
"${ZLM_PREP}" dedup \
  --input \
    "${WORKDIR}/stage1/finewiki" \
    "${WORKDIR}/stage1/academic-theses" \
    "${WORKDIR}/stage1/finepdfs" \
    "${WORKDIR}/stage1/tascib" \
  --output "${WORKDIR}/clean" \
  --work-dir "${WORKDIR}/dedup_work" \
  --buckets 256 \
  --seed 137 \
  --shard-rows 100000 \
  --benchmarks "${WORKDIR}/benchmarks" \
  --mask-pii \
  --threads 64

rm -rf "${WORKDIR}/stage1" "${WORKDIR}/dedup_work" "${WORKDIR}/benchmarks"
mv "${WORKDIR}/clean/stage2-report.json" "${WORKDIR}/reports/stage2-report.json"
mv "${WORKDIR}/clean/stage2-report.md" "${WORKDIR}/reports/stage2-report.md"
cp "${WORKDIR}/reports/stage2-report.json" "${WORKDIR}/reports/stage2-report.md" "${LOG_DIR}/"

echo "=== STAGE 4 PREP: STRATIFIED 600K TEACHER SAMPLE ==="
"${PY}" "${REPO_ROOT}/scripts/sample_teacher_subset.py" \
  --input "${WORKDIR}/clean" \
  --output "${WORKDIR}/teacher_sample" \
  --seed 137 \
  --shard-rows 100000 \
  --train-count 560000 \
  --cal-count 20000 \
  --test-count 20000

mv "${WORKDIR}/teacher_sample/teacher_sample_report.json" "${WORKDIR}/reports/teacher_sample_report.json"
cp "${WORKDIR}/reports/teacher_sample_report.json" "${LOG_DIR}/teacher_sample_report.json"

echo "=== UPLOAD ARTIFACTS TO 137N/zlm-turkish-pretrain ==="
run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/reports" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "reports" \
  --batch-size 50 \
  --workers 8 \
  --public

run_with_retry 3 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/teacher_sample" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "teacher_sample" \
  --batch-size 50 \
  --workers 8 \
  --public

run_with_retry 5 "${PY}" "${REPO_ROOT}/scripts/stage0_io.py" upload \
  --local-dir "${WORKDIR}/clean" \
  --repo-id "137N/zlm-turkish-pretrain" \
  --path-in-repo "clean" \
  --batch-size 50 \
  --workers 8 \
  --public

echo "STAGE_0_3_COMPLETED"
