"""Prepare, score, and tokenize the three BILGEM synthetic sources as a corpus extension."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .stage0_io import BILGE_SOURCES
else:
    from stage0_io import BILGE_SOURCES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("prepare", help="Run Stages 0–3 against a local clean reference corpus")
    prepare.add_argument("--zlm-prep", type=Path, required=True)
    prepare.add_argument("--reference-clean", type=Path, required=True)
    prepare.add_argument("--benchmarks", type=Path, required=True)
    prepare.add_argument("--threads", type=int, required=True)
    score = stages.add_parser("score", help="Run Stage 5 with the existing ModernBERT scorer")
    score.add_argument("--model-dir", type=Path, required=True)
    score.add_argument("--device", required=True)
    score.add_argument("--rank", type=int, default=0)
    score.add_argument("--world-size", type=int, default=1)
    tokenize = stages.add_parser("tokenize", help="Run Stage 6.5 and report separate token shards")
    tokenize.add_argument("--tokenizer", type=Path, required=True)
    tokenize.add_argument("--base-train-manifest", type=Path, required=True)
    for stage in (prepare, score, tokenize):
        stage.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    scripts = Path(__file__).resolve().parent
    work = args.work_dir
    clean = work / "clean"
    scores = work / "scores"
    if args.stage != "prepare" and not (clean / "stage2-report.json").is_file():
        parser.error("The prepare stage must finish before scoring or tokenization")
    if args.stage == "prepare":
        if args.threads <= 0:
            parser.error("--threads must be positive")
        if not args.zlm_prep.is_file():
            parser.error("The zlm-prep executable must exist")
        if not args.benchmarks.is_dir() or not any(
            path.suffix in {".jsonl", ".parquet"} for path in args.benchmarks.rglob("*") if path.is_file()
        ):
            parser.error("--benchmarks must contain the prepared benchmark files")
        if not args.reference_clean.is_dir() or not any(args.reference_clean.rglob("*.parquet")):
            parser.error("--reference-clean must contain the existing clean Parquet shards")
        if work.resolve().is_relative_to(args.reference_clean.resolve()):
            parser.error("The work directory must be outside the read-only reference directory")
        if clean.exists() and any(clean.iterdir()):
            parser.error("The clean output directory must be empty")
        stage1 = work / "stage1"
        subprocess.run([
            sys.executable, str(scripts / "stage0_io.py"), "stream-clean-all",
            "--sources", *BILGE_SOURCES,
            "--raw-root", str(work / "raw"), "--output-root", str(stage1),
            "--zlm-prep", str(args.zlm_prep.resolve()), "--threads", str(args.threads),
            "--workers", "4", "--max-rate-mbps", "800", "--batch-timeout", "900",
        ], check=True)
        subprocess.run([
            str(args.zlm_prep.resolve()), "dedup",
            "--input", *(str(stage1 / source) for source in BILGE_SOURCES),
            "--reference", str(args.reference_clean), "--output", str(clean),
            "--work-dir", str(work / "dedup_work"), "--benchmarks", str(args.benchmarks),
            "--mask-pii", "--threads", str(args.threads),
        ], check=True)
    elif args.stage == "score":
        if not 0 <= args.rank < args.world_size:
            parser.error("Expected 0 <= rank < world size")
        subprocess.run([
            sys.executable, str(scripts / "score_corpus_modernbert.py"), "score",
            "--input-dir", str(clean), "--output-dir", str(scores),
            "--model-dir", str(args.model_dir), "--device", args.device,
            "--rank", str(args.rank), "--world-size", str(args.world_size),
            "--token-budget", "131072", "--max-batch-docs", "2048", "--tok-workers", "12",
            "--attn-impl", "flash_attention_2", "--compile",
        ], check=True)
    else:
        base = json.loads(args.base_train_manifest.read_text(encoding="utf-8"))
        tokenizer_sha256 = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
        if base.get("tokenizer_sha256") != tokenizer_sha256:
            parser.error("The tokenizer hash differs from the base training manifest")
        clean_shards = {path.name for path in clean.glob("*.parquet")}
        score_shards = {path.name for path in scores.glob("*.parquet")}
        if not clean_shards or clean_shards != score_shards:
            parser.error("Every clean shard must have a matching score shard")
        output = work / "tokens_v2"
        if output.exists():
            parser.error("Token output already exists")
        with TemporaryDirectory(prefix=".bilge-tokens-", dir=work) as temp:
            staged = Path(temp) / "tokens_v2"
            subprocess.run([
                sys.executable, str(scripts / "tokenize_corpus_v2.py"), "tokenize-local",
                "--clean-dir", str(clean), "--scores-dir", str(scores),
                "--tokenizer", str(args.tokenizer), "--output-dir", str(staged),
            ], check=True)
            staged.rename(output)


if __name__ == "__main__":
    main()
