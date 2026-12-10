"""Label the 600K teacher subset with baselabs/elephant-1 on multi-GPU shards."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

if __package__:
    from .label_common import (
        GENRE_LABELS,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        build_elephant_questions,
        extract_excerpt_texts_with_lengths,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import (
        GENRE_LABELS,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        build_elephant_questions,
        extract_excerpt_texts_with_lengths,
    )

LABEL_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.uint64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("word_len", pa.uint32(), nullable=False),
        pa.field("quality_score", pa.float32(), nullable=False),
        pa.field("quality_probs", pa.list_(pa.float32(), len(QUALITY_LEVELS)), nullable=False),
        pa.field("nsfw_prob", pa.float32(), nullable=False),
        pa.field("genre_probs", pa.list_(pa.float32(), len(GENRE_LABELS)), nullable=False),
        pa.field("topic_probs", pa.list_(pa.float32(), len(TOPIC_LABELS)), nullable=False),
    ]
)


def build_left_padded_block_ids(
    prefix_lens: Sequence[int],
    max_prefix: int,
    suffix_lens: Sequence[int],
    max_suffix: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Build block_sequence_ids: -1 left pad, 0 prefix, 1 active suffix, -1 right pad."""
    total_width = max_prefix + max_suffix
    batch_size = len(prefix_lens)
    if batch_size != len(suffix_lens):
        raise ValueError("prefix_lens and suffix_lens must have equal length")

    pos = torch.arange(total_width, device=device, dtype=torch.long).unsqueeze(0)
    p = torch.tensor(list(prefix_lens), device=device, dtype=torch.long).unsqueeze(1)
    s = torch.tensor(list(suffix_lens), device=device, dtype=torch.long).unsqueeze(1)
    left_pad = max_prefix - p

    in_prefix = (pos >= left_pad) & (pos < max_prefix)
    in_suffix = (pos >= max_prefix) & (pos < max_prefix + s)
    out = torch.full((batch_size, total_width), -1, device=device, dtype=torch.long)
    out = torch.where(in_prefix, 0, out)
    out = torch.where(in_suffix, 1, out)
    return out


class BatchedDecisionRunner:
    """Run multi-document batched prefill + per-question zero-padding readout via OneJev."""

    STATE_SENTINEL = "<<<ZLM_STATE_SENTINEL>>>"
    SUFFIX_SENTINEL = "<<<ZLM_SUFFIX_SENTINEL>>>"

    def __init__(self, engine: Any, questions: dict[str, dict[str, Any]]) -> None:
        from qev.prompt import render_question
        from qev.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion

        if engine.readout.head is not None:
            raise ValueError("BatchedDecisionRunner supports slot_lm readout only")

        self.engine = engine
        self.questions = questions
        model_map = {"score": ScoreQuestion, "noul": NoulQuestion, "choice": ChoiceQuestion}
        self.qids = list(questions.keys())
        self.rendered = [
            render_question(
                qid,
                model_map[spec["type"]](**spec),
                style=engine.style,
            )
            for qid, spec in questions.items()
        ]

        tmpl = engine._render_prompt(self.STATE_SENTINEL, self.SUFFIX_SENTINEL)
        state_idx = tmpl.index(self.STATE_SENTINEL)
        suf_idx = tmpl.index(self.SUFFIX_SENTINEL)
        self._prefix_before_state = tmpl[:state_idx]
        self._prefix_after_state = tmpl[state_idx + len(self.STATE_SENTINEL) : suf_idx]

        probe_text = "ZLM probe text."
        probe_prefix, fixed_suffixes, _ = engine._split(probe_text, self.rendered)
        fast_probe = engine.tokenizer.encode(
            f"{self._prefix_before_state}{probe_text}{self._prefix_after_state}",
            add_special_tokens=False,
        )
        if fast_probe != probe_prefix:
            raise RuntimeError("Fast prefix template diverged from engine._split")

        dev = engine.device
        self._fixed_suffix_ids: list[list[int]] = fixed_suffixes
        self._fixed_suffix_tensors = [
            torch.tensor([suf], dtype=torch.long, device=dev) for suf in fixed_suffixes
        ]
        self._slot_ids_t = [
            torch.tensor(engine.slot_ids[: rq.n_slots], dtype=torch.long, device=dev)
            for rq in self.rendered
        ]
        self._temps: list[float] = []
        self._nsfw_yes_idx = 0
        self._genre_perm: list[int] = []
        self._topic_perm: list[int] = []
        for qid, rq in zip(self.qids, self.rendered):
            temp = float(engine.calibration.temperature(rq.kind, len(rq.labels)))
            if temp <= 0:
                raise ValueError(f"Calibration temperature must be positive for {qid}, got {temp}")
            self._temps.append(temp)
            if qid == "nsfw":
                self._nsfw_yes_idx = rq.labels.index("yes")
            elif qid == "genre":
                self._genre_perm = [rq.labels.index(name) for name in GENRE_LABELS]
            elif qid == "topic":
                self._topic_perm = [rq.labels.index(name) for name in TOPIC_LABELS]

    def _blocks_ctx(self, block_ids: torch.Tensor):
        import contextlib
        from qev import readout as ro

        if not self.engine.readout.config.noncausal:
            return contextlib.nullcontext()
        return ro.blocks(block_ids)

    def score_batch(self, excerpts: Sequence[str]) -> dict[str, np.ndarray]:
        """Return calibrated soft probabilities for quality, nsfw, genre, and topic."""
        if not excerpts:
            raise ValueError("excerpts batch must be non-empty")

        dev = self.engine.device
        batch_size = len(excerpts)
        num_questions = len(self.rendered)

        prefix_texts = [f"{self._prefix_before_state}{ex}{self._prefix_after_state}" for ex in excerpts]
        prefixes = self.engine.tokenizer(
            prefix_texts,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )["input_ids"]
        prefix_lens = [len(p) for p in prefixes]
        max_prefix = max(prefix_lens)

        non_blocking = dev.type == "cuda"
        pref_ids_cpu = torch.full((batch_size, max_prefix), self.engine.pad_id, dtype=torch.long)
        pref_mask_cpu = torch.zeros((batch_size, max_prefix), dtype=torch.long)
        pref_pos_cpu = torch.zeros((batch_size, max_prefix), dtype=torch.long)

        for row, p_ids in enumerate(prefixes):
            p_len = len(p_ids)
            pad_l = max_prefix - p_len
            pref_ids_cpu[row, pad_l:] = torch.as_tensor(p_ids, dtype=torch.long)
            pref_mask_cpu[row, pad_l:] = 1
            pref_pos_cpu[row, pad_l:] = torch.arange(p_len, dtype=torch.long)

        pref_ids = pref_ids_cpu.to(dev, non_blocking=non_blocking)
        pref_mask = pref_mask_cpu.to(dev, non_blocking=non_blocking)
        pref_pos = pref_pos_cpu.to(dev, non_blocking=non_blocking)
        pref_blocks = build_left_padded_block_ids(prefix_lens, max_prefix, [0] * batch_size, 0, dev)
        prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.long, device=dev)

        quality_probs = np.zeros((batch_size, len(QUALITY_LEVELS)), dtype=np.float32)
        nsfw_probs = np.zeros((batch_size,), dtype=np.float32)
        genre_probs = np.zeros((batch_size, len(GENRE_LABELS)), dtype=np.float32)
        topic_probs = np.zeros((batch_size, len(TOPIC_LABELS)), dtype=np.float32)

        with torch.inference_mode():
            with self._blocks_ctx(pref_blocks):
                pref_out = self.engine.model(
                    input_ids=pref_ids,
                    attention_mask=pref_mask,
                    position_ids=pref_pos,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
            base_cache = pref_out.past_key_values
            del pref_out

            for q_idx, qid in enumerate(self.qids):
                q_cache = copy.deepcopy(base_cache) if q_idx + 1 < num_questions else base_cache
                s_len = len(self._fixed_suffix_ids[q_idx])
                suf_ids = self._fixed_suffix_tensors[q_idx].expand(batch_size, s_len)
                suf_mask = torch.cat(
                    [pref_mask, torch.ones((batch_size, s_len), dtype=torch.long, device=dev)],
                    dim=1,
                )
                suf_pos = prefix_lens_t.unsqueeze(1) + torch.arange(s_len, dtype=torch.long, device=dev).unsqueeze(0)
                suf_blocks = build_left_padded_block_ids(prefix_lens, max_prefix, [s_len] * batch_size, s_len, dev)
                with self._blocks_ctx(suf_blocks):
                    suf_out = self.engine.model(
                        input_ids=suf_ids,
                        attention_mask=suf_mask,
                        position_ids=suf_pos,
                        past_key_values=q_cache,
                        use_cache=True,
                        return_dict=True,
                        logits_to_keep=1,
                    )
                sel_logits = suf_out.logits[:, -1, :].float().index_select(-1, self._slot_ids_t[q_idx])
                probs = torch.softmax(sel_logits / self._temps[q_idx], dim=-1).cpu().numpy().astype(np.float32)
                if qid == "quality":
                    quality_probs = probs
                elif qid == "nsfw":
                    nsfw_probs = probs[:, self._nsfw_yes_idx]
                elif qid == "genre":
                    genre_probs = probs[:, self._genre_perm]
                elif qid == "topic":
                    topic_probs = probs[:, self._topic_perm]
                del suf_out, q_cache

        return {
            "quality": quality_probs,
            "nsfw": nsfw_probs,
            "genre": genre_probs,
            "topic": topic_probs,
        }

    def verify_against_reference(self, sample_texts: Sequence[str], max_abs_diff_tol: float = 0.03) -> float:
        """Compare batched predictions against DecisionEngine.decide() before bulk labeling."""
        from qev.schema import SystemOneRequest

        batched = self.score_batch(sample_texts)
        max_diff = 0.0
        for idx, text in enumerate(sample_texts):
            resp, _ = self.engine.decide(SystemOneRequest(state=text, questions=self.questions))
            ref_q = [float(resp.answers["quality"].probabilities[str(i)]) for i in range(len(QUALITY_LEVELS))]
            ref_n = float(resp.answers["nsfw"].noul)
            ref_g = [float(resp.answers["genre"].probabilities[k]) for k in GENRE_LABELS]
            ref_t = [float(resp.answers["topic"].probabilities[k]) for k in TOPIC_LABELS]

            max_diff = max(
                max_diff,
                float(np.max(np.abs(batched["quality"][idx] - np.asarray(ref_q)))),
                abs(float(batched["nsfw"][idx]) - ref_n),
                float(np.max(np.abs(batched["genre"][idx] - np.asarray(ref_g)))),
                float(np.max(np.abs(batched["topic"][idx] - np.asarray(ref_t)))),
            )
        if max_diff > max_abs_diff_tol:
            raise RuntimeError(
                f"Batched elephant-1 verification failed: max |diff|={max_diff:.5f} > tol={max_abs_diff_tol:.5f}"
            )
        return max_diff


def _discover_shards(input_dir: Path) -> list[tuple[str, Path]]:
    shards: list[tuple[str, Path]] = []
    for split in ("train", "cal", "test"):
        split_dir = input_dir / split
        if not split_dir.is_dir():
            continue
        for path in sorted(split_dir.glob("*.parquet")):
            shards.append((split, path))
    return shards


def _write_label_shard(
    out_path: Path,
    meta: dict[str, list[Any]],
    preds: dict[str, np.ndarray],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores = np.arange(len(QUALITY_LEVELS), dtype=np.float32)
    q_scores = (preds["quality"] @ scores).astype(np.float32)

    q_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(preds["quality"].reshape(-1), type=pa.float32()),
        len(QUALITY_LEVELS),
    )
    g_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(preds["genre"].reshape(-1), type=pa.float32()),
        len(GENRE_LABELS),
    )
    t_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(preds["topic"].reshape(-1), type=pa.float32()),
        len(TOPIC_LABELS),
    )

    table = pa.Table.from_arrays(
        [
            pa.array(meta["doc_id"], type=pa.uint64()),
            pa.array(meta["source"], type=pa.string()),
            pa.array(meta["split"], type=pa.string()),
            pa.array(meta["word_len"], type=pa.uint32()),
            pa.array(q_scores, type=pa.float32()),
            q_arr,
            pa.array(preds["nsfw"].astype(np.float32), type=pa.float32()),
            g_arr,
            t_arr,
        ],
        schema=LABEL_SCHEMA,
    )
    tmp_path = out_path.with_suffix(".parquet.partial")
    pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
    tmp_path.replace(out_path)


def plan_balanced_chunks(
    shards: Sequence[tuple[str, Path]],
    world_size: int,
    chunk_rows: int = 10_000,
) -> list[list[tuple[str, Path, int, int, str]]]:
    """Split shards into <=chunk_rows slices and LPT-balance total rows across GPU ranks."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")

    chunks: list[tuple[str, Path, int, int, str]] = []
    for split, path in shards:
        num_rows = int(pq.ParquetFile(path).metadata.num_rows)
        if num_rows == 0:
            continue
        if num_rows <= chunk_rows:
            chunks.append((split, path, 0, num_rows, path.name))
        else:
            for c_idx, start in enumerate(range(0, num_rows, chunk_rows)):
                end = min(num_rows, start + chunk_rows)
                chunks.append((split, path, start, end, f"{path.stem}_c{c_idx:03d}.parquet"))

    chunks.sort(key=lambda item: (-(item[3] - item[2]), item[0], item[4]))
    per_rank: list[list[tuple[str, Path, int, int, str]]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for chunk in chunks:
        target_rank = min(range(world_size), key=lambda r: (loads[r], r))
        per_rank[target_rank].append(chunk)
        loads[target_rank] += chunk[3] - chunk[2]
    for rank_chunks in per_rank:
        rank_chunks.sort(key=lambda item: (item[0], item[4]))
    return per_rank


def run_worker(args: argparse.Namespace) -> None:
    from qev.engine import DecisionEngine

    torch.backends.cuda.matmul.allow_tf32 = True
    shards = _discover_shards(args.input_dir)
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found under {args.input_dir}")

    assigned = plan_balanced_chunks(shards, args.world_size, chunk_rows=args.chunk_rows)[args.rank]
    pending = [c for c in assigned if not (args.output_dir / c[0] / c[4]).exists()]
    assigned_docs = sum(c[3] - c[2] for c in assigned)
    pending_docs = sum(c[3] - c[2] for c in pending)
    print(
        f"[rank {args.rank}] chunks={len(assigned)} pending={len(pending)} "
        f"assigned_docs={assigned_docs} pending_docs={pending_docs}",
        flush=True,
    )
    if not pending:
        return

    engine = DecisionEngine(args.model_path, device=args.device, fork_mode="batched")
    runner = BatchedDecisionRunner(engine, build_elephant_questions())

    first_split, first_path, first_start, first_end, _ = pending[0]
    first_table = pq.read_table(first_path, columns=["text"]).slice(first_start, first_end - first_start).to_pylist()
    verify_texts, _ = extract_excerpt_texts_with_lengths(
        [row["text"] for row in first_table[: min(args.verify_docs, len(first_table))]],
        engine.tokenizer,
        args.max_tokens,
    )
    max_diff = runner.verify_against_reference(verify_texts, args.tol)
    print(f"[rank {args.rank}] reference verification passed ({first_split}): max |delta_p|={max_diff:.5f}", flush=True)

    total_docs = 0
    t_start = time.perf_counter()
    for split, shard_path, row_start, row_end, out_name in pending:
        t0 = time.perf_counter()
        table = pq.read_table(shard_path, columns=["doc_id", "source", "word_len", "text"]).slice(
            row_start, row_end - row_start
        )
        rows = table.to_pylist()
        n = len(rows)
        excerpts, lengths = extract_excerpt_texts_with_lengths(
            [r["text"] for r in rows], engine.tokenizer, args.max_tokens
        )
        order = sorted(range(n), key=lengths.__getitem__)

        q_all = np.zeros((n, len(QUALITY_LEVELS)), dtype=np.float32)
        n_all = np.zeros((n,), dtype=np.float32)
        g_all = np.zeros((n, len(GENRE_LABELS)), dtype=np.float32)
        t_all = np.zeros((n, len(TOPIC_LABELS)), dtype=np.float32)

        done_in_chunk = 0
        next_log = args.log_every
        for start in range(0, n, args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            batch_excerpts = [excerpts[i] for i in batch_idx]
            preds = runner.score_batch(batch_excerpts)
            q_all[batch_idx] = preds["quality"]
            n_all[batch_idx] = preds["nsfw"]
            g_all[batch_idx] = preds["genre"]
            t_all[batch_idx] = preds["topic"]
            done_in_chunk += len(batch_idx)
            if done_in_chunk >= next_log and done_in_chunk < n:
                chunk_elapsed = time.perf_counter() - t0
                tot_elapsed = time.perf_counter() - t_start
                tot_done = total_docs + done_in_chunk
                rate = tot_done / tot_elapsed if tot_elapsed > 0 else 0.0
                eta_s = (pending_docs - tot_done) / rate if rate > 0 else 0.0
                print(
                    f"[rank {args.rank}] chunk={split}/{out_name} progress={done_in_chunk}/{n} "
                    f"chunk_s={chunk_elapsed:.1f} total_done={tot_done}/{pending_docs} "
                    f"docs_per_s={rate:.2f} eta_s={eta_s:.0f}",
                    flush=True,
                )
                next_log += args.log_every

        out_path = args.output_dir / split / out_name
        _write_label_shard(
            out_path,
            {
                "doc_id": [r["doc_id"] for r in rows],
                "source": [r["source"] for r in rows],
                "split": [split] * n,
                "word_len": [r["word_len"] for r in rows],
            },
            {"quality": q_all, "nsfw": n_all, "genre": g_all, "topic": t_all},
        )
        total_docs += n
        elapsed = time.perf_counter() - t0
        rate = n / elapsed if elapsed > 0 else 0.0
        print(
            f"[rank {args.rank}] shard={split}/{out_name} docs={n} "
            f"elapsed_s={elapsed:.1f} docs_per_s={rate:.2f} total_done={total_docs}/{pending_docs}",
            flush=True,
        )

    summary = {
        "rank": args.rank,
        "world_size": args.world_size,
        "shards_completed": len(pending),
        "docs_labeled": total_docs,
        "elapsed_seconds": time.perf_counter() - t_start,
        "verify_max_abs_diff": max_diff,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"teacher_rank_{args.rank}.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default="baselabs/elephant-1")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--verify-docs", type=int, default=8)
    parser.add_argument("--tol", type=float, default=0.03)
    parser.add_argument("--chunk-rows", type=int, default=10_000)
    parser.add_argument("--log-every", type=int, default=5_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_worker(args)


if __name__ == "__main__":
    main()
