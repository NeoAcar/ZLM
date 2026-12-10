"""Profile and benchmark baselabs/elephant-1 throughput strategies on a single GPU."""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

if __package__:
    from .label_common import (
        GENRE_LABELS,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        build_elephant_questions,
        extract_excerpt_texts_with_lengths,
    )
    from .label_teacher_elephant import BatchedDecisionRunner, build_left_padded_block_ids
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from label_common import (
        GENRE_LABELS,
        QUALITY_LEVELS,
        TOPIC_LABELS,
        build_elephant_questions,
        extract_excerpt_texts_with_lengths,
    )
    from label_teacher_elephant import BatchedDecisionRunner, build_left_padded_block_ids


def build_compact_elephant_questions() -> dict[str, dict[str, Any]]:
    """Return a compact (~400-token total suffix) version of the 4 System One questions."""
    return {
        "quality": {
            "type": "score",
            "instructions": "Rate Turkish pretraining quality and depth.",
            "criteria": [
                "Garbled, spam, or incoherent",
                "Low-quality filler or clickbait",
                "Basic news, listing, or shallow text",
                "Clear, coherent, moderate value",
                "High-quality informative, technical, or literary",
                "Authoritative academic, reference, or expert",
            ],
        },
        "nsfw": {
            "type": "noul",
            "instructions": "Explicit adult/escort, illegal gambling/betting, or adult spam?",
            "criteria": {"true": "yes", "false": "no"},
        },
        "genre": {
            "type": "choice",
            "instructions": "Dominant text genre:",
            "criteria": {
                "news": "journalistic report",
                "academic": "research paper",
                "reference": "encyclopedic facts",
                "how_to": "tutorial, recipe, guide",
                "dialogue": "forum, chat, interview",
                "literary": "fiction, poetry, drama",
                "opinion": "essay, editorial, review",
                "commercial": "ad or product listing",
                "official_legal": "law, gazette, ruling",
                "other_unclear": "other or unclear",
            },
        },
        "topic": {
            "type": "choice",
            "instructions": "Dominant subject:",
            "criteria": {
                "science": "natural sciences",
                "mathematics": "proofs, calculations, stats",
                "technology": "hardware, engineering, digital",
                "programming": "software, code, algorithms",
                "health": "medicine, nutrition, wellness",
                "economy_business": "finance, markets, companies",
                "law": "statutes, courts, legal",
                "politics_society": "government, elections, society",
                "history_geography": "historical events, places",
                "culture_arts": "art, literature, music, cinema",
                "sports": "athletics, competitions",
                "religion_philosophy": "theology, beliefs, ethics",
                "daily_life": "everyday, home, lifestyle",
                "education": "schooling, exams, study",
                "other_unclear": "other or unclear",
            },
        },
    }


def _get_backbone(engine: Any) -> Any:
    return engine.model.model


def _extract_cache(out: Any) -> Any:
    cache = getattr(out, "cache", None)
    if cache is not None:
        return cache
    return out.past_key_values


def _extract_slot_weights(
    engine: Any, slot_ids_list: Sequence[torch.Tensor]
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    head = engine.model.get_output_embeddings()
    if head is None or not hasattr(head, "weight"):
        raise ValueError("Model must expose an output embedding weight for slot projection")
    weight = head.weight.detach().float()
    bias = getattr(head, "bias", None)
    bias_f = bias.detach().float() if bias is not None else None
    slot_weights = [weight.index_select(0, slot_ids).contiguous() for slot_ids in slot_ids_list]
    slot_biases = [
        bias_f.index_select(0, slot_ids).contiguous() if bias_f is not None else None
        for slot_ids in slot_ids_list
    ]
    return slot_weights, slot_biases


def _snapshot_cache(cache: Any) -> list[dict[str, Any]]:
    snaps: list[dict[str, Any]] = []
    for layer in cache.layers:
        entry: dict[str, Any] = {}
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            entry["keys"] = layer.keys
            entry["values"] = layer.values
        if hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states"):
            entry["conv"] = {
                k: v.clone() for k, v in layer.conv_states.items() if torch.is_tensor(v)
            }
            entry["rec"] = {
                k: v.clone() for k, v in layer.recurrent_states.items() if torch.is_tensor(v)
            }
            if hasattr(layer, "cumulative_length_linear") and torch.is_tensor(layer.cumulative_length_linear):
                entry["cum_lin"] = layer.cumulative_length_linear.clone()
        snaps.append(entry)
    return snaps


def _restore_cache(cache: Any, snaps: Sequence[dict[str, Any]]) -> None:
    for layer, entry in zip(cache.layers, snaps):
        if "keys" in entry:
            layer.keys = entry["keys"]
            layer.values = entry["values"]
        if "conv" in entry:
            for k, v in entry["conv"].items():
                layer.conv_states[k].copy_(v)
            for k, v in entry["rec"].items():
                layer.recurrent_states[k].copy_(v)
            if "cum_lin" in entry:
                layer.cumulative_length_linear.copy_(entry["cum_lin"])


def _start_timer(dev: torch.device) -> Any:
    if dev.type == "cuda":
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        return (ev0, ev1)
    return time.perf_counter()


def _stop_timer(dev: torch.device, handle: Any) -> float:
    if dev.type == "cuda":
        ev0, ev1 = handle
        ev1.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1))
    return (time.perf_counter() - float(handle)) * 1000.0


def _tokenize_prefixes(base: BatchedDecisionRunner, excerpts: Sequence[str], dev: torch.device):
    batch_size = len(excerpts)
    prefix_texts = [f"{base._prefix_before_state}{ex}{base._prefix_after_state}" for ex in excerpts]
    prefixes = base.engine.tokenizer(
        prefix_texts,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]
    prefix_lens = [len(p) for p in prefixes]
    max_prefix = max(prefix_lens)

    pref_ids_cpu = torch.full((batch_size, max_prefix), base.engine.pad_id, dtype=torch.long)
    pref_mask_cpu = torch.zeros((batch_size, max_prefix), dtype=torch.long)
    pref_pos_cpu = torch.zeros((batch_size, max_prefix), dtype=torch.long)
    for row, p_ids in enumerate(prefixes):
        p_len = len(p_ids)
        pad_l = max_prefix - p_len
        pref_ids_cpu[row, pad_l:] = torch.as_tensor(p_ids, dtype=torch.long)
        pref_mask_cpu[row, pad_l:] = 1
        pref_pos_cpu[row, pad_l:] = torch.arange(p_len, dtype=torch.long)

    non_blocking = dev.type == "cuda"
    pref_ids = pref_ids_cpu.to(dev, non_blocking=non_blocking)
    pref_mask = pref_mask_cpu.to(dev, non_blocking=non_blocking)
    pref_pos = pref_pos_cpu.to(dev, non_blocking=non_blocking)
    pref_blocks = build_left_padded_block_ids(prefix_lens, max_prefix, [0] * batch_size, 0, dev)
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.long, device=dev)
    return prefix_lens, max_prefix, pref_ids, pref_mask, pref_pos, pref_blocks, prefix_lens_t


class TimedBaselineRunner:
    """Instrument existing BatchedDecisionRunner flow with per-phase timings."""

    def __init__(self, base_runner: BatchedDecisionRunner) -> None:
        self.base = base_runner
        self.engine = base_runner.engine
        self.questions = base_runner.questions
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stage_ms = {
            "tok_ms": 0.0,
            "prefill_ms": 0.0,
            "cache_ms": 0.0,
            "suffix_ms": 0.0,
            "readout_ms": 0.0,
        }

    def score_batch(self, excerpts: Sequence[str]) -> dict[str, np.ndarray]:
        r = self.base
        dev = self.engine.device
        batch_size = len(excerpts)
        num_questions = len(r.rendered)

        t0 = time.perf_counter()
        prefix_lens, max_prefix, pref_ids, pref_mask, pref_pos, pref_blocks, prefix_lens_t = _tokenize_prefixes(
            r, excerpts, dev
        )
        self.stage_ms["tok_ms"] += (time.perf_counter() - t0) * 1000.0

        quality_probs = np.zeros((batch_size, len(QUALITY_LEVELS)), dtype=np.float32)
        nsfw_probs = np.zeros((batch_size,), dtype=np.float32)
        genre_probs = np.zeros((batch_size, len(GENRE_LABELS)), dtype=np.float32)
        topic_probs = np.zeros((batch_size, len(TOPIC_LABELS)), dtype=np.float32)

        with torch.inference_mode():
            h = _start_timer(dev)
            with r._blocks_ctx(pref_blocks):
                pref_out = self.engine.model(
                    input_ids=pref_ids,
                    attention_mask=pref_mask,
                    position_ids=pref_pos,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
            self.stage_ms["prefill_ms"] += _stop_timer(dev, h)
            base_cache = _extract_cache(pref_out)
            del pref_out

            for q_idx, qid in enumerate(r.qids):
                h = _start_timer(dev)
                q_cache = copy.deepcopy(base_cache) if q_idx + 1 < num_questions else base_cache
                self.stage_ms["cache_ms"] += _stop_timer(dev, h)

                s_len = len(r._fixed_suffix_ids[q_idx])
                suf_ids = r._fixed_suffix_tensors[q_idx].expand(batch_size, s_len)
                suf_mask = torch.cat(
                    [pref_mask, torch.ones((batch_size, s_len), dtype=torch.long, device=dev)],
                    dim=1,
                )
                suf_pos = prefix_lens_t.unsqueeze(1) + torch.arange(s_len, dtype=torch.long, device=dev).unsqueeze(0)
                suf_blocks = build_left_padded_block_ids(prefix_lens, max_prefix, [s_len] * batch_size, s_len, dev)

                h = _start_timer(dev)
                with r._blocks_ctx(suf_blocks):
                    suf_out = self.engine.model(
                        input_ids=suf_ids,
                        attention_mask=suf_mask,
                        position_ids=suf_pos,
                        past_key_values=q_cache,
                        use_cache=True,
                        return_dict=True,
                        logits_to_keep=1,
                    )
                self.stage_ms["suffix_ms"] += _stop_timer(dev, h)

                h = _start_timer(dev)
                sel_logits = suf_out.logits[:, -1, :].float().index_select(-1, r._slot_ids_t[q_idx])
                probs = torch.softmax(sel_logits / r._temps[q_idx], dim=-1).cpu().numpy().astype(np.float32)
                self.stage_ms["readout_ms"] += _stop_timer(dev, h)

                if qid == "quality":
                    quality_probs = probs
                elif qid == "nsfw":
                    nsfw_probs = probs[:, r._nsfw_yes_idx]
                elif qid == "genre":
                    genre_probs = probs[:, r._genre_perm]
                elif qid == "topic":
                    topic_probs = probs[:, r._topic_perm]
                del suf_out, q_cache

        return {"quality": quality_probs, "nsfw": nsfw_probs, "genre": genre_probs, "topic": topic_probs}


class OptimizedDecisionRunner:
    """Bypass 248K lm_head via backbone + slot-only linear projection + zero-deepcopy cache."""

    def __init__(self, base_runner: BatchedDecisionRunner, backbone: Any | None = None) -> None:
        self.base = base_runner
        self.engine = base_runner.engine
        self.questions = base_runner.questions
        raw_backbone = _get_backbone(self.engine)
        self.backbone = raw_backbone if backbone is None else backbone
        self._cache_kw = "cache" if "cache" in inspect.signature(raw_backbone.forward).parameters else "past_key_values"
        self._slot_weights, self._slot_biases = _extract_slot_weights(self.engine, base_runner._slot_ids_t)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stage_ms = {
            "tok_ms": 0.0,
            "prefill_ms": 0.0,
            "cache_ms": 0.0,
            "suffix_ms": 0.0,
            "readout_ms": 0.0,
        }

    def score_batch(self, excerpts: Sequence[str]) -> dict[str, np.ndarray]:
        r = self.base
        dev = self.engine.device
        batch_size = len(excerpts)

        t0 = time.perf_counter()
        prefix_lens, max_prefix, pref_ids, pref_mask, pref_pos, pref_blocks, prefix_lens_t = _tokenize_prefixes(
            r, excerpts, dev
        )
        self.stage_ms["tok_ms"] += (time.perf_counter() - t0) * 1000.0

        quality_probs = np.zeros((batch_size, len(QUALITY_LEVELS)), dtype=np.float32)
        nsfw_probs = np.zeros((batch_size,), dtype=np.float32)
        genre_probs = np.zeros((batch_size, len(GENRE_LABELS)), dtype=np.float32)
        topic_probs = np.zeros((batch_size, len(TOPIC_LABELS)), dtype=np.float32)

        with torch.inference_mode():
            h = _start_timer(dev)
            with r._blocks_ctx(pref_blocks):
                pref_out = self.backbone(
                    input_ids=pref_ids,
                    attention_mask=pref_mask,
                    position_ids=pref_pos,
                    use_cache=True,
                    return_dict=True,
                )
            self.stage_ms["prefill_ms"] += _stop_timer(dev, h)
            base_cache = _extract_cache(pref_out)
            del pref_out

            h = _start_timer(dev)
            snapshot = _snapshot_cache(base_cache)
            self.stage_ms["cache_ms"] += _stop_timer(dev, h)

            for q_idx, qid in enumerate(r.qids):
                if q_idx > 0:
                    h = _start_timer(dev)
                    _restore_cache(base_cache, snapshot)
                    self.stage_ms["cache_ms"] += _stop_timer(dev, h)

                s_len = len(r._fixed_suffix_ids[q_idx])
                suf_ids = r._fixed_suffix_tensors[q_idx].expand(batch_size, s_len)
                suf_mask = torch.cat(
                    [pref_mask, torch.ones((batch_size, s_len), dtype=torch.long, device=dev)],
                    dim=1,
                )
                suf_pos = prefix_lens_t.unsqueeze(1) + torch.arange(s_len, dtype=torch.long, device=dev).unsqueeze(0)
                suf_blocks = build_left_padded_block_ids(prefix_lens, max_prefix, [s_len] * batch_size, s_len, dev)

                h = _start_timer(dev)
                with r._blocks_ctx(suf_blocks):
                    suf_out = self.backbone(
                        input_ids=suf_ids,
                        attention_mask=suf_mask,
                        position_ids=suf_pos,
                        use_cache=True,
                        return_dict=True,
                        **{self._cache_kw: base_cache},
                    )
                self.stage_ms["suffix_ms"] += _stop_timer(dev, h)

                h = _start_timer(dev)
                h_last = suf_out.last_hidden_state[:, -1, :].float()
                sel_logits = F.linear(h_last, self._slot_weights[q_idx], self._slot_biases[q_idx])
                probs = torch.softmax(sel_logits / r._temps[q_idx], dim=-1).cpu().numpy().astype(np.float32)
                self.stage_ms["readout_ms"] += _stop_timer(dev, h)

                if qid == "quality":
                    quality_probs = probs
                elif qid == "nsfw":
                    nsfw_probs = probs[:, r._nsfw_yes_idx]
                elif qid == "genre":
                    genre_probs = probs[:, r._genre_perm]
                elif qid == "topic":
                    topic_probs = probs[:, r._topic_perm]
                del suf_out

            del base_cache, snapshot

        return {"quality": quality_probs, "nsfw": nsfw_probs, "genre": genre_probs, "topic": topic_probs}


def _verify_runner(runner: Any, sample_texts: Sequence[str], tol: float) -> float:
    from qev.schema import SystemOneRequest

    batched = runner.score_batch(sample_texts)
    max_diff = 0.0
    for idx, text in enumerate(sample_texts):
        resp, _ = runner.engine.decide(SystemOneRequest(state=text, questions=runner.questions))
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
    if max_diff > tol:
        raise RuntimeError(f"Runner verification failed: max |diff|={max_diff:.5f} > tol={tol:.5f}")
    return max_diff


def compute_agreement_metrics(
    full_preds: dict[str, np.ndarray], compact_preds: dict[str, np.ndarray]
) -> dict[str, float]:
    """Compare 831-token full vs ~400-token compact teacher predictions over identical documents."""
    levels = np.arange(len(QUALITY_LEVELS), dtype=np.float32)
    q_full = full_preds["quality"] @ levels
    q_comp = compact_preds["quality"] @ levels
    q_spear = float(spearmanr(q_full, q_comp).statistic)
    q_pear = float(np.corrcoef(q_full, q_comp)[0, 1]) if np.std(q_full) > 0 and np.std(q_comp) > 0 else 1.0
    q_mae = float(np.mean(np.abs(q_full - q_comp)))

    n_full = full_preds["nsfw"]
    n_comp = compact_preds["nsfw"]
    n_spear = float(spearmanr(n_full, n_comp).statistic) if np.std(n_full) > 0 and np.std(n_comp) > 0 else 1.0
    n_mae = float(np.mean(np.abs(n_full - n_comp)))
    n_agree_03 = float(np.mean((n_full >= 0.3) == (n_comp >= 0.3)))
    n_agree_05 = float(np.mean((n_full >= 0.5) == (n_comp >= 0.5)))

    g_full = full_preds["genre"]
    g_comp = compact_preds["genre"]
    g_top1 = float(np.mean(np.argmax(g_full, axis=1) == np.argmax(g_comp, axis=1)))
    g_l1 = float(np.mean(np.sum(np.abs(g_full - g_comp), axis=1)))

    t_full = full_preds["topic"]
    t_comp = compact_preds["topic"]
    t_top1 = float(np.mean(np.argmax(t_full, axis=1) == np.argmax(t_comp, axis=1)))
    t_l1 = float(np.mean(np.sum(np.abs(t_full - t_comp), axis=1)))

    return {
        "quality_spearman": q_spear,
        "quality_pearson": q_pear,
        "quality_mae": q_mae,
        "quality_mean_full": float(np.mean(q_full)),
        "quality_mean_compact": float(np.mean(q_comp)),
        "nsfw_spearman": n_spear,
        "nsfw_mae": n_mae,
        "nsfw_agree_03": n_agree_03,
        "nsfw_agree_05": n_agree_05,
        "genre_top1_agree": g_top1,
        "genre_mean_l1": g_l1,
        "topic_top1_agree": t_top1,
        "topic_mean_l1": t_l1,
    }


def _print_diagnostics(
    engine: Any,
    full_runner: BatchedDecisionRunner,
    compact_runner: BatchedDecisionRunner,
    probe_text: str,
) -> None:
    import transformers
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_mod

    dev = engine.device
    if dev.type == "cuda":
        dev_idx = dev.index if dev.index is not None else 0
        props = torch.cuda.get_device_properties(dev_idx)
        gpu_name = props.name
        vram_gb = props.total_memory / (1024**3)
    else:
        gpu_name = "cpu"
        vram_gb = 0.0

    cfg = engine.model.config
    chunk_fn = getattr(qwen_mod, "torch_chunk_gated_delta_rule", None)
    conv_fn = getattr(qwen_mod, "causal_conv1d_fn", None)
    fla_spec = importlib.util.find_spec("fla")
    triton_spec = importlib.util.find_spec("triton")

    full_lens = [(qid, len(suf)) for qid, suf in zip(full_runner.qids, full_runner._fixed_suffix_ids)]
    compact_lens = [(qid, len(suf)) for qid, suf in zip(compact_runner.qids, compact_runner._fixed_suffix_ids)]

    print(
        f"DIAG env torch={torch.__version__} transformers={transformers.__version__} "
        f"gpu={gpu_name} vram_gb={vram_gb:.2f}",
        flush=True,
    )
    print(
        f"DIAG model type={cfg.model_type} attn={getattr(cfg, '_attn_implementation', None)} "
        f"layers={getattr(cfg, 'num_hidden_layers', None)} hidden={getattr(cfg, 'hidden_size', None)} "
        f"vocab={getattr(cfg, 'vocab_size', None)} noncausal={engine.readout.config.noncausal}",
        flush=True,
    )
    print(
        f"DIAG kernels fla_spec={fla_spec is not None} triton_spec={triton_spec is not None} "
        f"chunk_type={type(chunk_fn).__name__} chunk_wrapped={hasattr(chunk_fn, '__wrapped__')} "
        f"conv_type={type(conv_fn).__name__} conv_wrapped={hasattr(conv_fn, '__wrapped__')}",
        flush=True,
    )
    print(
        f"DIAG suffix_full={full_lens} total={sum(x[1] for x in full_lens)} "
        f"suffix_compact={compact_lens} total={sum(x[1] for x in compact_lens)}",
        flush=True,
    )

    probe_ids = engine.tokenizer(probe_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    with torch.inference_mode():
        out = _get_backbone(engine)(input_ids=probe_ids, use_cache=True, return_dict=True)
    cache = _extract_cache(out)
    layer_types: dict[str, int] = {}
    for layer in cache.layers:
        name = type(layer).__name__
        layer_types[name] = layer_types.get(name, 0) + 1
    first_linear = next((l for l in cache.layers if hasattr(l, "conv_states")), None)
    first_attn = next((l for l in cache.layers if hasattr(l, "keys") and l.keys is not None), None)
    print(
        f"DIAG cache cls={type(cache).__name__} layer_counts={layer_types} "
        f"has_keys={first_attn is not None} has_linear={first_linear is not None}",
        flush=True,
    )


def _run_sweep_excerpts(runner: Any, excerpts: Sequence[str], batch_size: int) -> dict[str, np.ndarray]:
    q_parts: list[np.ndarray] = []
    n_parts: list[np.ndarray] = []
    g_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    for start in range(0, len(excerpts), batch_size):
        preds = runner.score_batch(excerpts[start : start + batch_size])
        q_parts.append(preds["quality"])
        n_parts.append(preds["nsfw"])
        g_parts.append(preds["genre"])
        t_parts.append(preds["topic"])
    return {
        "quality": np.concatenate(q_parts, axis=0),
        "nsfw": np.concatenate(n_parts, axis=0),
        "genre": np.concatenate(g_parts, axis=0),
        "topic": np.concatenate(t_parts, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage 4A elephant-1 teacher labeling")
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--docs", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--verify-docs", type=int, default=8)
    parser.add_argument("--tol", type=float, default=0.03)
    parser.add_argument(
        "--variants",
        type=str,
        default="baseline:full:32,baseline:compact:32,slot_fastcache:compact:32,slot_fastcache:compact:64,slot_fastcache:compact:96,slot_fastcache:compact:128",
    )
    args = parser.parse_args()

    from qev.engine import DecisionEngine

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    engine = DecisionEngine(args.model_path, device=args.device, fork_mode="batched")
    full_runner = BatchedDecisionRunner(engine, build_elephant_questions())
    compact_runner = BatchedDecisionRunner(engine, build_compact_elephant_questions())

    rows = pq.read_table(args.input_parquet, columns=["text"]).slice(0, args.docs).to_pylist()
    excerpts, lengths = extract_excerpt_texts_with_lengths(
        [row["text"] for row in rows], engine.tokenizer, args.max_tokens
    )
    order = sorted(range(len(excerpts)), key=lengths.__getitem__)
    sorted_excerpts = [excerpts[i] for i in order]
    verify_texts = excerpts[: min(args.verify_docs, len(excerpts))]

    _print_diagnostics(engine, full_runner, compact_runner, verify_texts[0])

    prompt_runners = {"full": full_runner, "compact": compact_runner}
    compiled_backbone = None
    first_full_preds: dict[str, np.ndarray] | None = None
    first_compact_preds: dict[str, np.ndarray] | None = None

    for spec in [s.strip() for s in args.variants.split(",") if s.strip()]:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(f"Variant spec must be mode:prompt_set:batch_size, got {spec}")
        mode, prompt_set, bsz_str = parts
        batch_size = int(bsz_str)
        base_r = prompt_runners[prompt_set]

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        if mode == "baseline":
            runner: Any = TimedBaselineRunner(base_r)
        elif mode == "slot_fastcache":
            runner = OptimizedDecisionRunner(base_r)
        elif mode == "compile":
            if compiled_backbone is None:
                compiled_backbone = torch.compile(_get_backbone(engine), dynamic=True)
            runner = OptimizedDecisionRunner(base_r, backbone=compiled_backbone)
        else:
            raise ValueError(f"Unknown benchmark mode: {mode}")

        max_diff = _verify_runner(runner, verify_texts, args.tol)
        for _ in range(2 if mode == "compile" else 1):
            _ = runner.score_batch(sorted_excerpts[: min(batch_size, len(sorted_excerpts))])
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        runner.reset_stats()

        t0 = time.perf_counter()
        sweep_preds = _run_sweep_excerpts(runner, sorted_excerpts, batch_size)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        else:
            peak_gb = 0.0
        elapsed_s = time.perf_counter() - t0
        rate = len(sorted_excerpts) / elapsed_s
        st = runner.stage_ms
        print(
            f"BENCH_RESULT variant={spec} docs={len(sorted_excerpts)} elapsed_s={elapsed_s:.2f} "
            f"docs_per_s={rate:.2f} peak_vram_gb={peak_gb:.2f} max_diff={max_diff:.5f} "
            f"tok_ms={st['tok_ms']:.1f} prefill_ms={st['prefill_ms']:.1f} "
            f"cache_ms={st['cache_ms']:.1f} suffix_ms={st['suffix_ms']:.1f} "
            f"readout_ms={st['readout_ms']:.1f}",
            flush=True,
        )

        if prompt_set == "full" and first_full_preds is None:
            first_full_preds = sweep_preds
        elif prompt_set == "compact" and first_compact_preds is None:
            first_compact_preds = sweep_preds

    if first_full_preds is not None and first_compact_preds is not None:
        m = compute_agreement_metrics(first_full_preds, first_compact_preds)
        print(
            f"AGREEMENT_REPORT docs={len(sorted_excerpts)} "
            f"quality_spearman={m['quality_spearman']:.4f} quality_pearson={m['quality_pearson']:.4f} "
            f"quality_mae={m['quality_mae']:.4f} quality_mean_full={m['quality_mean_full']:.4f} "
            f"quality_mean_compact={m['quality_mean_compact']:.4f} "
            f"nsfw_spearman={m['nsfw_spearman']:.4f} nsfw_mae={m['nsfw_mae']:.4f} "
            f"nsfw_agree_03={m['nsfw_agree_03']:.4f} nsfw_agree_05={m['nsfw_agree_05']:.4f} "
            f"genre_top1_agree={m['genre_top1_agree']:.4f} genre_mean_l1={m['genre_mean_l1']:.4f} "
            f"topic_top1_agree={m['topic_top1_agree']:.4f} topic_mean_l1={m['topic_mean_l1']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
