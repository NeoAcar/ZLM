"""Regression checks for the production trainer using a small Canon decoder."""

import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import torch.multiprocessing as mp

from scripts.model_v2 import ModelV2Config, ZLMv2, loss_token_counts
from scripts.train_zlm_1b import train_zlm_1b


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_ddp_worker(rank: int, world_size: int, port: int, data_dir: str, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    train_zlm_1b(
        train_dir=Path(data_dir),
        val_dir=Path(data_dir),
        output_dir=Path(out_dir),
        total_tokens=32,
        global_batch_tokens=16,
        micro_batch_blocks=1,
        warmup_steps=0,
        save_every=1,
        log_every=1,
        eval_every=0,
        final_eval_blocks=4,
        compile_model=False,
        base_config=tiny_config(),
        device_override="cpu",
    )


def tiny_config():
    return ModelV2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_layers=2,
        num_heads=2, num_kv_heads=1, context_length=8, extended_context_length=32,
        gated_attention=True, value_residual=True, mtp_k=1, canon_layers=True,
    )


class TrainZLM1BTest(unittest.TestCase):
    def test_uneven_document_masks_preserve_gradients_across_microbatches(self):
        config = tiny_config()
        model = ZLMv2(config)
        tokens = torch.tensor([
            [0, 4, 5, 6, 7, 8, 9, 1, 0],
            [0, 4, 1, 0, 5, 1, 0, 6, 1],
        ])
        x, y = tokens[:, :-1], tokens[:, 1:]
        counts = torch.stack([loss_token_counts(row, config.bos_token_id) for row in y])
        self.assertEqual(counts.tolist(), [[7, 6], [6, 3]])

        full_loss, _ = model(x, y)
        full_loss.backward()
        expected = {name: p.grad.clone() for name, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)

        for idx, weights in enumerate(counts / counts.sum(dim=0)):
            loss, _ = model(x[idx:idx + 1], y[idx:idx + 1], loss_weights=weights)
            loss.backward()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.grad, expected[name], msg=name)

    def test_checkpoint_resume_and_cooldown(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "tokens"
            data.mkdir()
            tokens = np.asarray([0, 4, 5, 6, 7, 1, 0, 8, 1] * 16, dtype="<u2")
            tokens.tofile(data / "data.bin")
            (data / "manifest.json").write_text(json.dumps({
                "status": "complete", "format_version": 1, "dtype": "<u2",
                "tokens": tokens.size, "bytes": tokens.nbytes, "shards": [
                    {"file": "data.bin", "tokens": tokens.size, "bytes": tokens.nbytes},
                ],
            }), encoding="utf-8")
            settings = dict(
                train_dir=data, val_dir=data, warmup_steps=0, save_every=1,
                log_every=0, eval_every=0, final_eval_blocks=4,
                compile_model=False, base_config=tiny_config(), device_override="cpu",
            )
            batch = dict(total_tokens=32, global_batch_tokens=16, micro_batch_blocks=1)
            base = train_zlm_1b(output_dir=root / "base", **settings, **batch)
            checkpoint = root / "base" / "checkpoints" / "step_0000001.pt"
            resumed = train_zlm_1b(
                output_dir=root / "resumed", resume_from=checkpoint, **settings, **batch,
            )
            self.assertEqual(resumed["tokens_seen"], 32)
            self.assertEqual(resumed["val_loss"], base["val_loss"])
            base_dir = root / "base" / "checkpoints"
            resumed_dir = root / "resumed" / "checkpoints"
            expected = torch.load(base_dir / base["final_checkpoint"], weights_only=True)["model"]
            actual = torch.load(resumed_dir / resumed["final_checkpoint"], weights_only=True)["model"]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "training plan differs"):
                train_zlm_1b(
                    output_dir=root / "invalid", resume_from=checkpoint,
                    **settings, **(batch | {"total_tokens": 48}),
                )

            cooled = train_zlm_1b(
                output_dir=root / "cooldown", phase="cooldown", init_from=base_dir,
                total_tokens=64, global_batch_tokens=32, **settings,
            )
            self.assertTrue(cooled["yarn"])
            self.assertEqual(cooled["active_context"], 32)
            self.assertEqual(cooled["micro_batch_blocks"], 1)

    def test_sharded_muon_ddp_matches_single_rank_and_cross_world_resume(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "tokens"
            data.mkdir()
            tokens = np.asarray([0, 4, 5, 6, 7, 1, 0, 8, 1] * 16, dtype="<u2")
            tokens.tofile(data / "data.bin")
            (data / "manifest.json").write_text(json.dumps({
                "status": "complete", "format_version": 1, "dtype": "<u2",
                "tokens": tokens.size, "bytes": tokens.nbytes, "shards": [
                    {"file": "data.bin", "tokens": tokens.size, "bytes": tokens.nbytes},
                ],
            }), encoding="utf-8")

            single = train_zlm_1b(
                train_dir=data, val_dir=data, output_dir=root / "single",
                total_tokens=32, global_batch_tokens=16, micro_batch_blocks=1,
                warmup_steps=0, save_every=1, log_every=1, eval_every=0,
                final_eval_blocks=4, compile_model=False, base_config=tiny_config(),
                device_override="cpu",
            )
            ddp_dir = root / "ddp2"
            port = _find_free_port()
            mp.spawn(_run_ddp_worker, args=(2, port, str(data), str(ddp_dir)), nprocs=2, join=True)

            ddp_summary = json.loads((ddp_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(ddp_summary["world_size"], 2)
            self.assertAlmostEqual(ddp_summary["val_loss"], single["val_loss"], places=5)

            single_ckpt = torch.load(root / "single" / "checkpoints" / "step_0000002.pt", weights_only=True)
            ddp_ckpt = torch.load(ddp_dir / "checkpoints" / "step_0000002.pt", weights_only=True)
            for name, ref_tensor in single_ckpt["model"].items():
                torch.testing.assert_close(ddp_ckpt["model"][name], ref_tensor, rtol=1e-4, atol=1e-4, msg=name)
            self.assertEqual(
                ddp_ckpt["muon"]["param_groups"][0]["params"],
                single_ckpt["muon"]["param_groups"][0]["params"],
            )
            self.assertEqual(set(ddp_ckpt["muon"]["state"].keys()), set(single_ckpt["muon"]["state"].keys()))

            # Resume the 2-rank checkpoint cleanly on 1 rank and verify step-2 equivalence.
            cross_resumed = train_zlm_1b(
                train_dir=data, val_dir=data, output_dir=root / "cross_resume",
                resume_from=ddp_dir / "checkpoints" / "step_0000001.pt",
                total_tokens=32, global_batch_tokens=16, micro_batch_blocks=1,
                warmup_steps=0, save_every=1, log_every=0, eval_every=0,
                final_eval_blocks=4, compile_model=False, base_config=tiny_config(),
                device_override="cpu",
            )
            self.assertAlmostEqual(cross_resumed["val_loss"], ddp_summary["val_loss"], places=5)
            cross_ckpt = torch.load(root / "cross_resume" / "checkpoints" / "step_0000002.pt", weights_only=True)
            for name, ref_tensor in ddp_ckpt["model"].items():
                torch.testing.assert_close(cross_ckpt["model"][name], ref_tensor, rtol=1e-4, atol=1e-4, msg=name)
