"""Unit tests for Stage 7 ZLM v2 model variants, isolation, chunked CE, and ablation runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from scripts import model_v2 as mv2
from scripts import run_stage7_ablations as abl


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_compile_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        base_cfg = mv2.ModelV2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            context_length=16,
            extended_context_length=64,
        )
        cfg = abl.resolve_ablation_config(base_cfg, "gated_vr_mtp_nope_canon")
        torch.manual_seed(cfg.seed)
        model = mv2.ZLMv2(cfg, device="cpu")
        model.train()
        raw_model = model
        raw_model.compile_blocks()
        ddp_model = DDP(model)
        muon, adamw = mv2.build_optimizers_v2(raw_model, muon_lr=0.002, adamw_lr=0.001)

        torch.manual_seed(1000 + rank)
        micro_batches = [
            (
                torch.randint(64, 120, (2, 16), dtype=torch.long),
                torch.randint(64, 120, (2, 16), dtype=torch.long),
            )
            for _ in range(2)
        ]
        micro_batches[0][0][:, 0] = 0
        micro_batches[1][0][:, 0] = 0
        micro_batches[0][1][:, 5] = 0
        micro_batches[1][1][:, 7] = 0

        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        for idx, (x, y) in enumerate(micro_batches):
            if idx == 0:
                with ddp_model.no_sync():
                    loss, _ = ddp_model(x, y, include_mtp=True, chunk_tokens=8)
                    (loss * 0.5).backward()
            else:
                loss, _ = ddp_model(x, y, include_mtp=True, chunk_tokens=8)
                (loss * 0.5).backward()

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        muon.step()
        adamw.step()

        state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
        torch.save({"loss": float(loss.item()), "state": state}, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _write_uint16_split(split_dir: Path, tokens: np.ndarray) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(tokens, dtype="<u2")
    (split_dir / "part-000000.bin").write_bytes(arr.tobytes())
    manifest = {
        "status": "complete",
        "format_version": 1,
        "dtype": "<u2",
        "split": split_dir.name,
        "tokens": int(arr.size),
        "bytes": int(arr.size * 2),
        "documents": 1,
        "shards": [{"file": "part-000000.bin", "tokens": int(arr.size), "bytes": int(arr.size * 2)}],
    }
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


class Stage7ModelV2Test(unittest.TestCase):
    def test_param_counts_and_g1_isoparam_parity(self) -> None:
        cfg_135_base = mv2.ModelV2Config.preset_135m()
        cfg_135_gated = cfg_135_base.with_ablation(gated_attention=True)
        m_135_base = mv2.ZLMv2(cfg_135_base, device="meta")
        m_135_gated = mv2.ZLMv2(cfg_135_gated, device="meta")
        c135_b = m_135_base.param_counts()
        c135_g = m_135_gated.param_counts()
        self.assertEqual(c135_b["total"], c135_g["total"])
        self.assertEqual(c135_b["non_embed"], c135_g["non_embed"])
        self.assertGreater(c135_b["total"], 125_000_000)
        self.assertLess(c135_b["total"], 150_000_000)

        cfg_1b_base = mv2.ModelV2Config.preset_1b()
        cfg_1b_gated = cfg_1b_base.with_ablation(gated_attention=True)
        m_1b_base = mv2.ZLMv2(cfg_1b_base, device="meta")
        m_1b_gated = mv2.ZLMv2(cfg_1b_gated, device="meta")
        c1b_b = m_1b_base.param_counts()
        c1b_g = m_1b_gated.param_counts()
        self.assertEqual(c1b_b["total"], c1b_g["total"])
        self.assertEqual(c1b_b["non_embed"], c1b_g["non_embed"])
        self.assertGreater(c1b_b["total"], 1_050_000_000)
        self.assertLess(c1b_b["total"], 1_200_000_000)

    def test_strict_document_isolation_across_all_features(self) -> None:
        torch.manual_seed(7)
        cfg = mv2.ModelV2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            context_length=64,
            extended_context_length=256,
            qk_norm=True,
            gated_attention=True,
            value_residual=True,
            nope_every_n=4,
            partial_rope_fraction=0.5,
            canon_layers=True,
            canon_kernel_size=4,
        )
        model = mv2.ZLMv2(cfg, device="cpu")
        # Populate Canon conv weights and value residual logits with non-zero values to verify isolation
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "canon" in name or "value_res_logit" in name:
                    p.normal_(0.0, 0.2)
        model.eval()

        doc_a = torch.tensor([0, 70, 71, 72, 73, 1], dtype=torch.long)
        doc_b = torch.tensor([0, 90, 91, 92, 93, 94, 1], dtype=torch.long)
        packed = torch.cat((doc_a, doc_b), dim=0).unsqueeze(0)
        standalone_b = doc_b.unsqueeze(0)

        with torch.no_grad():
            h_packed = model.hidden_states(packed)[:, len(doc_a) :]
            h_solo = model.hidden_states(standalone_b)

        max_delta = float((h_packed - h_solo).abs().max().item())
        self.assertLess(max_delta, 1e-5)

    def test_chunked_cross_entropy_forward_and_grad_parity(self) -> None:
        torch.manual_seed(11)
        hidden_ref = torch.randn(4, 15, 32, dtype=torch.float32, requires_grad=True)
        weight_ref = torch.randn(128, 32, dtype=torch.float32, requires_grad=True)
        hidden_chk = hidden_ref.detach().clone().requires_grad_(True)
        weight_chk = weight_ref.detach().clone().requires_grad_(True)

        targets = torch.randint(0, 128, (4, 15))
        targets[:, ::5] = 0
        masked = mv2.mask_cross_document_targets(targets, bos_token_id=0)
        self.assertTrue(torch.all(masked[:, ::5] == -100))

        full_logits = F.linear(hidden_ref, weight_ref)
        loss_ref = F.cross_entropy(full_logits.view(-1, 128), masked.view(-1), ignore_index=-100)
        loss_ref.backward()

        loss_chk = mv2.chunked_cross_entropy(hidden_chk, weight_chk, masked, chunk_tokens=11)
        loss_chk.backward()

        self.assertLess(float((loss_ref - loss_chk).abs().item()), 1e-6)
        self.assertLess(float((hidden_ref.grad - hidden_chk.grad).abs().max().item()), 1e-6)
        self.assertLess(float((weight_ref.grad - weight_chk.grad).abs().max().item()), 1e-6)

    def test_mtp_loss_and_optimizer_partition_and_yarn(self) -> None:
        torch.manual_seed(19)
        cfg = mv2.ModelV2Config(
            vocab_size=256,
            hidden_size=48,
            intermediate_size=96,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            context_length=32,
            extended_context_length=128,
            mtp_k=1,
            mtp_loss_weight=0.3,
        )
        model = mv2.ZLMv2(cfg, device="cpu")
        model.train()

        seq = torch.tensor([[0, 65, 66, 67, 1, 0, 70, 71, 72, 1]], dtype=torch.long)
        x = seq[:, :-1]
        y = seq[:, 1:]
        loss_all, stats = model(x, y, include_mtp=True)
        loss_main_only, _ = model(x, y, include_mtp=False)

        self.assertGreater(float(stats["mtp_loss"].item()), 0.0)
        expected = stats["main_loss"] + 0.3 * stats["mtp_loss"]
        self.assertLess(float((loss_all.detach() - expected).abs().item()), 1e-6)
        self.assertLess(float((loss_main_only.detach() - stats["main_loss"]).abs().item()), 1e-6)

        loss_all.backward()
        self.assertIsNotNone(model.mtp_proj.weight.grad)
        self.assertIsNotNone(model.layers[0].attention.q_proj.weight.grad)

        muon, adamw = mv2.build_optimizers_v2(model, muon_lr=0.002, adamw_lr=0.001)
        muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
        adamw_ids = {id(p) for g in adamw.param_groups for p in g["params"]}
        all_ids = {id(p) for p in model.parameters()}
        self.assertEqual(muon_ids & adamw_ids, set())
        self.assertEqual(muon_ids | adamw_ids, all_ids)
        muon.step()
        adamw.step()

        model.rope.set_phase(True)
        self.assertTrue(model.rope.yarn)
        self.assertEqual(model.rope.cos.shape[0], 128)

    def test_ablation_runner_prepare_run_and_select_winners(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote_tokens"
            data_dir = root / "local_data"
            out_dir = root / "ablation_out"

            rng = np.random.default_rng(137)
            stream = rng.integers(64, 240, size=600, dtype=np.uint16)
            stream[0::25] = 0
            stream[24::25] = 1
            _write_uint16_split(remote / "train", stream)
            _write_uint16_split(remote / "val", stream[:150])

            def mock_dl(files, raw_dir: Path, cache_dir: Path) -> Path:
                import shutil

                for rel in files:
                    dest = raw_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(remote / rel, dest)
                return raw_dir

            prep = abl.prepare_ablation_data(
                output_dir=data_dir,
                min_train_tokens=200,
                download_fn=mock_dl,
            )
            self.assertEqual(prep["train_tokens"], 600)

            base_cfg = mv2.ModelV2Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_layers=2,
                num_heads=4,
                num_kv_heads=2,
                context_length=16,
                extended_context_length=64,
            )
            for name in ("baseline", "value_residual", "nope_3to1", "partial_rope_50"):
                res = abl.run_single_ablation(
                    name=name,
                    data_dir=data_dir,
                    output_dir=out_dir,
                    total_tokens=128,
                    global_batch_tokens=64,
                    micro_batch_blocks=2,
                    seq_len=16,
                    eval_every=1,
                    eval_blocks=2,
                    final_eval_blocks=4,
                    log_every=1,
                    base_config=base_cfg,
                    device_override="cpu",
                )
                self.assertGreater(res["val_loss"], 0.0)

            # Force synthetic improvements to test winner selection & RoPE mutual-exclusion tie-break
            for name, delta in (("value_residual", -0.05), ("nope_3to1", -0.03), ("partial_rope_50", -0.04)):
                p = out_dir / f"{name}.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                base_val = json.loads((out_dir / "baseline.json").read_text(encoding="utf-8"))["val_loss"]
                d["val_loss"] = base_val + delta
                p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

            summary = abl.select_ablation_winners(out_dir)
            self.assertEqual(summary["winners"], ["value_residual", "partial_rope_50"])
            self.assertTrue((out_dir / "ablation_summary.md").is_file())

            comb = abl.run_single_ablation(
                name="combined",
                data_dir=data_dir,
                output_dir=out_dir,
                total_tokens=128,
                global_batch_tokens=64,
                micro_batch_blocks=2,
                seq_len=16,
                eval_every=0,
                final_eval_blocks=4,
                log_every=1,
                winners=summary["winners"],
                base_config=base_cfg,
                device_override="cpu",
            )
            self.assertTrue(comb["config"]["value_residual"])
            self.assertEqual(comb["config"]["partial_rope_fraction"], 0.5)
            self.assertEqual(comb["config"]["nope_every_n"], 0)

    def test_wave2_variants_and_compile_blocks_varying_doc_boundaries(self) -> None:
        preset = mv2.ModelV2Config.preset_135m()
        cfg_vr_mtp = abl.resolve_ablation_config(preset, "vr_mtp")
        cfg_gated_vr_mtp = abl.resolve_ablation_config(preset, "gated_vr_mtp")
        self.assertTrue(cfg_vr_mtp.value_residual)
        self.assertEqual(cfg_vr_mtp.mtp_k, 1)
        self.assertFalse(cfg_vr_mtp.gated_attention)
        self.assertTrue(cfg_gated_vr_mtp.gated_attention)
        self.assertTrue(cfg_gated_vr_mtp.value_residual)
        self.assertEqual(cfg_gated_vr_mtp.mtp_k, 1)
        p_vr = mv2.ZLMv2(cfg_vr_mtp, device="meta").param_counts()
        p_gv = mv2.ZLMv2(cfg_gated_vr_mtp, device="meta").param_counts()
        self.assertEqual(p_vr["total"], p_gv["total"])
        self.assertEqual(p_vr["non_embed"], p_gv["non_embed"])

        torch.manual_seed(99)
        cfg = mv2.ModelV2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            context_length=24,
            extended_context_length=64,
            qk_norm=True,
            gated_attention=True,
            value_residual=True,
            canon_layers=True,
            mtp_k=1,
        )
        eager = mv2.ZLMv2(cfg, device="cpu")
        compiled = mv2.ZLMv2(cfg, device="cpu")
        compiled.load_state_dict(eager.state_dict())
        compiled.compile_blocks()

        # Two batches with distinct document counts and boundary offsets to ensure zero recompiles
        batches = [
            torch.tensor([[0, 70, 71, 72, 1, 0, 80, 81, 1, 0, 90, 91, 92, 93, 94, 95, 1]], dtype=torch.long),
            torch.tensor([[0, 65, 66, 1, 0, 67, 68, 69, 1, 0, 72, 73, 1, 0, 75, 76, 1]], dtype=torch.long),
        ]
        for seq in batches:
            x, y = seq[:, :-1], seq[:, 1:]
            eager.zero_grad(set_to_none=True)
            compiled.zero_grad(set_to_none=True)
            l_e, _ = eager(x, y, include_mtp=True, chunk_tokens=8)
            l_c, _ = compiled(x, y, include_mtp=True, chunk_tokens=8)
            self.assertLess(float((l_e - l_c).abs().item()), 1e-4)
            l_e.backward()
            l_c.backward()
            max_g = max(
                float((p_e.grad - p_c.grad).abs().max().item())
                for p_e, p_c in zip(eager.parameters(), compiled.parameters())
                if p_e.grad is not None
            )
            self.assertLess(max_g, 1e-4)

    def test_wave3_variants_and_ddp_compile_canon_step(self) -> None:
        preset = mv2.ModelV2Config.preset_135m()
        cfg_noconv = abl.resolve_ablation_config(preset, "gated_vr_mtp_nope")
        cfg_conv = abl.resolve_ablation_config(preset, "gated_vr_mtp_nope_canon")

        self.assertTrue(cfg_noconv.gated_attention)
        self.assertTrue(cfg_noconv.value_residual)
        self.assertEqual(cfg_noconv.mtp_k, 1)
        self.assertEqual(cfg_noconv.nope_every_n, 4)
        self.assertFalse(cfg_noconv.canon_layers)
        self.assertEqual(cfg_noconv.intermediate_size, preset.intermediate_size - (preset.hidden_size // 2))

        self.assertTrue(cfg_conv.gated_attention)
        self.assertTrue(cfg_conv.value_residual)
        self.assertEqual(cfg_conv.mtp_k, 1)
        self.assertEqual(cfg_conv.nope_every_n, 4)
        self.assertTrue(cfg_conv.canon_layers)
        self.assertEqual(cfg_conv.canon_kernel_size, 4)
        self.assertEqual(cfg_conv.intermediate_size, cfg_noconv.intermediate_size)

        with tempfile.TemporaryDirectory() as tmp:
            port = _find_free_port()
            mp.spawn(_ddp_compile_worker, args=(2, port, tmp), nprocs=2, join=True)
            r0 = torch.load(Path(tmp) / "rank0.pt", weights_only=True)
            r1 = torch.load(Path(tmp) / "rank1.pt", weights_only=True)
            self.assertGreater(r0["loss"], 0.0)
            self.assertTrue(np.isfinite(r0["loss"]))
            self.assertEqual(set(r0["state"].keys()), set(r1["state"].keys()))
            max_param_diff = max(
                float((r0["state"][k] - r1["state"][k]).abs().max().item())
                for k in r0["state"]
            )
            self.assertLess(max_param_diff, 1e-6)


if __name__ == "__main__":
    unittest.main()
