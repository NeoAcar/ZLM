"""CUDA checks against PyTorch for the fused ZLM training paths."""

import unittest

import torch
from torch.nn import functional as F

from scripts import model_v2 as model


@unittest.skipUnless(torch.cuda.is_available() and model.zlm_kernels is not None, "CUDA Triton required")
class TrainingKernelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        ids = torch.randint(2, 128, (2, 4095), device="cuda")
        ids[:, [1, 2, 4, 31, 32, 513, 2047, 4094]] = 0
        self.docs, self.positions, _ = model.compute_doc_packing(ids)

    def check_vjp(self, actual, expected, inputs):
        grad = torch.randn_like(expected)
        actual_grads = torch.autograd.grad(actual, inputs, grad)
        expected_grads = torch.autograd.grad(expected, inputs, grad)
        for a, b in zip((actual, *actual_grads), (expected, *expected_grads)):
            self.assertTrue(torch.isfinite(a).all())
            error = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
            self.assertLess(error.item(), 0.002)

    def test_canon_row_and_document_boundaries(self):
        x = torch.randn(2, 4095, 2048, device="cuda", requires_grad=True)
        norm = model.RMSNorm(2048).cuda()
        canon = model.CanonConv1d(2048).cuda()
        with torch.no_grad():
            canon.weight.normal_(0, 0.1)
        h = norm(x)
        expected = (h + canon(h, self.docs)).bfloat16()
        actual, residual = model.zlm_kernels.NormCanon.apply(x, norm.weight, canon.weight, self.positions, norm.eps, None)
        self.check_vjp(actual.float() + residual, expected.float() + x, (x, norm.weight, canon.weight))
        with torch.no_grad():
            x[:, :513].zero_()
            changed, _ = model.zlm_kernels.NormCanon.apply(x, norm.weight, canon.weight, self.positions, norm.eps, None)
        torch.testing.assert_close(changed[:, 513:], actual[:, 513:], rtol=0, atol=0)

    def test_qk_with_and_without_rotation(self):
        rope = model.RotaryEmbeddingV2(model.ModelV2Config()).cuda()
        rope.set_phase(False)
        norm = model.RMSNorm(128).cuda()
        x = torch.randn(2, 4095, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for rotate in (False, True):
            expected = norm(x)
            if rotate:
                expected = rope.apply(expected, self.positions)
            actual = model.zlm_kernels.RotaryNorm.apply(
                x, norm.weight, rope.cos, rope.sin, self.positions, norm.eps, rotate
            )
            self.check_vjp(actual, expected, (x, norm.weight))

    def test_large_vocab_masked_loss(self):
        hidden = torch.randn(129, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.empty(65536, 128, device="cuda", dtype=torch.bfloat16).normal_(0, 0.02).requires_grad_()
        targets = torch.randint(0, 65536, (129,), device="cuda")
        targets[::3] = -100
        for labels in (targets, torch.full_like(targets, -100)):
            expected = F.cross_entropy(F.linear(hidden, weight).float(), labels, reduction="sum")
            actual = model.zlm_kernels.ProjectedLoss.apply(hidden, weight, labels, -100, 64)
            self.check_vjp(actual, expected, (hidden, weight))

    def test_strided_gate(self):
        x = torch.randn(2, 63, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        packed = torch.randn(2, 63, 10, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        logits = packed[:, :, -4:]
        actual = model.zlm_kernels.AttentionGate.apply(x, logits)
        self.check_vjp(actual, x * logits.sigmoid(), (x, packed))

    def test_squared_down(self):
        x = torch.randn(2, 63, 448, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(128, 448, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        actual = F.linear(model.zlm_kernels.ReluSquared.apply(x), weight)
        self.check_vjp(actual, F.linear(F.relu(x).square(), weight), (x, weight))

    def test_value_residual(self):
        packed = torch.randn(2, 63, 10, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        first = torch.randn_like(packed, requires_grad=True)
        v = packed[:, :, 4:6]
        v_first = first[:, :, 4:6]
        lam = torch.tensor([0.457], device="cuda", dtype=torch.bfloat16, requires_grad=True)
        actual = model.zlm_kernels.MixValues.apply(v, v_first, lam)
        self.check_vjp(actual, (1 - lam) * v + lam * v_first, (packed, first, lam))

    def test_attention_residual_gradient(self):
        x = torch.randn(2, 4095, 128, device="cuda", requires_grad=True)
        delta = torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True)
        norm = model.RMSNorm(128).cuda()
        canon = model.CanonConv1d(128).cuda()
        with torch.no_grad():
            canon.weight.normal_(0, 0.1)
        h = norm(x + delta)
        expected = (h + canon(h, self.docs)).bfloat16()
        actual, residual = model.zlm_kernels.NormCanon.apply(
            x, norm.weight, canon.weight, self.positions, norm.eps, delta
        )
        self.check_vjp(residual + actual, x + delta + expected, (x, delta, norm.weight, canon.weight))

    def test_muon_symmetric_gram(self):
        for n, k in ((64, 128), (512, 2048), (2048, 7168)):
            x = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
            for matrix in (x, x.T.contiguous().T):
                gram = model.zlm_kernels.symmetric_gram(matrix)
                torch.testing.assert_close(gram, gram.T, rtol=0, atol=0)
                reference = matrix.float() @ matrix.float().T
                self.assertLess(((gram.float() - reference).norm() / reference.norm()).item(), 0.004)
                poly = model.zlm_kernels.symmetric_gram(gram, alpha=2.0315, beta=-4.775)
                expected = torch.addmm(gram.float(), gram.float(), gram.float(), beta=-4.775, alpha=2.0315)
                self.assertLess(((poly.float() - expected).norm() / expected.norm()).item(), 0.004)

    def test_packed_head_gradients(self):
        rope = model.RotaryEmbeddingV2(model.ModelV2Config()).cuda()
        rope.set_phase(False)
        q_norm = model.RMSNorm(128).cuda()
        k_norm = model.RMSNorm(128).cuda()
        x = torch.randn(2, 65, 10, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        pos = self.positions[:, :65].contiguous()
        for rotate in (True, False):
            q, k, v, gate = x.split((4, 1, 1, 4), dim=2)
            q, k = q_norm(q), k_norm(k)
            if rotate:
                q, k = rope.apply(q, pos), rope.apply(k, pos)
            expected = torch.cat((q, k, v, gate), dim=2)
            actual = model.zlm_kernels.PackedHeads.apply(
                x, q_norm.weight, k_norm.weight, rope.cos, rope.sin, pos, q_norm.eps, rotate, 4, 1
            )
            self.check_vjp(torch.cat(actual, dim=2), expected, (x, q_norm.weight, k_norm.weight))

    def test_muon_momentum_and_decay(self):
        grad = torch.randn(512, 2048, device="cuda")
        buf = torch.randn_like(grad)
        expected_buf = buf.clone()
        param = torch.randn_like(grad)
        expected = param.clone()
        for step in range(3):
            expected_buf.lerp_(grad, 1.0 - 0.95)
            update = model.zlm_kernels.prepare_muon(grad, buf, 0.95)
            torch.testing.assert_close(buf, expected_buf)
            torch.testing.assert_close(update, grad.lerp(expected_buf, 0.95).bfloat16())
            if step % 2:
                update = update.T.contiguous().T
            expected.mul_(0.9998).add_(update.float(), alpha=-0.01)
            model.zlm_kernels.decay_add_(param, update, 0.9998, -0.01)
            torch.testing.assert_close(param, expected)
            grad.normal_()

    def test_cached_cast_refreshes_after_muon(self):
        weights = [torch.nn.Parameter(torch.randn(128, 128, device="cuda")) for _ in range(2)]
        opt = model.MuonOptimizer(weights, lr=0.01)
        first = model._CachedCast.apply(*weights)
        first.float().sum().backward()
        same = model._CachedCast.apply(*weights)
        self.assertEqual(first.data_ptr(), same.data_ptr())
        same.float().sum().backward()
        for w in weights:
            torch.testing.assert_close(w.grad, torch.full_like(w, 2.0))
        opt.step()
        new = model._CachedCast.apply(*weights)
        self.assertNotEqual(first.data_ptr(), new.data_ptr())
        torch.testing.assert_close(new, torch.cat(weights).bfloat16(), rtol=0, atol=0)

    def test_fused_adamw_refreshes_cached_cast_and_resume_parity(self):
        cfg = model.ModelV2Config(
            vocab_size=512,
            hidden_size=256,
            intermediate_size=512,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            context_length=128,
            extended_context_length=256,
            qk_norm=True,
            gated_attention=True,
            value_residual=True,
            mtp_k=1,
            nope_every_n=2,
            canon_layers=True,
        )
        m = model.ZLMv2(cfg, device="cuda")
        m.rope.set_phase(False, context_length=128)
        muon, adamw = model.build_optimizers_v2(m, muon_lr=1e-3, adamw_lr=1e-2)
        self.assertTrue(adamw.defaults.get("fused", False))

        x = torch.randint(64, 500, (2, 128), device="cuda", dtype=torch.long)
        y = torch.randint(64, 500, (2, 128), device="cuda", dtype=torch.long)

        v_before = m.embed_tokens.weight._version
        w0 = model._CachedCast.apply(m.embed_tokens.weight).clone()
        for _ in range(3):
            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = m.compute_loss(x, y, include_mtp=True, chunk_tokens=128)
            loss.backward()
            muon.step()
            adamw.step()

        self.assertGreater(m.embed_tokens.weight._version, v_before)
        w_after = model._CachedCast.apply(m.embed_tokens.weight)
        torch.testing.assert_close(w_after, m.embed_tokens.weight.bfloat16(), rtol=0, atol=0)
        self.assertGreater((w_after.float() - w0.float()).abs().max().item(), 1e-3)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            live_loss, _ = m.compute_loss(x, y, include_mtp=True, chunk_tokens=128)
        m2 = model.ZLMv2(cfg, device="cuda")
        m2.rope.set_phase(False, context_length=128)
        m2.load_state_dict({k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, strict=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            reloaded_loss, _ = m2.compute_loss(x, y, include_mtp=True, chunk_tokens=128)
        torch.testing.assert_close(reloaded_loss, live_loss, rtol=0, atol=0)
