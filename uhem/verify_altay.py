"""Verify GPU kernels, OneJev, W&B reachability, and HF Hub speeds on UHeM Altay."""

from __future__ import annotations

import http.client
import importlib.metadata
import os
from pathlib import Path
import sys
import time

import causal_conv1d
import flash_attn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from huggingface_hub import HfApi, hf_hub_download
from qev.engine import DecisionEngine
from qev.readout import Readout, ReadoutConfig
from qev.schema import SystemOneRequest
import torch
import transformers
from transformers import ModernBertModel, Qwen3_5ForConditionalGeneration


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: verify_altay.py <workdir>")
    workdir = Path(sys.argv[1])
    workdir.mkdir(parents=True, exist_ok=True)

    print("python:", sys.version.split()[0])
    print("torch:", torch.__version__, "cuda:", torch.version.cuda)
    print("cxx11_abi:", torch._C._GLIBCXX_USE_CXX11_ABI)
    print("cuda_available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this node")

    print("gpu:", torch.cuda.get_device_name(0))
    print("transformers:", transformers.__version__)
    print("flash_attn:", flash_attn.__version__)
    print("causal_conv1d:", causal_conv1d.__version__)
    print(
        "flash-linear-attention:",
        importlib.metadata.version("flash-linear-attention"),
    )
    print("qev:", importlib.metadata.version("qev"))

    with torch.inference_mode():
        q = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.bfloat16)
        fa_out = flash_attn.flash_attn_func(q, k, v, causal=False)
        torch.cuda.synchronize()
        assert fa_out.shape == (2, 128, 8, 64)
        assert torch.isfinite(fa_out).all()
        print("flash_attn_func_ok:", tuple(fa_out.shape))

        x = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)
        cc_out = causal_conv1d.causal_conv1d_fn(x, weight, bias, activation="silu")
        torch.cuda.synchronize()
        assert cc_out.shape == (2, 64, 128)
        assert torch.isfinite(cc_out).all()
        print("causal_conv1d_fn_ok:", tuple(cc_out.shape))

        gq = torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        gk = torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        gv = torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        gg = -torch.rand(2, 128, 4, device="cuda", dtype=torch.float32)
        gbeta = torch.rand(2, 128, 4, device="cuda", dtype=torch.bfloat16)
        gdr_out, _ = chunk_gated_delta_rule(gq, gk, gv, gg, gbeta)
        torch.cuda.synchronize()
        assert gdr_out.shape == (2, 128, 4, 64)
        assert torch.isfinite(gdr_out).all()
        print("chunk_gated_delta_rule_ok:", tuple(gdr_out.shape))

    req = SystemOneRequest(
        state="Merhaba",
        questions={"q": {"type": "noul", "instructions": "Test?"}},
    )
    assert DecisionEngine is not None
    assert Readout is not None
    assert ReadoutConfig is not None
    assert ModernBertModel is not None
    assert Qwen3_5ForConditionalGeneration is not None
    print("qev_and_model_classes_ok:", list(req.questions.keys()))

    conn = http.client.HTTPSConnection("api.wandb.ai", timeout=10)
    conn.request("HEAD", "/")
    resp = conn.getresponse()
    print("wandb_api_status:", resp.status, resp.reason)
    conn.close()

    api = HfApi()
    who = api.whoami()
    print("hf_user:", who["name"])

    theses_info = api.dataset_info("umutertugrul/turkish-academic-theses-dataset")
    print("gated_theses_sha:", theses_info.sha)

    finewiki_rev = "8bd13e72e6a002407649b3e898535f42ceb1aeb9"
    repo_files = api.list_repo_files(
        repo_id="HuggingFaceFW/finewiki",
        repo_type="dataset",
        revision=finewiki_rev,
    )
    trwiki_files = sorted(
        f for f in repo_files if f.startswith("data/trwiki/") and f.endswith(".parquet")
    )
    if not trwiki_files:
        raise RuntimeError("No data/trwiki/*.parquet file found in HuggingFaceFW/finewiki")
    dl_target = trwiki_files[0]
    dl_dir = workdir / "dl_test"
    t0 = time.perf_counter()
    dl_path = Path(
        hf_hub_download(
            repo_id="HuggingFaceFW/finewiki",
            filename=dl_target,
            repo_type="dataset",
            revision=finewiki_rev,
            local_dir=str(dl_dir),
        )
    )
    dl_elapsed = time.perf_counter() - t0
    dl_mb = dl_path.stat().st_size / (1024 * 1024)
    print(
        f"hf_download_ok: file={dl_target} size_mib={dl_mb:.2f} "
        f"elapsed_s={dl_elapsed:.2f} speed_mib_s={dl_mb / dl_elapsed:.2f}"
    )

    corpus_repo = "137N/zlm-turkish-pretrain"
    api.create_repo(
        repo_id=corpus_repo,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )
    probe_path = workdir / "probe_64mb.bin"
    probe_bytes = 64 * 1024 * 1024
    probe_path.write_bytes(os.urandom(probe_bytes))

    t1 = time.perf_counter()
    api.upload_file(
        path_or_fileobj=str(probe_path),
        path_in_repo="_verify/probe_64mb.bin",
        repo_id=corpus_repo,
        repo_type="dataset",
        commit_message="Verify upload speed from UHeM Altay",
    )
    ul_elapsed = time.perf_counter() - t1
    ul_mb = probe_bytes / (1024 * 1024)
    print(
        f"hf_upload_ok: repo={corpus_repo} size_mib={ul_mb:.2f} "
        f"elapsed_s={ul_elapsed:.2f} speed_mib_s={ul_mb / ul_elapsed:.2f}"
    )

    api.delete_file(
        path_in_repo="_verify/probe_64mb.bin",
        repo_id=corpus_repo,
        repo_type="dataset",
        commit_message="Remove temporary upload verification probe",
    )
    print("hf_probe_deleted_ok")
    print("ALTAY_VERIFY_ALL_OK")


if __name__ == "__main__":
    main()
