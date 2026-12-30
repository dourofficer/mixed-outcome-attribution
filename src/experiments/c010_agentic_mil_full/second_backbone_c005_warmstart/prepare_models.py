"""Download and verify second-backbone C005 models on node21 (Llama-3.1-Nemotron-Nano-8B-v1 & Ministral-3-8B-Reasoning-2512).

Inputs
    --skip-verify   skip real-model load_c009_ckpt round-trip check (default: False)

Outputs
    /export/home3/thanhdo/hub/nvidia/Llama-3.1-Nemotron-Nano-8B-v1             full HF snapshot (LlamaForCausalLM)
    /export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512          HF snapshot excluding duplicate consolidated.safetensors
    /export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512-text     lossless Ministral3ForCausalLM text decoder + fixed fast tokenizer
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Ministral3ForCausalLM,
    Mistral3ForConditionalGeneration,
)

from src.utils.agentic_mil_engine import load_c009_ckpt
from src.utils.gen_ab_lora import get_adapter_state_dict, inject_lora, set_active_adapter
from src.utils.step_value_lora import StepValueHead

NEMOTRON_REPO = "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"
NEMOTRON_DIR = Path("/export/home3/thanhdo/hub/nvidia/Llama-3.1-Nemotron-Nano-8B-v1")

MINISTRAL_REPO = "mistralai/Ministral-3-8B-Reasoning-2512"
MINISTRAL_RAW_DIR = Path("/export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512")
MINISTRAL_TEXT_DIR = Path("/export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512-text")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _shards_complete(model_dir: Path) -> bool:
    idx = model_dir / "model.safetensors.index.json"
    if not idx.is_file() or not (model_dir / "config.json").is_file():
        return False
    wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
    if not wm:
        return False
    return all((model_dir / fname).is_file() for fname in set(wm.values()))


def _load_tok(model_dir: Path):
    kwargs = {"use_fast": True}
    if any(k in str(model_dir).lower() for k in ("mistral", "ministral")):
        try:
            return AutoTokenizer.from_pretrained(str(model_dir), fix_mistral_regex=True, **kwargs)
        except TypeError:
            pass
    return AutoTokenizer.from_pretrained(str(model_dir), **kwargs)


def download_nemotron() -> Path:
    if _shards_complete(NEMOTRON_DIR):
        print(f"[prepare_models] Nemotron already complete at {NEMOTRON_DIR}", flush=True)
        return NEMOTRON_DIR
    t0 = time.time()
    print(f"[prepare_models] Downloading {NEMOTRON_REPO} -> {NEMOTRON_DIR}", flush=True)
    NEMOTRON_DIR.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=NEMOTRON_REPO, local_dir=str(NEMOTRON_DIR), max_workers=2)
    assert _shards_complete(NEMOTRON_DIR), f"Incomplete shards in {NEMOTRON_DIR}"
    print(f"[prepare_models] Downloaded {NEMOTRON_REPO} in {time.time() - t0:.1f}s", flush=True)
    return NEMOTRON_DIR


def download_and_extract_ministral_text() -> Path:
    marker = MINISTRAL_TEXT_DIR / ".text_extract_verified"
    if _shards_complete(MINISTRAL_TEXT_DIR) and marker.is_file():
        print(f"[prepare_models] Ministral text decoder already verified at {MINISTRAL_TEXT_DIR}", flush=True)
        return MINISTRAL_TEXT_DIR

    if not _shards_complete(MINISTRAL_RAW_DIR):
        t0 = time.time()
        print(f"[prepare_models] Downloading {MINISTRAL_REPO} (excluding consolidated.safetensors) -> {MINISTRAL_RAW_DIR}", flush=True)
        MINISTRAL_RAW_DIR.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=MINISTRAL_REPO,
            local_dir=str(MINISTRAL_RAW_DIR),
            ignore_patterns=["consolidated*.safetensors", "params.json"],
            max_workers=2,
        )
        assert _shards_complete(MINISTRAL_RAW_DIR), f"Incomplete shards in {MINISTRAL_RAW_DIR}"
        print(f"[prepare_models] Downloaded {MINISTRAL_REPO} in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    print(f"[prepare_models] Extracting lossless Ministral3ForCausalLM -> {MINISTRAL_TEXT_DIR}", flush=True)
    vlm = Mistral3ForConditionalGeneration.from_pretrained(
        str(MINISTRAL_RAW_DIR),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    vlm.eval()
    test_ids = torch.tensor([[1, 200, 300, 400, 500, 600]], dtype=torch.long)
    with torch.no_grad():
        ref_hidden = vlm.model.language_model(input_ids=test_ids, use_cache=False).last_hidden_state.clone()
        ref_logits = vlm.lm_head(ref_hidden).clone()

    text_cfg = vlm.config.text_config
    text_cfg.tie_word_embeddings = bool(
        getattr(vlm.config, "tie_word_embeddings", getattr(text_cfg, "tie_word_embeddings", False))
    )
    with torch.device("meta"):
        clm = Ministral3ForCausalLM(text_cfg)
    clm.model = vlm.model.language_model
    clm.lm_head = vlm.lm_head
    del vlm
    gc.collect()

    MINISTRAL_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    clm.save_pretrained(str(MINISTRAL_TEXT_DIR), max_shard_size="5GB")
    del clm
    gc.collect()

    tok = _load_tok(MINISTRAL_RAW_DIR)
    tok.save_pretrained(str(MINISTRAL_TEXT_DIR))

    # Reload via AutoModelForCausalLM and assert exact hidden-state & logit parity
    clm_re = AutoModelForCausalLM.from_pretrained(
        str(MINISTRAL_TEXT_DIR),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    clm_re.eval()
    with torch.no_grad():
        got_hidden = clm_re.model(input_ids=test_ids, use_cache=False).last_hidden_state
        got_logits = clm_re(input_ids=test_ids, use_cache=False).logits
    max_h_diff = float((got_hidden.float() - ref_hidden.float()).abs().max().item())
    max_l_diff = float((got_logits.float() - ref_logits.float()).abs().max().item())
    print(
        f"[prepare_models] Extracted {type(clm_re).__name__} in {time.time() - t1:.1f}s | "
        f"parity max_hidden_diff={max_h_diff:.6g} max_logit_diff={max_l_diff:.6g}",
        flush=True,
    )
    assert max_h_diff <= 1e-5 and max_l_diff <= 1e-5, (
        f"Parity mismatch: max_hidden_diff={max_h_diff}, max_logit_diff={max_l_diff}"
    )
    marker.write_text(
        json.dumps(
            {
                "model_class": type(clm_re).__name__,
                "max_hidden_diff": max_h_diff,
                "max_logit_diff": max_l_diff,
                "hidden_size": int(clm_re.config.hidden_size),
                "num_hidden_layers": int(clm_re.config.num_hidden_layers),
                "max_position_embeddings": int(clm_re.config.max_position_embeddings),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    del clm_re
    gc.collect()
    return MINISTRAL_TEXT_DIR


def verify_model_for_c005_and_c010(model_dir: Path) -> None:
    print(f"[prepare_models] Verifying {model_dir} (tokenizer + AutoModelForCausalLM + load_c009_ckpt)", flush=True)
    tok = _load_tok(model_dir)
    enc = tok("Problem: 2+2\nStep 1: 4", return_offsets_mapping=True, add_special_tokens=False)
    assert tok.is_fast and len(enc["input_ids"]) == len(enc["offset_mapping"]) > 0

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if hasattr(model, "lm_head"):
        del model.lm_head
    hidden_size = int(model.config.hidden_size)
    replaced, n_lora = inject_lora(
        model, target_modules=LORA_TARGETS, r=16, alpha=32.0, dropout=0.05, adapter_names=("step",)
    )
    set_active_adapter(model, "step", trainable=True)
    head = StepValueHead(hidden_size=hidden_size, init_bias=0.0)
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "ckpt_end.pt"
        torch.save(
            {
                "arm": "m3_mil_softmin_lse",
                "adapter_name": "step",
                "state_dict": get_adapter_state_dict(model, "step"),
                "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "metadata": {"opt_step": 312},
            },
            ckpt_p,
        )
        # Re-inject with C010 adapter name and load checkpoint
        model2 = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True)
        if hasattr(model2, "lm_head"):
            del model2.lm_head
        inject_lora(
            model2, target_modules=LORA_TARGETS, r=16, alpha=32.0, dropout=0.05, adapter_names=("c010_p1e_mil",)
        )
        head2 = StepValueHead(hidden_size=hidden_size, init_bias=1.0)
        meta = load_c009_ckpt(model2, head2, None, "c010_p1e_mil", ckpt_p, strict_head=True)
        assert meta["opt_step"] == 312
        del model2, head2
    print(
        f"[prepare_models] VERIFIED {model_dir.name}: cls={type(model).__name__} "
        f"layers={model.config.num_hidden_layers} hidden={hidden_size} "
        f"max_pos={model.config.max_position_embeddings} lora_layers={len(replaced)} lora_params={n_lora:,}",
        flush=True,
    )
    del model, head
    gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    nem_dir = download_nemotron()
    min_dir = download_and_extract_ministral_text()
    if not args.skip_verify:
        verify_model_for_c005_and_c010(nem_dir)
        verify_model_for_c005_and_c010(min_dir)
    print("[prepare_models] ALL MODELS READY & VERIFIED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
