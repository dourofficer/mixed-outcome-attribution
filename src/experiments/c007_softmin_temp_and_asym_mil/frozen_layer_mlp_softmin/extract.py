"""Single-pass multi-layer frozen hidden-state extraction for Qwen3.5-9B on clean ActPRM + 5 eval splits.

Inputs
    --config   resolved config.resolved.yaml
    --out      output directory under assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/
    --smoke    run minimal smoke subset (16 train / 16 eval traces)

Outputs
    <out>/embeddings/layer_<LL>/<split>.pt   per-(layer, split) dict mapping trace_id -> {h0, h_steps, step_valid, step_tok_lens}
    <out>/embeddings/.extract.done           stage completion marker
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace
from src.utils.mil_train_eval import (
    ALL_EVAL_SPLITS,
    build_block_ab_splits,
    load_clean_eval_datasets,
    patch_triton_hopper_workaround,
)
from src.utils.step_value_lora import get_backbone, pack_encoded_batches


def get_decoder_layers(backbone: nn.Module) -> nn.ModuleList:
    """Locate the 32 decoder layers on Qwen3.5 / standard causal LM backbones."""
    for attr_chain in (("layers",), ("language_model", "layers"), ("model", "layers")):
        cur: Any = backbone
        ok = True
        for name in attr_chain:
            if hasattr(cur, name):
                cur = getattr(cur, name)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise AttributeError(f"Could not locate decoder layers on backbone {type(backbone).__name__}")


def _encode_split(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> list[EncodedTrace]:
    return [
        format_and_encode_trace(str(r["prompt"]), r["steps"], tokenizer, max_seq_len=max_seq_len)
        for r in rows
    ]


def _compute_batch_positions(
    encs: list[EncodedTrace],
) -> tuple[list[int], list[list[int]], list[list[bool]]]:
    prompt_positions: list[int] = []
    step_positions_list: list[list[int]] = []
    step_valids_list: list[list[bool]] = []
    for e in encs:
        seq_len = len(e.input_ids)
        p_pos = min(max(0, e.prompt_len - 1), seq_len - 1)
        prompt_positions.append(p_pos)
        s_pos: list[int] = []
        s_val: list[bool] = []
        last_pos = p_pos
        for s, end in e.step_spans:
            if end > s:
                pos = min(end - 1, seq_len - 1)
                s_pos.append(pos)
                s_val.append(True)
                last_pos = pos
            else:
                s_pos.append(last_pos)
                s_val.append(False)
        step_positions_list.append(s_pos)
        step_valids_list.append(s_val)
    return prompt_positions, step_positions_list, step_valids_list


def extract_split_multilayer(
    *,
    backbone: nn.Module,
    decoder_layers: nn.ModuleList,
    layers_1idx: list[int],
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    max_tokens: int,
    max_bs: int,
    device: torch.device,
    split_name: str,
) -> dict[int, dict[str, dict[str, Any]]]:
    """Run one batched forward pass over rows and capture prompt-end + step-end states for all layers."""
    num_layers = len(decoder_layers)
    for l_idx in layers_1idx:
        if l_idx < 1 or l_idx > num_layers:
            raise ValueError(f"Layer {l_idx} out of range 1..{num_layers}")

    encs = _encode_split(rows, tokenizer, max_seq_len=max_seq_len)
    batches = pack_encoded_batches(encs, max_tokens=max_tokens, max_bs=max_bs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    out_by_layer: dict[int, dict[str, dict[str, Any]]] = {l_idx: {} for l_idx in layers_1idx}

    # Current-batch extraction buffers filled by lightweight forward hooks
    cur_ctx: dict[str, Any] = {}
    hook_layers = [l_idx for l_idx in layers_1idx if l_idx < num_layers]
    handles = []

    def _capture_tensor(l_idx: int, hidden: torch.Tensor) -> None:
        # hidden: [B, S, H]
        p_pos_list: list[int] = cur_ctx["p_pos"]
        s_pos_list: list[list[int]] = cur_ctx["s_pos"]
        s_val_list: list[list[bool]] = cur_ctx["s_val"]
        batch_rows: list[dict[str, Any]] = cur_ctx["rows"]
        batch_encs: list[EncodedTrace] = cur_ctx["encs"]
        layer_store = out_by_layer[l_idx]
        for b_i, (row, enc) in enumerate(zip(batch_rows, batch_encs)):
            h_seq = hidden[b_i]
            h0 = h_seq[p_pos_list[b_i]].detach().to(dtype=torch.bfloat16, device="cpu")
            idx_t = torch.tensor(s_pos_list[b_i], dtype=torch.long, device=hidden.device)
            hs = h_seq.index_select(0, idx_t).detach().to(dtype=torch.bfloat16, device="cpu")
            layer_store[str(row["id"])] = {
                "h0": h0,
                "h_steps": hs,
                "step_valid": s_val_list[b_i],
                "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
            }

    for l_idx in hook_layers:
        def _make_hook(layer_num: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                _capture_tensor(layer_num, h)
            return _hook

        handles.append(decoder_layers[l_idx - 1].register_forward_hook(_make_hook(l_idx)))

    try:
        with torch.inference_mode():
            for b_indices in tqdm(batches, desc=f"extract:{split_name}", leave=False):
                b_encs = [encs[i] for i in b_indices]
                b_rows = [rows[i] for i in b_indices]
                p_pos, s_pos, s_val = _compute_batch_positions(b_encs)
                cur_ctx["p_pos"] = p_pos
                cur_ctx["s_pos"] = s_pos
                cur_ctx["s_val"] = s_val
                cur_ctx["rows"] = b_rows
                cur_ctx["encs"] = b_encs

                max_len = max(len(e.input_ids) for e in b_encs)
                bs = len(b_encs)
                ids = torch.full((bs, max_len), int(pad_id), dtype=torch.long, device=device)
                attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
                for b_i, e in enumerate(b_encs):
                    sl = len(e.input_ids)
                    ids[b_i, :sl] = torch.tensor(e.input_ids, dtype=torch.long, device=device)
                    attn[b_i, :sl] = 1

                out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
                if num_layers in layers_1idx:
                    last_h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    _capture_tensor(num_layers, last_h)
    finally:
        for h in handles:
            h.remove()

    return out_by_layer


def main() -> int:
    patch_triton_hopper_workaround()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    model_cfg = cfg["setup"]["model"]["content"]
    layers_1idx = [int(x) for x in params["layers"]]

    emb_root = args.out / "embeddings"
    emb_root.mkdir(parents=True, exist_ok=True)
    done_marker = emb_root / ".extract.done"
    if done_marker.exists():
        print(f"[frozen_layer_mlp_softmin] {done_marker} exists; skipping extraction.", flush=True)
        return 0

    by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    rows_5k = [json.loads(ln) for ln in Path(by_ds["actprm_clean_mixed_5k_v1"]["splits_file"]).open(encoding="utf-8") if ln.strip()]
    rows_10k = [json.loads(ln) for ln in Path(by_ds["actprm_clean_mixed_10k_v1"]["splits_file"]).open(encoding="utf-8") if ln.strip()]
    train_splits = build_block_ab_splits(rows_5k, rows_10k)
    mixed_pairs = train_splits["block_a_pairs"]
    if args.smoke:
        mixed_pairs = mixed_pairs[: int(params.get("smoke_train_pairs", 8))]
    train_rows = [r for pair in mixed_pairs for r in pair]
    eval_datasets = load_clean_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=int(params.get("smoke_eval_traces", 16)),
    )

    splits_to_run: list[tuple[str, list[dict[str, Any]]]] = [("actprm_clean_train", train_rows)]
    for sname in ALL_EVAL_SPLITS:
        splits_to_run.append((sname, eval_datasets[sname]))

    pending = [
        (sname, rows)
        for sname, rows in splits_to_run
        if not all((emb_root / f"layer_{l_idx:02d}" / f"{sname}.pt").exists() for l_idx in layers_1idx)
    ]
    if not pending:
        done_marker.write_text(f"done {time.time():.0f}\n")
        print("[frozen_layer_mlp_softmin] all layer/split files already present.", flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = str(model_cfg["model_path"])
    max_seq_len = int(model_cfg.get("max_seq_len", 4096))
    print(f"[frozen_layer_mlp_softmin] loading frozen {model_path} on {device} for layers {layers_1idx}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if hasattr(model, "lm_head"):
        del model.lm_head
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    backbone = get_backbone(model)
    decoder_layers = get_decoder_layers(backbone)
    print(f"[frozen_layer_mlp_softmin] decoder layers={len(decoder_layers)}", flush=True)

    max_tokens = int(params.get("max_extract_tokens", 49152))
    max_bs = int(params.get("max_extract_bs", 48))

    t0 = time.time()
    for sname, rows in pending:
        ts = time.time()
        print(f"[extract] split={sname} n={len(rows)}", flush=True)
        by_layer = extract_split_multilayer(
            backbone=backbone,
            decoder_layers=decoder_layers,
            layers_1idx=layers_1idx,
            rows=rows,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            max_tokens=max_tokens,
            max_bs=max_bs,
            device=device,
            split_name=sname,
        )
        for l_idx, store in by_layer.items():
            ldir = emb_root / f"layer_{l_idx:02d}"
            ldir.mkdir(parents=True, exist_ok=True)
            tmp = ldir / f".{sname}.pt.tmp"
            dst = ldir / f"{sname}.pt"
            torch.save(store, tmp)
            tmp.replace(dst)
        print(f"[extract] split={sname} saved {len(layers_1idx)} layers in {time.time() - ts:.1f}s", flush=True)

    done_marker.write_text(f"done elapsed={time.time() - t0:.1f}s\n")
    print(f"[frozen_layer_mlp_softmin] extraction finished in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
