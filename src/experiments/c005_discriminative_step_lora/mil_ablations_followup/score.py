"""Score a C005 MIL Ablation checkpoint across all 5 eval splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.mil_ablations_followup.train import (
    ABLATION_ARMS,
    ARM_SPECS,
    aggregate_ablation_logits,
    build_ablation_head,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    load_mil_ckpt,
)
from src.utils.gen_ab_lora import format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.step_value_lora import extract_batch_step_hidden, pack_encoded_batches


@torch.no_grad()
def score_ablation_ckpt_shard(
    *,
    arm: str,
    model: torch.nn.Module,
    head: torch.nn.Module,
    tok,
    ckpt_path: Path,
    datasets: dict[str, list[dict]],
    out_scores_dir: Path,
    shard_idx: int,
    num_shards: int,
    max_seq_len: int,
    kappa: float,
    device: torch.device,
    adapter_name: str = "step",
    max_eval_tokens: int = 8192,
    max_eval_bs: int = 16,
) -> None:
    agg = ARM_SPECS[arm]["agg"]
    load_mil_ckpt(model, head, adapter_name, ckpt_path)
    set_active_adapter(model, adapter_name, trainable=False)
    model.eval()
    head.eval()
    out_scores_dir.mkdir(parents=True, exist_ok=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    for split_name, rows in datasets.items():
        shard_rows = [r for i, r in enumerate(rows) if (i % num_shards) == shard_idx]
        out_path = out_scores_dir / f"{split_name}_shard{shard_idx}.jsonl"
        done: set[str] = set()
        if out_path.exists():
            with out_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done.add(str(json.loads(line)["id"]))
                    except json.JSONDecodeError:
                        continue
        todo = [r for r in shard_rows if str(r["id"]) not in done]
        if not todo:
            continue
        encs = [
            format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False)
            for r in todo
        ]
        batches = pack_encoded_batches(encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs)
        with out_path.open("a", encoding="utf-8") as fout:
            for b_idx in batches:
                b_res = extract_batch_step_hidden(
                    model, [encs[i] for i in b_idx], device, pad_token_id=int(pad_id)
                )
                for idx_in_todo, (_, s_hid, s_valid) in zip(b_idx, b_res):
                    r = todo[idx_in_todo]
                    enc = encs[idx_in_todo]
                    vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                    if agg == "m4_mil_abmil":
                        out = head(s_hid, valid_mask=vmask)
                        rec_out = {
                            "id": str(r["id"]),
                            "validity_logits": [float(v) for v in out["inst_logits"].detach().cpu().tolist()],
                            "bag_logit": float(out["bag_logit"].detach().cpu().item()),
                            "attn_weights": [float(v) for v in out["attn_weights"].detach().cpu().tolist()],
                            "signed_attn": [float(v) for v in out["signed_attn"].detach().cpu().tolist()],
                            "step_valid": list(s_valid),
                            "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                        }
                    else:
                        z = head(s_hid)
                        bag_logit = aggregate_ablation_logits(z, arm, valid_mask=vmask, kappa=kappa)
                        rec_out = {
                            "id": str(r["id"]),
                            "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                            "bag_logit": float(bag_logit.detach().cpu().item()),
                            "step_valid": list(s_valid),
                            "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                        }
                    fout.write(json.dumps(rec_out) + "\n")
            fout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ABLATION_ARMS, required=True)
    ap.add_argument("--tag", choices=("end", "best_auroc"), required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    ckpt_name = "ckpt_end.pt" if args.tag == "end" else "ckpt_best_auroc.pt"
    ckpt_path = args.out / "checkpoints" / args.arm / ckpt_name
    out_dir = args.out / "scores" / args.arm / args.tag
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    load_kwargs: dict = {"dtype": torch.bfloat16}
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
    hidden_size = int(getattr(model.config, "hidden_size", None) or model.config.text_config.hidden_size)
    if hasattr(model, "lm_head"):
        del model.lm_head
    lora_cfg = ms["lora"]
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=("step",),
    )
    model.to(device)
    head = build_ablation_head(
        args.arm,
        hidden_size=hidden_size,
        init_bias=float(params["init_bias"]),
        abmil_attn_dim=int(params["abmil_attn_dim"]),
    ).to(device)

    score_ablation_ckpt_shard(
        arm=args.arm,
        model=model,
        head=head,
        tok=tok,
        ckpt_path=ckpt_path,
        datasets=datasets,
        out_scores_dir=out_dir,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        max_seq_len=int(ms["max_seq_len"]),
        kappa=float(params["softmin_kappa"]),
        device=device,
        max_eval_tokens=int(params.get("max_eval_tokens", 8192)),
        max_eval_bs=int(params.get("max_eval_bs", 16)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
