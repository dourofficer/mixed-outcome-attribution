"""Fast GPU diagnostic comparing solution-token NLL/ppl across plain vs official chat templates.

Inputs
    8 clean ActPRM validation traces from setup/dataset/actprm_clean_mixed_5k_v1.yaml
    Both local backbones (Llama-3.1-Nemotron-Nano-8B-v1, Ministral-3-8B-Reasoning-2512-text)

Outputs
    assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/template_diag.json
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_PATH = Path("assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/template_diag.json")
MODELS = {
    "nemotron_nano8b": "/export/home3/thanhdo/hub/nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
    "ministral3_8b": "/export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512-text",
}


def _load_tok(path: str):
    if any(k in path.lower() for k in ("mistral", "ministral")):
        try:
            return AutoTokenizer.from_pretrained(path, use_fast=True, fix_mistral_regex=True)
        except TypeError:
            pass
    return AutoTokenizer.from_pretrained(path, use_fast=True)


def _render_prefix(prompt: str, tok, bb: str, mode: str) -> str:
    p = prompt.strip()
    if mode == "plain_no_bos":
        return f"Problem:\n{p}\n\nSolution:\n"
    if mode == "plain_bos":
        return f"{tok.bos_token}Problem:\n{p}\n\nSolution:\n"
    if bb == "nemotron_nano8b":
        if mode == "chat_think_off":
            return tok.apply_chat_template(
                [{"role": "system", "content": "detailed thinking off"}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if mode == "chat_think_on":
            return (
                tok.apply_chat_template(
                    [{"role": "system", "content": "detailed thinking on"}, {"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + "<think>\n"
            )
        if mode == "chat_empty_sys":
            return tok.apply_chat_template(
                [{"role": "system", "content": ""}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if mode == "chat_solve_step_sys":
            return tok.apply_chat_template(
                [{"role": "system", "content": "Solve the math problem step by step."}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
    else:
        if mode == "chat_inst_direct":
            return tok.apply_chat_template(
                [{"role": "system", "content": "Solve the math problem step by step."}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if mode == "chat_inst_think":
            return (
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + "[THINK]"
            )
        if mode == "chat_inst_no_sys":
            return tok.apply_chat_template(
                [{"role": "system", "content": ""}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if mode == "chat_inst_default_sys_direct":
            return tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
    raise ValueError(f"Unknown mode {mode} for {bb}")


def main() -> int:
    sp = Path(yaml.safe_load(open("setup/dataset/actprm_clean_mixed_5k_v1.yaml"))["splits_file"])
    rows = [json.loads(l) for l in sp.open(encoding="utf-8") if l.strip()]
    val_rows = [r for r in rows if r["split"] == "val"][:8]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    modes_by_bb = {
        "nemotron_nano8b": [
            "plain_no_bos",
            "plain_bos",
            "chat_think_off",
            "chat_think_on",
            "chat_empty_sys",
            "chat_solve_step_sys",
        ],
        "ministral3_8b": [
            "plain_no_bos",
            "plain_bos",
            "chat_inst_direct",
            "chat_inst_think",
            "chat_inst_no_sys",
            "chat_inst_default_sys_direct",
        ],
    }

    results: dict = {}
    for bb, path in MODELS.items():
        print(f"\n=== Benchmarking templates for {bb} ({path}) ===", flush=True)
        tok = _load_tok(path)
        jinja_p = Path(path) / "chat_template.jinja"
        if not getattr(tok, "chat_template", None) and jinja_p.is_file():
            tok.chat_template = jinja_p.read_text(encoding="utf-8")
        print(
            f"  bos={tok.bos_token!r}({tok.bos_token_id}) eos={tok.eos_token!r}({tok.eos_token_id}) "
            f"pad={tok.pad_token!r}({tok.pad_token_id}) has_chat_template={bool(tok.chat_template)}",
            flush=True,
        )
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
        m.eval()
        bb_res: dict = {"bos_token_id": tok.bos_token_id, "pad_token_id": tok.pad_token_id, "modes": {}}

        with torch.no_grad():
            for mode in modes_by_bb[bb]:
                nlls: list[float] = []
                hnorms: list[float] = []
                first_ids_sample = None
                prefix_preview = None
                double_bos = False
                starts_with_bos = True
                for idx, r in enumerate(val_rows):
                    prefix = _render_prefix(r["prompt"], tok, bb, mode)
                    sol = "\n\n".join(str(s) for s in r["steps"])
                    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
                    s_ids = tok(sol, add_special_tokens=False)["input_ids"]
                    if idx == 0:
                        first_ids_sample = p_ids[:6]
                        prefix_preview = prefix[:140]
                    if tok.bos_token_id is not None:
                        if not p_ids or p_ids[0] != tok.bos_token_id:
                            starts_with_bos = False
                        if len(p_ids) >= 2 and p_ids[0] == tok.bos_token_id and p_ids[1] == tok.bos_token_id:
                            double_bos = True
                    ids_full = (p_ids + s_ids)[:2048]
                    p_len = len(p_ids)
                    if len(ids_full) <= p_len + 2:
                        continue
                    t_ids = torch.tensor([ids_full], dtype=torch.long, device=device)
                    h = m.model(input_ids=t_ids, use_cache=False).last_hidden_state
                    logits = m.lm_head(h[:, p_len - 1 : -1, :]).float()
                    targets = t_ids[:, p_len:]
                    nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
                    nlls.append(nll)
                    hnorms.append(float(h[0, p_len:].float().norm(dim=-1).mean().item()))

                mean_nll = sum(nlls) / max(1, len(nlls))
                mean_h = sum(hnorms) / max(1, len(hnorms))
                ppl = math.exp(min(mean_nll, 20.0))
                rec = {
                    "n": len(nlls),
                    "mean_sol_nll": round(mean_nll, 4),
                    "ppl": round(ppl, 3),
                    "mean_h_norm": round(mean_h, 2),
                    "starts_with_bos": starts_with_bos,
                    "double_bos": double_bos,
                    "first_ids": first_ids_sample,
                    "prefix_preview": prefix_preview,
                }
                bb_res["modes"][mode] = rec
                print(
                    f"  {mode:28s}: nll={mean_nll:6.4f} ppl={ppl:8.2f} h_norm={mean_h:6.2f} "
                    f"bos0={starts_with_bos} dbl_bos={double_bos} ids[:6]={first_ids_sample}",
                    flush=True,
                )

        # Also check Llama-3.1 finetune right pad token ID if present
        ft_pad = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
        if isinstance(ft_pad, int) and ft_pad != getattr(tok, "unk_token_id", -999) and ft_pad >= 0:
            bb_res["finetune_right_pad_id"] = ft_pad
        results[bb] = bb_res
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
