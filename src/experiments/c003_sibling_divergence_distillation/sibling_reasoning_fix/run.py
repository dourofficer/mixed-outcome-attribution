"""Test anti-anchoring sibling-reasoning prompt fixes on PRM800K and ActPRM validation subsets.

Inputs
    --config    config.resolved.yaml (qwen3_8b_sibling_comparator_v2 + ref jsonl paths)
    --stage     run (GPU, optional --dataset) or score (CPU)
Outputs
    <out>/<dataset>/{fix1_unnumbered_after,fix2_sibling_laststep}_direct.jsonl
    <out>/<dataset>/{fix1_unnumbered_after,fix2_sibling_laststep,fix3_stage1_1280,fix3_two_stage_check}_reasoning.jsonl
    <out>/sibling_reasoning_fix.json   comparison vs ref single_reasoning & sibling1_reasoning (and direct modes)
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.utils.llm_judge import (
    candidate_logprobs_kv,
    chat_ids,
    chat_messages_ids,
    cut_thinking,
    format_sibling_message,
    format_single_message,
    prose_block,
)
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.run_config import load


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def _load_jsonl_map(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def load_val_items(ds_cfg: dict, split: str, max_pair_chars: int) -> tuple[list[dict], list[dict]]:
    """Load exact all-val mixed failures and exact 120-trace reasoning subset matching prior audits."""
    emb_path = Path(ds_cfg["embedding"])
    splits_file = Path(ds_cfg["splits_file"])
    ref_sr = _load_jsonl_map(Path(ds_cfg["ref_single_reasoning"]))
    ref_sd = _load_jsonl_map(Path(ds_cfg["ref_single_direct"]))
    ref_sibd = _load_jsonl_map(Path(ds_cfg["ref_sibling_direct"]))

    z = np.load(emb_path, allow_pickle=False)
    splits, ids, tids, y, fe, lens, off = (
        z["split"],
        z["ids"],
        z["task_id"],
        z["outcome_y"],
        z["first_error_step"],
        z["lengths"],
        z["offsets"],
    )
    se = z["step_emb"].astype(np.float32)

    tr_idx = np.where(splits == "train_mc")[0]
    tr_steps = np.concatenate([np.arange(off[i], off[i + 1]) for i in tr_idx])
    mean = se[tr_steps].mean(axis=0, keepdims=True)
    std = np.maximum(se[tr_steps].std(axis=0, keepdims=True), 1e-3)

    sp_idx = np.where(splits == split)[0]
    want_ids = {str(ids[i]) for i in sp_idx}
    text_by_id: dict[str, dict] = {}
    with splits_file.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want_ids:
                text_by_id[r["id"]] = r

    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in sp_idx:
        by_task[str(tids[i])].append(int(i))

    all_items: list[dict] = []
    for tid in sorted(by_task):
        idxs = by_task[tid]
        pos = [i for i in idxs if y[i] == 1]
        neg = [i for i in idxs if y[i] == 0 and fe[i] >= 0 and str(ids[i]) in ref_sd]
        if not pos or not neg:
            continue

        pos_vecs = {pi: _l2_norm((se[off[pi] : off[pi + 1]] - mean) / std) for pi in pos}
        pos_chars = {pi: sum(len(s) for s in text_by_id[str(ids[pi])]["steps"]) for pi in pos}

        for ni in neg:
            nid = str(ids[ni])
            nr = text_by_id[nid]
            sib_row = ref_sibd.get(nid, {})
            if "sibling_ids" in sib_row and sib_row["sibling_ids"]:
                chosen_sib_id = sib_row["sibling_ids"][0]
            else:
                f_vec = _l2_norm((se[off[ni] : off[ni + 1]] - mean) / std)
                f_chars = len(nr["prompt"]) + sum(len(s) for s in nr["steps"])
                ranked = []
                for pi in pos:
                    sim = float((f_vec @ pos_vecs[pi].T).max(axis=1).mean())
                    fits = (f_chars + pos_chars[pi]) <= max_pair_chars
                    ranked.append((fits, sim, -pos_chars[pi], pi))
                ranked.sort(reverse=True)
                chosen_sib_id = str(ids[ranked[0][3]])
            all_items.append(
                {
                    "id": nid,
                    "task_id": tid,
                    "prompt": nr["prompt"],
                    "steps": nr["steps"],
                    "n_steps": int(lens[ni]),
                    "first_error_step": int(fe[ni]),
                    "sibling_id": chosen_sib_id,
                    "sibling_steps": text_by_id[chosen_sib_id]["steps"],
                }
            )

    r_items = [it for it in all_items if it["id"] in ref_sr]
    r_items.sort(key=lambda x: x["id"])
    return all_items, r_items


def _run_direct(model, tok, digits, spec, tmpl: str, items: list[dict], out_path: Path, desc: str) -> None:
    fin = _done_ids(out_path)
    todo = [it for it in items if it["id"] not in fin]
    bar = tqdm(total=len(items), initial=len(items) - len(todo), desc=desc)
    with out_path.open("a", encoding="utf-8") as f:
        for it in todo:
            msg = format_sibling_message(tmpl, it["prompt"], it["sibling_steps"], it["steps"])
            pre_ids = chat_ids(tok, msg, spec["enable_thinking"], spec.get("answer_prefix", ""))
            cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
            lp = candidate_logprobs_kv(model, pre_ids, cands, not_next=digits)
            row = {
                "id": it["id"],
                "task_id": it["task_id"],
                "n_steps": it["n_steps"],
                "first_error_step": it["first_error_step"],
                "logprobs": lp.tolist(),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            bar.update(1)
    bar.close()


def _generate_batch_thinking(
    model, tok, pad_id: int, batch_pres: list[list[int]], max_new: int, samp_cfg: dict, think_end: int, stops: set[int]
) -> list[tuple[list[int], bool]]:
    width = max(len(pre) for pre in batch_pres)
    ids_t = torch.full((len(batch_pres), width), pad_id, dtype=torch.long)
    mask_t = torch.zeros((len(batch_pres), width), dtype=torch.long)
    for b, pre in enumerate(batch_pres):
        ids_t[b, width - len(pre) :] = torch.tensor(pre)
        mask_t[b, width - len(pre) :] = 1
    with torch.no_grad():
        gen = model.generate(
            input_ids=ids_t.to(model.device),
            attention_mask=mask_t.to(model.device),
            max_new_tokens=max_new,
            pad_token_id=pad_id,
            eos_token_id=sorted(stops | {think_end}),
            **samp_cfg,
        )
    return [cut_thinking(gen[b, width:].tolist(), think_end, stops) for b in range(len(batch_pres))]


def _run_single_pass_reasoning(
    model, tok, pad_id: int, digits: list[int], spec: dict, tmpl: str, items: list[dict], out_path: Path, desc: str, bs: int, max_new: int
) -> None:
    fin = _done_ids(out_path)
    todo = [it for it in items if it["id"] not in fin]
    prepared = []
    for it in todo:
        msg = format_sibling_message(tmpl, it["prompt"], it["sibling_steps"], it["steps"])
        prepared.append((it, chat_ids(tok, msg, spec["enable_thinking"], "")))
    prepared.sort(key=lambda x: len(x[1]))

    think_end = tok.convert_tokens_to_ids("</think>")
    stops = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), pad_id) if i is not None}
    answer_ids = tok.encode(spec["forced_answer"], add_special_tokens=False)
    samp = dict(spec["sampling"])
    torch.manual_seed(int(samp.pop("seed")))

    bar = tqdm(total=len(items), initial=len(items) - len(todo), desc=desc)
    with out_path.open("a", encoding="utf-8") as f:
        for a in range(0, len(prepared), bs):
            batch = prepared[a : a + bs]
            outs = _generate_batch_thinking(model, tok, pad_id, [pre for _, pre in batch], max_new, samp, think_end, stops)
            for (it, pre), (thinking, closed) in zip(batch, outs):
                cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                lp = candidate_logprobs_kv(model, pre + thinking + answer_ids, cands, not_next=digits)
                row = {
                    "id": it["id"],
                    "task_id": it["task_id"],
                    "n_steps": it["n_steps"],
                    "first_error_step": it["first_error_step"],
                    "logprobs": lp.tolist(),
                    "thinking_closed": closed,
                    "thinking_tokens": len(thinking),
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            bar.update(len(batch))
    bar.close()


def _run_two_stage_reasoning(
    model,
    tok,
    pad_id: int,
    digits: list[int],
    spec: dict,
    ms: dict,
    items: list[dict],
    out_s1: Path,
    out_s2: Path,
    desc: str,
    bs: int,
    t1_max: int,
    t2_max: int,
) -> None:
    """Two-stage budget-matched reasoning: Turn 1 independent (x, tau-), Turn 2 sibling cross-check & revision."""
    think_end = tok.convert_tokens_to_ids("</think>")
    stops = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), pad_id) if i is not None}
    answer_ids = tok.encode(spec["forced_answer"], add_special_tokens=False)

    # ---- Stage 1: Independent single-trace reasoning ----
    fin1 = _done_ids(out_s1)
    todo1 = [it for it in items if it["id"] not in fin1]
    prep1 = []
    for it in todo1:
        msg1 = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
        prep1.append((it, msg1, chat_ids(tok, msg1, spec["enable_thinking"], "")))
    prep1.sort(key=lambda x: len(x[2]))

    samp1 = dict(spec["sampling"])
    torch.manual_seed(int(samp1.pop("seed")))
    bar1 = tqdm(total=len(items), initial=len(items) - len(todo1), desc=f"{desc}/s1")
    with out_s1.open("a", encoding="utf-8") as f:
        for a in range(0, len(prep1), bs):
            batch = prep1[a : a + bs]
            outs = _generate_batch_thinking(model, tok, pad_id, [pre for _, _, pre in batch], t1_max, samp1, think_end, stops)
            for (it, _msg1, pre), (thinking, closed) in zip(batch, outs):
                cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                lp = candidate_logprobs_kv(model, pre + thinking + answer_ids, cands, not_next=digits)
                pred_k = int(np.argmax(lp)) + 1
                think_txt = tok.decode(thinking, skip_special_tokens=True).strip()
                row = {
                    "id": it["id"],
                    "task_id": it["task_id"],
                    "n_steps": it["n_steps"],
                    "first_error_step": it["first_error_step"],
                    "logprobs": lp.tolist(),
                    "pred_step_1idx": pred_k,
                    "thinking_closed": closed,
                    "thinking_tokens": len(thinking),
                    "thinking_text": think_txt,
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            bar1.update(len(batch))
    bar1.close()

    # ---- Stage 2: Sibling cross-check & revision ----
    s1_map = _load_jsonl_map(out_s1)
    fin2 = _done_ids(out_s2)
    todo2 = [it for it in items if it["id"] not in fin2]
    prep2 = []
    for it in todo2:
        r1 = s1_map[it["id"]]
        msg1 = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
        asst1 = f"Initial step-by-step check:\n{r1['thinking_text']}\n\nInitial answer: Step {r1['pred_step_1idx']}."
        msg2 = ms["fix3_turn2_revision"].format(ref_prose=prose_block(it["sibling_steps"]))
        pre2 = chat_messages_ids(
            tok,
            [
                {"role": "user", "content": msg1},
                {"role": "assistant", "content": asst1},
                {"role": "user", "content": msg2},
            ],
            enable_thinking=spec["enable_thinking"],
            answer_prefix="",
        )
        prep2.append((it, r1["thinking_tokens"], pre2))
    prep2.sort(key=lambda x: len(x[2]))

    samp2 = dict(spec["sampling"])
    torch.manual_seed(int(samp2.pop("seed")) + 17)
    bar2 = tqdm(total=len(items), initial=len(items) - len(todo2), desc=f"{desc}/s2")
    with out_s2.open("a", encoding="utf-8") as f:
        for a in range(0, len(prep2), max(1, bs // 2)):
            batch = prep2[a : a + max(1, bs // 2)]
            outs = _generate_batch_thinking(model, tok, pad_id, [pre for _, _, pre in batch], t2_max, samp2, think_end, stops)
            for (it, t1_tok, pre), (thinking, closed) in zip(batch, outs):
                cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                lp = candidate_logprobs_kv(model, pre + thinking + answer_ids, cands, not_next=digits)
                row = {
                    "id": it["id"],
                    "task_id": it["task_id"],
                    "n_steps": it["n_steps"],
                    "first_error_step": it["first_error_step"],
                    "logprobs": lp.tolist(),
                    "thinking_closed": closed,
                    "thinking_tokens": len(thinking),
                    "total_thinking_tokens": int(t1_tok) + len(thinking),
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            bar2.update(len(batch))
    bar2.close()


def stage_run(cfg: dict, out: Path, dataset_filter: str | None, smoke: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ms = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    tok = AutoTokenizer.from_pretrained(ms["path"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"])
    except Exception as exc:
        print(f"attn fallback to sdpa ({exc})", flush=True)
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()

    digits = [i for d in "0123456789" for i in tok.encode(d, add_special_tokens=False)]
    d_spec = ms["modes"]["direct"]
    r_spec = ms["modes"]["reasoning"]
    bs = int(params["reasoning_batch"])
    max_new = int(params["smoke_max_new_tokens"]) if smoke else int(r_spec["max_new_tokens"])
    t1_max = int(params["smoke_max_new_tokens"]) if smoke else int(r_spec["two_stage_turn1_tokens"])
    t2_max = int(params["smoke_max_new_tokens"]) if smoke else int(r_spec["two_stage_turn2_tokens"])

    for ds_name, ds_cfg in params["datasets"].items():
        if dataset_filter and ds_name != dataset_filter:
            continue
        all_items, r_items = load_val_items(ds_cfg, params["eval_split"], int(params["max_pair_chars"]))
        if smoke:
            k = int(params["smoke_traces"])
            all_items, r_items = all_items[:k], r_items[:k]
        ds_out = out / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)

        # Direct checks on all val mixed failures
        _run_direct(model, tok, digits, d_spec, ms["fix1_unnumbered_after"], all_items, ds_out / "fix1_unnumbered_after_direct.jsonl", f"{ds_name}/fix1_d")
        _run_direct(model, tok, digits, d_spec, ms["fix2_sibling_laststep"], all_items, ds_out / "fix2_sibling_laststep_direct.jsonl", f"{ds_name}/fix2_d")

        # Reasoning fixes on exact 120-trace audit subset
        _run_single_pass_reasoning(model, tok, pad_id, digits, r_spec, ms["fix1_unnumbered_after"], r_items, ds_out / "fix1_unnumbered_after_reasoning.jsonl", f"{ds_name}/fix1_r", bs, max_new)
        _run_single_pass_reasoning(model, tok, pad_id, digits, r_spec, ms["fix2_sibling_laststep"], r_items, ds_out / "fix2_sibling_laststep_reasoning.jsonl", f"{ds_name}/fix2_r", bs, max_new)
        _run_two_stage_reasoning(
            model,
            tok,
            pad_id,
            digits,
            r_spec,
            ms,
            r_items,
            ds_out / "fix3_stage1_1280_reasoning.jsonl",
            ds_out / "fix3_two_stage_check_reasoning.jsonl",
            f"{ds_name}/fix3_r",
            bs,
            t1_max,
            t2_max,
        )


def _lsm(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    m = float(np.max(a))
    return a - (m + float(np.log(np.sum(np.exp(a - m)))))


def _eval_map(items: list[dict], score_map: dict[str, np.ndarray]) -> dict:
    sc = [score_map[it["id"]] for it in items]
    fe = np.array([it["first_error_step"] for it in items], dtype=np.int64)
    lens = np.array([it["n_steps"] for it in items], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    res = eval_scores_all_and_early(sc, fe, lens, ems)
    return {s: {k: v for k, v in m.items() if k != "auroc_all"} for s, m in res.items()}


def stage_score(cfg: dict, out: Path, smoke: bool) -> None:
    params = cfg["params"]
    summary: dict = {}

    for ds_name, ds_cfg in params["datasets"].items():
        all_items, r_items = load_val_items(ds_cfg, params["eval_split"], int(params["max_pair_chars"]))
        if smoke:
            k = int(params["smoke_traces"])
            all_items, r_items = all_items[:k], r_items[:k]
        ds_out = out / ds_name

        ref_sd = _load_jsonl_map(Path(ds_cfg["ref_single_direct"]))
        ref_sibd = _load_jsonl_map(Path(ds_cfg["ref_sibling_direct"]))
        ref_sr = _load_jsonl_map(Path(ds_cfg["ref_single_reasoning"]))
        ref_sibr = _load_jsonl_map(Path(ds_cfg["ref_sibling_reasoning"]))

        ds_res: dict = {"n_direct": len(all_items), "n_reasoning": len(r_items), "direct": {}, "reasoning": {}}

        # Direct modes
        ds_res["direct"]["ref_single_direct"] = _eval_map(all_items, {i: np.asarray(ref_sd[i]["logprobs"]) for i in ref_sd})
        ds_res["direct"]["ref_sibling1_direct_v1"] = _eval_map(
            all_items,
            {
                i: np.asarray(r["sibling_logprobs"][0] if "sibling_logprobs" in r else r["logprobs"])
                for i, r in ref_sibd.items()
            },
        )
        for mname in ["fix1_unnumbered_after", "fix2_sibling_laststep"]:
            rows = _load_jsonl_map(ds_out / f"{mname}_direct.jsonl")
            ds_res["direct"][mname] = _eval_map(all_items, {i: np.asarray(r["logprobs"]) for i, r in rows.items()})

        # Reasoning modes
        def pack_r(rows: dict[str, dict]) -> dict:
            m = _eval_map(r_items, {i: np.asarray(rows[i]["logprobs"]) for i in rows})
            m["thinking_closed_rate"] = float(np.mean([rows[it["id"]]["thinking_closed"] for it in r_items]))
            m["thinking_tokens_mean"] = float(np.mean([rows[it["id"]]["thinking_tokens"] for it in r_items]))
            if "total_thinking_tokens" in rows[r_items[0]["id"]]:
                m["total_thinking_tokens_mean"] = float(np.mean([rows[it["id"]]["total_thinking_tokens"] for it in r_items]))
            return m

        ds_res["reasoning"]["ref_single_reasoning"] = pack_r(ref_sr)
        ds_res["reasoning"]["ref_sibling1_reasoning_v1"] = pack_r(ref_sibr)
        loaded_r = {}
        for mname in ["fix1_unnumbered_after", "fix2_sibling_laststep", "fix3_stage1_1280", "fix3_two_stage_check"]:
            rows = _load_jsonl_map(ds_out / f"{mname}_reasoning.jsonl")
            loaded_r[mname] = rows
            ds_res["reasoning"][mname] = pack_r(rows)

        # Also check 50/50 normalized logprob blend of fix3 stage1 + stage2 (same 2048 budget)
        s1_rows, s2_rows = loaded_r["fix3_stage1_1280"], loaded_r["fix3_two_stage_check"]
        ds_res["reasoning"]["fix3_blend_s1_s2"] = _eval_map(
            r_items,
            {it["id"]: 0.5 * _lsm(s1_rows[it["id"]]["logprobs"]) + 0.5 * _lsm(s2_rows[it["id"]]["logprobs"]) for it in r_items},
        )
        # And 50/50 blend of ref_single_reasoning + fix1 / fix2
        for mname in ["fix1_unnumbered_after", "fix2_sibling_laststep"]:
            ds_res["reasoning"][f"blend_single_{mname}"] = _eval_map(
                r_items,
                {it["id"]: 0.5 * _lsm(ref_sr[it["id"]]["logprobs"]) + 0.5 * _lsm(loaded_r[mname][it["id"]]["logprobs"]) for it in r_items},
            )

        summary[ds_name] = ds_res
        print(f"=== {ds_name} (direct n={len(all_items)}, reasoning n={len(r_items)}) ===", flush=True)
        for k, v in ds_res["direct"].items():
            a, e = v["all"], v["early"]
            print(f"  [direct]    {k:28s} all={a['step1']:.3f} early={e['step1']:.3f} auroc={a['auroc_1st']:.3f} off={a['offset']:+.2f}", flush=True)
        for k, v in ds_res["reasoning"].items():
            a, e = v["all"], v["early"]
            extra = ""
            if "thinking_closed_rate" in v:
                tok_s = f"{v['total_thinking_tokens_mean']:.0f}" if "total_thinking_tokens_mean" in v else f"{v['thinking_tokens_mean']:.0f}"
                extra = f" closed={v['thinking_closed_rate']:.2f} tok={tok_s}"
            print(f"  [reasoning] {k:28s} all={a['step1']:.3f} early={e['step1']:.3f} auroc={a['auroc_1st']:.3f} off={a['offset']:+.2f}{extra}", flush=True)

    (out / "sibling_reasoning_fix.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["run", "score"], required=True)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    if args.stage == "run":
        stage_run(cfg, args.out, args.dataset, args.smoke)
    else:
        stage_score(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
