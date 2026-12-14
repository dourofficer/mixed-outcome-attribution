"""Gate 1b: Qwen3-8B single-trace vs same-task sibling comparator audit on mixed-task validation failures.

Inputs
    --config    config.resolved.yaml: qwen3_8b_sibling_comparator_v1, dataset setups, params
    --stage     run (GPU, supports --dataset to shard across GPUs) or score (CPU)
Outputs
    <out>/<dataset>/single_direct.jsonl       per-trace step logprobs for (x_i, tau-_i)
    <out>/<dataset>/sibling_direct.jsonl      per-trace list of step logprobs for top-M same-task passing siblings
    <out>/<dataset>/single_reasoning.jsonl    reasoning-mode logprobs on the stratified audit subset (K=1 control)
    <out>/<dataset>/sibling1_reasoning.jsonl  reasoning-mode logprobs on the same subset with top-1 sibling (K>1)
    <out>/comparator_audit_val.json           summary metrics (Step@1 all/early, +-1, MRR, AUROC, offset) + Gate 1 check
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
    cut_thinking,
    format_sibling_message,
    format_single_message,
)
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.run_config import load


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def load_mixed_failures(
    emb_path: Path,
    splits_file: Path,
    split: str,
    max_siblings: int,
    max_pair_chars: int,
) -> list[dict]:
    """Load labeled mixed-task failures with top-M same-task passing siblings ranked by Layer-27 similarity.

    Ranking uses only cached step embeddings and character lengths (zero step labels).
    """
    z = np.load(emb_path, allow_pickle=False)
    splits = z["split"]
    ids = z["ids"]
    task_ids = z["task_id"]
    outcome_y = z["outcome_y"]
    first_err = z["first_error_step"]
    lengths = z["lengths"]
    offsets = z["offsets"]
    step_emb = z["step_emb"].astype(np.float32)

    # Standardize on train_mc (no leakage)
    tr_idx = np.where(splits == "train_mc")[0]
    tr_step_idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in tr_idx])
    mean = step_emb[tr_step_idx].mean(axis=0, keepdims=True)
    std = np.maximum(step_emb[tr_step_idx].std(axis=0, keepdims=True), 1e-3)

    # Identify all indices in target split
    split_idx = np.where(splits == split)[0]
    want_ids = {str(ids[i]) for i in split_idx}

    text_by_id: dict[str, dict] = {}
    with splits_file.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want_ids:
                text_by_id[r["id"]] = r

    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in split_idx:
        by_task[str(task_ids[i])].append(int(i))

    items = []
    for tid in sorted(by_task):
        idxs = by_task[tid]
        pos_idxs = [i for i in idxs if outcome_y[i] == 1]
        neg_idxs = [i for i in idxs if outcome_y[i] == 0 and first_err[i] >= 0]
        if not pos_idxs or not neg_idxs:
            continue

        # Pre-normalize passing sibling embeddings for this task
        pos_vecs = {}
        pos_chars = {}
        for pi in pos_idxs:
            pid = str(ids[pi])
            se = (step_emb[offsets[pi] : offsets[pi + 1]] - mean) / std
            pos_vecs[pi] = _l2_norm(se)
            pos_chars[pi] = sum(len(s) for s in text_by_id[pid]["steps"])

        for ni in neg_idxs:
            nid = str(ids[ni])
            nr = text_by_id[nid]
            L = int(lengths[ni])
            fe = int(first_err[ni])
            if len(nr["steps"]) != L or int(nr["first_error_step"]) != fe:
                raise ValueError(f"{nid}: splits file and embedding file disagree")

            f_vec = _l2_norm((step_emb[offsets[ni] : offsets[ni + 1]] - mean) / std)
            f_chars = len(nr["prompt"]) + sum(len(s) for s in nr["steps"])

            # Rank passing siblings: prefer those fitting within max_pair_chars, then highest mean max-step cosine sim
            ranked = []
            for pi in pos_idxs:
                sim = float((f_vec @ pos_vecs[pi].T).max(axis=1).mean())
                fits = (f_chars + pos_chars[pi]) <= max_pair_chars
                ranked.append((fits, sim, -pos_chars[pi], pi))
            ranked.sort(reverse=True)
            chosen_pos = [pi for _, _, _, pi in ranked[:max_siblings]]
            siblings = [
                {
                    "id": str(ids[pi]),
                    "steps": text_by_id[str(ids[pi])]["steps"],
                    "sim": float((f_vec @ pos_vecs[pi].T).max(axis=1).mean()),
                }
                for pi in chosen_pos
            ]
            items.append(
                {
                    "id": nid,
                    "task_id": tid,
                    "prompt": nr["prompt"],
                    "steps": nr["steps"],
                    "n_steps": L,
                    "first_error_step": fe,
                    "n_pos_siblings": len(pos_idxs),
                    "siblings": siblings,
                }
            )
    return items


def select_reasoning_subset(items: list[dict], n_target: int, seed: int) -> list[dict]:
    """Deterministic stratified subset (balanced across early vs late errors) for reasoning-mode audit."""
    if len(items) <= n_target:
        return list(items)
    rng = np.random.default_rng(seed)
    early = [it for it in items if it["first_error_step"] < it["n_steps"] - 1]
    late = [it for it in items if it["first_error_step"] == it["n_steps"] - 1]
    # Keep natural proportion while ensuring both early and late are represented
    n_early = min(len(early), max(1, round(n_target * len(early) / len(items)))) if early else 0
    n_late = min(len(late), n_target - n_early)
    if n_early + n_late < n_target:
        n_early = min(len(early), n_target - n_late)
    chosen = []
    if n_early > 0:
        idx = rng.choice(len(early), size=n_early, replace=False)
        chosen.extend(early[i] for i in sorted(idx))
    if n_late > 0:
        idx = rng.choice(len(late), size=n_late, replace=False)
        chosen.extend(late[i] for i in sorted(idx))
    chosen.sort(key=lambda x: x["id"])
    return chosen


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def _normalize_logprobs(lp: np.ndarray) -> np.ndarray:
    m = float(np.max(lp))
    return lp - (m + float(np.log(np.sum(np.exp(lp - m)))))


def ensemble_sibling_scores(sib_logprobs: list[list[float]], mode: str = "logprob_mean") -> np.ndarray:
    """Combine normalized step distributions across multiple passing siblings."""
    arrs = [_normalize_logprobs(np.asarray(lp, dtype=np.float64)) for lp in sib_logprobs]
    if mode == "logprob_mean":
        return np.mean(arrs, axis=0)
    if mode == "prob_mean":
        probs = np.mean([np.exp(a) for a in arrs], axis=0)
        return np.log(np.maximum(probs, 1e-12))
    raise ValueError(mode)


def stage_run(cfg: dict, out: Path, dataset_filter: str | None, smoke: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ms = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    tok = AutoTokenizer.from_pretrained(ms["path"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(
            ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"]
        )
    except Exception as exc:
        print(f"{ms['attn_implementation']} failed ({exc}); falling back to sdpa", flush=True)
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()

    digits = [i for d in "0123456789" for i in tok.encode(d, add_special_tokens=False)]
    direct_spec = ms["modes"]["direct"]
    reason_spec = ms["modes"]["reasoning"]

    for emb, ds in zip(params["embeddings"], cfg["setup"]["dataset"]):
        name = Path(emb).stem.split("_")[0]
        if dataset_filter and name != dataset_filter:
            continue

        items = load_mixed_failures(
            Path(emb),
            Path(ds["content"]["splits_file"]),
            params["eval_split"],
            int(params["max_siblings"]),
            int(params["max_pair_chars"]),
        )
        if smoke:
            items = items[: int(params["smoke_traces"])]
        ds_out = out / name
        ds_out.mkdir(parents=True, exist_ok=True)

        # ---- 1. single_direct (all items) ----
        p_sd = ds_out / "single_direct.jsonl"
        fin = done_ids(p_sd)
        todo = [it for it in items if it["id"] not in fin]
        bar = tqdm(total=len(items), initial=len(items) - len(todo), desc=f"{name}/single_direct")
        with p_sd.open("a", encoding="utf-8") as f:
            for it in todo:
                msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
                pre_ids = chat_ids(tok, msg, direct_spec["enable_thinking"], direct_spec.get("answer_prefix", ""))
                cands = [tok.encode(direct_spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                lp = candidate_logprobs_kv(model, pre_ids, cands, not_next=digits)
                row = {
                    "id": it["id"],
                    "task_id": it["task_id"],
                    "first_error_step": it["first_error_step"],
                    "n_steps": it["n_steps"],
                    "n_pos_siblings": it["n_pos_siblings"],
                    "logprobs": lp.tolist(),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                bar.update(1)
        bar.close()

        # ---- 2. sibling_direct (all items, top-M passing siblings) ----
        p_sibd = ds_out / "sibling_direct.jsonl"
        fin = done_ids(p_sibd)
        todo = [it for it in items if it["id"] not in fin]
        bar = tqdm(total=len(items), initial=len(items) - len(todo), desc=f"{name}/sibling_direct")
        with p_sibd.open("a", encoding="utf-8") as f:
            for it in todo:
                cands = [tok.encode(direct_spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                sib_lps = []
                sib_ids = []
                for sib in it["siblings"]:
                    msg = format_sibling_message(ms["sibling_user_message"], it["prompt"], sib["steps"], it["steps"])
                    pre_ids = chat_ids(tok, msg, direct_spec["enable_thinking"], direct_spec.get("answer_prefix", ""))
                    lp = candidate_logprobs_kv(model, pre_ids, cands, not_next=digits)
                    sib_lps.append(lp.tolist())
                    sib_ids.append(sib["id"])
                row = {
                    "id": it["id"],
                    "task_id": it["task_id"],
                    "first_error_step": it["first_error_step"],
                    "n_steps": it["n_steps"],
                    "n_pos_siblings": it["n_pos_siblings"],
                    "sibling_ids": sib_ids,
                    "sibling_logprobs": sib_lps,
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                bar.update(1)
        bar.close()

        # ---- 3. Reasoning audit subset (single_reasoning vs sibling1_reasoning) ----
        r_items = select_reasoning_subset(
            items,
            int(params["smoke_reasoning_traces"]) if smoke else int(params["reasoning_traces"]),
            int(params["seed"]),
        )
        max_new = int(params["smoke_max_new_tokens"]) if smoke else int(reason_spec["max_new_tokens"])
        think_end = tok.convert_tokens_to_ids("</think>")
        stops = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), pad_id) if i is not None}
        answer_ids = tok.encode(reason_spec["forced_answer"], add_special_tokens=False)
        bs = int(params["reasoning_batch"])

        for rmode in ["single_reasoning", "sibling1_reasoning"]:
            p_r = ds_out / f"{rmode}.jsonl"
            fin = done_ids(p_r)
            todo = [it for it in r_items if it["id"] not in fin]
            # Tokenize and sort by prompt length for efficient batching
            prepared = []
            for it in todo:
                if rmode == "single_reasoning":
                    msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
                else:
                    msg = format_sibling_message(ms["sibling_user_message"], it["prompt"], it["siblings"][0]["steps"], it["steps"])
                pre_ids = chat_ids(tok, msg, reason_spec["enable_thinking"], "")
                prepared.append((it, pre_ids))
            prepared.sort(key=lambda x: len(x[1]))

            samp = dict(reason_spec["sampling"])
            torch.manual_seed(int(samp.pop("seed")))
            bar = tqdm(total=len(r_items), initial=len(r_items) - len(todo), desc=f"{name}/{rmode}")
            with p_r.open("a", encoding="utf-8") as f:
                for a in range(0, len(prepared), bs):
                    batch = prepared[a : a + bs]
                    width = max(len(pre) for _, pre in batch)
                    ids_t = torch.full((len(batch), width), pad_id, dtype=torch.long)
                    mask_t = torch.zeros((len(batch), width), dtype=torch.long)
                    for b, (_, pre) in enumerate(batch):
                        ids_t[b, width - len(pre) :] = torch.tensor(pre)
                        mask_t[b, width - len(pre) :] = 1
                    with torch.no_grad():
                        gen = model.generate(
                            input_ids=ids_t.to(model.device),
                            attention_mask=mask_t.to(model.device),
                            max_new_tokens=max_new,
                            pad_token_id=pad_id,
                            eos_token_id=sorted(stops | {think_end}),
                            **samp,
                        )
                    for b, (it, pre) in enumerate(batch):
                        thinking, closed = cut_thinking(gen[b, width:].tolist(), think_end, stops)
                        cands = [tok.encode(reason_spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                        lp = candidate_logprobs_kv(model, pre + thinking + answer_ids, cands, not_next=digits)
                        row = {
                            "id": it["id"],
                            "task_id": it["task_id"],
                            "first_error_step": it["first_error_step"],
                            "n_steps": it["n_steps"],
                            "n_pos_siblings": it["n_pos_siblings"],
                            "logprobs": lp.tolist(),
                            "thinking_closed": closed,
                            "thinking_tokens": len(thinking),
                        }
                        f.write(json.dumps(row) + "\n")
                    f.flush()
                    bar.update(len(batch))
            bar.close()


def _eval_rows(items: list[dict], score_map: dict[str, np.ndarray]) -> dict:
    scores = [score_map[it["id"]] for it in items]
    fe = np.array([it["first_error_step"] for it in items], dtype=np.int64)
    lens = np.array([it["n_steps"] for it in items], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    res = eval_scores_all_and_early(scores, fe, lens, ems)
    return {s: {k: v for k, v in m.items() if k != "auroc_all"} for s, m in res.items()}


def stage_score(cfg: dict, out: Path, smoke: bool) -> None:
    params = cfg["params"]
    summary: dict = {}
    for emb, ds in zip(params["embeddings"], cfg["setup"]["dataset"]):
        name = Path(emb).stem.split("_")[0]
        items = load_mixed_failures(
            Path(emb),
            Path(ds["content"]["splits_file"]),
            params["eval_split"],
            int(params["max_siblings"]),
            int(params["max_pair_chars"]),
        )
        if smoke:
            items = items[: int(params["smoke_traces"])]
        r_items = select_reasoning_subset(
            items,
            int(params["smoke_reasoning_traces"]) if smoke else int(params["reasoning_traces"]),
            int(params["seed"]),
        )
        ds_out = out / name
        ds_res: dict = {"n_direct": len(items), "n_reasoning": len(r_items)}

        # Load direct files
        sd_rows = {json.loads(l)["id"]: json.loads(l) for l in (ds_out / "single_direct.jsonl").open(encoding="utf-8") if l.strip()}
        sib_rows = {json.loads(l)["id"]: json.loads(l) for l in (ds_out / "sibling_direct.jsonl").open(encoding="utf-8") if l.strip()}
        if set(sd_rows) != {it["id"] for it in items} or set(sib_rows) != {it["id"] for it in items}:
            raise RuntimeError(f"{name}: direct jsonl row mismatch")

        ds_res["single_direct"] = _eval_rows(items, {i: np.asarray(r["logprobs"]) for i, r in sd_rows.items()})
        ds_res["sibling1_direct"] = _eval_rows(items, {i: np.asarray(r["sibling_logprobs"][0]) for i, r in sib_rows.items()})
        ds_res["sibling_ens_logprob_direct"] = _eval_rows(
            items, {i: ensemble_sibling_scores(r["sibling_logprobs"], "logprob_mean") for i, r in sib_rows.items()}
        )
        ds_res["sibling_ens_prob_direct"] = _eval_rows(
            items, {i: ensemble_sibling_scores(r["sibling_logprobs"], "prob_mean") for i, r in sib_rows.items()}
        )

        # Load reasoning files
        for rmode in ["single_reasoning", "sibling1_reasoning"]:
            rows = {json.loads(l)["id"]: json.loads(l) for l in (ds_out / f"{rmode}.jsonl").open(encoding="utf-8") if l.strip()}
            if set(rows) != {it["id"] for it in r_items}:
                raise RuntimeError(f"{name}/{rmode}: row mismatch")
            m = _eval_rows(r_items, {i: np.asarray(r["logprobs"]) for i, r in rows.items()})
            m["thinking_closed_rate"] = float(np.mean([rows[it["id"]]["thinking_closed"] for it in r_items]))
            m["thinking_tokens_mean"] = float(np.mean([rows[it["id"]]["thinking_tokens"] for it in r_items]))
            ds_res[rmode] = m

        # Also evaluate direct modes on the exact same reasoning subset for apples-to-apples comparison
        ds_res["single_direct_on_rsub"] = _eval_rows(r_items, {i: np.asarray(r["logprobs"]) for i, r in sd_rows.items()})
        ds_res["sibling1_direct_on_rsub"] = _eval_rows(r_items, {i: np.asarray(r["sibling_logprobs"][0]) for i, r in sib_rows.items()})

        summary[name] = ds_res
        print(f"=== {name} (direct n={len(items)}, reasoning n={len(r_items)}) ===")
        for key in [
            "single_direct",
            "sibling1_direct",
            "sibling_ens_logprob_direct",
            "sibling_ens_prob_direct",
            "single_direct_on_rsub",
            "sibling1_direct_on_rsub",
            "single_reasoning",
            "sibling1_reasoning",
        ]:
            a = ds_res[key]["all"]
            e = ds_res[key]["early"]
            extra = ""
            if "thinking_closed_rate" in ds_res[key]:
                extra = f" closed={ds_res[key]['thinking_closed_rate']:.2f} tok={ds_res[key]['thinking_tokens_mean']:.0f}"
            print(
                f"  {key:28s} all={a['step1']:.3f} early={e['step1']:.3f} "
                f"pm1={a['step1_pm1']:.3f} auroc={a['auroc_1st']:.3f} off={a['offset']:+.2f}{extra}"
            )

    (out / "comparator_audit_val.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["run", "score"], required=True)
    ap.add_argument("--dataset", type=str, default=None, help="optional dataset filter for multi-GPU sharding")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    if args.stage == "run":
        stage_run(cfg, args.out, args.dataset, args.smoke)
    else:
        stage_score(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
