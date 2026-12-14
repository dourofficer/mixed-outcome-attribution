"""ActPRM Gate 1a/1b comparator audit, Gate 2a train pseudo-labels, and test direct-judge reference.

Inputs
    --config   config.resolved.yaml (actprm_auto_outcome_k2_v1, qwen3_8b_sibling_comparator_v1, actprm_L27.npz)
    --stage    run (GPU, sharded via --shard-idx / --num-shards) or merge_score (CPU)
Outputs
    <out>/val/{single_direct,sibling1_direct,single_reasoning,sibling1_reasoning}.jsonl
    <out>/train/{single_direct,sibling1_direct}.jsonl
    <out>/test/single_direct.jsonl
    <out>/actprm_comparator.json   Gate 1a embedding divergence, Gate 1b val audit, test direct judge reference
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


def _changepoint(support: np.ndarray) -> np.ndarray:
    s = np.asarray(support, dtype=np.float64)
    if len(s) <= 1:
        return np.zeros(len(s), dtype=np.float64)
    c = s - float(np.mean(s))
    return np.concatenate([[0.0], np.cumsum(c[:-1])]) - np.cumsum(c[::-1])[::-1]


def load_actprm_items(emb_path: Path, splits_file: Path, split: str, mixed_only: bool, labeled_only: bool) -> list[dict]:
    """Load failed traces of `split` with their same-task passing sibling (when mixed_only=True)."""
    z = np.load(emb_path, allow_pickle=False)
    splits = z["split"]
    ids = z["ids"]
    task_ids = z["task_id"]
    outcome_y = z["outcome_y"]
    first_err = z["first_error_step"]
    lengths = z["lengths"]

    split_idx = np.where(splits == split)[0]
    want_ids = {str(ids[i]) for i in split_idx}
    text_by_id = {}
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
        pos = [i for i in idxs if outcome_y[i] == 1]
        neg = [i for i in idxs if outcome_y[i] == 0 and (not labeled_only or first_err[i] >= 0)]
        if mixed_only and (not pos or not neg):
            continue
        if not neg:
            continue
        sib_steps = text_by_id[str(ids[pos[0]])]["steps"] if pos else None
        sib_id = str(ids[pos[0]]) if pos else None
        for ni in neg:
            nid = str(ids[ni])
            nr = text_by_id[nid]
            L = int(lengths[ni])
            fe = int(first_err[ni])
            items.append(
                {
                    "id": nid,
                    "task_id": tid,
                    "prompt": nr["prompt"],
                    "steps": nr["steps"],
                    "n_steps": L,
                    "first_error_step": fe,
                    "sibling_id": sib_id,
                    "sibling_steps": sib_steps,
                    "has_sibling": sib_steps is not None,
                }
            )
    return items


def select_stratified(items: list[dict], n_target: int, seed: int) -> list[dict]:
    if len(items) <= n_target:
        return list(items)
    rng = np.random.default_rng(seed)
    early = [it for it in items if it["first_error_step"] < it["n_steps"] - 1]
    late = [it for it in items if it["first_error_step"] == it["n_steps"] - 1]
    n_early = min(len(early), max(1, round(n_target * len(early) / len(items)))) if early else 0
    n_late = min(len(late), n_target - n_early)
    if n_early + n_late < n_target:
        n_early = min(len(early), n_target - n_late)
    chosen = []
    if n_early > 0:
        chosen.extend(early[i] for i in sorted(rng.choice(len(early), size=n_early, replace=False)))
    if n_late > 0:
        chosen.extend(late[i] for i in sorted(rng.choice(len(late), size=n_late, replace=False)))
    chosen.sort(key=lambda x: x["id"])
    return chosen


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def _run_direct(model, tok, digits, spec, ms, items: list[dict], kind: str, out_path: Path, desc: str) -> None:
    fin = done_ids(out_path)
    todo = [it for it in items if it["id"] not in fin]
    bar = tqdm(total=len(items), initial=len(items) - len(todo), desc=desc)
    with out_path.open("a", encoding="utf-8") as f:
        for it in todo:
            if kind == "single_direct":
                msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
            else:
                msg = format_sibling_message(ms["sibling_user_message"], it["prompt"], it["sibling_steps"], it["steps"])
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


def _run_reasoning(
    model, tok, pad_id, digits, spec, ms, items: list[dict], kind: str, out_path: Path, desc: str, bs: int, max_new: int, seed: int
) -> None:
    fin = done_ids(out_path)
    todo = [it for it in items if it["id"] not in fin]
    prepared = []
    for it in todo:
        if kind == "single_reasoning":
            msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
        else:
            msg = format_sibling_message(ms["sibling_user_message"], it["prompt"], it["sibling_steps"], it["steps"])
        prepared.append((it, chat_ids(tok, msg, spec["enable_thinking"], "")))
    prepared.sort(key=lambda x: len(x[1]))

    think_end = tok.convert_tokens_to_ids("</think>")
    stops = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), pad_id) if i is not None}
    answer_ids = tok.encode(spec["forced_answer"], add_special_tokens=False)
    samp = dict(spec["sampling"])
    torch.manual_seed(int(samp.pop("seed")) + seed)

    bar = tqdm(total=len(items), initial=len(items) - len(todo), desc=desc)
    with out_path.open("a", encoding="utf-8") as f:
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


def stage_run(cfg: dict, out: Path, shard_idx: int, num_shards: int, smoke: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ms = cfg["setup"]["model"]["content"]
    ds = cfg["setup"]["dataset"]["content"]
    params = cfg["params"]
    emb_path = Path(params["embedding"])
    splits_file = Path(ds["splits_file"])

    val_items = load_actprm_items(emb_path, splits_file, "val", mixed_only=True, labeled_only=True)
    train_items = load_actprm_items(emb_path, splits_file, "train_mc", mixed_only=True, labeled_only=False)
    test_items = load_actprm_items(emb_path, splits_file, "test", mixed_only=False, labeled_only=True)
    if smoke:
        val_items = val_items[:8]
        train_items = train_items[:8]
        test_items = test_items[:8]
    val_r_items = select_stratified(
        val_items, int(params["smoke_reasoning_traces"]) if smoke else int(params["reasoning_traces"]), int(params["seed"])
    )

    def my_shard(lst: list[dict]) -> list[dict]:
        return [x for i, x in enumerate(lst) if i % num_shards == shard_idx]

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

    for sub in ("val", "train", "test"):
        (out / sub / "shards").mkdir(parents=True, exist_ok=True)

    # 1. Val direct (single & sibling1)
    _run_direct(model, tok, digits, d_spec, ms, my_shard(val_items), "single_direct", out / "val" / "shards" / f"single_direct_s{shard_idx}.jsonl", f"s{shard_idx}/val_single_d")
    _run_direct(model, tok, digits, d_spec, ms, my_shard(val_items), "sibling1_direct", out / "val" / "shards" / f"sibling1_direct_s{shard_idx}.jsonl", f"s{shard_idx}/val_sib1_d")

    # 2. Val reasoning (stratified subset: single & sibling1)
    max_new = int(params["smoke_max_new_tokens"]) if smoke else int(r_spec["max_new_tokens"])
    bs = int(params["reasoning_batch"])
    _run_reasoning(model, tok, pad_id, digits, r_spec, ms, my_shard(val_r_items), "single_reasoning", out / "val" / "shards" / f"single_reasoning_s{shard_idx}.jsonl", f"s{shard_idx}/val_single_r", bs, max_new, shard_idx)
    _run_reasoning(model, tok, pad_id, digits, r_spec, ms, my_shard(val_r_items), "sibling1_reasoning", out / "val" / "shards" / f"sibling1_reasoning_s{shard_idx}.jsonl", f"s{shard_idx}/val_sib1_r", bs, max_new, shard_idx)

    # 3. Train direct (single & sibling1)
    _run_direct(model, tok, digits, d_spec, ms, my_shard(train_items), "single_direct", out / "train" / "shards" / f"single_direct_s{shard_idx}.jsonl", f"s{shard_idx}/tr_single_d")
    _run_direct(model, tok, digits, d_spec, ms, my_shard(train_items), "sibling1_direct", out / "train" / "shards" / f"sibling1_direct_s{shard_idx}.jsonl", f"s{shard_idx}/tr_sib1_d")

    # 4. Test direct judge reference (single_direct on ALL test labeled failures)
    _run_direct(model, tok, digits, d_spec, ms, my_shard(test_items), "single_direct", out / "test" / "shards" / f"single_direct_s{shard_idx}.jsonl", f"s{shard_idx}/test_single_d")


def _merge_shards(base_dir: Path, kind: str, want_items: list[dict]) -> dict[str, dict]:
    want_ids = [it["id"] for it in want_items]
    want_set = set(want_ids)
    rows = {}
    for sp in sorted((base_dir / "shards").glob(f"{kind}_s*.jsonl")):
        with sp.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["id"]] = r
    if set(rows) != want_set:
        raise RuntimeError(f"{base_dir}/{kind}: got {len(rows)} rows, expected {len(want_set)}")
    merged = base_dir / f"{kind}.jsonl"
    with merged.open("w", encoding="utf-8") as f:
        for wid in want_ids:
            f.write(json.dumps(rows[wid]) + "\n")
    return rows


def _score_items(items: list[dict], rows: dict[str, dict]) -> dict:
    sc = [np.asarray(rows[it["id"]]["logprobs"], dtype=np.float64) for it in items]
    fe = np.array([it["first_error_step"] for it in items], dtype=np.int64)
    lens = np.array([it["n_steps"] for it in items], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    res = eval_scores_all_and_early(sc, fe, lens, ems)
    return {s: {k: v for k, v in m.items() if k != "auroc_all"} for s, m in res.items()}


def _emb_div_val(emb_path: Path, smoke: bool) -> dict:
    z = np.load(emb_path, allow_pickle=False)
    splits, tids, y, fe, lens, off = z["split"], z["task_id"], z["outcome_y"], z["first_error_step"], z["lengths"], z["offsets"]
    se = z["step_emb"].astype(np.float32)
    tr_idx = np.where(splits == "train_mc")[0]
    tr_steps = np.concatenate([np.arange(off[i], off[i + 1]) for i in tr_idx])
    mean = se[tr_steps].mean(axis=0, keepdims=True)
    std = np.maximum(se[tr_steps].std(axis=0, keepdims=True), 1e-3)
    se = (se - mean) / std

    by_t: dict[str, list[int]] = collections.defaultdict(list)
    for i in np.where(splits == "val")[0]:
        by_t[str(tids[i])].append(int(i))
    pairs = []
    for tid in sorted(by_t):
        pos = [i for i in by_t[tid] if y[i] == 1]
        neg = [i for i in by_t[tid] if y[i] == 0 and fe[i] >= 0]
        if pos and neg:
            for ni in neg:
                pairs.append((ni, pos[0]))
    if smoke:
        pairs = pairs[:8]

    sc_neg, sc_cp, fes, ls, ems = [], [], [], [], []
    for ni, pi in pairs:
        fn = _l2_norm(se[off[ni] : off[ni + 1]])
        pn = _l2_norm(se[off[pi] : off[pi + 1]])
        sup = (fn @ pn.T).max(axis=1).astype(np.float64)
        sc_neg.append(-sup)
        sc_cp.append(_changepoint(sup))
        fes.append(int(fe[ni]))
        ls.append(int(lens[ni]))
        ems.append(np.arange(int(lens[ni])) == int(fe[ni]))
    fe_a, l_a = np.array(fes), np.array(ls)
    return {
        "n": len(pairs),
        "state_neg_sim": eval_scores_all_and_early(sc_neg, fe_a, l_a, ems),
        "state_changepoint": eval_scores_all_and_early(sc_cp, fe_a, l_a, ems),
    }


def stage_merge_score(cfg: dict, out: Path, smoke: bool) -> None:
    ds = cfg["setup"]["dataset"]["content"]
    params = cfg["params"]
    emb_path = Path(params["embedding"])
    splits_file = Path(ds["splits_file"])

    val_items = load_actprm_items(emb_path, splits_file, "val", mixed_only=True, labeled_only=True)
    train_items = load_actprm_items(emb_path, splits_file, "train_mc", mixed_only=True, labeled_only=False)
    test_items = load_actprm_items(emb_path, splits_file, "test", mixed_only=False, labeled_only=True)
    if smoke:
        val_items, train_items, test_items = val_items[:8], train_items[:8], test_items[:8]
    val_r_items = select_stratified(
        val_items, int(params["smoke_reasoning_traces"]) if smoke else int(params["reasoning_traces"]), int(params["seed"])
    )

    val_sd = _merge_shards(out / "val", "single_direct", val_items)
    val_sibd = _merge_shards(out / "val", "sibling1_direct", val_items)
    val_sr = _merge_shards(out / "val", "single_reasoning", val_r_items)
    val_sibr = _merge_shards(out / "val", "sibling1_reasoning", val_r_items)
    tr_sd = _merge_shards(out / "train", "single_direct", train_items)
    tr_sibd = _merge_shards(out / "train", "sibling1_direct", train_items)
    te_sd = _merge_shards(out / "test", "single_direct", test_items)

    summary = {
        "counts": {
            "val_mixed_labeled": len(val_items),
            "val_reasoning": len(val_r_items),
            "train_mixed": len(train_items),
            "test_labeled": len(test_items),
        },
        "emb_sibling_div_val": _emb_div_val(emb_path, smoke),
        "val": {
            "single_direct": _score_items(val_items, val_sd),
            "sibling1_direct": _score_items(val_items, val_sibd),
            "single_direct_on_rsub": _score_items(val_r_items, val_sd),
            "sibling1_direct_on_rsub": _score_items(val_r_items, val_sibd),
            "single_reasoning": {
                **_score_items(val_r_items, val_sr),
                "thinking_closed_rate": float(np.mean([val_sr[it["id"]]["thinking_closed"] for it in val_r_items])),
                "thinking_tokens_mean": float(np.mean([val_sr[it["id"]]["thinking_tokens"] for it in val_r_items])),
            },
            "sibling1_reasoning": {
                **_score_items(val_r_items, val_sibr),
                "thinking_closed_rate": float(np.mean([val_sibr[it["id"]]["thinking_closed"] for it in val_r_items])),
                "thinking_tokens_mean": float(np.mean([val_sibr[it["id"]]["thinking_tokens"] for it in val_r_items])),
            },
        },
        "test_direct_judge_ref": _score_items(test_items, te_sd),
    }

    # Train pseudo-label entropy/boundary diagnostics
    tr_diag = {}
    for name, rows in [("single_direct", tr_sd), ("sibling1_direct", tr_sibd)]:
        ents, maxps, s1s, lasts = [], [], [], []
        for r in rows.values():
            lp = np.asarray(r["logprobs"], dtype=np.float64)
            lp -= np.max(lp)
            p = np.exp(lp)
            p /= p.sum()
            T = len(p)
            ents.append(-float(np.sum(p * np.log(np.maximum(p, 1e-12)))) / max(np.log(T), 1e-6))
            maxps.append(float(np.max(p)))
            am = int(np.argmax(p))
            s1s.append(float(am == 0))
            lasts.append(float(am == T - 1))
        tr_diag[name] = {
            "n": len(rows),
            "norm_H": float(np.mean(ents)),
            "max_p": float(np.mean(maxps)),
            "step1_share": float(np.mean(s1s)),
            "last_share": float(np.mean(lasts)),
        }
    summary["train_pseudolabel_diagnostics"] = tr_diag

    (out / "actprm_comparator.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== ActPRM Comparator Summary ===", flush=True)
    for k, v in summary["val"].items():
        a, e = v["all"], v["early"]
        extra = f" closed={v['thinking_closed_rate']:.2f} tok={v['thinking_tokens_mean']:.0f}" if "thinking_closed_rate" in v else ""
        print(f"  val/{k:24s} all={a['step1']:.3f} early={e['step1']:.3f} pm1={a['step1_pm1']:.3f} auroc={a['auroc_1st']:.3f} off={a['offset']:+.2f}{extra}", flush=True)
    ta, te = summary["test_direct_judge_ref"]["all"], summary["test_direct_judge_ref"]["early"]
    print(f"  test/single_direct_ref       all={ta['step1']:.3f} early={te['step1']:.3f} pm1={ta['step1_pm1']:.3f} auroc={ta['auroc_1st']:.3f} off={ta['offset']:+.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["run", "merge_score"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    if args.stage == "run":
        stage_run(cfg, args.out, args.shard_idx, args.num_shards, args.smoke)
    else:
        stage_merge_score(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
