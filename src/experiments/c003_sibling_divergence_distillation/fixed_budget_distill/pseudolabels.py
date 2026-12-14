"""Generate missing single_direct pseudo-labels for fair fixed-budget comparison on PRM800K and ActPRM.

Reuses existing mixed-task single_direct pseudo-labels and scores only the remaining p_hat=0 train/val
failures plus the 12,000 extra disjoint ActPRM K=1 train failures.

Inputs
    --config    config.resolved.yaml
    --stage     run (GPU sharded via --shard-idx / --num-shards) or merge (CPU)
Outputs
    <out>/pseudolabels/prm800k/{train_all_single_direct,val_all_single_direct}.jsonl
    <out>/pseudolabels/actprm/{train_all_single_direct,val_all_single_direct,k1_extra_single_direct}.jsonl
    <out>/pseudolabels/manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.utils.llm_judge import candidate_logprobs_kv, chat_ids, format_single_message
from src.utils.run_config import load


def _find_setup(cfg: dict, kind: str, setup_id: str) -> dict:
    entries = cfg["setup"][kind]
    if isinstance(entries, dict):
        entries = [entries]
    for e in entries:
        if e["id"] == setup_id:
            return e["content"]
    raise ValueError(f"setup {kind}/{setup_id} not found")


def _load_id_map(path: Path) -> dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def _collect_missing_fails(
    emb_path: Path,
    splits_file: Path,
    split_name: str,
    existing_ids: set[str],
    smoke_limit: int | None,
) -> tuple[list[dict], list[str]]:
    """Return (missing_items_with_text, all_embedded_fail_ids) for split_name."""
    z = np.load(emb_path, allow_pickle=False)
    splits, ids, tids, y, lens = z["split"], z["ids"], z["task_id"], z["outcome_y"], z["lengths"]
    all_fail_ids = []
    missing_meta = {}
    for i in range(len(ids)):
        if str(splits[i]) == split_name and int(y[i]) == 0:
            sid = str(ids[i])
            all_fail_ids.append(sid)
            if sid not in existing_ids:
                missing_meta[sid] = (str(tids[i]), int(lens[i]))

    if smoke_limit is not None:
        keep_missing = sorted(missing_meta)[:smoke_limit]
        missing_meta = {k: missing_meta[k] for k in keep_missing}
        # In smoke mode, expected set is existing + kept missing
        all_fail_ids = sorted(existing_ids | set(keep_missing))

    items = []
    if missing_meta:
        with splits_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = r["id"]
                if rid in missing_meta:
                    tid, L = missing_meta[rid]
                    if len(r["steps"]) != L:
                        raise ValueError(f"{rid}: len mismatch {len(r['steps'])} != {L}")
                    items.append(
                        {
                            "id": rid,
                            "task_id": tid,
                            "prompt": r["prompt"],
                            "steps": r["steps"],
                            "n_steps": L,
                        }
                    )
        items.sort(key=lambda x: x["id"])
        if len(items) != len(missing_meta):
            raise RuntimeError(f"{split_name}: found {len(items)} text rows for {len(missing_meta)} missing ids")
    return items, all_fail_ids


def _build_buckets(cfg: dict, out: Path, smoke: bool) -> dict[str, tuple[list[dict], list[str], Path | None]]:
    """Build the 5 scoring buckets: bucket_name -> (missing_items, expected_all_ids, existing_jsonl_path)."""
    params = cfg["params"]
    lim = int(params["smoke_traces"]) if smoke else None
    p_cfg = params["prm800k"]
    a_cfg = params["actprm"]

    buckets: dict[str, tuple[list[dict], list[str], Path | None]] = {}
    for bname, emb_p, sp_p, sp_name, ex_p in [
        ("prm800k_train_p0", Path(p_cfg["embedding"]), Path(p_cfg["splits_file"]), "train_mc", Path(p_cfg["mixed_train_single"])),
        ("prm800k_val_rest", Path(p_cfg["embedding"]), Path(p_cfg["splits_file"]), "val", Path(p_cfg["mixed_val_single"])),
        ("actprm_train_p0", Path(a_cfg["embedding"]), Path(a_cfg["splits_file"]), "train_mc", Path(a_cfg["mixed_train_single"])),
        ("actprm_val_rest", Path(a_cfg["embedding"]), Path(a_cfg["splits_file"]), "val", Path(a_cfg["mixed_val_single"])),
        ("actprm_k1_extra", out / "actprm_k1_extra_L27.npz", out / "actprm_k1_extra_fails.jsonl", "train_k1_extra", None),
    ]:
        ex_ids = set(_load_id_map(ex_p).keys()) if ex_p is not None else set()
        # In smoke mode, limit existing ids check to intersection with embedded ids
        if ex_p is not None:
            z = np.load(emb_p, allow_pickle=False)
            emb_fail_set = {str(z["ids"][i]) for i in range(len(z["ids"])) if str(z["split"][i]) == sp_name and int(z["outcome_y"][i]) == 0}
            ex_ids &= emb_fail_set
        missing, expected = _collect_missing_fails(emb_p, sp_p, sp_name, ex_ids, lim)
        buckets[bname] = (missing, expected, ex_p)
    return buckets


def stage_run(cfg: dict, out: Path, shard_idx: int, num_shards: int, smoke: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ms = _find_setup(cfg, "model", "qwen3_8b_sibling_comparator_v1")
    buckets = _build_buckets(cfg, out, smoke)

    tok = AutoTokenizer.from_pretrained(ms["path"])
    try:
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"])
    except Exception as exc:
        print(f"attn fallback to sdpa ({exc})", flush=True)
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()

    digits = [i for d in "0123456789" for i in tok.encode(d, add_special_tokens=False)]
    spec = ms["modes"]["direct"]
    shard_dir = out / "pseudolabels" / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    for bname, (items, _expected, _ex_p) in buckets.items():
        my_items = [it for idx, it in enumerate(items) if idx % num_shards == shard_idx]
        p_out = shard_dir / f"{bname}_s{shard_idx}.jsonl"
        fin = set(_load_id_map(p_out).keys())
        todo = [it for it in my_items if it["id"] not in fin]
        bar = tqdm(total=len(my_items), initial=len(my_items) - len(todo), desc=f"s{shard_idx}/{bname}")
        with p_out.open("a", encoding="utf-8") as f:
            for it in todo:
                msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
                pre_ids = chat_ids(tok, msg, spec["enable_thinking"], spec.get("answer_prefix", ""))
                cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                lp = candidate_logprobs_kv(model, pre_ids, cands, not_next=digits)
                row = {
                    "id": it["id"],
                    "task_id": it["task_id"],
                    "n_steps": it["n_steps"],
                    "logprobs": lp.tolist(),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                bar.update(1)
        bar.close()


def stage_merge(cfg: dict, out: Path, smoke: bool) -> None:
    buckets = _build_buckets(cfg, out, smoke)
    shard_dir = out / "pseudolabels" / "shards"
    out_map = {
        "prm800k_train_p0": out / "pseudolabels" / "prm800k" / "train_all_single_direct.jsonl",
        "prm800k_val_rest": out / "pseudolabels" / "prm800k" / "val_all_single_direct.jsonl",
        "actprm_train_p0": out / "pseudolabels" / "actprm" / "train_all_single_direct.jsonl",
        "actprm_val_rest": out / "pseudolabels" / "actprm" / "val_all_single_direct.jsonl",
        "actprm_k1_extra": out / "pseudolabels" / "actprm" / "k1_extra_single_direct.jsonl",
    }
    manifest = {}
    for bname, (_missing, expected, ex_p) in buckets.items():
        rows = _load_id_map(ex_p) if ex_p is not None else {}
        for sp in sorted(shard_dir.glob(f"{bname}_s*.jsonl")):
            rows.update(_load_id_map(sp))
        exp_set = set(expected)
        missing_ids = exp_set - set(rows.keys())
        if missing_ids:
            raise RuntimeError(f"{bname}: missing {len(missing_ids)} rows (have {len(rows)}, need {len(exp_set)})")
        dest = out_map[bname]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
            for wid in sorted(exp_set):
                r = rows[wid]
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "task_id": r["task_id"],
                            "n_steps": r["n_steps"],
                            "logprobs": r["logprobs"],
                        }
                    )
                    + "\n"
                )
        manifest[bname] = {"path": str(dest), "n_rows": len(exp_set)}
        print(f"merged {bname} -> {dest}: {len(exp_set)} rows", flush=True)
    (out / "pseudolabels" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["run", "merge"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    if args.stage == "run":
        stage_run(cfg, args.out, args.shard_idx, args.num_shards, args.smoke)
    else:
        stage_merge(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
