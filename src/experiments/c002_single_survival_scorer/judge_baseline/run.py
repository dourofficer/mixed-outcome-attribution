"""Run the zero-shot judge on the failed test traces of each dataset, then score it.

Inputs
    --config   config.resolved.yaml: the judge model setup, the dataset setups (their splits files hold the text) and
               params.embeddings, whose failed test traces with a step label are the traces to judge
    --stage    judge (GPU) or score (CPU)
Outputs
    <out>/<dataset>/<mode>.jsonl   one row per trace: id, first error, length, the step log-probabilities and, in
                                   reasoning mode, the generated thinking. Finished ids are skipped.
    <out>/judge_baseline.json      per dataset and mode: localisation metrics on all and early failed traces
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.experiments.c002_single_survival_scorer.judge_baseline.judge import (
    candidate_logprobs,
    chat_ids,
    cut_thinking,
    trace_text,
)
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.run_config import load


def eval_traces(emb_path: Path, splits_file: Path, limit: int | None) -> list[dict]:
    """The failed test traces with a step label of an embedding file, with their text, in the file's order."""
    z = np.load(emb_path, allow_pickle=False)
    keep = (z["split"] == "test") & (z["outcome_y"] == 0) & (z["first_error_step"] >= 0)
    want = {str(i): (int(fe), int(L)) for i, fe, L in zip(z["ids"][keep], z["first_error_step"][keep], z["lengths"][keep])}
    rows = {}
    with splits_file.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want:
                fe, L = want[r["id"]]
                if len(r["steps"]) != L or int(r["first_error_step"]) != fe:
                    raise ValueError(f"{r['id']}: the splits file and the embedding file disagree")
                rows[r["id"]] = {"id": r["id"], "prompt": r["prompt"], "steps": r["steps"], "first_error_step": fe, "n_steps": L}
    if len(rows) != len(want):
        raise ValueError(f"{splits_file}: {len(want) - len(rows)} evaluated traces have no text")
    ordered = [rows[str(i)] for i in z["ids"][keep]]
    return ordered[:limit] if limit else ordered


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def stage_judge(cfg: dict, out: Path, smoke: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ms, params = cfg["setup"]["model"]["content"], cfg["params"]
    tok = AutoTokenizer.from_pretrained(ms["path"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"])
    except Exception as exc:  # the flash-attn wheel is tied to one torch build
        print(f"{ms['attn_implementation']} failed ({exc}); falling back to sdpa", flush=True)
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()

    for emb, ds in zip(params["embeddings"], cfg["setup"]["dataset"]):
        traces = eval_traces(Path(emb), Path(ds["content"]["splits_file"]), int(params["smoke_traces"]) if smoke else None)
        name = Path(emb).stem.split("_")[0]
        (out / name).mkdir(parents=True, exist_ok=True)
        for mode in params["modes"]:
            spec = ms["modes"][mode]
            path = out / name / f"{mode}.jsonl"
            finished = done_ids(path)
            todo = [t for t in traces if t["id"] not in finished]
            for t in todo:
                msg = ms["user_message"].format(trace=trace_text(t["prompt"], t["steps"]))
                t["ids"] = chat_ids(tok, msg, spec["enable_thinking"], spec.get("answer_prefix", ""))
            todo.sort(key=lambda t: len(t["ids"]))
            digits = [i for d in "0123456789" for i in tok.encode(d, add_special_tokens=False)]
            bar = tqdm(total=len(traces), initial=len(traces) - len(todo), desc=f"{name}/{mode}")
            with path.open("a", encoding="utf-8") as f:
                if mode == "direct":
                    for t in todo:
                        cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, t["n_steps"] + 1)]
                        lp = candidate_logprobs(model, t["ids"], cands, pad_id, int(params["direct_tokens_per_forward"]), not_next=digits)
                        row = {"id": t["id"], "first_error_step": t["first_error_step"], "n_steps": t["n_steps"], "logprobs": lp.tolist()}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        bar.update(1)
                else:
                    samp = dict(spec["sampling"])
                    torch.manual_seed(int(samp.pop("seed")))
                    max_new = int(params["smoke_max_new_tokens"]) if smoke else int(spec["max_new_tokens"])
                    think_end = tok.convert_tokens_to_ids("</think>")
                    stops = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), pad_id) if i is not None}
                    if think_end is None or think_end == tok.unk_token_id:
                        raise ValueError("the tokenizer has no closing think token")
                    answer_ids = tok.encode(spec["forced_answer"], add_special_tokens=False)
                    bs = int(params["reasoning_batch"])
                    for a in range(0, len(todo), bs):
                        batch = todo[a : a + bs]
                        width = max(len(t["ids"]) for t in batch)
                        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
                        mask = torch.zeros((len(batch), width), dtype=torch.long)
                        for b, t in enumerate(batch):  # left padding: generation continues from the last real token
                            ids[b, width - len(t["ids"]) :] = torch.tensor(t["ids"])
                            mask[b, width - len(t["ids"]) :] = 1
                        with torch.no_grad():
                            gen = model.generate(
                                input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                max_new_tokens=max_new, pad_token_id=pad_id, eos_token_id=sorted(stops | {think_end}), **samp,
                            )
                        for b, t in enumerate(batch):
                            thinking, closed = cut_thinking(gen[b, width:].tolist(), think_end, stops)
                            cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, t["n_steps"] + 1)]
                            lp = candidate_logprobs(
                                model, t["ids"] + thinking + answer_ids, cands, pad_id, int(params["direct_tokens_per_forward"]), not_next=digits
                            )
                            row = {
                                "id": t["id"], "first_error_step": t["first_error_step"], "n_steps": t["n_steps"],
                                "logprobs": lp.tolist(), "thinking_closed": closed, "thinking_tokens": len(thinking),
                                "thinking": tok.decode(thinking),
                            }
                            f.write(json.dumps(row) + "\n")
                        f.flush()
                        bar.update(len(batch))
            bar.close()
            if len(done_ids(path)) != len(traces):
                raise RuntimeError(f"{path}: {len(done_ids(path))} rows for {len(traces)} traces")


def stage_score(cfg: dict, out: Path, smoke: bool) -> None:
    params = cfg["params"]
    summary: dict = {}
    for emb, ds in zip(params["embeddings"], cfg["setup"]["dataset"]):
        traces = eval_traces(Path(emb), Path(ds["content"]["splits_file"]), int(params["smoke_traces"]) if smoke else None)
        name = Path(emb).stem.split("_")[0]
        fe = np.array([t["first_error_step"] for t in traces])
        lens = np.array([t["n_steps"] for t in traces])
        summary[name] = {"n_traces": len(traces)}
        for mode in params["modes"]:
            rows = {}
            with (out / name / f"{mode}.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rows[r["id"]] = r
            if set(rows) != {t["id"] for t in traces}:
                raise RuntimeError(f"{name}/{mode}: rows do not match the evaluated traces")
            scores = [np.array(rows[t["id"]]["logprobs"]) for t in traces]
            err_masks = [np.arange(L) == f for f, L in zip(fe, lens)]
            res = eval_scores_all_and_early(scores, fe, lens, err_masks)
            res = {s: {k: v for k, v in m.items() if k != "auroc_all"} for s, m in res.items()}  # only the first error is marked here
            if mode != "direct":
                res["thinking_closed_rate"] = float(np.mean([rows[t["id"]]["thinking_closed"] for t in traces]))
                res["thinking_tokens_mean"] = float(np.mean([rows[t["id"]]["thinking_tokens"] for t in traces]))
            summary[name][mode] = res
            print(
                f"{name:9s} {mode:9s} Step@1 all {res['all']['step1']:.3f} early {res['early']['step1']:.3f} "
                f"AUROC {res['all']['auroc_1st']:.3f} offset {res['all']['offset']:+.2f}"
                + (f" thinking closed {res['thinking_closed_rate']:.3f}" if mode != "direct" else ""),
                flush=True,
            )
    (out / "judge_baseline.json").write_text(json.dumps(summary, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["judge", "score"], required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    (stage_judge if args.stage == "judge" else stage_score)(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
