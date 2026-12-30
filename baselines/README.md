# Self-Contained Prompting Baselines for Multi-Agent Failure Attribution

This folder is a fully self-contained, zero-GPU prompting benchmark suite for evaluating **6 multi-agent failure-attribution baselines** across **full Who&When (`WW-HC` + `WW-AG`)** and **full TraceElephant (`TE-M1` + `TE-Cap`)** using any OpenAI-compatible API endpoint (including **`GPT-5.6-Luna`** and **`DeepSeek V4 Flash`**).

## Methods Included

- `all_at_once`: Who&When All-at-Once single-pass attribution (`baselines/prompting/methods.py`).
- `step_by_step`: Who&When Step-by-Step sequential attribution (`early_stop` default for API efficiency; `batch` also supported).
- `chief`: Wang et al. 6-stage hierarchical causal-graph attribution (`baselines/chief/`), shipped with bundled slimmed GAIA + AssistantBench knowledge bases (`baselines/chief/rag_assets/`) and a zero-dependency TF-IDF lexical retriever (`--chief-rag-mode lexical`, plus optional `faiss` or `off`).
- `errorprobe`: ErrorProbe Analyzer + Verifier attribution (`baselines/errorprobe/`; optional backward-tracing mode `errorprobe_bt` also included).
- `raffles`: RAFFLES (EACL 2026) iterative Judge + 3 parallel Evaluators + rule-based check (`baselines/raffles/`, default `K=2`, `threshold=350`).
- `sdbl`: **SDBL** (Sun et al., AAAI 2026, *"Scope Delineation Before Localization"*, pp. 33108–33116) two-stage framework (`baselines/sdbl/`, documented in [IMPLEMENTATION.md](sdbl/IMPLEMENTATION.md)): Stage 1 Scope Delineation (`easd` Expertise-Assisted Overstep/Loop/Execution paradigms by default, or `ssd` Stepwise Scope Delineation via `--sdbl-strategy ssd`) followed by Stage 2 Within-Scope Localization.

## Benchmark Splits & Data Layout

All 4 official splits are loaded directly from `--data-root` (which auto-detects both standard `Who&When/` + `TraceElephant/` folders and cluster `who_and_when/` + `traceelephant/extracted/data/` layouts):

| Split ID | Benchmark | Valid Traces | Expected Subdirectory Under `--data-root` | Notes |
| --- | --- | ---: | --- | --- |
| `ww_hc` | Who&When Hand-Crafted | 58 | `Who&When/Hand-Crafted/*.json` | 0-based `mistake_step`; supports both `groundtruth` and `ground_truth`. |
| `ww_ag` | Who&When Algorithm-Generated | 126 | `Who&When/Algorithm-Generated/*.json` | Reports both full `n=126` and the ReCast `n=124` subset (`ww_ag_recast124`, excluding `14.json` and `59.json`). |
| `te_m1` | TraceElephant Magentic-One | 90 | `TraceElephant/magentic-runs-gaia/*/` (74) + `TraceElephant/magentic-runs-assistant-bench/*/` (16 valid) | Explicitly logs and skips invalid `"none"` trace `assistant_bench_task_26_gpt_4o_r6uatbdru2pa`. |
| `te_cap` | TraceElephant Captain-Agent | 85 | `TraceElephant/captain-runs-gaia/*/` (73) + `TraceElephant/captain-runs-assistantbench/*/` (12) | 1-based `step_id` aligned cleanly to 0-based original trace index. |

Example `--data-root` layout when copying `baselines/` to a collaborator machine:

```text
/path/to/data_root/
├── Who&When/
│   ├── Hand-Crafted/                 # 1.json .. 58.json
│   └── Algorithm-Generated/          # 1.json .. 126.json
└── TraceElephant/
    ├── magentic-runs-gaia/           # <run_id>/{trace_metadata.json, step_records.json}
    ├── magentic-runs-assistant-bench/
    ├── captain-runs-gaia/
    └── captain-runs-assistantbench/
```

## Trace Formats & Ground-Truth Toggle

- `--trace-format unified` (default): Lossless unified format preserving exact `orig_step_idx` mapping back to raw trace indices. On `ww_hc`, canonicalizes Magentic-One roles, strips AutoGen harness footers/warnings and deterministic `Next speaker ...` / `termination condition` fillers, and normalizes WebSurfer phrasing. On `ww_ag`, extracts true agent names from `name` and strips trailing `TERMINATE` boilerplate. On `te_m1`, renders `ToolCalls` prose and appends the immediate unseen environment observation diff from `step[t+1]["input"]` (viewport text / file viewport / terminal stdout, plus precomputed local RapidOCR bundled at `baselines/assets/te_m1_ocr_cache.json` covering all `2,070` `TE-M1` screenshots and wired by default in all configs). On `te_cap`, appends the immediate unseen `Computer_terminal` stdout diff from `step[t+1]["input"]`.
- `--trace-format raw_output_only`: Compatibility mode matching ReCast's TraceElephant evaluation (`step["output"]` only on `te_m1`/`te_cap`, untouched raw text on `ww_hc`/`ww_ag`).
- `--with-gt` / `--no-gt`: Cleanly includes or omits `The Answer for the problem is: <gt>` across all 6 methods so you can run both standard Who&When/ReCast prompting tables (`--with-gt`) and fair no-GT comparisons (`--no-gt`). Outputs are isolated automatically under `{output_root}/{trace_format}/{with_gt|no_gt}/{model_name}/{split}/{method}/predictions.jsonl`.

## Step 1: Installation

You only need Python 3.10+ and three lightweight packages (`openai`, `pyyaml`, `tqdm`). Copy the `baselines/` folder anywhere and install with either `pip` or `uv`:

```bash
pip install -r baselines/requirements.txt
# Optional (only if you want FAISS + MiniLM instead of the bundled zero-dep lexical retriever for CHIEF):
# pip install -e "baselines[rag]"
```

## Step 2: Dry-Run Smoke Test (Zero API Cost, Keyless)

Verify your data layout, trace loading, parsing, `orig_step_idx` remapping, JSONL resume, and report generation offline before spending a single token:

```bash
python -m baselines.run_all \
  --config baselines/configs/smoke_dummy.yaml \
  --data-root /path/to/data_root

python -m baselines.report_all \
  --output-root baselines/outputs_smoke \
  --data-root /path/to/data_root
```

## Step 3: Configure API Credentials

Export the credentials for your OpenAI-compatible API gateway:

```bash
# For GPT-5.6-Luna
export OPENAI_API_KEY="your-gpt-api-key"
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"   # optional if using api.openai.com

# For DeepSeek V4 Flash (falls back to OPENAI_API_KEY / OPENAI_BASE_URL if unset)
export DEEPSEEK_API_KEY="your-deepseek-api-key"
export DEEPSEEK_BASE_URL="https://your-deepseek-endpoint/v1"
```

Check `baselines/configs/*.yaml` to confirm exact `model` string names, `api_params` (e.g., `max_completion_tokens` vs `max_tokens`), `concurrency`, and optional `pricing_per_1m` rates for USD cost logging.

## Step 4: Run Full Benchmarks (All 6 Methods × 4 Splits)

Run **`GPT-5.6-Luna`** (with-GT and no-GT, unified trace format):

```bash
python -m baselines.run_all \
  --config baselines/configs/gpt-5.6-luna_with_gt.yaml \
  --data-root /path/to/data_root

python -m baselines.run_all \
  --config baselines/configs/gpt-5.6-luna_no_gt.yaml \
  --data-root /path/to/data_root
```

Run **`DeepSeek V4 Flash`** (with-GT and no-GT, unified trace format):

```bash
python -m baselines.run_all \
  --config baselines/configs/deepseek-v4-flash_with_gt.yaml \
  --data-root /path/to/data_root

python -m baselines.run_all \
  --config baselines/configs/deepseek-v4-flash_no_gt.yaml \
  --data-root /path/to/data_root
```

To also run the ReCast-compatible `raw_output_only` comparison (e.g., on `te_m1` and `te_cap`), pass `--trace-format raw_output_only`:

```bash
python -m baselines.run_all \
  --config baselines/configs/gpt-5.6-luna_no_gt.yaml \
  --data-root /path/to/data_root \
  --splits te_m1 te_cap \
  --trace-format raw_output_only
```

## Step 5: Resuming Interrupted Runs

Every completed trajectory is flushed atomically to `{output_root}/{trace_format}/{gt_tag}/{model_name}/{split}/{method}/predictions.jsonl`. If a run is interrupted by rate limits, network errors, or Ctrl-C, simply re-run the exact same command—completed trace IDs are skipped automatically and only missing or previously failed traces are executed. Pass `--overwrite` only if you want to wipe a cache and start from scratch.

## Step 6: Generate Final Summary Tables

Aggregate all completed runs into `baselines/outputs/summary.json` and `baselines/outputs/summary.md` (reporting `Agent@1`, `Step@1`, `Step@3`, `Step@5`, `Within-1`, call counts, token counts, estimated USD cost, and both `ww_ag` `n=126` and `ww_ag_recast124` `n=124`):

```bash
python -m baselines.report_all \
  --output-root baselines/outputs \
  --data-root /path/to/data_root \
  --save-prefix baselines/outputs/summary
```

Note on `Step@3` and `Step@5`: multi-candidate methods (`chief` via Stage-5 candidates, `raffles` via scored refinement iterations, `sdbl` via Stage-1 delineated scope $S$, and `errorprobe` via predicted error span) populate ranked original step indices `ranked_steps`; single-step prompting methods (`all_at_once`, `step_by_step` early-stop) emit a single step so `Step@3` and `Step@5` equal `Step@1`. All metrics are strictly evaluated on exact original step indices (`orig_step_idx`).
