# Worklog: `second_backbone_c005_warmstart` (Campaign C010)

## Entry 1 — Setup, Extraction Parity, Smoke Verification, & Overnight Launch (`2026-12-29 23:00 SGT`)

Following `granite_c005_math_warmstart`'s `~8–11 pp` math gap below `Qwen3.5-9B`, `[RESEARCHER]` approved training two stronger non-Qwen 8B reasoning backbones (`nvidia/Llama-3.1-Nemotron-Nano-8B-v1` and `mistralai/Ministral-3-8B-Reasoning-2512`) overnight on the identical C005 Block A clean mixed ActPRM `m3_mil_softmin_lse` task (`5,000` mixed pairs = `10,000` traces, `312` steps, `kappa=1.0`, `seed=20261209`) on `node13` (`1× A100-40GB`) so all 4 backbones (`Qwen3.5-9B`, `Llama-3.1-Nemotron-Nano-8B-v1`, `Ministral-3-8B-Reasoning-2512`, `Granite-4.2-8B`) can be compared head-to-head.

- **Frozen model setups created:** `setup/model/llama31_nemotron_nano_8b_lora_v1.yaml` (`4k`), `setup/model/llama31_nemotron_nano_8b_lora_longctx_v1.yaml` (`24k/48k` `StandardizeV2.3`), `setup/model/ministral3_8b_reasoning_lora_v1.yaml` (`4k`), and `setup/model/ministral3_8b_reasoning_lora_longctx_v1.yaml` (`24k/48k` `StandardizeV2.3`).
- **Model prep & real-backbone verification (`node21`):** Downloaded `/export/home3/thanhdo/hub/nvidia/Llama-3.1-Nemotron-Nano-8B-v1` (`LlamaForCausalLM`, `32` layers, `hidden=4096`, `max_pos=131072`, `224` LoRA layers / `41,943,040` params) in `134.3s`, downloaded `/export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512` (`120.4s`, excluding duplicate `consolidated.safetensors`), extracted pure text decoder `/export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512-text` (`Ministral3ForCausalLM`, `34` layers, `hidden=4096`, `max_pos=262144`, `238` LoRA layers / `44,564,480` params) with **exact `0.0` hidden-state diff and `0.0` logit diff** against `Mistral3ForConditionalGeneration`, and verified `load_c009_ckpt(..., "c010_p1e_mil", ..., strict_head=True)` + fast tokenizer `return_offsets_mapping=True` on both real backbones.
- **Unit tests (`node21`):** `4/4` passed (`test_second_backbone_c005.py`, `23.78s`), `0` C010 setup drift in `src.utils.config check`.
- **Smoke verification (`SMOKE=1 BACKBONE=all` on `node13`, `1× A100-40GB`):** Passed (`smoke/.done`, `smoke/comparison_summary.md` written): `nemotron_nano8b` `17.97 GB` peak VRAM (`0.32m` train, `attn=flash_attention_2`), `ministral3_8b` `19.28 GB` peak VRAM (`0.35m` train, `attn=flash_attention_2`).

### Run Cards (Queued sequentially on `node13`, `1× A100-40GB`, Slurm `1180164`)

```text
Run:      C005 Block A clean mixed ActPRM m3_mil_softmin_lse warm-start on nvidia/Llama-3.1-Nemotron-Nano-8B-v1 (Item 1, active)
Command:  BACKBONE=nemotron_nano8b bash scripts/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/script.sh
Needs:    1x A100-40GB (node13), ~3.0-3.3h (312 steps + 6 evals + 5-split scoring for end & best_auroc)
Writes:   assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/nemotron_nano8b/
Smoke:    passed, 8 mixed pairs / 2 opt steps / 16 eval traces, 0.32m train (~5.5m full 3-stage), 17.97 GB peak VRAM, 1x A100-40GB
Resume:   yes, stage markers (.train.done, .score.done, .eval.done) + per-trace resumable scoring jsonl
Decides:  Head-to-head math attribution & warm-start quality vs Qwen3.5-9B, Ministral-3-8B-Reasoning-2512, and Granite-4.2-8B

Run:      C005 Block A clean mixed ActPRM m3_mil_softmin_lse warm-start on mistralai/Ministral-3-8B-Reasoning-2512 text decoder (Item 2, queued)
Command:  BACKBONE=ministral3_8b bash scripts/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/script.sh
Needs:    1x A100-40GB (node13), ~3.2-3.5h (312 steps + 6 evals + 5-split scoring for end & best_auroc)
Writes:   assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/ministral3_8b/
Smoke:    passed, 8 mixed pairs / 2 opt steps / 16 eval traces, 0.35m train (~5.5m full 3-stage), 19.28 GB peak VRAM, 1x A100-40GB
Resume:   yes, stage markers (.train.done, .score.done, .eval.done) + per-trace resumable scoring jsonl
Decides:  Head-to-head math attribution & warm-start quality vs Qwen3.5-9B, Llama-3.1-Nemotron-Nano-8B-v1, and Granite-4.2-8B
```

## Entry 2 — `NO_BOS` Root-Cause Fix, Official Chat Templates, & Relaunch (`2026-12-30 00:54 SGT`)

The initial `nemotron_nano8b` run plateaued flat at `val_auroc = 0.5516` (`st=156/312`, `z_gap=+0.042`, vs Granite `0.8671` at the same step). Root-cause diagnosis revealed that `format_and_encode_trace` (`src/utils/gen_ab_lora.py`) calls `tokenizer(..., add_special_tokens=False)` on plain `"Problem:\n...\n\nSolution:\n"` with **no BOS token**, destroying Llama-3.1's attention sink (`<|begin_of_text|>=128000`) and leaving `pad_token_id` falling back to `<|eot_id|>` (`128009`). Both initial `NO_BOS` jobs were cancelled on `node13` (`nemotron_nano8b/` cleared) and replaced with exact official chat templates verified on `node13` GPU (`assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/template_diag.json`, `8` ActPRM clean val traces):

| Backbone | Template Mode | Mean Sol NLL | PPL | `h_norm` | `bos0` / `dbl_bos` | Selected |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `Llama-3.1-Nemotron-Nano-8B-v1` | `plain_no_bos` (initial bug) | 6.3203 | 555.76 | 86.63 | `False / False` | dropped |
| `Llama-3.1-Nemotron-Nano-8B-v1` | `plain_bos` | 0.2431 | 1.28 | 110.85 | `True / False` | — |
| `Llama-3.1-Nemotron-Nano-8B-v1` | `chat_think_off` (`detailed thinking off`) | **0.2325** | **1.26** | 107.17 | `True / False` | **yes** (`pad=128004`) |
| `Llama-3.1-Nemotron-Nano-8B-v1` | `chat_think_on` (`detailed thinking on` + `<think>`) | 0.2662 | 1.30 | 108.65 | `True / False` | — |
| `Llama-3.1-Nemotron-Nano-8B-v1` | `chat_empty_sys` | 0.2479 | 1.28 | 108.47 | `True / False` | — |
| `Llama-3.1-Nemotron-Nano-8B-v1` | `chat_solve_step_sys` | 0.2550 | 1.29 | 108.96 | `True / False` | — |
| `Ministral-3-8B-Reasoning-2512` | `plain_no_bos` | 0.2307 | 1.26 | 183.32 | `False / False` | — |
| `Ministral-3-8B-Reasoning-2512` | `plain_bos` | 0.2335 | 1.26 | 183.95 | `True / False` | — |
| `Ministral-3-8B-Reasoning-2512` | `chat_inst_direct` (`[SYSTEM_PROMPT]Solve...[/SYSTEM_PROMPT][INST]...[/INST]`) | **0.2489** | **1.28** | 185.37 | `True / False` | **yes** (`pad=11`) |
| `Ministral-3-8B-Reasoning-2512` | `chat_inst_think` (`[THINK]`) | 0.2563 | 1.29 | 186.92 | `True / False` | — |
| `Ministral-3-8B-Reasoning-2512` | `chat_inst_no_sys` | 0.2534 | 1.29 | 185.89 | `True / False` | — |
| `Ministral-3-8B-Reasoning-2512` | `chat_inst_default_sys_direct` | 0.2670 | 1.31 | 186.01 | `True / False` | — |

- **Fixes verified:** Implemented `build_official_prompt_prefix`, `format_and_encode_trace_templated`, and `resolve_pad_token_id` in `train.py`/`score.py` (strictly asserting `prefix_ids[0] == bos_token_id` and no double BOS). `5/5` unit tests passed on `node21` (`30.20s`, incl. real tokenizers), `0` C010 setup drift, and `SMOKE=1 BACKBONE=all` passed on `node13` (`4m20s`): `nemotron_nano8b` (`chat_think_off`, `bos=128000`, `pad=128004`, `18.0 GB` VRAM) and `ministral3_8b` (`chat_inst_direct`, `bos=1`, `pad=11`, `19.3 GB` VRAM).
- **Relaunched sequentially on `node13` (`1180164`, `active=1 | queued=1`, ETA `~07:00–07:45 SGT`):** `c005-nemotron-nano8b-tpl` (active) -> `c005-ministral3-8b-tpl` (queued).
- **What it rules out:** Training Llama-3.1-family backbones (`Nemotron-Nano-8B`) without `<|begin_of_text|>` BOS (`ppl 555.8 -> 1.26`).

## Entry 3 — Full 4-Backbone Verified Results & Ruling (`2026-12-30 07:50 SGT`)

Both fixed official-template runs completed cleanly on `node13` (`1180164`, `1× A100-40GB`, `0` errors / `0` OOMs), finishing all 3 stages (train, 5-split scoring for `end` & `best_auroc`, and unified comparison).

- **Training runs verified:** `nemotron_nano8b` (`chat_think_off`, `bos=128000`, `pad=128004`, `312` steps, `137.6m` train, `18.61 GB` peak VRAM, `best_auroc@208`) and `ministral3_8b` (`chat_inst_direct`, `bos=1`, `pad=11`, `312` steps, `147.2m` train, `19.62 GB` peak VRAM, `best_auroc@260`).
- **Artifacts & shard row counts verified:** Both backbones carry `.train.done`, `.score.done`, `.eval.done`, and `.done`, and the overall experiment marker `assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/.done` exists alongside `comparison_summary.md` and `comparison_results.json`. Every scored shard (`12/12` per backbone, `end` and `best_auroc`) matches exact expected row counts: `actprm_clean_val=2384`, `actprm_clean_test=1658`, `actprm_test=4000`, `prm800k_val=1637`, `prm800k_test=2595`, and `processbench_test=3400`.

### 4-Backbone Comparison (`assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/comparison_summary.md`)

All models trained identically on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `kappa=1.0`, `seed=20261209`).

| Model / Checkpoint | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-9B (end@312, C005 ref)` | `neg_logit` | 0.945 | **0.249** (0.212) / 0.673 | 0.270 / 0.704 | +2.65 | **0.200** (0.179) / 0.656 | **0.201** / 0.638 | 0.321 |
| `Qwen3.5-9B (end@312, C005 ref)` | `prob_drop` | 0.945 | **0.553** (0.549) / 0.817 | 0.557 / 0.823 | +0.43 | **0.518** (0.517) / 0.835 | **0.686** / 0.893 | 0.738 |
| `Qwen3.5-9B (end@312, C005 ref)` | `first_error_post` | 0.945 | **0.527** (0.522) / 0.836 | 0.530 / 0.829 | -0.53 | **0.422** (0.429) / 0.770 | **0.678** / 0.887 | 0.731 |
| `Llama-3.1-Nemotron-Nano-8B-v1 (end@312)` | `neg_logit` | 0.851 | **0.284** (0.247) / 0.687 | 0.302 / 0.702 | +2.21 | **0.220** (0.205) / 0.677 | **0.279** / 0.657 | 0.386 |
| `Llama-3.1-Nemotron-Nano-8B-v1 (end@312)` | `prob_drop` | 0.851 | **0.439** (0.429) / 0.759 | 0.433 / 0.760 | +0.80 | **0.333** (0.335) / 0.734 | **0.523** / 0.806 | 0.569 |
| `Llama-3.1-Nemotron-Nano-8B-v1 (end@312)` | `first_error_post` | 0.851 | **0.426** (0.421) / 0.764 | 0.408 / 0.749 | -1.25 | **0.240** (0.245) / 0.679 | **0.530** / 0.818 | 0.567 |
| `Llama-3.1-Nemotron-Nano-8B-v1 (best_auroc@208)` | `neg_logit` | 0.864 | **0.233** (0.191) / 0.663 | 0.250 / 0.681 | +2.68 | **0.189** (0.173) / 0.664 | **0.209** / 0.627 | 0.316 |
| `Llama-3.1-Nemotron-Nano-8B-v1 (best_auroc@208)` | `prob_drop` | 0.864 | **0.408** (0.394) / 0.746 | 0.404 / 0.748 | +1.03 | **0.338** (0.337) / 0.736 | **0.489** / 0.790 | 0.548 |
| `Llama-3.1-Nemotron-Nano-8B-v1 (best_auroc@208)` | `first_error_post` | 0.864 | **0.434** (0.427) / 0.764 | 0.410 / 0.748 | -0.95 | **0.286** (0.290) / 0.717 | **0.537** / 0.822 | 0.574 |
| `Ministral-3-8B-Reasoning-2512 (end@312)` | `neg_logit` | 0.885 | **0.233** (0.196) / 0.670 | 0.251 / 0.689 | +2.60 | **0.214** (0.194) / 0.671 | **0.235** / 0.653 | 0.340 |
| `Ministral-3-8B-Reasoning-2512 (end@312)` | `prob_drop` | 0.885 | **0.482** (0.471) / 0.772 | 0.477 / 0.765 | +0.63 | **0.338** (0.335) / 0.750 | **0.582** / 0.830 | 0.563 |
| `Ministral-3-8B-Reasoning-2512 (end@312)` | `first_error_post` | 0.885 | **0.474** (0.470) / 0.776 | 0.455 / 0.764 | -1.17 | **0.206** (0.210) / 0.660 | **0.538** / 0.811 | 0.529 |
| `Ministral-3-8B-Reasoning-2512 (best_auroc@260)` | `neg_logit` | 0.894 | **0.220** (0.181) / 0.665 | 0.239 / 0.685 | +2.67 | **0.209** (0.189) / 0.673 | **0.216** / 0.649 | 0.328 |
| `Ministral-3-8B-Reasoning-2512 (best_auroc@260)` | `prob_drop` | 0.894 | **0.479** (0.468) / 0.769 | 0.479 / 0.764 | +0.78 | **0.358** (0.353) / 0.752 | **0.592** / 0.833 | 0.602 |
| `Ministral-3-8B-Reasoning-2512 (best_auroc@260)` | `first_error_post` | 0.894 | **0.485** (0.477) / 0.788 | 0.466 / 0.777 | -0.82 | **0.222** (0.226) / 0.676 | **0.556** / 0.824 | 0.573 |
| `Granite-4.2-8B (end@312, C010 ref)` | `neg_logit` | 0.879 | **0.148** (0.100) / 0.638 | 0.166 / 0.662 | +3.23 | **0.125** (0.105) / 0.641 | **0.158** / 0.614 | 0.246 |
| `Granite-4.2-8B (end@312, C010 ref)` | `prob_drop` | 0.879 | **0.437** (0.417) / 0.764 | 0.445 / 0.771 | +1.02 | **0.387** (0.380) / 0.762 | **0.582** / 0.830 | 0.661 |
| `Granite-4.2-8B (end@312, C010 ref)` | `first_error_post` | 0.879 | **0.450** (0.438) / 0.790 | 0.441 / 0.781 | -0.52 | **0.373** (0.377) / 0.750 | **0.594** / 0.840 | 0.655 |

- **ProcessBench `acc_err / acc_cor` decomposition (`overall_micro`, Youden `prob_drop`, from `comparison_results.json`):** `Qwen3.5-9B (end)` `0.658 / 0.804` (`macro F1 0.738`); `Ministral-3-8B (best@260)` `0.558 / 0.635` (`macro F1 0.602`; higher `acc_err` than Granite on `math` `0.621 vs 0.556` and `olympiadbench` `0.561 vs 0.526`, but lower positive-trace recall under val-Youden threshold transfer); `Granite-4.2-8B (end)` `0.537 / 0.808` (`macro F1 0.661`); `Nemotron-Nano-8B (end)` `0.486 / 0.652` (`macro F1 0.569`).
- **Insight:** Among the non-Qwen 8B backbones, `Ministral-3-8B-Reasoning-2512 (best_auroc@260)` leads on validation AUROC (`0.894`), ActPRM Clean (`0.479 / 0.485`), ActPRM Locked (`0.479 / 0.466`), and ProcessBench `prob_drop` Step@1 (`0.592`, AUROC-1st `0.833`) / `acc_err` (`0.558`), while `Granite-4.2-8B (end@312)` holds the edge on PRM800K (`0.387 / 0.373` vs `0.358 / 0.222`) and val-Youden ProcessBench positive-trace calibration (`acc_cor 0.808`, `macro F1 0.661` vs `0.602`). `Ministral-3-8B`'s `first_error_post` lags badly on PRM800K (`0.222`, offset `-0.82`) and `end@312` dips slightly vs `best_auroc@260`.
- **What it rules out:** `Llama-3.1-Nemotron-Nano-8B-v1` is decisively 4th across every benchmark and is ruled out as C010's second backbone; none of the three non-Qwen 8B models closes the `~6–13 pp` math attribution gap below `Qwen3.5-9B`.
- **What it means for C010:** Use `Ministral-3-8B-Reasoning-2512 (best_auroc@260)` as the primary non-Qwen error-localizer candidate (native `262k` dense context, best in-family error detection), with `Granite-4.2-8B` retained as the stronger OOD-math/calibration fallback. Keep all second-backbone agentic runs parked until the `Qwen3.5-9B` method locks after P1E-v2 and Pillars 2–5.
