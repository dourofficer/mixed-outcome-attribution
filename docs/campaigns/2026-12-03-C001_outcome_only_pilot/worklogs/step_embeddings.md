# Worklog: step_embeddings

## 2026-12-03: Qwen3-8B step embeddings of both split files

**Status:** done

### Run card

```
Run:      frozen prompt and step embeddings for every trace of both split files
Command:  bash scripts/experiments/c001_outcome_only_pilot/step_embeddings/script.sh
Needs:    1 card, under 1 hour (by file times, the pilot wrote the VersaPRM files within 18 min and the PRM800K file within 19 min)
Writes:   assets/experiments/c001_outcome_only_pilot/step_embeddings/{versaprm_L18,versaprm_L27,prm800k_L27}.npz
Smoke:    passed, 64 traces, 1 min, 1 A6000 (node16, through srun)
Resume:   partial: per dataset; a killed dataset starts again from its first trace
Decides:  None
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
python ~/scratch/mixed_outcomes_tmp/extract_embeddings.py --splits ~/scratch/mixed_outcomes_tmp/splits/versaprm_splits.jsonl --out ~/scratch/mixed_outcomes_tmp/emb
python ~/scratch/mixed_outcomes_tmp/extract_embeddings.py --splits ~/scratch/mixed_outcomes_tmp/splits/prm800k_splits.jsonl --out ~/scratch/mixed_outcomes_tmp/emb --layer-fracs 0.75 --max-batch 1 --prefix prm800k_
```

Setup: model `qwen3_8b_frozen_v1` (bf16, FlashAttention-2), both dataset setups. VersaPRM: layers 18 and 27, batches of up to 16 traces sorted by length. PRM800K: layer 27, one trace per batch. The report names the card as an RTX 6000 Ada with 48 GB.

### Result

| File | Traces | Steps | Width | Size |
| ---- | ------ | ----- | ----- | ---- |
| `versaprm_L18.npz`, `versaprm_L27.npz` | 15,000 | 108,368 | 4,096 | 1.02 GB each |
| `prm800k_L27.npz` | 12,533 | 160,508 | 4,096 | 1.42 GB |

No trace was dropped for length (the counts equal those of the split files). Files: `assets/experiments/c001_outcome_only_pilot/step_embeddings/*.npz`, links to `~/scratch/mixed_outcomes_tmp/emb/`.

### Insight

Batching changes the embeddings slightly under bf16 with padding. On VersaPRM the batched and single-trace embeddings agree to a cosine of 0.99991 or more (the script's own parity check). On PRM800K's short LaTeX steps the report gives a minimum cosine of 0.980, which is why that dataset was extracted one trace at a time.

### Rules out

- Padding drift as an explanation of any PRM800K result: those embeddings were computed without padding.

It does **not** rule out a small effect of batching on the VersaPRM numbers.

### For the campaign's question

Supplies the inputs. Everything downstream is a claim about small heads on these frozen embeddings, at layers 18 and 27 only, and says nothing yet about a fine-tuned encoder.

### Port to this repo

`extract.py` is the pilot script with the model path made a required argument (it comes from the model setup). Its smoke run on 2026-12-03 (64 VersaPRM traces, one A6000) gives embeddings bitwise equal to the pilot's own smoke files at both layers. The docstring of the pilot script promised chunked resume; the code has none, and the docstring here says so.

## 2026-12-03 (later): files moved into the repo

The three `.npz` files were moved from `~/scratch/mixed_outcomes_tmp/` into `assets/experiments/c001_outcome_only_pilot/step_embeddings/` on [RESEARCHER]'s word, replacing the links described above. Sizes and row counts were checked after the move. They are the pilot's own files, not a rerun.
