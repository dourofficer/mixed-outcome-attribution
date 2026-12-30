#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

REPO="/export/home3/thanhdo/workspace/mixed-outcome-attribution"
AUDIT_DIR="$REPO/assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit"
cd "$REPO"

HOST="$(hostname -s 2>/dev/null || hostname)"
if [[ "$HOST" == "ccdsAAI" ]]; then
  echo "ERROR: Refusing to run heavy audit on head node ccdsAAI." >&2
  exit 1
fi

mkdir -p "$AUDIT_DIR/logs"
rm -f "$AUDIT_DIR/.failed"

RUNTIME_CACHE="$HOME/.cache/bench_fail_audit_runtime/${HOST}"
export TMPDIR="$RUNTIME_CACHE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

trap 'touch "$AUDIT_DIR/.failed"; jobs -p | xargs -r kill 2>/dev/null || true' ERR

IFS=',' read -r -a GPU_ARR <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NUM_GPUS="${#GPU_ARR[@]}"
echo "[run_audit] Host=$HOST CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} NUM_GPUS=$NUM_GPUS"

# Stage 1: Audit A (Integrity & Truncation) + Audit C CPU (Offsets & C009 diff)
if [[ ! -f "$AUDIT_DIR/.audit_a.done" ]]; then
  echo "[run_audit] === Stage 1: Audit A + Audit C CPU ==="
  uv run --no-sync python "$AUDIT_DIR/audit_a_integrity.py" 2>&1 | tee "$AUDIT_DIR/logs/audit_a.log"
  uv run --no-sync python "$AUDIT_DIR/audit_c_counterfactuals.py" --cpu-only 2>&1 | tee "$AUDIT_DIR/logs/audit_c_cpu.log"
  touch "$AUDIT_DIR/.audit_a.done"
fi

# Stage 2: Audit C GPU Counterfactuals (4 parallel 9B workers across 4x H100)
if [[ ! -f "$AUDIT_DIR/.audit_c.done" ]]; then
  echo "[run_audit] === Stage 2: Audit C GPU Counterfactuals (4x H100 parallel) ==="
  PIDS=()
  for i in 0 1 2 3; do
    gpu_idx="${GPU_ARR[$((i % NUM_GPUS))]}"
    CUDA_VISIBLE_DEVICES="$gpu_idx" uv run --no-sync python "$AUDIT_DIR/audit_c_counterfactuals.py" \
      --gpu-worker "$i" --stagger-s "$((i * 5))" \
      > "$AUDIT_DIR/logs/audit_c_gpu_${i}.log" 2>&1 &
    PIDS+=($!)
  done
  for idx in "${!PIDS[@]}"; do
    pid="${PIDS[$idx]}"
    if ! wait "$pid"; then
      echo "[run_audit] ERROR: Audit C GPU worker $idx failed! Tail:" >&2
      tail -n 40 "$AUDIT_DIR/logs/audit_c_gpu_${idx}.log" >&2
      exit 1
    fi
  done
  uv run --no-sync python "$AUDIT_DIR/audit_c_counterfactuals.py" --merge 2>&1 | tee "$AUDIT_DIR/logs/audit_c_merge.log"
  touch "$AUDIT_DIR/.audit_c.done"
fi

# Stage 3: Audit B GPU Qwen3.5-27B Observability & Taxonomy Judge (4 parallel shards across 4x H100)
if [[ ! -f "$AUDIT_DIR/.audit_b.done" ]]; then
  echo "[run_audit] === Stage 3: Audit B Qwen3.5-27B Judge (4x H100 parallel, 359 traces) ==="
  PIDS=()
  for i in 0 1 2 3; do
    gpu_idx="${GPU_ARR[$((i % NUM_GPUS))]}"
    CUDA_VISIBLE_DEVICES="$gpu_idx" uv run --no-sync python "$AUDIT_DIR/audit_b_llm_judge.py" \
      --shard-id "$i" --num-shards 4 --stagger-s "$((i * 8))" \
      > "$AUDIT_DIR/logs/audit_b_shard_${i}.log" 2>&1 &
    PIDS+=($!)
  done
  for idx in "${!PIDS[@]}"; do
    pid="${PIDS[$idx]}"
    if ! wait "$pid"; then
      echo "[run_audit] ERROR: Audit B shard $idx failed! Tail:" >&2
      tail -n 40 "$AUDIT_DIR/logs/audit_b_shard_${idx}.log" >&2
      exit 1
    fi
  done
  uv run --no-sync python "$AUDIT_DIR/audit_b_llm_judge.py" --merge --num-shards 4 2>&1 | tee "$AUDIT_DIR/logs/audit_b_merge.log"
  touch "$AUDIT_DIR/.audit_b.done"
fi

# Stage 4: Compile unified JSON + Markdown report
echo "[run_audit] === Stage 4: Compiling audit_results.json & audit_report.md ==="
uv run --no-sync python "$AUDIT_DIR/compile_report.py" 2>&1 | tee "$AUDIT_DIR/logs/compile.log"
touch "$AUDIT_DIR/.done"
echo "[run_audit] ALL STAGES COMPLETE -> $AUDIT_DIR/.done"
