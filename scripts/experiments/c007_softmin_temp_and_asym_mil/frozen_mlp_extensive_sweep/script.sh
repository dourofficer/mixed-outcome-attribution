#!/usr/bin/env bash
set -euo pipefail

# Never run heavy Python/PyTorch training on the shared head node ccdsAAI
if [[ "$(hostname -s)" == "ccdsAAI" ]]; then
  echo "ERROR: Refusing to run frozen_mlp_extensive_sweep on head node ccdsAAI. Submit via gpu-session / Slurm." >&2
  exit 2
fi

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

CAMPAIGN="c007_softmin_temp_and_asym_mil"
EXP="frozen_mlp_extensive_sweep"
CFG="scripts/experiments/${CAMPAIGN}/${EXP}/config.yaml"
BASE_OUT="assets/experiments/${CAMPAIGN}/${EXP}"
SMOKE="${SMOKE:-0}"

if [[ "${SMOKE}" == "1" ]]; then
  OUT="${BASE_OUT}/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT="${BASE_OUT}"
  SMOKE_FLAG=""
fi

mkdir -p "${OUT}"
rm -f "${OUT}/.failed"
trap 'touch "${OUT}/.failed"' ERR

echo "[${EXP}] Resolving config -> ${OUT}/config.resolved.yaml (SMOKE=${SMOKE})"
uv run python -m src.utils.config resolve "${CFG}" --out "${OUT}"

if [[ "${SMOKE}" != "1" && -f "${OUT}/.done" && "${FORCE:-0}" != "1" ]]; then
  echo "[${EXP}] Already complete (${OUT}/.done). Set FORCE=1 to rerun."
  exit 0
fi

uv run python -m "src.experiments.${CAMPAIGN}.${EXP}.sweep" \
  --config "${OUT}/config.resolved.yaml" \
  --out "${OUT}" \
  ${SMOKE_FLAG}

touch "${OUT}/.done"
echo "[${EXP}] COMPLETE -> ${OUT}/summary.md"
