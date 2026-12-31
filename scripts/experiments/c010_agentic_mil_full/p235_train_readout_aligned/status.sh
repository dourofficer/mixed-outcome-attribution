#!/usr/bin/env bash
set -euo pipefail
OUT="assets/experiments/c010_agentic_mil_full/p235_train_readout_aligned"
echo "=== p235_train_readout_aligned status ==="
ls -la "$OUT"/arms/*/.done 2>/dev/null || echo "(no arms .done yet)"
