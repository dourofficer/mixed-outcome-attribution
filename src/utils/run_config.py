"""Read a resolved experiment config (config.resolved.yaml).

Inputs
    the file written by `python -m src.utils.config resolve`

Outputs
    load(path)       the resolved config as a dict
    run_plan(...)    the embedding files, seeds and epochs of a run; the smoke values when smoke is set
    CLI              `python -m src.utils.run_config get <resolved> <dotted.key>` prints one value for script.sh
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml


def load(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def run_plan(config_path: Path, smoke: bool) -> tuple[list[Path], list[int], int, dict]:
    """Return (embedding files, seeds, epochs, params). Smoke: the smoke file, seed 0, 4 epochs."""
    params = load(config_path)["params"]
    if smoke:
        return [Path(p) for p in params["smoke_embeddings"]], [0], 4, params
    return [Path(p) for p in params["embeddings"]], list(params["seeds"]), int(params["epochs"]), params


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] != "get":
        print(__doc__)
        return 2
    value = load(Path(sys.argv[2]))
    for key in sys.argv[3].split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    print(" ".join(str(v) for v in value) if isinstance(value, list) else value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
