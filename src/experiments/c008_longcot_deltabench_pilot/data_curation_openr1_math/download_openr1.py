"""Download open-r1/OpenR1-Math-220k (`default` config parquet shards, ~2.1 GB) to local disk.

Inputs
    --local-dir   target directory (default: data/openr1_math_220k)
    --max-shards  optional cap on number of parquet shards to fetch (default: all 10 default shards)

Outputs
    <local-dir>/data/train-*.parquet   local parquet shards ready for offline curation
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="all", choices=("all", "default", "extended"))
    ap.add_argument("--local-dir", default="data/openr1_math_220k_all")
    ap.add_argument("--max-shards", type=int, default=0, help="0 = download all shards for config")
    args = ap.parse_args()

    subdir = "data" if args.config == "default" else args.config
    allow = [f"{subdir}/train-*.parquet"]
    if args.max_shards > 0:
        allow = [f"{subdir}/train-{i:05d}-of-*.parquet" for i in range(args.max_shards)]

    out = snapshot_download(
        repo_id="open-r1/OpenR1-Math-220k",
        repo_type="dataset",
        local_dir=args.local_dir,
        allow_patterns=allow,
    )
    files = sorted(Path(out).rglob("*.parquet"))
    print(f"Downloaded {len(files)} parquet shard(s) to {out}")


if __name__ == "__main__":
    main()
