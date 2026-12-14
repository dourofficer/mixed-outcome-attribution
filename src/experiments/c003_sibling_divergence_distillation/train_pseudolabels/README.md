# train_pseudolabels

Gate 2a of C003: generates training-set step log-probability pseudo-labels on all `train_mc` mixed-task failures (2,228 VersaPRM + 2,726 PRM800K) for the winning sibling-comparator mode from Gate 1b and its matched $K=1$ single-trace control, using zero step labels and zero gold-answer text. Shards cleanly across multiple GPUs and merges with strict row-count checks.
