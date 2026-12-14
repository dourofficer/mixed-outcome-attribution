# distill_student

Gate 2b of C003: distills training-time sibling vs $K=1$ single-trace pseudo-labels into lightweight single-trace student scorers (`StepMLP`, `StepBiTransformer`) on frozen Layer-27 embeddings, with zero step labels used for training or early stopping. Evaluates on validation first, then runs a locked ten-seed test evaluation stratified by all failures, early errors, mixed tasks, and hard ($\hat{p}_i = 0$) tasks.
