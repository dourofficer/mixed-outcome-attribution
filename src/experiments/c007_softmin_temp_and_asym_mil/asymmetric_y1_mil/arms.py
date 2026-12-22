"""Arm registry and C005 reference anchors for asymmetric_y1_mil (C007)."""

from __future__ import annotations

from src.utils.mil_train_eval import ArmSpec

ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("trimmed_m1_mixed", "mixed", "trimmed_y1_softmin", kappa=1.0, trim_m=1, label="Trimmed-y1 (m=1, k=1)"),
    ArmSpec("trimmed_m1_disjoint", "disjoint", "trimmed_y1_softmin", kappa=1.0, trim_m=1, label="Trimmed-y1 (m=1, k=1)"),
    ArmSpec("trimmed_m3_mixed", "mixed", "trimmed_y1_softmin", kappa=1.0, trim_m=3, label="Trimmed-y1 (m=3, k=1)"),
    ArmSpec("trimmed_m3_disjoint", "disjoint", "trimmed_y1_softmin", kappa=1.0, trim_m=3, label="Trimmed-y1 (m=3, k=1)"),
    ArmSpec("asym_top3_bot3_mixed", "mixed", "asym_topk_botk", topk=3, label="Asym Top-3 / Bot-3"),
    ArmSpec("asym_top3_bot3_disjoint", "disjoint", "asym_topk_botk", topk=3, label="Asym Top-3 / Bot-3"),
    ArmSpec("asym_top5_bot5_mixed", "mixed", "asym_topk_botk", topk=5, label="Asym Top-5 / Bot-5"),
    ArmSpec("asym_top5_bot5_disjoint", "disjoint", "asym_topk_botk", topk=5, label="Asym Top-5 / Bot-5"),
)

ARMS_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

# Exact locked C005 Soft-Min (m=0) anchors on the identical splits, seed, and hyperparameters
C005_ANCHORS: tuple[dict, ...] = (
    {"label": "Soft-Min (m=0, k=1.0)", "curation": "disjoint", "val_auroc": 0.9525, "actprm_s1": 0.524, "actprm_auc": 0.809, "prm_s1": 0.489, "prm_auc": 0.831, "pb_s1": 0.665, "pb_auc": 0.883, "pb_f1": "0.740", "ac_s1": 0.517},
    {"label": "Soft-Min (m=0, k=1.0)", "curation": "mixed", "val_auroc": 0.9448, "actprm_s1": 0.557, "actprm_auc": 0.823, "prm_s1": 0.518, "prm_auc": 0.835, "pb_s1": 0.686, "pb_auc": 0.893, "pb_f1": "0.738", "ac_s1": 0.553},
)
