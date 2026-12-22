"""Arm registry and C005 reference anchors for softmin_kappa_sweep (C007)."""

from __future__ import annotations

from src.utils.mil_train_eval import ArmSpec

ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("softmin_k025_mixed", "mixed", "softmin", kappa=0.25, label="Soft-Min (k=0.25)"),
    ArmSpec("softmin_k025_disjoint", "disjoint", "softmin", kappa=0.25, label="Soft-Min (k=0.25)"),
    ArmSpec("softmin_k050_mixed", "mixed", "softmin", kappa=0.50, label="Soft-Min (k=0.50)"),
    ArmSpec("softmin_k050_disjoint", "disjoint", "softmin", kappa=0.50, label="Soft-Min (k=0.50)"),
    ArmSpec("softmin_k200_mixed", "mixed", "softmin", kappa=2.00, label="Soft-Min (k=2.00)"),
    ArmSpec("softmin_k200_disjoint", "disjoint", "softmin", kappa=2.00, label="Soft-Min (k=2.00)"),
    ArmSpec("softmin_k400_mixed", "mixed", "softmin", kappa=4.00, label="Soft-Min (k=4.00)"),
    ArmSpec("softmin_k400_disjoint", "disjoint", "softmin", kappa=4.00, label="Soft-Min (k=4.00)"),
)

ARMS_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

# Exact locked C005 anchors on the identical splits, seed, and hyperparameters (0 GPU cost)
C005_ANCHORS: tuple[dict, ...] = (
    {"label": "Mean (k->0)", "curation": "disjoint", "val_auroc": 0.9359, "actprm_s1": 0.425, "actprm_auc": 0.748, "prm_s1": 0.128, "prm_auc": 0.728, "pb_s1": 0.474, "pb_auc": 0.808, "pb_f1": "—", "ac_s1": 0.428},
    {"label": "Mean (k->0)", "curation": "mixed", "val_auroc": 0.9346, "actprm_s1": 0.252, "actprm_auc": 0.710, "prm_s1": 0.101, "prm_auc": 0.720, "pb_s1": 0.273, "pb_auc": 0.761, "pb_f1": "0.370", "ac_s1": 0.261},
    {"label": "Soft-Min (k=1.0)", "curation": "disjoint", "val_auroc": 0.9525, "actprm_s1": 0.524, "actprm_auc": 0.809, "prm_s1": 0.489, "prm_auc": 0.831, "pb_s1": 0.665, "pb_auc": 0.883, "pb_f1": "0.740", "ac_s1": 0.517},
    {"label": "Soft-Min (k=1.0)", "curation": "mixed", "val_auroc": 0.9448, "actprm_s1": 0.557, "actprm_auc": 0.823, "prm_s1": 0.518, "prm_auc": 0.835, "pb_s1": 0.686, "pb_auc": 0.893, "pb_f1": "0.738", "ac_s1": 0.553},
    {"label": "Hard-Min (k->inf)", "curation": "disjoint", "val_auroc": 0.9430, "actprm_s1": 0.464, "actprm_auc": 0.785, "prm_s1": 0.444, "prm_auc": 0.807, "pb_s1": 0.546, "pb_auc": 0.844, "pb_f1": "—", "ac_s1": 0.443},
    {"label": "Hard-Min (k->inf)", "curation": "mixed", "val_auroc": 0.9442, "actprm_s1": 0.236, "actprm_auc": 0.698, "prm_s1": 0.206, "prm_auc": 0.715, "pb_s1": 0.273, "pb_auc": 0.730, "pb_f1": "0.433", "ac_s1": 0.238},
)
