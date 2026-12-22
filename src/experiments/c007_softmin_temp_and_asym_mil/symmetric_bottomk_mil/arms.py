"""Arm definitions for C007 Symmetric Bottom-k MIL (Bottom-k Mean & Bottom-k Soft-Min, k in {2,3,5}, Mixed).

Inputs
    None (static arm registry and C005 reference anchor rows)

Outputs
    ARMS           ordered tuple of 6 ArmSpec objects (Mixed curation only)
    ARMS_BY_NAME   dict mapping arm name -> ArmSpec
    C005_ANCHORS   zero-cost C005 reference rows (Mean, Soft-Min k=1, Hard-Min on Mixed)
"""

from __future__ import annotations

from src.utils.mil_train_eval import ArmSpec

ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(name="botk_mean_k2_mixed", curation="mixed", objective="sym_botk_mean", kappa=1.0, topk=2, label="Bot-2 Mean (Mixed)"),
    ArmSpec(name="botk_mean_k3_mixed", curation="mixed", objective="sym_botk_mean", kappa=1.0, topk=3, label="Bot-3 Mean (Mixed)"),
    ArmSpec(name="botk_mean_k5_mixed", curation="mixed", objective="sym_botk_mean", kappa=1.0, topk=5, label="Bot-5 Mean (Mixed)"),
    ArmSpec(name="botk_softmin_k2_mixed", curation="mixed", objective="sym_botk_softmin", kappa=1.0, topk=2, label="Bot-2 Soft-Min k=1 (Mixed)"),
    ArmSpec(name="botk_softmin_k3_mixed", curation="mixed", objective="sym_botk_softmin", kappa=1.0, topk=3, label="Bot-3 Soft-Min k=1 (Mixed)"),
    ArmSpec(name="botk_softmin_k5_mixed", curation="mixed", objective="sym_botk_softmin", kappa=1.0, topk=5, label="Bot-5 Soft-Min k=1 (Mixed)"),
)

ARMS_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

C005_ANCHORS: list[dict] = [
    {
        "label": "Mean (k->0)",
        "curation": "mixed",
        "val_auroc": 0.9346,
        "actprm_s1": 0.252,
        "actprm_auc": 0.710,
        "prm_s1": 0.101,
        "prm_auc": 0.720,
        "pb_s1": 0.273,
        "pb_auc": 0.761,
        "pb_f1": "0.370",
        "ac_s1": 0.261,
    },
    {
        "label": "Soft-Min (full, k=1.0)",
        "curation": "mixed",
        "val_auroc": 0.9448,
        "actprm_s1": 0.557,
        "actprm_auc": 0.823,
        "prm_s1": 0.518,
        "prm_auc": 0.835,
        "pb_s1": 0.686,
        "pb_auc": 0.893,
        "pb_f1": "0.738",
        "ac_s1": 0.553,
    },
    {
        "label": "Hard-Min (k=1)",
        "curation": "mixed",
        "val_auroc": 0.9442,
        "actprm_s1": 0.236,
        "actprm_auc": 0.698,
        "prm_s1": 0.206,
        "prm_auc": 0.715,
        "pb_s1": 0.273,
        "pb_auc": 0.730,
        "pb_f1": "0.433",
        "ac_s1": 0.238,
    },
]
