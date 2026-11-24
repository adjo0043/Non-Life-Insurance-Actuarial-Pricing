"""Constantes, prétraitement et lecture de grilles partagés entre les scripts de fréquence."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import cumulative_phase_features
from actuarial_pricing.preprocessing.transformers import (
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    QuantileClipper,
    UpperBoundCapper,
)

__all__ = [
    "INTERACTIONS",
    "M_FINAL_FEATURES",
    "M_FINAL_KEPT_LEVELS",
    "PDP_TERMS",
    "PHASE",
    "RF_FEATURES",
    "RF_FEATURES_WITH_YCF",
    "_transformers",
    "best_from_grid_csv",
]

PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
# Spécification retenue de M_final (GLM de référence).
M_FINAL_FEATURES: tuple[str, ...] = (
    "driv_m_age",
    "driv_y_add_flg",
    "driv_y_age",
    "veh_age",
    "veh_fuel",
    "veh_use",
    "cont_seniority",
    "veh_years_claim_free",
    "flg_missing_ycf",
    "geo_postcode_2digits",
)
M_FINAL_KEPT_LEVELS: dict[str, tuple[str, ...]] = {
    "geo_postcode_2digits": ("10", "11", "12", "20", "21", "41", "44", "60", "62"),
    "veh_fuel": ("petrol",),
    "veh_use": ("professional",),
}
INTERACTIONS: tuple[tuple[str, str], ...] = (("driv_m_age", "veh_age"),)

RF_FEATURES_WITH_YCF: tuple[str, ...] = cumulative_phase_features(PHASE) + (
    "flg_driv_m_age",
    "flg_veh_age",
    "flg_missing_ycf",
)
RF_FEATURES: tuple[str, ...] = tuple(f for f in RF_FEATURES_WITH_YCF if f != "veh_years_claim_free")
PDP_TERMS: dict[str, tuple[float, str]] = {
    "driv_m_age": (49.0, "Âge du conducteur principal (ans)"),
    "veh_age": (6.0, "Âge du véhicule (ans)"),
    "cont_seniority": (3.0, "Ancienneté du contrat (ans)"),
}


def _transformers() -> list[Any]:
    """Renvoie la chaîne standard de prétraitement réajustée dans chaque pli."""
    return [
        DriverAgeCapper(18, 80),
        QuantileClipper(),
        UpperBoundCapper({"veh_age": 25}),
        CategoryHarmonizer(min_exposure=100.0),
        MissingValueImputer(),
    ]


def best_from_grid_csv(
    path: str | Path,
    keys: Sequence[str],
    score: str,
    defaults: Mapping[str, Any],
    *,
    announce: bool = True,
) -> dict[str, Any]:
    """Lit la ligne optimale d'une grille CSV, ou renvoie ``defaults`` avec avertissement."""
    csv_path = str(path)
    if not os.path.exists(csv_path):
        if announce:
            print(
                f"[AVERTISSEMENT] Grille {csv_path} introuvable ; utilisation des réglages par défaut : {dict(defaults)}",
                flush=True,
            )
        return dict(defaults)
    grid = pd.read_csv(csv_path, sep=";", encoding="utf-8")
    best = grid.loc[grid[score].idxmin()]
    if announce:
        print(
            f"{os.path.basename(csv_path)} : {', '.join(f'{k}={best[k]}' for k in keys)}",
            flush=True,
        )
    return {k: best[k] for k in keys}
