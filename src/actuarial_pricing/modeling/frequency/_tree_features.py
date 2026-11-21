"""Préparation des variables commune aux modèles de fréquence à base d'arbres."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Optional

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.modeling.base import CATEGORICAL_FEATURES

YEAR_COLUMN: Final[str] = "admi_risk_year"
_MISSING_LEVEL: Final[str] = "Missing"
# Paramètre de la loi a priori Gamma(gamma, gamma) qui rapproche la fréquence d'une modalité peu
# exposée de la fréquence du portefeuille (une seule étape, valeur 1).
_CATEGORY_PRIOR_GAMMA: Final[float] = 1.0


def mean_poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Calcule la déviance de Poisson moyenne."""
    mu_safe = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
    term = np.zeros_like(mu_safe, dtype=np.float64)
    pos = y > 0.0
    if bool(np.any(pos)):
        yp = y[pos]
        term[pos] = yp * np.log(yp / mu_safe[pos])
    return float(2.0 * np.mean(term - (y - mu_safe)))


def category_labels(dataset: PolicyDataset, col: str) -> np.ndarray:
    """Convertit une colonne catégorielle en modalités textuelles."""
    arr = dataset.column_array(col)
    if col == "driv_y_add_flg":
        return np.where(np.isnan(arr), _MISSING_LEVEL, np.where(arr == 1.0, "1", "0")).astype(object)
    if arr.dtype.kind == "U":
        return arr.astype(object)
    uniq, inv = np.unique(arr, return_inverse=True)
    labels_uniq = np.array(
        [_MISSING_LEVEL if math.isnan(float(v)) else str(int(v)) for v in uniq.tolist()],
        dtype=object,
    )
    return labels_uniq[inv]


def category_frequencies(labels: np.ndarray, counts: np.ndarray, volumes: np.ndarray) -> tuple[dict[str, float], float]:
    """Calcule la fréquence lissée de chaque modalité et la fréquence du portefeuille."""
    c0 = float(counts.sum() / volumes.sum())
    codes, inverse = np.unique(labels, return_inverse=True)
    n_lvl = np.bincount(inverse, weights=counts, minlength=codes.size)
    w_lvl = np.bincount(inverse, weights=volumes, minlength=codes.size)
    smoothed = (_CATEGORY_PRIOR_GAMMA + n_lvl) / (_CATEGORY_PRIOR_GAMMA / c0 + w_lvl)
    return {str(k): float(v) for k, v in zip(codes.tolist(), smoothed.tolist())}, c0


def ids_digest(dataset: PolicyDataset) -> str:
    """Renvoie une empreinte de la suite des identifiants de polices."""
    ids = np.ascontiguousarray(dataset.column_array("id"), dtype=np.int64)
    return hashlib.sha1(ids.tobytes()).hexdigest()


class TreeFeatureMixin:
    """Encodage des variables et dépendance partielle partagés par les modèles d'arbres de fréquence.

    La classe qui l'utilise doit fournir _require_fitted() et _unit_frequency(x).
    """

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Colonnes vues par les arbres, dans l'ordre de la matrice."""
        return tuple(self._require_fitted()["columns"])

    def _volume(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le volume de chaque police : exposition fois prédiction du modèle de base."""
        return np.exp(np.asarray(self._total_log_offset(dataset), dtype=np.float64))

    def _learn_schema(self, dataset: PolicyDataset, counts: np.ndarray, volumes: np.ndarray) -> dict[str, Any]:
        """Fige sur l'échantillon d'ajustement l'encodage de chaque colonne."""
        columns = [f for f in self._features if f != YEAR_COLUMN]
        years = np.unique(dataset.column_array(YEAR_COLUMN))
        if (self._include_risk_year or YEAR_COLUMN in self._features) and years.size > 1:
            columns.append(YEAR_COLUMN)
        codes: dict[str, Mapping[str, float]] = {}
        defaults: dict[str, float] = {}
        medians: dict[str, float] = {}
        for col in columns:
            if col in CATEGORICAL_FEATURES:
                freq, c0 = category_frequencies(category_labels(dataset, col), counts, volumes)
                codes[col], defaults[col] = MappingProxyType(freq), c0
            elif col != YEAR_COLUMN:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                medians[col] = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        return {"columns": tuple(columns), "category_codes": MappingProxyType(codes), "category_defaults": MappingProxyType(defaults), "medians": MappingProxyType(medians)}

    def _encode(self, dataset: PolicyDataset, schema: Mapping[str, Any], *, fitting: bool) -> np.ndarray:
        """Construit la matrice des variables selon le schéma appris."""
        out = np.empty((dataset.size(), len(schema["columns"])), dtype=np.float32)
        for j, col in enumerate(schema["columns"]):
            if col == YEAR_COLUMN:
                out[:, j] = self._effective_risk_years(dataset, fitting=fitting)
            elif col in schema["category_codes"]:
                code, default = schema["category_codes"][col], schema["category_defaults"][col]
                out[:, j] = [code.get(lvl, default) for lvl in category_labels(dataset, col).tolist()]
            else:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                out[:, j] = np.where(np.isfinite(arr), arr, schema["medians"][col])
        return out

    def partial_dependence(self, dataset: PolicyDataset, feature: str, grid: Optional[Sequence[Any]] = None, *, max_rows: int = 20000, random_state: int = 0) -> pd.DataFrame:
        """Calcule la dépendance partielle de la fréquence annuelle à une variable.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée.
            grid: Valeurs (ou modalités) à évaluer ; toutes les valeurs observées par défaut.
            max_rows: Nombre maximal de polices tirées pour la moyenne.
            random_state: Graine du tirage des polices.

        Returns:
            Tableau value, annual_frequency.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si la variable n'est pas utilisée par le modèle.
        """
        be = self._require_fitted()
        if feature not in be["columns"]:
            raise KeyError(f"unknown feature {feature!r}; available: {list(be['columns'])}")
        j = be["columns"].index(feature)
        x = self._encode(dataset, be, fitting=False)
        if x.shape[0] > max_rows:
            x = x[np.random.default_rng(random_state).choice(x.shape[0], size=max_rows, replace=False)]
        code = be["category_codes"].get(feature)
        if grid is None:
            grid = sorted(code) if code is not None else np.unique(x[:, j]).tolist()
        rows = []
        for value in grid:
            xg = x.copy()
            xg[:, j] = code.get(str(value), be["category_defaults"][feature]) if code is not None else float(value)
            rows.append({"value": value, "annual_frequency": float(self._unit_frequency(xg).mean())})
        return pd.DataFrame(rows)
