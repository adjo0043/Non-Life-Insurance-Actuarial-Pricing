"""Préparation des variables commune aux modèles de fréquence à base d'arbres."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Final, Optional

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset

YEAR_COLUMN: Final[str] = "admi_risk_year"
_MISSING_LEVEL: Final[str] = "Missing"
# Valeur manquante structurelle : l'âge du conducteur secondaire n'existe pas sans conducteur secondaire
# (driv_y_add_flg = 0). Une sentinelle hors du domaine laisse l'arbre isoler ces polices en une coupure,
# au lieu de les confondre avec les conducteurs de l'âge médian.
STRUCTURAL_MISSING: Final[frozenset[str]] = frozenset({"driv_y_age"})
MISSING_SENTINEL: Final[float] = 999.0


class _PoissonDevianceScorer:
    """Évalue rapidement la déviance de Poisson moyenne à cible ``y`` fixée."""

    __slots__ = ("n", "pos", "yp", "sum_y", "y_log_y", "inv_n")

    def __init__(self, y: np.ndarray) -> None:
        y_arr = np.asarray(y, dtype=np.float64)
        self.n = int(y_arr.size)
        self.pos = np.flatnonzero(y_arr > 0.0)
        self.yp = np.ascontiguousarray(y_arr[self.pos], dtype=np.float64)
        self.sum_y = float(np.sum(y_arr))
        self.y_log_y = float(np.dot(self.yp, np.log(self.yp))) if self.pos.size > 0 else 0.0
        self.inv_n = 2.0 / float(max(self.n, 1))

    def from_mu(self, mu: np.ndarray) -> float:
        """Calcule la déviance de Poisson moyenne à partir des prédictions ``mu``."""
        if self.n == 0:
            return float("nan")
        mu_safe = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
        log_part = (
            self.y_log_y - float(np.dot(self.yp, np.log(mu_safe[self.pos])))
            if self.pos.size > 0
            else 0.0
        )
        return float(self.inv_n * (log_part - self.sum_y + float(np.sum(mu_safe))))

    def from_log_rate(
        self,
        score: np.ndarray,
        volumes: np.ndarray,
        *,
        buf: Optional[np.ndarray] = None,
    ) -> float:
        """Calcule la déviance moyenne depuis ``score`` et ``volumes`` en réutilisant ``buf``."""
        if self.n == 0:
            return float("nan")
        work = np.empty_like(volumes, dtype=np.float64) if buf is None else buf
        np.clip(score, -30.0, 30.0, out=work)
        np.exp(work, out=work)
        np.multiply(work, volumes, out=work)
        np.maximum(work, 1e-12, out=work)
        log_part = (
            self.y_log_y - float(np.dot(self.yp, np.log(work[self.pos])))
            if self.pos.size > 0
            else 0.0
        )
        return float(self.inv_n * (log_part - self.sum_y + float(np.sum(work))))

    def from_eta(
        self,
        eta: np.ndarray,
        *,
        buf: Optional[np.ndarray] = None,
    ) -> float:
        """Calcule la déviance moyenne depuis le prédicteur linéaire ``eta``."""
        if self.n == 0:
            return float("nan")
        work = np.empty_like(eta, dtype=np.float64) if buf is None else buf
        np.clip(eta, -30.0, 30.0, out=work)
        np.exp(work, out=work)
        np.maximum(work, 1e-12, out=work)
        log_part = (
            self.y_log_y - float(np.dot(self.yp, np.log(work[self.pos])))
            if self.pos.size > 0
            else 0.0
        )
        return float(self.inv_n * (log_part - self.sum_y + float(np.sum(work))))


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


def level_label(value: Any) -> str:
    """Libellé d'une modalité passée en valeur (1.0 -> "1", NaN -> "Missing")."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        v = float(value)
        if math.isnan(v):
            return _MISSING_LEVEL
        if v.is_integer():
            return str(int(v))
    return str(value)


def ids_digest(dataset: PolicyDataset) -> str:
    """Renvoie une empreinte de la suite des identifiants de polices."""
    ids = np.ascontiguousarray(dataset.column_array("id"), dtype=np.int64)
    return hashlib.sha1(ids.tobytes()).hexdigest()


class TreeFeatureMixin:
    """Volume et dépendance partielle partagés par les modèles d'arbres de fréquence.

    La classe qui l'utilise doit fournir _require_fitted(), _encode(dataset, schema, fitting=...) et
    _unit_frequency(x) ; son schéma appris contient columns, category_codes (modalité -> valeur encodée)
    et category_defaults (valeur d'une modalité rare ou inconnue).
    """

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Colonnes vues par les arbres, dans l'ordre de la matrice."""
        return tuple(self._require_fitted()["columns"])

    def _volume(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le volume de chaque police : exposition fois prédiction du modèle de base."""
        return np.exp(np.asarray(self._total_log_offset(dataset), dtype=np.float64))

    def partial_dependence(self, dataset: PolicyDataset, feature: str, grid: Optional[Sequence[Any]] = None, *, max_rows: int = 20000, random_state: int = 0) -> pd.DataFrame:
        """Calcule la dépendance partielle de la fréquence annuelle à une variable.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée.
            grid: Valeurs (ou modalités) à évaluer ; toutes les valeurs observées par défaut (sans la
                sentinelle d'une valeur manquante structurelle ; NaN la désigne).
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
        structural = feature in STRUCTURAL_MISSING
        if grid is None:
            if code is not None:
                grid = sorted(code)
            else:
                observed = np.unique(x[:, j])
                grid = (observed[observed != MISSING_SENTINEL] if structural else observed).tolist()
        rows = []
        for value in grid:
            xg = x.copy()
            if code is not None:
                xg[:, j] = code.get(level_label(value), be["category_defaults"][feature])
            else:
                v = float(value)
                xg[:, j] = MISSING_SENTINEL if structural and not math.isfinite(v) else v
            rows.append({"value": value, "annual_frequency": float(self._unit_frequency(xg).mean())})
        return pd.DataFrame(rows)
