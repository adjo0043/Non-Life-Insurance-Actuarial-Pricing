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
    """Évalue rapidement la déviance de Poisson moyenne à cible `y` fixée."""

    __slots__ = ("n", "pos", "yp", "sum_y", "y_log_y", "inv_n")

    def __init__(self, y: np.ndarray) -> None:
        """Précalcule les termes fixes liés à `y` pour évaluer la déviance."""
        y_arr = np.asarray(y, dtype=np.float64)
        self.n = int(y_arr.size)
        self.pos = np.flatnonzero(y_arr > 0.0)
        self.yp = np.ascontiguousarray(y_arr[self.pos], dtype=np.float64)
        self.sum_y = float(np.sum(y_arr))
        self.y_log_y = float(np.dot(self.yp, np.log(self.yp))) if self.pos.size > 0 else 0.0
        self.inv_n = 2.0 / float(max(self.n, 1))

    def from_mu(self, mu: np.ndarray) -> float:
        """Calcule la déviance de Poisson moyenne à partir des prédictions `mu`.

        Args:
            mu: Nombres de sinistres prédits.

        Returns:
            Déviance de Poisson moyenne, ou `nan` si l'échantillon est vide.
        """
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
        """Calcule la déviance moyenne depuis `score` et `volumes` en réutilisant `buf`.

        Args:
            score: Logarithme des fréquences unitaires prédites.
            volumes: Volumes d'exposition ou de base par police.
            buf: Tableau de travail optionnel réutilisé en place.

        Returns:
            Déviance de Poisson moyenne, ou `nan` si l'échantillon est vide.
        """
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
        """Calcule la déviance moyenne depuis le prédicteur linéaire `eta`.

        Args:
            eta: Prédicteur linéaire total en échelle logarithmique.
            buf: Tableau de travail optionnel réutilisé en place.

        Returns:
            Déviance de Poisson moyenne, ou `nan` si l'échantillon est vide.
        """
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
    """Calcule la déviance de Poisson moyenne entre `y` et `mu`.

    Args:
        y: Nombres de sinistres observés.
        mu: Nombres de sinistres attendus.

    Returns:
        Déviance de Poisson moyenne sur les observations.
    """
    mu_safe = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
    term = np.zeros_like(mu_safe, dtype=np.float64)
    pos = y > 0.0
    if bool(np.any(pos)):
        yp = y[pos]
        term[pos] = yp * np.log(yp / mu_safe[pos])
    return float(2.0 * np.mean(term - (y - mu_safe)))

def category_labels(dataset: PolicyDataset, col: str) -> np.ndarray:
    """Convertit une colonne catégorielle en modalités textuelles.

    Args:
        dataset: Jeu de données de polices.
        col: Nom de la colonne à convertir.

    Returns:
        Tableau NumPy de libellés de modalités (`"Missing"` pour les valeurs manquantes).
    """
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
    """Convertit une modalité en libellé textuel (`1.0` en `"1"`, `NaN` en `"Missing"`).

    Args:
        value: Valeur brute de la modalité.

    Returns:
        Libellé textuel normalisé de la modalité.
    """
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        v = float(value)
        if math.isnan(v):
            return _MISSING_LEVEL
        if v.is_integer():
            return str(int(v))
    return str(value)

def ids_digest(dataset: PolicyDataset) -> str:
    """Calcule une empreinte SHA-1 de la suite ordonnée des identifiants de polices.

    Args:
        dataset: Jeu de données de polices.

    Returns:
        Empreinte hexadécimale des identifiants de polices.
    """
    ids = np.ascontiguousarray(dataset.column_array("id"), dtype=np.int64)
    return hashlib.sha1(ids.tobytes()).hexdigest()

class TreeFeatureMixin:
    """Mixin fournissant le calcul de volume et la dépendance partielle aux modèles d'arbres."""

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Noms des colonnes vues par les arbres, dans l'ordre de la matrice."""
        return tuple(self._require_fitted()["columns"])

    def _volume(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le volume de chaque police (exposition multipliée par le modèle de base)."""
        return np.exp(np.asarray(self._total_log_offset(dataset), dtype=np.float64))

    def partial_dependence(self, dataset: PolicyDataset, feature: str, grid: Optional[Sequence[Any]] = None, *, max_rows: int = 20000, random_state: int = 0) -> pd.DataFrame:
        """Calcule la dépendance partielle de la fréquence annuelle à une variable.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée.
            grid: Valeurs ou modalités à évaluer ; toutes les valeurs observées par défaut (hors
                sentinelle de valeur manquante structurelle, désignée par `NaN`).
            max_rows: Nombre maximal de polices tirées pour la moyenne.
            random_state: Graine du tirage des polices.

        Returns:
            Tableau contenant les colonnes `value` et `annual_frequency`.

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
