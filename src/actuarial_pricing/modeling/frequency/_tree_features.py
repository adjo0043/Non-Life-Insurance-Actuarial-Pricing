"""Préparation des variables commune aux modèles de fréquence à base d'arbres."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Final, Optional

import numpy as np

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

    def _base_log_for_grid(
        self,
        sample_ds: PolicyDataset,
        feature: str,
        value: Any,
        *,
        cached_base_log: Optional[np.ndarray],
        geo_rep: Optional[dict[str, tuple[tuple[int, ...], tuple[float, ...]]]],
    ) -> np.ndarray:
        """Évalue l'offset logarithmique du modèle de base pour une valeur de grille de `feature`."""
        if cached_base_log is not None:
            return cached_base_log
        if feature == YEAR_COLUMN:
            ds_v = sample_ds.with_risk_year(int(value))
            return np.asarray(self._base_log_offset(ds_v), dtype=np.float64)
        if feature in ("geo_region", "geo_province") and geo_rep is not None:
            entry = geo_rep.get(level_label(value))
            if entry is None:
                return np.asarray(self._base_log_offset(sample_ds), dtype=np.float64)
            pcs_g, w_g = entry
            n = sample_ds.size()
            if len(pcs_g) == 1:
                ds_v = sample_ds._with_col_overrides({"geo_postcode_2digits": np.full(n, pcs_g[0], dtype=np.int64)})
                return np.asarray(self._base_log_offset(ds_v), dtype=np.float64)
            acc = np.zeros(n, dtype=np.float64)
            for pc, w in zip(pcs_g, w_g):
                ds_v = sample_ds._with_col_overrides({"geo_postcode_2digits": np.full(n, pc, dtype=np.int64)})
                acc += w * np.exp(np.asarray(self._base_log_offset(ds_v), dtype=np.float64))
            return np.log(np.maximum(acc, 1e-300))
        raw_arr = sample_ds.column_array(feature)
        if raw_arr.dtype.kind in ("U", "S", "O"):
            fill_arr = np.full(sample_ds.size(), level_label(value), dtype=object)
        elif feature == "driv_y_add_flg":
            lbl = level_label(value)
            v_num = np.nan if lbl == _MISSING_LEVEL else float(lbl)
            fill_arr = np.full(sample_ds.size(), v_num, dtype=np.float64)
        else:
            try:
                v_float = float(value)
            except (TypeError, ValueError):
                return np.asarray(self._base_log_offset(sample_ds), dtype=np.float64)
            fill_arr = np.full(sample_ds.size(), v_float, dtype=np.float64)
        ds_v = sample_ds._with_col_overrides({feature: fill_arr})
        return np.asarray(self._base_log_offset(ds_v), dtype=np.float64)

    def _prepare_pdp_base(
        self,
        sample_ds: PolicyDataset,
        feature: str,
    ) -> tuple[bool, Optional[np.ndarray], Optional[dict[str, tuple[tuple[int, ...], tuple[float, ...]]]]]:
        """Prépare le calcul de l'offset du modèle de base pour la dépendance partielle."""
        if self._base_model is None:
            return False, None, None
        base_feats = set(self._base_model.features)
        if feature in ("geo_region", "geo_province") and "geo_postcode_2digits" in base_feats:
            from actuarial_pricing.modeling.frequency.glm import _province, _region

            fn = _region if feature == "geo_region" else _province
            pcs_all = np.asarray(sample_ds.column_array("geo_postcode_2digits"), dtype=np.int64)
            expo_all = np.asarray(sample_ds.column_array("admi_risk_exposure"), dtype=np.float64)
            uniq_pcs, inv = np.unique(pcs_all, return_inverse=True)
            expo_by_pc = np.bincount(inv, weights=expo_all, minlength=uniq_pcs.size)
            grouped: dict[str, list[tuple[int, float]]] = {}
            for pc, lbl, w in zip(uniq_pcs.tolist(), fn(uniq_pcs).tolist(), expo_by_pc.tolist()):
                grouped.setdefault(str(lbl), []).append((int(pc), float(w)))
            geo_rep: dict[str, tuple[tuple[int, ...], tuple[float, ...]]] = {}
            for lbl, items in grouped.items():
                total_w = sum(w for _, w in items)
                if total_w > 0.0:
                    geo_rep[lbl] = (tuple(pc for pc, _ in items), tuple(w / total_w for _, w in items))
                else:
                    geo_rep[lbl] = (tuple(pc for pc, _ in items), tuple(1.0 / len(items) for _ in items))
            return True, None, geo_rep
        affects_base = (feature in base_feats) or (feature == YEAR_COLUMN and self._base_model.include_risk_year)
        if affects_base:
            return True, None, None
        return True, np.asarray(self._base_log_offset(sample_ds), dtype=np.float64), None
