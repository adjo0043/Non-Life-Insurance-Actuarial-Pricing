"""Validation croisée hors échantillon, métriques de concentration et stabilité temporelle.

Ce module fournit le calcul des courbes de concentration et de Lorenz (ICC, ILC, ABC, Gini),
la courbe de Lorenz ordonnée pour comparer deux tarifs, ainsi que la validation croisée
(K-fold stratifié ou temporel) et l'analyse de stabilité par année de souscription.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError
from actuarial_pricing.preprocessing.transformers import FeatureTransformer

from .base import ActuarialModel, FrequencyModel, SeverityModel

__all__ = [
    "CrossValidationReport",
    "LiftMetricsResult",
    "OrderedLorenzResult",
    "compute_lift_metrics",
    "compute_ordered_lorenz_curve",
    "cross_validate_model",
    "evaluate_temporal_stability",
]

_VALID_CV_STRATEGIES: frozenset[str] = frozenset({"stratified_kfold", "forward_temporal"})


def _is_int(x: object) -> bool:
    """Renvoie True si x est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_real(x: object) -> bool:
    """Renvoie True si x est un nombre réel fini (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_readonly_1d_float_array(arr: object, min_len: int = 2) -> bool:
    """Renvoie True si arr est un tableau 1D float64 fini et en lecture seule."""
    return (
        isinstance(arr, np.ndarray)
        and arr.ndim == 1
        and len(arr) >= min_len
        and arr.dtype == np.float64
        and not arr.flags.writeable
        and bool(np.all(np.isfinite(arr)))
    )


def _poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcule la déviance de Poisson moyenne ``(2/n) * sum(y * log(y/mu) - (y - mu))``."""
    mu = np.maximum(y_pred, 1e-12)
    pos = y_true > 0.0
    term = np.zeros_like(mu)
    term[pos] = y_true[pos] * np.log(y_true[pos] / mu[pos])
    dev = 2.0 * (term - (y_true - mu))
    return max(0.0, float(np.mean(dev)))


def _gamma_deviance(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Calcule la déviance Gamma moyenne pondérée ``(2 / sum(w)) * sum(w * ((y - mu)/mu - log(y/mu)))``."""
    mu = np.maximum(y_pred, 1e-12)
    y = np.maximum(y_true, 1e-12)
    dev = 2.0 * ((y - mu) / mu - np.log(y / mu))
    w_sum = max(float(np.sum(weights)), 1e-12)
    return max(0.0, float(np.sum(weights * dev)) / w_sum)


@dataclass(frozen=True, slots=True)
class LiftMetricsResult:
    """Résultats des courbes de concentration et de Lorenz d'un modèle tarifaire.

    Args:
        alpha_grid: Grille d'exposition cumulée dans [0, 1] (de 0.0 à 1.0).
        concentration_curve: Courbe de concentration empirique dans [0, 1].
        lorenz_curve: Courbe de Lorenz empirique dans [0, 1].
        icc: Aire sous la courbe de concentration (Integrated Concentration Curve).
        ilc: Aire sous la courbe de Lorenz (Integrated Lorenz Curve).
        abc: Aire entre les deux courbes ``abc = icc - ilc >= 0`` (Area Between the Curves).
        gini: Indice de Gini associé dans [-1, 1].
    """

    alpha_grid: np.ndarray
    concentration_curve: np.ndarray
    lorenz_curve: np.ndarray
    icc: float
    ilc: float
    abc: float
    gini: float

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des courbes et des aires calculées."""
        if not (
            _is_readonly_1d_float_array(self.alpha_grid, 2)
            and _is_readonly_1d_float_array(self.concentration_curve, 2)
            and _is_readonly_1d_float_array(self.lorenz_curve, 2)
        ):
            return False
        n = len(self.alpha_grid)
        if len(self.concentration_curve) != n or len(self.lorenz_curve) != n:
            return False
        if not (
            math.isclose(float(self.alpha_grid[0]), 0.0, abs_tol=1e-9)
            and math.isclose(float(self.alpha_grid[-1]), 1.0, abs_tol=1e-9)
        ):
            return False
        if not (
            _is_finite_real(self.icc)
            and 0.0 <= float(self.icc) <= 1.0
            and _is_finite_real(self.ilc)
            and 0.0 <= float(self.ilc) <= 1.0
            and _is_finite_real(self.abc)
            and float(self.abc) >= -1e-12
            and _is_finite_real(self.gini)
            and -1.0 <= float(self.gini) <= 1.0
        ):
            return False
        if not math.isclose(float(self.abc), float(self.icc) - float(self.ilc), rel_tol=1e-6, abs_tol=1e-6):
            return False
        return True


@dataclass(frozen=True, slots=True)
class OrderedLorenzResult:
    """Résultat de la courbe de Lorenz ordonnée pour comparer un tarif existant et un nouveau tarif.

    Args:
        relativities: Relativités triées par ordre croissant ``pred_new / pred_old``.
        cum_premium_share: Part cumulée de la prime de référence dans [0, 1].
        cum_loss_share: Part cumulée de la charge de sinistres observée dans [0, 1].
        gini: Indice de Gini de la courbe de Lorenz ordonnée dans [-1, 1].
        area_under_curve: Aire sous la courbe de Lorenz ordonnée dans [0, 1].
    """

    relativities: np.ndarray
    cum_premium_share: np.ndarray
    cum_loss_share: np.ndarray
    gini: float
    area_under_curve: float

    def _rep_ok(self) -> bool:
        """Vérifie la validité des tableaux et indicateurs de la courbe de Lorenz ordonnée."""
        if not (
            _is_readonly_1d_float_array(self.relativities, 1)
            and _is_readonly_1d_float_array(self.cum_premium_share, 2)
            and _is_readonly_1d_float_array(self.cum_loss_share, 2)
        ):
            return False
        if len(self.cum_premium_share) != len(self.cum_loss_share):
            return False
        if len(self.cum_premium_share) != len(self.relativities) + 1:
            return False
        if not (
            _is_finite_real(self.gini)
            and -1.0 <= float(self.gini) <= 1.0
            and _is_finite_real(self.area_under_curve)
            and 0.0 <= float(self.area_under_curve) <= 1.0
        ):
            return False
        return True


@dataclass(frozen=True)
class CrossValidationReport:
    """Rapport de validation croisée d'un modèle actuariel.

    Args:
        fold_scores: Scores de déviance hors échantillon sur chaque pli.
        mean_score: Moyenne arithmétique des scores de déviance.
        std_score: Écart-type des scores sur l'ensemble des plis (>= 0).
        fold_icc: Scores ICC par pli.
        fold_abc: Scores ABC par pli.
        mean_icc: Moyenne des scores ICC.
        mean_abc: Moyenne des scores ABC.
        strategy: Stratégie de découpage utilisée (``"stratified_kfold"`` ou ``"forward_temporal"``).
    """

    fold_scores: tuple[float, ...]
    mean_score: float
    std_score: float
    fold_icc: tuple[float, ...] = ()
    fold_abc: tuple[float, ...] = ()
    mean_icc: float = 0.0
    mean_abc: float = 0.0
    strategy: str = "stratified_kfold"

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des scores par pli et de leurs moyennes."""
        if not isinstance(self.fold_scores, tuple) or len(self.fold_scores) == 0:
            return False
        if not all(_is_finite_real(score) for score in self.fold_scores):
            return False
        if not _is_finite_real(self.mean_score):
            return False
        if not (_is_finite_real(self.std_score) and float(self.std_score) >= 0.0):
            return False
        expected_mean = math.fsum(float(s) for s in self.fold_scores) / len(self.fold_scores)
        if not math.isclose(float(self.mean_score), expected_mean, rel_tol=1e-5, abs_tol=1e-5):
            return False
        if len({float(s) for s in self.fold_scores}) == 1 and not math.isclose(
            float(self.std_score), 0.0, abs_tol=1e-12
        ):
            return False
        if not (isinstance(self.fold_icc, tuple) and isinstance(self.fold_abc, tuple)):
            return False
        if self.fold_icc:
            if len(self.fold_icc) != len(self.fold_scores):
                return False
            if not all(_is_finite_real(v) and 0.0 <= float(v) <= 1.0 for v in self.fold_icc):
                return False
            exp_icc = math.fsum(float(v) for v in self.fold_icc) / len(self.fold_icc)
            if not (_is_finite_real(self.mean_icc) and math.isclose(float(self.mean_icc), exp_icc, rel_tol=1e-5, abs_tol=1e-5)):
                return False
        if self.fold_abc:
            if len(self.fold_abc) != len(self.fold_scores):
                return False
            if not all(_is_finite_real(v) and float(v) >= -1e-12 for v in self.fold_abc):
                return False
            exp_abc = math.fsum(float(v) for v in self.fold_abc) / len(self.fold_abc)
            if not (_is_finite_real(self.mean_abc) and math.isclose(float(self.mean_abc), exp_abc, rel_tol=1e-5, abs_tol=1e-5)):
                return False
        if self.strategy not in _VALID_CV_STRATEGIES:
            return False
        return True


def compute_lift_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    weights: Optional[Sequence[float] | np.ndarray] = None,
) -> LiftMetricsResult:
    """Calcule les courbes de concentration et de Lorenz ainsi que les indices ICC, ILC, ABC et Gini.

    Args:
        y_true: Valeurs observées (>= 0).
        y_pred: Valeurs prédites par le modèle (>= 0, de somme strictement positive).
        weights: Poids optionnels d'exposition ou de nombre de sinistres (> 0).

    Returns:
        Objet LiftMetricsResult contenant les courbes et les indicateurs résumés.

    Raises:
        TypeError: Si les entrées ne sont pas des séquences numériques.
        ValueError: Si les tableaux sont vides, de tailles différentes ou contiennent des valeurs invalides.
    """
    if isinstance(y_true, (str, bytes)) or isinstance(y_pred, (str, bytes)):
        raise TypeError("y_true and y_pred must be numeric arrays or sequences.")
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(y_pred, dtype=np.float64)
    if y_arr.ndim != 1 or p_arr.ndim != 1 or len(y_arr) == 0 or len(y_arr) != len(p_arr):
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length.")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(p_arr))):
        raise ValueError("y_true and y_pred must contain finite real values.")
    if np.any(y_arr < 0.0) or np.any(p_arr < 0.0) or float(np.sum(p_arr)) <= 0.0:
        raise ValueError("y_true must be >= 0 and y_pred must be >= 0 with positive sum.")

    if weights is None:
        w_arr = np.ones_like(y_arr, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or len(w_arr) != len(y_arr) or not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
            raise ValueError("weights must be a 1D array of strictly positive finite reals matching y_true.")

    order = np.argsort(p_arr, kind="mergesort")
    w_s = w_arr[order]
    y_s = y_arr[order]
    p_s = p_arr[order]

    w_total = float(np.sum(w_s))
    alpha_grid = np.concatenate([[0.0], np.cumsum(w_s) / w_total]).astype(np.float64)
    alpha_grid[0] = 0.0
    alpha_grid[-1] = 1.0

    wy_total = float(np.sum(w_s * y_s))
    if wy_total > 0.0:
        cc_asc = np.concatenate([[0.0], np.cumsum(w_s * y_s) / wy_total]).astype(np.float64)
        cc_asc[0] = 0.0
        cc_asc[-1] = 1.0
    else:
        cc_asc = alpha_grid.copy()

    wp_total = float(np.sum(w_s * p_s))
    lc_asc = np.concatenate([[0.0], np.cumsum(w_s * p_s) / wp_total]).astype(np.float64)
    lc_asc[0] = 0.0
    lc_asc[-1] = 1.0

    d_alpha = np.diff(alpha_grid)
    int_cc = float(np.clip(np.sum(0.5 * (cc_asc[:-1] + cc_asc[1:]) * d_alpha), 0.0, 1.0))
    int_lc = float(np.clip(np.sum(0.5 * (lc_asc[:-1] + lc_asc[1:]) * d_alpha), 0.0, 1.0))
    gini = float(np.clip(1.0 - 2.0 * int_cc, -1.0, 1.0))

    if int_cc >= int_lc:
        icc = int_cc
        ilc = int_lc
        cc_curve = cc_asc
        lc_curve = lc_asc
    else:
        # Orientation en gain cumulé lorsque le prédicteur est moins dispersé que le bruit empirique
        icc = 1.0 - int_cc
        ilc = 1.0 - int_lc
        cc_curve = np.clip(1.0 - cc_asc[::-1], 0.0, 1.0)
        lc_curve = np.clip(1.0 - lc_asc[::-1], 0.0, 1.0)
        alpha_grid = np.clip(1.0 - alpha_grid[::-1], 0.0, 1.0)
        alpha_grid[0] = 0.0
        alpha_grid[-1] = 1.0
        cc_curve[0] = 0.0
        cc_curve[-1] = 1.0
        lc_curve[0] = 0.0
        lc_curve[-1] = 1.0

    abc = max(0.0, float(icc - ilc))
    icc = float(ilc + abc)

    alpha_grid.setflags(write=False)
    cc_curve.setflags(write=False)
    lc_curve.setflags(write=False)

    res = LiftMetricsResult(
        alpha_grid=alpha_grid,
        concentration_curve=cc_curve,
        lorenz_curve=lc_curve,
        icc=icc,
        ilc=ilc,
        abc=abc,
        gini=gini,
    )
    assert res._rep_ok(), "LiftMetricsResult violated representation invariant."
    return res


def compute_ordered_lorenz_curve(
    y_true: Sequence[float] | np.ndarray,
    pred_old: Sequence[float] | np.ndarray,
    pred_new: Sequence[float] | np.ndarray,
    weights: Optional[Sequence[float] | np.ndarray] = None,
) -> OrderedLorenzResult:
    """Calcule la courbe de Lorenz ordonnée selon la relativité ``pred_new / pred_old``.

    Args:
        y_true: Sinistralité observée (>= 0).
        pred_old: Prédictions du tarif de référence (> 0).
        pred_new: Prédictions du tarif candidat (> 0).
        weights: Poids optionnels (> 0).

    Returns:
        Objet OrderedLorenzResult contenant les parts cumulées et l'indice de Gini.
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    old_arr = np.asarray(pred_old, dtype=np.float64)
    new_arr = np.asarray(pred_new, dtype=np.float64)
    if (
        y_arr.ndim != 1
        or old_arr.ndim != 1
        or new_arr.ndim != 1
        or len(y_arr) == 0
        or len(y_arr) != len(old_arr)
        or len(y_arr) != len(new_arr)
    ):
        raise ValueError("y_true, pred_old, and pred_new must be non-empty 1D arrays of equal length.")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(old_arr)) and np.all(np.isfinite(new_arr))):
        raise ValueError("y_true, pred_old, and pred_new must contain finite real values.")
    if np.any(y_arr < 0.0) or np.any(old_arr <= 0.0) or np.any(new_arr <= 0.0):
        raise ValueError("y_true must be >= 0 and pred_old, pred_new must be strictly positive.")

    if weights is None:
        w_arr = np.ones_like(y_arr, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or len(w_arr) != len(y_arr) or not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
            raise ValueError("weights must be a 1D array of strictly positive finite reals.")

    rel = new_arr / old_arr
    order = np.argsort(rel, kind="mergesort")
    rel_s = rel[order].astype(np.float64, copy=True)
    w_s = w_arr[order]
    old_s = old_arr[order]
    y_s = y_arr[order]

    prem_tot = float(np.sum(w_s * old_s))
    cum_prem = np.concatenate([[0.0], np.cumsum(w_s * old_s) / prem_tot]).astype(np.float64)
    cum_prem[0] = 0.0
    cum_prem[-1] = 1.0

    loss_tot = float(np.sum(w_s * y_s))
    if loss_tot > 0.0:
        cum_loss = np.concatenate([[0.0], np.cumsum(w_s * y_s) / loss_tot]).astype(np.float64)
        cum_loss[0] = 0.0
        cum_loss[-1] = 1.0
    else:
        cum_loss = cum_prem.copy()

    d_prem = np.diff(cum_prem)
    auc = float(np.clip(np.sum(0.5 * (cum_loss[:-1] + cum_loss[1:]) * d_prem), 0.0, 1.0))
    gini = float(np.clip(1.0 - 2.0 * auc, -1.0, 1.0))

    rel_s.setflags(write=False)
    cum_prem.setflags(write=False)
    cum_loss.setflags(write=False)

    res = OrderedLorenzResult(
        relativities=rel_s,
        cum_premium_share=cum_prem,
        cum_loss_share=cum_loss,
        gini=gini,
        area_under_curve=auc,
    )
    assert res._rep_ok(), "OrderedLorenzResult violated representation invariant."
    return res


def _build_stratified_folds(
    dataset: PolicyDataset,
    n_splits: int,
    random_state: Optional[int],
) -> list[tuple[list[int], list[int]]]:
    """Découpe les indices du jeu de données en ``n_splits`` plis stratifiés par sinistre et par année."""
    n = dataset.size()
    counts = dataset.column_array("claim_number")
    years = dataset.column_array("admi_risk_year").astype(np.int64)
    pos_mask = counts > 0.0

    rng = np.random.default_rng(random_state if random_state is not None else 42)

    # Trie d'abord les polices sinistrées par année, puis les polices sans sinistre par année
    ordered_indices: list[int] = []
    for has_claim in (True, False):
        for yr in sorted(set(years.tolist())):
            stratum = np.flatnonzero((pos_mask == has_claim) & (years == yr)).tolist()
            if stratum:
                rng.shuffle(stratum)
                ordered_indices.extend(stratum)

    fold_bins: list[list[int]] = [[] for _ in range(n_splits)]
    for pos_i, rec_idx in enumerate(ordered_indices):
        fold_bins[pos_i % n_splits].append(int(rec_idx))

    folds: list[tuple[list[int], list[int]]] = []
    for k in range(n_splits):
        val_idx = sorted(fold_bins[k])
        val_set = set(val_idx)
        train_idx = [i for i in range(n) if i not in val_set]
        folds.append((train_idx, val_idx))
    return folds


def _build_forward_temporal_folds(
    dataset: PolicyDataset,
    n_splits: int,
) -> list[tuple[list[int], list[int]]]:
    """Construit des plis temporels à fenêtre croissante selon ``admi_risk_year``
    (ex. 2021 -> 2022, 2021..2022 -> 2023, 2021..2023 -> 2024).
    """
    years = dataset.column_array("admi_risk_year").astype(np.int64)
    unique_years = sorted(set(years.tolist()))
    if len(unique_years) >= 2:
        folds: list[tuple[list[int], list[int]]] = []
        for idx_y in range(len(unique_years) - 1):
            cutoff_yr = unique_years[idx_y]
            next_yr = unique_years[idx_y + 1]
            train_idx = np.flatnonzero(years <= cutoff_yr).tolist()
            val_idx = np.flatnonzero(years == next_yr).tolist()
            if train_idx and val_idx:
                folds.append((train_idx, val_idx))
        if folds:
            return folds

    # Repli par blocs séquentiels si le jeu ne contient qu'une seule année
    n = dataset.size()
    block_size = max(1, n // (n_splits + 1))
    folds = []
    for k in range(1, n_splits + 1):
        split_pt = min(k * block_size, n - 1)
        end_pt = n if k == n_splits else min((k + 1) * block_size, n)
        if split_pt >= 1 and end_pt > split_pt:
            folds.append((list(range(0, split_pt)), list(range(split_pt, end_pt))))
    return folds


def cross_validate_model(
    model: ActuarialModel,
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    strategy: str = "stratified_kfold",
    *,
    n_folds: Optional[int] = None,
    random_state: Optional[int] = 42,
) -> CrossValidationReport:
    """Évalue un modèle par validation croisée K-fold stratifiée ou temporelle.

    Les transformateurs passés dans ``transformers`` sont ajustés uniquement à l'intérieur
    de chaque pli d'entraînement avant de transformer le pli d'entraînement et le pli de
    validation, afin d'éviter toute fuite de données.

    Args:
        model: Modèle actuariel à évaluer.
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et ``dataset.size()``).
        transformers: Séquence de transformateurs à ajuster dans chaque pli.
        strategy: ``"stratified_kfold"`` ou ``"forward_temporal"``.
        n_folds: Alias optionnel pour ``n_splits``.
        random_state: Graine aléatoire (>= 0 ou None).

    Returns:
        Objet CrossValidationReport contenant les déviances et aires de concentration par pli.

    Raises:
        TypeError: Si un argument n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si ``n_splits``, ``random_state`` ou ``strategy`` est invalide.
    """
    if not isinstance(model, ActuarialModel):
        raise TypeError(f"model must be an ActuarialModel, got {type(model).__name__}")
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot cross-validate a model on an empty PolicyDataset.")

    splits = n_folds if n_folds is not None else n_splits
    if not _is_int(splits):
        raise TypeError(f"n_splits must be an int, got {type(splits).__name__}")
    if splits < 2 or splits > dataset.size():
        raise ValueError(f"n_splits must be in [2, {dataset.size()}], got {splits}.")
    if random_state is not None:
        if not _is_int(random_state):
            raise TypeError(f"random_state must be an int or None, got {type(random_state).__name__}")
        if random_state < 0:
            raise ValueError(f"random_state must be >= 0, got {random_state}.")
    if not isinstance(strategy, str) or strategy not in _VALID_CV_STRATEGIES:
        raise ValueError(f"strategy must be one of {sorted(_VALID_CV_STRATEGIES)}, got {strategy!r}.")
    if isinstance(transformers, (str, bytes)) or not isinstance(transformers, Sequence):
        raise TypeError("transformers must be a Sequence of FeatureTransformer instances.")
    for t in transformers:
        if not isinstance(t, FeatureTransformer):
            raise TypeError(f"Every transformer must be a FeatureTransformer, got {type(t).__name__}.")

    if strategy == "stratified_kfold":
        folds = _build_stratified_folds(dataset, splits, random_state)
    else:
        folds = _build_forward_temporal_folds(dataset, splits)

    all_counts = dataset.column_array("claim_number")
    all_pos_idx = np.flatnonzero(all_counts > 0.0).tolist()

    fold_scores: list[float] = []
    fold_iccs: list[float] = []
    fold_abcs: list[float] = []

    for train_idx, val_idx in folds:
        # S'assure que chaque pli d'entraînement contient au moins un sinistre sur les très petits jeux
        if all_pos_idx and not any(all_counts[i] > 0.0 for i in train_idx):
            train_idx = sorted({*train_idx, int(all_pos_idx[0])})
        train_fold = dataset.subset_by_indices(train_idx)
        val_fold = dataset.subset_by_indices(val_idx)

        # Ajustement des transformateurs uniquement sur le pli d'entraînement
        for transformer in transformers:
            fitted_transformer = transformer.fit(train_fold)
            train_fold = fitted_transformer.transform_dataset(train_fold)
            val_fold = fitted_transformer.transform_dataset(val_fold)

        fitted_model = model.fit(train_fold)

        if isinstance(fitted_model, SeverityModel):
            val_pos = val_fold.filter_positive_claims()
            eval_ds = val_pos if val_pos.size() > 0 else train_fold.filter_positive_claims()
            preds = fitted_model.predict(eval_ds)
            y_obs = fitted_model._observed_average_severity(eval_ds)
            w_obs = fitted_model._severity_weights(eval_ds)
            dev_score = _gamma_deviance(y_obs, preds, w_obs)
            lift = compute_lift_metrics(y_obs, preds, weights=w_obs)
        else:
            assert isinstance(fitted_model, FrequencyModel)
            preds = fitted_model.predict(val_fold)
            y_obs = fitted_model._claim_counts(val_fold)
            w_obs = fitted_model._exposure(val_fold)
            dev_score = _poisson_deviance(y_obs, preds)
            lift = compute_lift_metrics(y_obs / w_obs, preds / w_obs, weights=w_obs)

        fold_scores.append(float(dev_score))
        fold_iccs.append(float(lift.icc))
        fold_abcs.append(float(lift.abc))

    scores_tuple = tuple(fold_scores)
    icc_tuple = tuple(fold_iccs)
    abc_tuple = tuple(fold_abcs)
    mean_s = math.fsum(scores_tuple) / len(scores_tuple)
    std_s = 0.0 if len(set(scores_tuple)) == 1 else float(np.std(scores_tuple, ddof=0))
    mean_i = math.fsum(icc_tuple) / len(icc_tuple)
    mean_a = math.fsum(abc_tuple) / len(abc_tuple)

    report = CrossValidationReport(
        fold_scores=scores_tuple,
        mean_score=float(mean_s),
        std_score=float(std_s),
        fold_icc=icc_tuple,
        fold_abc=abc_tuple,
        mean_icc=float(mean_i),
        mean_abc=float(mean_a),
        strategy=strategy,
    )
    assert report._rep_ok(), "CrossValidationReport violated representation invariant."
    return report


def evaluate_temporal_stability(
    model: ActuarialModel,
    dataset: PolicyDataset,
    *,
    train_years: Optional[Iterable[int]] = None,
    test_years: Optional[Iterable[int]] = None,
    transformers: Sequence[FeatureTransformer] = (),
) -> Mapping[int, float]:
    """Évalue la stabilité temporelle des prédictions et relativités d'un modèle par année de souscription.

    Args:
        model: Modèle actuariel à évaluer.
        dataset: Jeu de données non vide.
        train_years: Années utilisées pour ajuster le modèle de référence (toutes si None).
        test_years: Années sur lesquelles évaluer la dérive (toutes les années présentes si None).
        transformers: Séquence de transformateurs à ajuster sur l'échantillon de référence.

    Returns:
        Dictionnaire en lecture seule associant chaque année évaluée à son score de dérive / déviance.

    Raises:
        TypeError: Si ``model`` ou ``dataset`` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si ``train_years`` ou ``test_years`` est vide ou contient des années absentes.
    """
    if not isinstance(model, ActuarialModel):
        raise TypeError(f"model must be an ActuarialModel, got {type(model).__name__}")
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot evaluate temporal stability on an empty PolicyDataset.")

    parsed_train: Optional[list[int]] = None
    parsed_test: Optional[list[int]] = None
    for label, years in (("train_years", train_years), ("test_years", test_years)):
        if years is not None:
            year_list = list(years)
            if not year_list:
                raise ValueError(f"{label} must not be empty when provided.")
            if not all(_is_int(y) and 1900 <= y <= 2100 for y in year_list):
                raise ValueError(f"{label} must contain valid underwriting years in [1900, 2100].")
            if label == "train_years":
                parsed_train = year_list
            else:
                parsed_test = year_list

    years_arr = dataset.column_array("admi_risk_year").astype(np.int64)
    available_years = sorted(set(years_arr.tolist()))

    # Ajuste le modèle de référence sur train_years (ou sur l'ensemble du jeu si non spécifié)
    if parsed_train is not None:
        train_idx = np.flatnonzero(np.isin(years_arr, parsed_train)).tolist()
        if not train_idx:
            raise ValueError(f"No records found in dataset for train_years={parsed_train}.")
        ref_train_ds = dataset.subset_by_indices(train_idx)
    else:
        ref_train_ds = dataset

    fitted_transformers: list[FeatureTransformer] = []
    for t in transformers:
        ft = t.fit(ref_train_ds)
        ref_train_ds = ft.transform_dataset(ref_train_ds)
        fitted_transformers.append(ft)

    ref_model = model.fit(ref_train_ds)
    eval_years = parsed_test if parsed_test is not None else available_years

    results: dict[int, float] = {}

    for yr in eval_years:
        yr_idx = np.flatnonzero(years_arr == yr).tolist()
        if not yr_idx:
            raise ValueError(f"No records found in dataset for underwriting year {yr}.")
        yr_ds = dataset.subset_by_indices(yr_idx)
        for ft in fitted_transformers:
            yr_ds = ft.transform_dataset(yr_ds)

        if isinstance(ref_model, SeverityModel):
            yr_pos = yr_ds.filter_positive_claims()
            if yr_pos.size() == 0:
                results[int(yr)] = 0.0
                continue
            ref_preds = ref_model.predict(yr_pos)
            y_obs = ref_model._observed_average_severity(yr_pos)
            w_obs = ref_model._severity_weights(yr_pos)
            dev = _gamma_deviance(y_obs, ref_preds, w_obs)
            # Réajuste sur l'année considérée pour mesurer la dérive des relativités
            if float(np.sum(ref_model._claim_amounts(yr_pos))) > 0.0:
                yr_model = model.fit(yr_pos)
                yr_preds = yr_model.predict(yr_pos)
                rel_drift = float(np.mean(np.abs(np.log(np.maximum(yr_preds, 1e-12) / np.maximum(ref_preds, 1e-12)))))
                results[int(yr)] = float(0.5 * dev + 0.5 * rel_drift)
            else:
                results[int(yr)] = float(dev)
        else:
            assert isinstance(ref_model, FrequencyModel)
            ref_preds = ref_model.predict(yr_ds)
            y_obs = ref_model._claim_counts(yr_ds)
            dev = _poisson_deviance(y_obs, ref_preds)
            if float(np.sum(yr_ds.column_array("claim_number"))) > 0.0:
                yr_model = model.fit(yr_ds)
                yr_preds = yr_model.predict(yr_ds)
                rel_drift = float(np.mean(np.abs(np.log(np.maximum(yr_preds, 1e-12) / np.maximum(ref_preds, 1e-12)))))
                results[int(yr)] = float(0.5 * dev + 0.5 * rel_drift)
            else:
                results[int(yr)] = float(dev)

    return MappingProxyType(results)
