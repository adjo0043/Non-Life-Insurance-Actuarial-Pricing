"""Validation croisée hors échantillon et prédictions hors pli."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError
from actuarial_pricing.preprocessing.transformers import FeatureTransformer

from .base import ActuarialModel, FrequencyModel, SeverityModel

__all__ = [
    "CrossValidationReport",
    "PairedFoldComparison",
    "build_cv_report",
    "cross_validate_frequency_with_oof",
    "cross_validate_model",
    "fixed_1se_tolerance",
    "fold_deviance_totals",
    "oof_deviance_by_year",
    "oof_exposure_table",
    "out_of_fold_predictions",
    "out_of_time_validation",
    "paired_fold_comparison",
    "prepare_cv_folds",
]

_VALID_CV_STRATEGIES: frozenset[str] = frozenset({"stratified_kfold", "forward_temporal"})

def _is_int(x: object) -> bool:
    """Renvoie `True` si `x` est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)

def _is_finite_real(x: object) -> bool:
    """Renvoie `True` si `x` est un nombre réel fini hors booléen."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcule la déviance de Poisson moyenne `(2/n) * sum(y * log(y/mu) - (y - mu))`."""
    mu = np.maximum(y_pred, 1e-12)
    pos = y_true > 0.0
    term = np.zeros_like(mu)
    term[pos] = y_true[pos] * np.log(y_true[pos] / mu[pos])
    dev = 2.0 * (term - (y_true - mu))
    return max(0.0, float(np.mean(dev)))

def _gamma_deviance(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Calcule la déviance Gamma moyenne pondérée `(2 / sum(w)) * sum(w * ((y - mu)/mu - log(y/mu)))`."""
    mu = np.maximum(y_pred, 1e-12)
    y = np.maximum(y_true, 1e-12)
    dev = 2.0 * ((y - mu) / mu - np.log(y / mu))
    w_sum = max(float(np.sum(weights)), 1e-12)
    return max(0.0, float(np.sum(weights * dev)) / w_sum)

@dataclass(frozen=True)
class CrossValidationReport:
    """Rapport de validation croisée d'un modèle actuariel.

    Args:
        fold_scores: Scores de déviance hors échantillon sur chaque pli.
        mean_score: Moyenne (pondérée par taille de pli si disponible) des scores de déviance.
        std_score: Écart-type empirique des scores sur l'ensemble des plis (>= 0).
        strategy: Stratégie de découpage utilisée (`"stratified_kfold"` ou `"forward_temporal"`).
        fold_weights: Poids positifs associés à chaque pli (effectif ou poids de sinistres), ou `None`.
    """

    fold_scores: tuple[float, ...]
    mean_score: float
    std_score: float
    strategy: str = "stratified_kfold"
    fold_weights: Optional[tuple[float, ...]] = None

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des scores par pli et de leur moyenne."""
        if not isinstance(self.fold_scores, tuple) or len(self.fold_scores) == 0:
            return False
        if not all(_is_finite_real(score) for score in self.fold_scores):
            return False
        if not _is_finite_real(self.mean_score):
            return False
        if not (_is_finite_real(self.std_score) and float(self.std_score) >= 0.0):
            return False
        if self.fold_weights is not None:
            if (
                not isinstance(self.fold_weights, tuple)
                or len(self.fold_weights) != len(self.fold_scores)
                or not all(_is_finite_real(w) and float(w) > 0.0 for w in self.fold_weights)
            ):
                return False
            expected_mean = float(np.average(self.fold_scores, weights=self.fold_weights))
        else:
            expected_mean = math.fsum(float(s) for s in self.fold_scores) / len(self.fold_scores)
        if not math.isclose(float(self.mean_score), expected_mean, rel_tol=1e-5, abs_tol=1e-5):
            return False
        if len({float(s) for s in self.fold_scores}) == 1 and not math.isclose(
            float(self.std_score), 0.0, abs_tol=1e-12
        ):
            return False
        if self.strategy not in _VALID_CV_STRATEGIES:
            return False
        return True

def _build_stratified_folds(
    dataset: PolicyDataset,
    n_splits: int,
    random_state: Optional[int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Découpe les indices du jeu de données en `n_splits` plis stratifiés par sinistre et par année."""
    n = dataset.size()
    counts = dataset.column_array("claim_number")
    years = dataset.column_array("admi_risk_year").astype(np.int64)
    pos_mask = counts > 0.0

    rng = np.random.default_rng(random_state if random_state is not None else 42)

    # Regroupe par présence de sinistre et par année avant la répartition cyclique dans les plis.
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

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_arr = np.sort(np.asarray(fold_bins[k], dtype=np.int64))
        mask = np.ones(n, dtype=bool)
        mask[val_arr] = False
        train_arr = np.flatnonzero(mask).astype(np.int64, copy=False)
        folds.append((train_arr, val_arr))
    return folds

def _build_forward_temporal_folds(
    dataset: PolicyDataset,
    n_splits: int,
) -> list[tuple[list[int], list[int]]]:
    """Construit des plis temporels à fenêtre croissante selon `admi_risk_year`."""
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

    # Repli par blocs séquentiels si le jeu ne contient qu'une seule année.
    n = dataset.size()
    block_size = max(1, n // (n_splits + 1))
    folds = []
    for k in range(1, n_splits + 1):
        split_pt = min(k * block_size, n - 1)
        end_pt = n if k == n_splits else min((k + 1) * block_size, n)
        if split_pt >= 1 and end_pt > split_pt:
            folds.append((list(range(0, split_pt)), list(range(split_pt, end_pt))))
    return folds

def _validate_cv_params(
    dataset: PolicyDataset,
    n_splits: int,
    n_folds: Optional[int],
    transformers: Sequence[FeatureTransformer],
    strategy: str,
    random_state: Optional[int],
) -> int:
    """Valide les arguments communs de découpage de validation croisée et renvoie le nombre de plis."""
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
    return splits

def prepare_cv_folds(
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    strategy: str = "stratified_kfold",
    *,
    n_folds: Optional[int] = None,
    random_state: Optional[int] = 42,
    ensure_claim_in_train: bool = True,
) -> tuple[tuple[PolicyDataset, PolicyDataset, list[int]], ...]:
    """Prépare et transforme les plis de validation croisée une fois pour réutilisation.

    Les transformateurs de `transformers` sont ajustés uniquement sur le pli
    d'entraînement de chaque pli afin d'éviter toute fuite de données.

    Args:
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et `dataset.size()`).
        transformers: Séquence de transformateurs à ajuster dans chaque pli.
        strategy: Stratégie de découpage (`"stratified_kfold"` ou `"forward_temporal"`).
        n_folds: Alias optionnel pour `n_splits`.
        random_state: Graine aléatoire (>= 0 ou `None`).
        ensure_claim_in_train: Assure qu'un pli d'entraînement possède au moins un sinistre.

    Returns:
        Tuple de plis préparés `(train_fold, val_fold, val_idx)`.

    Raises:
        TypeError: Si un argument n'a pas le type attendu.
        EmptyDatasetError: Si `dataset` est vide.
        ValueError: Si `n_splits`, `random_state` ou `strategy` est invalide.
    """
    splits = _validate_cv_params(dataset, n_splits, n_folds, transformers, strategy, random_state)
    if strategy == "stratified_kfold":
        folds = _build_stratified_folds(dataset, splits, random_state)
    else:
        folds = _build_forward_temporal_folds(dataset, splits)

    all_counts = dataset.column_array("claim_number") if ensure_claim_in_train else None
    all_pos_idx = np.flatnonzero(all_counts > 0.0).tolist() if all_counts is not None else []

    prepared: list[tuple[PolicyDataset, PolicyDataset, list[int]]] = []
    for train_idx, val_idx in folds:
        if all_counts is not None and all_pos_idx and not bool(np.any(all_counts[train_idx] > 0.0)):
            val_list = val_idx.tolist() if isinstance(val_idx, np.ndarray) else list(val_idx)
            train_list = train_idx.tolist() if isinstance(train_idx, np.ndarray) else list(train_idx)
            val_set = set(val_list)
            candidate_pos = next((i for i in all_pos_idx if i not in val_set), None)
            if candidate_pos is not None:
                train_idx = sorted({*train_list, int(candidate_pos)})
            elif len(val_list) > 1:
                donor = next((i for i in val_list if all_counts[i] > 0.0), int(all_pos_idx[0]))
                train_idx = sorted({*train_list, donor})
                val_idx = [i for i in val_list if i != donor]
            else:
                donor = int(all_pos_idx[0])
                swap_out = int(train_list[-1])
                train_idx = sorted([*(i for i in train_list if i != swap_out), donor])
                val_idx = [swap_out]
        train_fold = dataset.subset_by_indices(train_idx)
        val_fold = dataset.subset_by_indices(val_idx)
        for transformer in transformers:
            fitted_transformer = transformer.fit(train_fold)
            train_fold = fitted_transformer.transform_dataset(train_fold)
            val_fold = fitted_transformer.transform_dataset(val_fold)
        prepared.append((train_fold, val_fold, val_idx.tolist() if isinstance(val_idx, np.ndarray) else list(val_idx)))
    return tuple(prepared)

def _validate_prepared_folds(
    prepared_folds: Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]],
) -> Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]:
    """Vérifie la structure d'une séquence de plis pré-transformés."""
    if isinstance(prepared_folds, (str, bytes)) or not isinstance(prepared_folds, Sequence):
        raise TypeError("prepared_folds must be a non-empty Sequence of (train_fold, val_fold, val_idx).")
    if len(prepared_folds) == 0:
        raise ValueError("prepared_folds must not be empty.")
    for item in prepared_folds:
        if not isinstance(item, tuple) or len(item) != 3:
            raise TypeError("Each entry in prepared_folds must be a 3-tuple (train_fold, val_fold, val_idx).")
        tr_ds, va_ds, _ = item
        if not isinstance(tr_ds, PolicyDataset) or not isinstance(va_ds, PolicyDataset):
            raise TypeError("Each prepared fold must hold PolicyDataset instances.")
    return prepared_folds

def cross_validate_model(
    model: ActuarialModel,
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    strategy: str = "stratified_kfold",
    *,
    n_folds: Optional[int] = None,
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
) -> CrossValidationReport:
    """Évalue un modèle par validation croisée K-fold stratifiée ou temporelle.

    Les transformateurs passés dans `transformers` sont ajustés uniquement à l'intérieur
    de chaque pli d'entraînement avant de transformer le pli d'entraînement et le pli de
    validation, afin d'éviter toute fuite de données.

    Args:
        model: Modèle actuariel à évaluer.
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et `dataset.size()`).
        transformers: Séquence de transformateurs à ajuster dans chaque pli.
        strategy: Stratégie de découpage (`"stratified_kfold"` ou `"forward_temporal"`).
        n_folds: Alias optionnel pour `n_splits`.
        random_state: Graine aléatoire (>= 0 ou `None`).
        prepared_folds: Plis déjà découpés et transformés via `prepare_cv_folds`.

    Returns:
        Objet `CrossValidationReport` contenant les déviances par pli.

    Raises:
        TypeError: Si un argument n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `n_splits`, `random_state` ou `strategy` est invalide.
    """
    if not isinstance(model, ActuarialModel):
        raise TypeError(f"model must be an ActuarialModel, got {type(model).__name__}")
    if prepared_folds is None:
        fold_pairs = prepare_cv_folds(
            dataset,
            n_splits=n_splits,
            transformers=transformers,
            strategy=strategy,
            n_folds=n_folds,
            random_state=random_state,
            ensure_claim_in_train=True,
        )
    else:
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("Cannot cross-validate a model on an empty PolicyDataset.")
        if not isinstance(strategy, str) or strategy not in _VALID_CV_STRATEGIES:
            raise ValueError(f"strategy must be one of {sorted(_VALID_CV_STRATEGIES)}, got {strategy!r}.")
        fold_pairs = _validate_prepared_folds(prepared_folds)

    fold_scores: list[float] = []
    fold_weights: list[float] = []

    for train_fold, val_fold, _ in fold_pairs:
        fitted_model = model.fit(train_fold)

        if isinstance(fitted_model, SeverityModel):
            val_pos = val_fold.filter_positive_claims()
            if val_pos.size() == 0:
                raise ValueError("Validation fold contains no positive claims for severity cross-validation.")
            preds = fitted_model.predict(val_pos)
            y_obs = fitted_model._observed_average_severity(val_pos)
            w_obs = fitted_model._severity_weights(val_pos)
            dev_score = _gamma_deviance(y_obs, preds, w_obs)
            fold_weights.append(max(float(np.sum(w_obs)), 1e-12))
        else:
            assert isinstance(fitted_model, FrequencyModel)
            preds = fitted_model.predict(val_fold)
            y_obs = fitted_model._claim_counts(val_fold)
            dev_score = _poisson_deviance(y_obs, preds)
            fold_weights.append(float(val_fold.size()))

        fold_scores.append(float(dev_score))

    return build_cv_report(fold_scores, strategy=strategy, fold_weights=fold_weights)

def build_cv_report(
    fold_scores: Sequence[float],
    *,
    strategy: str = "stratified_kfold",
    fold_weights: Optional[Sequence[float]] = None,
) -> CrossValidationReport:
    """Construit et contrôle un `CrossValidationReport` à partir des déviances par pli.

    Args:
        fold_scores: Séquence des scores de déviance obtenus sur chaque pli.
        strategy: Stratégie de découpage utilisée (`"stratified_kfold"` ou `"forward_temporal"`).
        fold_weights: Poids positifs par pli pour pondérer la moyenne, ou `None`.

    Returns:
        Instance validée de `CrossValidationReport`.
    """
    scores_tuple = tuple(float(s) for s in fold_scores)
    weights_tuple: Optional[tuple[float, ...]] = None
    if fold_weights is not None:
        weights_tuple = tuple(float(w) for w in fold_weights)
        if len(weights_tuple) != len(scores_tuple) or not all(
            _is_finite_real(w) and w > 0.0 for w in weights_tuple
        ):
            raise ValueError("fold_weights must have the same length as fold_scores with strictly positive finite values.")
        mean_s = float(np.average(scores_tuple, weights=weights_tuple))
    else:
        mean_s = math.fsum(scores_tuple) / len(scores_tuple)
    std_s = 0.0 if len(scores_tuple) <= 1 or len(set(scores_tuple)) == 1 else float(np.std(scores_tuple, ddof=1))
    report = CrossValidationReport(
        fold_scores=scores_tuple,
        mean_score=float(mean_s),
        std_score=float(std_s),
        strategy=strategy,
        fold_weights=weights_tuple,
    )
    assert report._rep_ok(), "CrossValidationReport violated representation invariant."
    return report

def out_of_fold_predictions(
    model: FrequencyModel,
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    *,
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prédit chaque police par le modèle ajusté sans elle en validation croisée.

    Les plis sont ceux de `cross_validate_model` avec la même graine. Les
    transformateurs sont ajustés uniquement sur chaque pli d'entraînement.

    Args:
        model: Modèle de fréquence non ajusté.
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et `dataset.size()`).
        transformers: Transformateurs à ajuster dans chaque pli.
        random_state: Graine aléatoire des plis, ou `None`.
        prepared_folds: Plis pré-découpés et transformés via `prepare_cv_folds`.

    Returns:
        Couple `(predictions, fold_id)` en lecture seule, dans l'ordre de `dataset`.

    Raises:
        TypeError: Si `model` n'est pas un `FrequencyModel` ou si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `n_splits` est hors bornes.
    """
    if not isinstance(model, FrequencyModel):
        raise TypeError(f"model must be a FrequencyModel, got {type(model).__name__}")
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot predict out of fold on an empty PolicyDataset.")
    if prepared_folds is None:
        fold_pairs = prepare_cv_folds(
            dataset,
            n_splits=n_splits,
            transformers=transformers,
            strategy="stratified_kfold",
            random_state=random_state,
            ensure_claim_in_train=True,
        )
    else:
        fold_pairs = _validate_prepared_folds(prepared_folds)
    preds = np.full(dataset.size(), np.nan)
    fold_id = np.full(dataset.size(), -1, dtype=np.int64)
    for k, (train_fold, val_fold, val_idx) in enumerate(fold_pairs):
        assert np.all(fold_id[val_idx] == -1), "a policy was predicted in multiple folds"
        preds[val_idx] = model.fit(train_fold).predict(val_fold)
        fold_id[val_idx] = k
    covered = fold_id >= 0
    if prepared_folds is None:
        assert np.all(np.isfinite(preds)) and np.all(covered), "every policy must be predicted exactly once"
    else:
        assert bool(covered.any()) and bool(np.all(np.isfinite(preds[covered]))), "predicted policies must have finite OOF predictions"
    preds.setflags(write=False)
    fold_id.setflags(write=False)
    return preds, fold_id

def cross_validate_frequency_with_oof(
    model: FrequencyModel,
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    *,
    strategy: str = "stratified_kfold",
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
) -> tuple[CrossValidationReport, np.ndarray, np.ndarray]:
    """Calcule en une seule passe par pli le rapport de validation croisée et les prédictions hors pli.

    Args:
        model: Modèle de fréquence non ajusté.
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et `dataset.size()`).
        transformers: Séquence de transformateurs ajustés dans chaque pli.
        strategy: Stratégie de découpage utilisée (`"stratified_kfold"` ou `"forward_temporal"`).
        random_state: Graine aléatoire des plis, ou `None`.
        prepared_folds: Plis pré-découpés et transformés via `prepare_cv_folds`.

    Returns:
        Tuple `(cv_report, oof_predictions, fold_ids)` avec vecteurs en lecture seule.

    Raises:
        TypeError: Si `model` n'est pas un `FrequencyModel` ou si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `n_splits`, `strategy` ou `random_state` est invalide.
    """
    if not isinstance(model, FrequencyModel):
        raise TypeError(f"model must be a FrequencyModel, got {type(model).__name__}")
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot cross-validate a model on an empty PolicyDataset.")
    if not isinstance(strategy, str) or strategy not in _VALID_CV_STRATEGIES:
        raise ValueError(f"strategy must be one of {sorted(_VALID_CV_STRATEGIES)}, got {strategy!r}.")
    if prepared_folds is None:
        fold_pairs = prepare_cv_folds(
            dataset,
            n_splits=n_splits,
            transformers=transformers,
            strategy=strategy,
            random_state=random_state,
            ensure_claim_in_train=True,
        )
    else:
        fold_pairs = _validate_prepared_folds(prepared_folds)

    preds = np.full(dataset.size(), np.nan)
    fold_id = np.full(dataset.size(), -1, dtype=np.int64)
    fold_scores: list[float] = []
    fold_weights: list[float] = []
    for k, (train_fold, val_fold, val_idx) in enumerate(fold_pairs):
        assert np.all(fold_id[val_idx] == -1), "a policy was predicted in multiple folds"
        fitted_model = model.fit(train_fold)
        fold_preds = fitted_model.predict(val_fold)
        preds[val_idx] = fold_preds
        fold_id[val_idx] = k
        y_obs = fitted_model._claim_counts(val_fold)
        fold_scores.append(float(_poisson_deviance(y_obs, fold_preds)))
        fold_weights.append(float(val_fold.size()))

    covered = fold_id >= 0
    if strategy == "forward_temporal" or prepared_folds is not None:
        assert bool(covered.any()) and bool(np.all(np.isfinite(preds[covered]))), "predicted policies must have finite OOF predictions"
    else:
        assert np.all(np.isfinite(preds)) and np.all(covered), "every policy must be predicted exactly once"
    preds.setflags(write=False)
    fold_id.setflags(write=False)
    return build_cv_report(fold_scores, strategy=strategy, fold_weights=fold_weights), preds, fold_id

def oof_deviance_by_year(dataset: PolicyDataset, oof_predictions: np.ndarray) -> dict[int, float]:
    """Calcule la déviance de Poisson moyenne hors pli par exercice `admi_risk_year`.

    Args:
        dataset: Jeu de données d'entraînement non vide.
        oof_predictions: Prédictions hors pli alignées sur `dataset`.

    Returns:
        Dictionnaire `{annee: deviance_moyenne}` trié par exercice croissant.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si `dataset` est vide.
        ValueError: Si `oof_predictions` n'a pas la taille de `dataset` ou contient des valeurs invalides.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot compute OOF deviance by year on an empty PolicyDataset.")
    preds = np.asarray(oof_predictions, dtype=np.float64)
    if preds.shape != (dataset.size(),):
        raise ValueError(f"oof_predictions must have shape ({dataset.size()},), got {preds.shape}")
    if not bool(np.all(np.isfinite(preds)) and np.all(preds > 0.0)):
        raise ValueError("oof_predictions must contain finite strictly positive values")
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    years = np.asarray(dataset.column_array("admi_risk_year"), dtype=np.int64)
    out: dict[int, float] = {}
    for yr in sorted(set(int(v) for v in years.tolist())):
        mask = years == yr
        out[yr] = float(_poisson_deviance(y[mask], preds[mask]))
    return out

def _poisson_deviance_terms(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Calcule la contribution individuelle `2 * (y * log(y / mu) - (y - mu))` à la déviance de Poisson."""
    mu = np.maximum(y_pred, 1e-12)
    term = np.zeros_like(mu, dtype=np.float64)
    pos = y_true > 0.0
    if bool(np.any(pos)):
        term[pos] = y_true[pos] * np.log(y_true[pos] / mu[pos])
    return np.maximum(0.0, 2.0 * (term - (y_true - mu)))

def fold_deviance_totals(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    fold_ids: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Calcule la déviance de Poisson totale sur chaque pli, par identifiant de pli croissant.

    Args:
        y_true: Nombres de sinistres observés (>= 0).
        y_pred: Nombres de sinistres prédits (> 0).
        fold_ids: Identifiants entiers des plis (>= 0), alignés sur `y_true`.

    Returns:
        Tableau 1D des déviances totales par pli.

    Raises:
        ValueError: Si les dimensions diffèrent, sont vides ou contiennent des valeurs invalides.
    """
    y = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(y_pred, dtype=np.float64)
    fids = np.asarray(fold_ids, dtype=np.int64)
    if y.ndim != 1 or y.size == 0 or mu.shape != y.shape or fids.shape != y.shape:
        raise ValueError("y_true, y_pred and fold_ids must be non-empty 1D arrays of identical length.")
    if not (bool(np.all(np.isfinite(y))) and bool(np.all(y >= 0.0))):
        raise ValueError("y_true must contain finite non-negative values.")
    if not (bool(np.all(np.isfinite(mu))) and bool(np.all(mu > 0.0))):
        raise ValueError("y_pred must contain finite strictly positive values.")
    if bool(np.any(fids < 0)):
        raise ValueError("fold_ids must be non-negative integers.")
    _, inv = np.unique(fids, return_inverse=True)
    terms = _poisson_deviance_terms(y, mu)
    return np.bincount(inv, weights=terms).astype(np.float64)

@dataclass(frozen=True)
class PairedFoldComparison:
    """Comparaison appariée pli par pli de la déviance totale d'un modèle candidat à une référence.

    Args:
        delta: Somme sur les plis des écarts `D_candidat - D_reference` (< 0 si le candidat fait mieux).
        std_error: Erreur-type appariée de la somme des écarts `sqrt(K) * sd(ecarts, ddof=1)`.
        tolerance: Seuil d'indifférence `max(min_tolerance, n_std_errors * std_error)`.
        folds_won: Nombre de plis où `D_candidat < D_reference`.
        verdict: Verdict de comparaison (`"meilleur"`, `"équivalent"` ou `"moins bon"`).
    """

    delta: float
    std_error: float
    tolerance: float
    folds_won: int
    verdict: str

def paired_fold_comparison(
    candidate_fold_deviance: Sequence[float] | np.ndarray,
    reference_fold_deviance: Sequence[float] | np.ndarray,
    *,
    min_tolerance: float = 2.0,
    n_std_errors: float = 1.0,
) -> PairedFoldComparison:
    """Compare pli par pli les déviances totales d'un candidat et d'un modèle de référence.

    Args:
        candidate_fold_deviance: Déviances totales par pli du modèle candidat.
        reference_fold_deviance: Déviances totales par pli du modèle de référence.
        min_tolerance: Tolérance plancher en points de déviance totale (2,0 par défaut, soit 1 point de log-vraisemblance).
        n_std_errors: Nombre d'erreurs-types appariées pour la règle de parcimonie (1,0 par défaut).

    Returns:
        Instance de `PairedFoldComparison`.

    Raises:
        ValueError: Si moins de 2 plis sont fournis ou si les entrées sont invalides.
    """
    cand = np.asarray(candidate_fold_deviance, dtype=np.float64)
    ref = np.asarray(reference_fold_deviance, dtype=np.float64)
    if cand.ndim != 1 or ref.ndim != 1 or cand.shape != ref.shape or cand.size < 2:
        raise ValueError("candidate_fold_deviance and reference_fold_deviance must be 1D arrays of the same length >= 2.")
    if not (bool(np.all(np.isfinite(cand))) and bool(np.all(np.isfinite(ref)))):
        raise ValueError("Fold deviances must be finite.")
    if not (_is_finite_real(min_tolerance) and float(min_tolerance) >= 0.0):
        raise ValueError(f"min_tolerance must be a finite real >= 0, got {min_tolerance!r}.")
    if not (_is_finite_real(n_std_errors) and float(n_std_errors) >= 0.0):
        raise ValueError(f"n_std_errors must be a finite real >= 0, got {n_std_errors!r}.")

    diffs = cand - ref
    delta = float(np.sum(diffs))
    se = float(math.sqrt(diffs.size) * np.std(diffs, ddof=1))
    tol = float(max(float(min_tolerance), float(n_std_errors) * se))
    won = int(np.sum(cand < ref))
    if delta < -tol:
        verdict = "meilleur"
    elif delta > tol:
        verdict = "moins bon"
    else:
        verdict = "équivalent"
    return PairedFoldComparison(delta=delta, std_error=se, tolerance=tol, folds_won=won, verdict=verdict)


def fixed_1se_tolerance(
    deltas: Sequence[float] | np.ndarray,
    paired_ses: Sequence[float] | np.ndarray,
    *,
    n_std_errors: float = 1.0,
) -> float:
    """Calcule une tolérance 1-SE unique et fixe pour comparer une grille au minimum CV.

    Contrairement à une tolérance variable `n_std_errors * se_i` par candidat (qui peut
    favoriser un candidat plus bruyant et plus mauvais), cette fonction retient la médiane
    des erreurs-types appariées de la meilleure moitié des candidats non minimaux (triés par
    écart `delta` croissant), garantissant la monotonie de l'éligibilité 1-SE en `delta`.

    Args:
        deltas: Écarts de déviance totale `D_i - D_min` pour chaque candidat de la grille.
        paired_ses: Erreurs-types appariées correspondantes face au minimum.
        n_std_errors: Multiplicateur d'erreur-type (>= 0, 1,0 par défaut).

    Returns:
        Tolérance fixe `>= 0.0` applicable à tous les candidats de la grille.

    Raises:
        ValueError: Si les tableaux n'ont pas la même taille 1D ou si `n_std_errors` est invalide.
    """
    d = np.asarray(deltas, dtype=np.float64)
    s = np.asarray(paired_ses, dtype=np.float64)
    if d.ndim != 1 or s.ndim != 1 or d.shape != s.shape:
        raise ValueError("deltas and paired_ses must be 1D arrays of identical length.")
    if not (_is_finite_real(n_std_errors) and float(n_std_errors) >= 0.0):
        raise ValueError(f"n_std_errors must be a finite real >= 0, got {n_std_errors!r}.")
    if d.size <= 1:
        return 0.0

    mask = np.isfinite(d) & np.isfinite(s) & (s > 0.0) & (d > 0.0)
    if not bool(np.any(mask)):
        min_pos = int(np.argmin(np.where(np.isfinite(d), d, np.inf)))
        mask = np.isfinite(d) & np.isfinite(s) & (s > 0.0)
        mask[min_pos] = False
    if not bool(np.any(mask)):
        return 0.0

    order = np.argsort(d[mask])
    sorted_ses = s[mask][order]
    k = max(1, (sorted_ses.size + 1) // 2)
    return float(float(n_std_errors) * float(np.median(sorted_ses[:k])))

_EXPOSURE_TABLE_BANDS: tuple[tuple[float, float, str], ...] = (
    (0.0, 0.25, "< 0,25"),
    (0.25, 0.50, "[0,25 ; 0,5)"),
    (0.50, 0.75, "[0,5 ; 0,75)"),
    (0.75, 0.999, "[0,75 ; 1)"),
    (0.999, 1.02, "1 an"),
)

def oof_exposure_table(
    dataset: PolicyDataset,
    oof_predictions: np.ndarray,
    bands: Sequence[tuple[float, float, str]] = _EXPOSURE_TABLE_BANDS,
) -> pd.DataFrame:
    """Construit la table observé / attendu hors pli par classe de durée d'exposition.

    Args:
        dataset: Jeu de données d'entraînement non vide.
        oof_predictions: Prédictions hors pli du nombre de sinistres alignées sur `dataset`.
        bands: Tranches `(borne_basse_incluse, borne_haute_exclue, libellé)`.

    Returns:
        DataFrame contenant `band`, `n_policies`, `exposure`, `observed_claims`,
        `expected_claims`, `observed_frequency`, `expected_frequency` et `oe_ratio`.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si `dataset` est vide.
        ValueError: Si `oof_predictions` n'a pas la taille de `dataset` ou contient des valeurs invalides.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot build OOF exposure table on an empty PolicyDataset.")
    preds = np.asarray(oof_predictions, dtype=np.float64)
    if preds.shape != (dataset.size(),):
        raise ValueError(f"oof_predictions must have shape ({dataset.size()},), got {preds.shape}")
    if not bool(np.all(np.isfinite(preds)) and np.all(preds > 0.0)):
        raise ValueError("oof_predictions must contain finite strictly positive values")

    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    expo = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    rows: list[dict[str, object]] = []
    for lo, hi, label in bands:
        m = (expo >= lo) & (expo < hi)
        if not bool(np.any(m)):
            continue
        e_sum = float(np.sum(expo[m]))
        obs_sum = float(np.sum(y[m]))
        exp_sum = float(np.sum(preds[m]))
        rows.append(
            {
                "band": str(label),
                "n_policies": int(np.sum(m)),
                "exposure": e_sum,
                "observed_claims": obs_sum,
                "expected_claims": exp_sum,
                "observed_frequency": obs_sum / max(e_sum, 1e-12),
                "expected_frequency": exp_sum / max(e_sum, 1e-12),
                "oe_ratio": obs_sum / max(exp_sum, 1e-12),
            }
        )
    return pd.DataFrame(rows)

def out_of_time_validation(
    model: FrequencyModel,
    dataset: PolicyDataset,
    transformers: Sequence[FeatureTransformer] = (),
) -> dict[str, float]:
    """Évalue un modèle de fréquence sur le dernier exercice après apprentissage sur les exercices antérieurs.

    Les transformateurs de `transformers` sont ajustés exclusivement sur les exercices antérieurs
    avant d'être appliqués au dernier exercice.

    Args:
        model: Modèle de fréquence non ajusté.
        dataset: Portefeuille d'entraînement couvrant au moins deux exercices `admi_risk_year`.
        transformers: Séquence de transformateurs à ajuster sans fuite temporelle.

    Returns:
        Dictionnaire de métriques hors temps (`test_year`, `n_policies`, `exposure`,
        `observed_claims`, `expected_claims`, `oe_ratio`, `deviance`, `mean_deviance`,
        `null_deviance`, `gain_pct`).

    Raises:
        TypeError: Si un argument n'a pas le type attendu.
        EmptyDatasetError: Si `dataset` est vide.
        ValueError: Si `dataset` contient moins de deux exercices distincts.
    """
    if not isinstance(model, FrequencyModel):
        raise TypeError(f"model must be a FrequencyModel, got {type(model).__name__}")
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot run out-of-time validation on an empty PolicyDataset.")
    if isinstance(transformers, (str, bytes)) or not isinstance(transformers, Sequence):
        raise TypeError("transformers must be a Sequence of FeatureTransformer instances.")
    for t in transformers:
        if not isinstance(t, FeatureTransformer):
            raise TypeError(f"Every transformer must be a FeatureTransformer, got {type(t).__name__}.")

    years = np.asarray(dataset.column_array("admi_risk_year"), dtype=np.int64)
    unique_years = sorted(set(int(v) for v in years.tolist()))
    if len(unique_years) < 2:
        raise ValueError("out_of_time_validation requires at least two distinct risk years.")
    test_year = unique_years[-1]
    train_part = dataset.subset_by_indices(np.flatnonzero(years < test_year).tolist())
    test_part = dataset.subset_by_indices(np.flatnonzero(years == test_year).tolist())

    for tr in transformers:
        fitted_tr = tr.fit(train_part)
        train_part = fitted_tr.transform_dataset(train_part)
        test_part = fitted_tr.transform_dataset(test_part)

    fitted_model = model.fit(train_part)
    preds = fitted_model.predict(test_part)

    y_tr = np.asarray(train_part.column_array("claim_number"), dtype=np.float64)
    e_tr = np.asarray(train_part.column_array("admi_risk_exposure"), dtype=np.float64)
    y_te = np.asarray(test_part.column_array("claim_number"), dtype=np.float64)
    e_te = np.asarray(test_part.column_array("admi_risk_exposure"), dtype=np.float64)

    null_rate = float(np.sum(y_tr) / max(float(np.sum(e_tr)), 1e-12))
    mu_null = np.maximum(null_rate * e_te, 1e-12)
    dev = float(np.sum(_poisson_deviance_terms(y_te, preds)))
    null_dev = float(np.sum(_poisson_deviance_terms(y_te, mu_null)))

    return {
        "test_year": float(test_year),
        "n_policies": float(test_part.size()),
        "exposure": float(np.sum(e_te)),
        "observed_claims": float(np.sum(y_te)),
        "expected_claims": float(np.sum(preds)),
        "oe_ratio": float(np.sum(y_te) / max(float(np.sum(preds)), 1e-12)),
        "deviance": dev,
        "mean_deviance": float(dev / max(test_part.size(), 1)),
        "null_deviance": null_dev,
        "gain_pct": float(100.0 * (1.0 - dev / max(null_dev, 1e-12))),
    }
