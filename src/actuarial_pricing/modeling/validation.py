"""Validation croisée hors échantillon et analyse de stabilité temporelle par exercice."""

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
    "build_cv_report",
    "cross_validate_frequency_with_oof",
    "cross_validate_model",
    "evaluate_temporal_stability",
    "out_of_fold_predictions",
    "prepare_cv_folds",
]

_VALID_CV_STRATEGIES: frozenset[str] = frozenset({"stratified_kfold", "forward_temporal"})


def _is_int(x: object) -> bool:
    """Renvoie True si x est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_real(x: object) -> bool:
    """Renvoie True si x est un nombre réel fini (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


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


@dataclass(frozen=True)
class CrossValidationReport:
    """Rapport de validation croisée d'un modèle actuariel.

    Args:
        fold_scores: Scores de déviance hors échantillon sur chaque pli.
        mean_score: Moyenne arithmétique des scores de déviance.
        std_score: Écart-type des scores sur l'ensemble des plis (>= 0).
        strategy: Stratégie de découpage utilisée (``"stratified_kfold"`` ou ``"forward_temporal"``).
    """

    fold_scores: tuple[float, ...]
    mean_score: float
    std_score: float
    strategy: str = "stratified_kfold"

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

    Les transformateurs de ``transformers`` restent ajustés uniquement sur le pli
    d'entraînement de chaque pli afin de garantir l'absence de fuite de données.

    Args:
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et ``dataset.size()``).
        transformers: Séquence de transformateurs à ajuster dans chaque pli.
        strategy: ``"stratified_kfold"`` ou ``"forward_temporal"``.
        n_folds: Alias optionnel pour ``n_splits``.
        random_state: Graine aléatoire (>= 0 ou None).
        ensure_claim_in_train: Assure qu'un pli d'entraînement possède au moins un sinistre.

    Returns:
        Tuple de plis préparés ``(train_fold, val_fold, val_idx)``.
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
        if all_counts is not None and all_pos_idx and not any(all_counts[i] > 0.0 for i in train_idx):
            train_idx = sorted({*train_idx, int(all_pos_idx[0])})
        train_fold = dataset.subset_by_indices(train_idx)
        val_fold = dataset.subset_by_indices(val_idx)
        for transformer in transformers:
            fitted_transformer = transformer.fit(train_fold)
            train_fold = fitted_transformer.transform_dataset(train_fold)
            val_fold = fitted_transformer.transform_dataset(val_fold)
        prepared.append((train_fold, val_fold, list(val_idx)))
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
        prepared_folds: Plis déjà découpés et transformés via ``prepare_cv_folds``.

    Returns:
        Objet CrossValidationReport contenant les déviances par pli.

    Raises:
        TypeError: Si un argument n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si ``n_splits``, ``random_state`` ou ``strategy`` est invalide.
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

    for train_fold, val_fold, _ in fold_pairs:
        fitted_model = model.fit(train_fold)

        if isinstance(fitted_model, SeverityModel):
            val_pos = val_fold.filter_positive_claims()
            eval_ds = val_pos if val_pos.size() > 0 else train_fold.filter_positive_claims()
            preds = fitted_model.predict(eval_ds)
            y_obs = fitted_model._observed_average_severity(eval_ds)
            w_obs = fitted_model._severity_weights(eval_ds)
            dev_score = _gamma_deviance(y_obs, preds, w_obs)
        else:
            assert isinstance(fitted_model, FrequencyModel)
            preds = fitted_model.predict(val_fold)
            y_obs = fitted_model._claim_counts(val_fold)
            dev_score = _poisson_deviance(y_obs, preds)

        fold_scores.append(float(dev_score))

    return build_cv_report(fold_scores, strategy=strategy)


def build_cv_report(
    fold_scores: Sequence[float],
    *,
    strategy: str = "stratified_kfold",
) -> CrossValidationReport:
    """Construit et contrôle un ``CrossValidationReport`` à partir des déviances par pli."""
    scores_tuple = tuple(float(s) for s in fold_scores)
    mean_s = math.fsum(scores_tuple) / len(scores_tuple)
    std_s = 0.0 if len(set(scores_tuple)) == 1 else float(np.std(scores_tuple, ddof=0))
    report = CrossValidationReport(
        fold_scores=scores_tuple,
        mean_score=float(mean_s),
        std_score=float(std_s),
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


def out_of_fold_predictions(
    model: FrequencyModel,
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    *,
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prédit chaque police par le modèle ajusté sans elle (validation croisée).

    Les plis sont ceux de ``cross_validate_model`` avec la même graine. Les
    transformateurs sont ajustés sur le pli d'entraînement seulement.

    Args:
        model: Modèle de fréquence non ajusté.
        dataset: Jeu de données d'entraînement non vide.
        n_splits: Nombre de plis (entre 2 et ``dataset.size()``).
        transformers: Transformateurs à ajuster dans chaque pli.
        random_state: Graine des plis.
        prepared_folds: Plis pré-découpés et transformés via ``prepare_cv_folds``.

    Returns:
        Couple (prédictions, numéro du pli) en lecture seule, dans l'ordre de ``dataset``.

    Raises:
        TypeError: Si ``model`` n'est pas un modèle de fréquence.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si ``n_splits`` est hors bornes.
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
            ensure_claim_in_train=False,
        )
    else:
        fold_pairs = _validate_prepared_folds(prepared_folds)
    preds = np.full(dataset.size(), np.nan)
    fold_id = np.full(dataset.size(), -1, dtype=np.int64)
    for k, (train_fold, val_fold, val_idx) in enumerate(fold_pairs):
        preds[val_idx] = model.fit(train_fold).predict(val_fold)
        fold_id[val_idx] = k
    assert np.all(np.isfinite(preds)) and np.all(fold_id >= 0), "every policy must be predicted exactly once"
    preds.setflags(write=False)
    fold_id.setflags(write=False)
    return preds, fold_id


def cross_validate_frequency_with_oof(
    model: FrequencyModel,
    dataset: PolicyDataset,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    *,
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
) -> tuple[CrossValidationReport, np.ndarray, np.ndarray]:
    """Calcule en une seule passe par pli le rapport de CV et les prédictions hors pli."""
    if not isinstance(model, FrequencyModel):
        raise TypeError(f"model must be a FrequencyModel, got {type(model).__name__}")
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot cross-validate a model on an empty PolicyDataset.")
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
    fold_scores: list[float] = []
    for k, (train_fold, val_fold, val_idx) in enumerate(fold_pairs):
        fitted_model = model.fit(train_fold)
        fold_preds = fitted_model.predict(val_fold)
        preds[val_idx] = fold_preds
        fold_id[val_idx] = k
        y_obs = fitted_model._claim_counts(val_fold)
        fold_scores.append(float(_poisson_deviance(y_obs, fold_preds)))

    assert np.all(np.isfinite(preds)) and np.all(fold_id >= 0), "every policy must be predicted exactly once"
    preds.setflags(write=False)
    fold_id.setflags(write=False)
    return build_cv_report(fold_scores, strategy="stratified_kfold"), preds, fold_id
