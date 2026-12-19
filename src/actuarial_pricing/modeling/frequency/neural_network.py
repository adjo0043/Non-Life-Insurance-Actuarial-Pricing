"""Réseau de neurones à propagation avant pour la fréquence des sinistres, avec l'exposition en offset."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Final, Literal, Optional, Self, TypeVar

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover
    def _threadpool_limits(limits: int = 1):  # type: ignore[misc]
        return nullcontext()

import numpy as np
import pandas as pd
import scipy.special

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError, ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import CATEGORICAL_FEATURES, PHASE_FEATURES, ActuarialModel, FrequencyModel, cumulative_phase_features
from actuarial_pricing.modeling.frequency._tree_features import (
    STRUCTURAL_MISSING,
    YEAR_COLUMN,
    _MISSING_LEVEL,
    _PoissonDevianceScorer,
    level_label,
    mean_poisson_deviance,
)
from actuarial_pricing.modeling.frequency.glm import _province, _region

_T = TypeVar("_T")

__all__ = [
    "PoissonNeuralNetworkFrequencyModel",
    "NeuralNetFrequencyModel",
]

_ACTIVATIONS: Final[tuple[str, ...]] = ("tanh", "sigmoid")
_SCALINGS: Final[tuple[str, ...]] = ("standard", "symmetric", "minmax")
_OPTIMIZERS: Final[tuple[str, ...]] = ("adam", "momentum")
_OUTPUT_INITS: Final[tuple[str, ...]] = ("random", "zero")
_GEO_SOURCE: Final[str] = "geo_postcode_2digits"
_GEO_REGION: Final[str] = "geo_region"
_GEO_PROVINCE: Final[str] = "geo_province"
_GEO_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "region": (_GEO_REGION,),
        "province_region": (_GEO_REGION, _GEO_PROVINCE),
        "all": (_GEO_REGION, _GEO_PROVINCE, _GEO_SOURCE),
        "raw": (_GEO_SOURCE,),
    }
)
_DERIVED_CATEGORICAL: Final[frozenset[str]] = frozenset({_GEO_REGION, _GEO_PROVINCE})
_RARE_LEVEL: Final[str] = "_RARE_OR_UNSEEN_"
_ADAM_BETA1: Final[float] = 0.9
_ADAM_BETA2: Final[float] = 0.999
_ADAM_EPS: Final[float] = 1e-8

GeoGranularity = Literal["region", "province_region", "all", "raw"]

def _is_int(x: object, minimum: int) -> bool:
    """Renvoie `True` si `x` est un entier supérieur ou égal à `minimum` (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum

def _is_real(x: object, low: float, high: float = math.inf, *, low_open: bool = False, high_open: bool = False) -> bool:
    """Renvoie `True` si `x` est un réel fini compris dans les bornes indiquées."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and (x < high if high_open else x <= high)

def _is_cat_column(col: str) -> bool:
    """Indique si la colonne est encodée par indicatrices de modalités dans le réseau."""
    return col == YEAR_COLUMN or col in _DERIVED_CATEGORICAL or col in CATEGORICAL_FEATURES

def _factorize_column(
    dataset: PolicyDataset,
    col: str,
    years: Optional[np.ndarray] = None,
) -> tuple[list[str], np.ndarray]:
    """Extrait `(modalites_uniques, indices)` sur types NumPy natifs sans tri de chaînes Python."""
    if col == YEAR_COLUMN:
        assert years is not None
        uniq_y, inv = np.unique(years, return_inverse=True)
        return [str(int(v)) for v in uniq_y.tolist()], inv.reshape(-1)
    if col in _DERIVED_CATEGORICAL:
        arr = np.asarray(dataset.column_array(_GEO_SOURCE), dtype=np.float64)
        uniq_p, inv_p = np.unique(arr, return_inverse=True)
        labels = np.full(uniq_p.shape, _MISSING_LEVEL, dtype=object)
        ok = np.isfinite(uniq_p)
        if bool(ok.any()):
            fn = _region if col == _GEO_REGION else _province
            labels[ok] = fn(uniq_p[ok].astype(np.int64))
        return [str(v) for v in labels.tolist()], inv_p.reshape(-1)
    arr = dataset.column_array(col)
    if col == "driv_y_add_flg":
        uniq, inv = np.unique(arr, return_inverse=True)
        u_labels = [_MISSING_LEVEL if math.isnan(float(v)) else ("1" if float(v) == 1.0 else "0") for v in uniq.tolist()]
        return u_labels, inv.reshape(-1)
    if arr.dtype.kind == "U":
        inv, uniq = pd.factorize(arr, sort=False)
        return [str(v) for v in uniq.tolist()], np.asarray(inv, dtype=np.int64)
    uniq, inv = np.unique(arr, return_inverse=True)
    u_labels = [_MISSING_LEVEL if math.isnan(float(v)) else str(int(v)) for v in uniq.tolist()]
    return u_labels, inv.reshape(-1)

def _activate(z: np.ndarray, name: str) -> np.ndarray:
    """Applique la fonction d'activation choisie (`tanh` ou sigmoïde)."""
    return np.tanh(z) if name == "tanh" else 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def _activation_slope(a: np.ndarray, name: str) -> np.ndarray:
    """Calcule la dérivée de l'activation à partir de sa sortie `a`."""
    return 1.0 - a * a if name == "tanh" else a * (1.0 - a)

def _forward(weights: Sequence[tuple[np.ndarray, np.ndarray]], x: np.ndarray, activation: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Propage `x` dans le réseau et renvoie le score de sortie ainsi que les sorties de chaque couche."""
    outputs = [x]
    for w, b in weights[:-1]:
        outputs.append(_activate(outputs[-1] @ w + b, activation))
    w, b = weights[-1]
    return (outputs[-1] @ w + b)[:, 0], outputs

def _gradients(weights: Sequence[tuple[np.ndarray, np.ndarray]], x: np.ndarray, y: np.ndarray, log_v: np.ndarray, activation: str, l2: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Calcule le gradient de la déviance de Poisson moyenne (avec pénalité L2) par rapport aux poids."""
    score, outputs = _forward(weights, x, activation)
    delta = (2.0 * (np.exp(np.clip(score + log_v, -30.0, 30.0)) - y) / y.size)[:, None]
    grads: list[tuple[np.ndarray, np.ndarray]] = []
    for layer in range(len(weights) - 1, -1, -1):
        w, _ = weights[layer]
        grads.append((outputs[layer].T @ delta + 2.0 * l2 * w, delta.sum(axis=0)))
        if layer > 0:
            delta = (delta @ w.T) * _activation_slope(outputs[layer], activation)
    return grads[::-1]

def _init_weights(n_in: int, hidden: Sequence[int], intercept: float, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Initialise les poids et biais cachés selon une loi normale centrée et fixe le biais de sortie à la fréquence moyenne."""
    if n_in <= 0:
        raise ValueError("cannot initialize neural network with zero input features")
    sizes = [n_in, *hidden, 1]
    weights = [(rng.normal(0.0, 1.0 / math.sqrt(a), size=(a, b)), rng.normal(0.0, 0.5, size=b)) for a, b in zip(sizes[:-1], sizes[1:])]
    weights[-1] = (weights[-1][0], np.array([intercept]))
    return weights

def _stratified_holdout(y: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Renvoie un masque de validation stratifié conservant la proportion de polices sinistrées."""
    held = np.zeros(y.size, dtype=bool)
    for group in (np.flatnonzero(y > 0.0), np.flatnonzero(y <= 0.0)):
        if group.size >= 2:
            k = min(max(1, int(round(fraction * group.size))), group.size - 1)
            held[rng.choice(group, size=k, replace=False)] = True
    return held

def _sgd_step(
    weights: list[tuple[np.ndarray, np.ndarray]],
    moments: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    xb: np.ndarray,
    yb: np.ndarray,
    lb: np.ndarray,
    step: int,
    activation: str,
    l2_penalty: float,
    optimizer: str,
    learning_rate: float,
    momentum: float,
) -> None:
    """Met à jour les poids et moments sur un mini-lot selon Adam ou la méthode du moment."""
    grads = _gradients(weights, xb, yb, lb, activation, l2_penalty)
    for k, ((w, b), (gw, gb)) in enumerate(zip(weights, grads)):
        mw, mb, vw, vb = moments[k]
        if optimizer == "momentum":
            mw, mb = momentum * mw - learning_rate * gw, momentum * mb - learning_rate * gb
            w, b = w + mw, b + mb
        else:
            mw, mb = _ADAM_BETA1 * mw + (1 - _ADAM_BETA1) * gw, _ADAM_BETA1 * mb + (1 - _ADAM_BETA1) * gb
            vw, vb = _ADAM_BETA2 * vw + (1 - _ADAM_BETA2) * gw**2, _ADAM_BETA2 * vb + (1 - _ADAM_BETA2) * gb**2
            c1, c2 = 1 - _ADAM_BETA1**step, 1 - _ADAM_BETA2**step
            w = w - learning_rate * (mw / c1) / (np.sqrt(vw / c2) + _ADAM_EPS)
            b = b - learning_rate * (mb / c1) / (np.sqrt(vb / c2) + _ADAM_EPS)
        weights[k], moments[k] = (w, b), (mw, mb, vw, vb)

def _freeze_weights(weights: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Copie et fige chaque couple poids-biais en lecture seule."""
    frozen = [(w.copy(), b.copy()) for w, b in weights]
    for w, b in frozen:
        w.flags.writeable = False
        b.flags.writeable = False
    return tuple(frozen)

def _freeze_array(values: Sequence[float]) -> np.ndarray:
    """Construit un vecteur NumPy en lecture seule à partir d'une suite de réels."""
    arr = np.array(values, dtype=np.float64)
    arr.flags.writeable = False
    return arr

def _run_parallel_networks(worker_fn: Callable[[int], _T], child_seeds: Sequence[int]) -> list[_T]:
    """Entraîne séquentiellement chaque réseau indépendant afin d'éviter la contention OpenBLAS sous Windows."""
    return [worker_fn(s) for s in child_seeds]

class PoissonNeuralNetworkFrequencyModel(FrequencyModel):
    """Réseau de neurones de Poisson pour la fréquence des sinistres, avec l'exposition en offset.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        hidden_layers: Nombre de neurones de chaque couche cachée.
        activation: Fonction d'activation des couches cachées (`"tanh"` ou `"sigmoid"`).
        numeric_scaling: Normalisation des variables continues (`"standard"` : centrée-réduite, `"symmetric"` : [-1, 1], `"minmax"` : [0, 1]).
        optimizer: Méthode de descente (`"adam"` ou `"momentum"`).
        learning_rate: Pas de la descente de gradient (> 0).
        momentum: Coefficient d'inertie de la méthode du moment, dans [0, 1).
        batch_size: Nombre de polices par lot (>= 1).
        max_epochs: Nombre d'époques maximal (ou fixe sans validation) (>= 1).
        patience: Nombre d'époques sans amélioration avant l'arrêt anticipé (>= 1).
        l2_penalty: Pénalité L2 sur les poids, hors biais (>= 0).
        validation_fraction: Part des polices réservée à la validation dans (0, 1), ou `None` pour entraîner sur tout l'échantillon pendant `max_epochs` époques.
        n_networks: Nombre de réseaux moyennés (>= 1).
        geo_granularity: Granularité géographique exposée en entrée : `"region"` (défaut),
            `"province_region"`, `"all"` (région, province et code postal) ou `"raw"` (code postal seul).
        min_category_exposure: Exposition minimale d'une modalité conservée séparément (>= 0).
        random_state: Graine aléatoire (>= 0 ou `None`).
        include_risk_year: Si `True`, inclut l'exercice comme variable explicative.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
        base_model: Modèle d'une phase précédente utilisé en offset.
        output_init: Initialisation des poids de sortie (`"random"` ou `"zero"` pour partir exactement du modèle de base).

    Raises:
        ValueError: Si un hyperparamètre est invalide.
    """

    objective: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _backend: Optional[Mapping[str, Any]]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        hidden_layers: Sequence[int] = (10,),
        activation: str = "tanh",
        numeric_scaling: str = "standard",
        optimizer: str = "adam",
        learning_rate: float = 0.003,
        momentum: float = 0.9,
        batch_size: int = 1024,
        max_epochs: int = 300,
        patience: int = 20,
        l2_penalty: float = 0.0,
        validation_fraction: Optional[float] = 0.15,
        n_networks: int = 1,
        geo_granularity: GeoGranularity = "region",
        min_category_exposure: float = 500.0,
        random_state: Optional[int] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        output_init: str = "random",
    ) -> None:
        """Initialise le modèle de réseau de neurones et valide ses hyperparamètres."""
        if features is None and isinstance(phase, ModelingPhase):
            features = cumulative_phase_features(phase) if base_model is None else PHASE_FEATURES[phase]
        super().__init__(phase, features, include_risk_year=include_risk_year, reference_prediction_year=reference_prediction_year, base_model=base_model)
        self._hidden_layers = tuple(hidden_layers) if isinstance(hidden_layers, Sequence) and not isinstance(hidden_layers, str) else hidden_layers
        self._activation = activation
        self._numeric_scaling = numeric_scaling
        self._optimizer = optimizer
        self._learning_rate = learning_rate
        self._momentum = momentum
        self._batch_size = batch_size
        self._max_epochs = max_epochs
        self._patience = patience
        self._l2_penalty = l2_penalty
        self._validation_fraction = validation_fraction
        self._n_networks = n_networks
        self._geo_granularity = geo_granularity
        self._min_category_exposure = min_category_exposure
        self._random_state = random_state
        self._output_init = output_init
        self._backend = None
        if not self._rep_ok():
            raise ValueError(f"invalid hyperparameters for {type(self).__name__}")

    @property
    def geo_granularity(self) -> str:
        """Granularité géographique exposée aux couches d'entrée."""
        return self._geo_granularity

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres du réseau."""
        return {
            "hidden_layers": self._hidden_layers,
            "activation": self._activation,
            "numeric_scaling": self._numeric_scaling,
            "optimizer": self._optimizer,
            "learning_rate": self._learning_rate,
            "momentum": self._momentum,
            "batch_size": self._batch_size,
            "max_epochs": self._max_epochs,
            "patience": self._patience,
            "l2_penalty": self._l2_penalty,
            "validation_fraction": self._validation_fraction,
            "n_networks": self._n_networks,
            "geo_granularity": self._geo_granularity,
            "min_category_exposure": self._min_category_exposure,
            "random_state": self._random_state,
            "output_init": self._output_init,
        }

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonNeuralNetworkFrequencyModel must be fitted first")
        return self._backend

    def _volume(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le volume de chaque police : exposition fois prédiction du modèle de base."""
        return np.exp(np.asarray(self._total_log_offset(dataset), dtype=np.float64))

    def _columns(self, dataset: PolicyDataset) -> tuple[str, ...]:
        """Renvoie les colonnes utilisées avec la géographie dérivée, l'exercice en dernier s'il est retenu."""
        columns: list[str] = []
        for f in self._features:
            if f == YEAR_COLUMN:
                continue
            columns.extend(_GEO_COLUMNS[self._geo_granularity] if f == _GEO_SOURCE else (f,))
        if (self._include_risk_year or YEAR_COLUMN in self._features) and np.unique(dataset.column_array(YEAR_COLUMN)).size > 1:
            columns.append(YEAR_COLUMN)
        return tuple(dict.fromkeys(columns))

    def _raw_values(self, dataset: PolicyDataset, columns: Sequence[str], *, fitting: bool) -> dict[str, Any]:
        """Lit les colonnes brutes : `(modalites_uniques, indices)` pour les catégorielles et l'exercice, réels sinon."""
        raw: dict[str, Any] = {}
        for col in columns:
            if col == YEAR_COLUMN:
                raw[col] = _factorize_column(dataset, col, years=self._effective_risk_years(dataset, fitting=fitting))
            elif _is_cat_column(col):
                raw[col] = _factorize_column(dataset, col)
            else:
                raw[col] = np.asarray(dataset.column_array(col), dtype=np.float64)
        return raw

    def _learn_schema(self, raw: Mapping[str, Any], columns: Sequence[str], exposures: np.ndarray) -> dict[str, Any]:
        """Fige les paramètres de normalisation des variables continues et les modalités des variables catégorielles."""
        scaling: dict[str, tuple[float, float, float, str, bool]] = {}
        levels: dict[str, tuple[str, ...]] = {}
        references: dict[str, str] = {}
        names: list[str] = []
        for col in columns:
            values = raw[col]
            if isinstance(values, tuple):
                u_labels, inverse = values
                cnt_u = np.bincount(inverse, minlength=len(u_labels))
                expo_u = np.bincount(inverse, weights=exposures, minlength=len(u_labels))
                expo_map: dict[str, float] = {}
                for lbl, cnt, e in zip(u_labels, cnt_u.tolist(), expo_u.tolist()):
                    if cnt > 0:
                        expo_map[lbl] = expo_map.get(lbl, 0.0) + e
                lv_list = sorted(expo_map)
                kept = [l for l in lv_list if expo_map[l] >= self._min_category_exposure or col == YEAR_COLUMN]
                if not kept:
                    # Aucune modalité assez exposée : toutes sont gardées, sans regroupement.
                    kept = list(lv_list)
                if len(kept) < len(lv_list):
                    kept.append(_RARE_LEVEL)
                expo_kept = {l: float(expo_map[l]) for l in kept if l != _RARE_LEVEL}
                reference = max(expo_kept, key=lambda l: (expo_kept[l], l))
                references[col] = reference
                levels[col] = tuple(l for l in kept if l != reference)
                names.extend(f"{col}[{l}]" for l in levels[col])
            else:
                finite = values[np.isfinite(values)]
                med = float(np.median(finite)) if finite.size else 0.0
                gated = col in STRUCTURAL_MISSING
                if not finite.size or bool(np.all((finite == 0.0) | (finite == 1.0))):
                    # Les indicatrices binaires (0/1) restent codées en {0, 1} comme les modalités catégorielles.
                    scaling[col] = (med, 0.0, 1.0, "binary", gated)
                elif self._numeric_scaling == "standard":
                    center = float(finite.mean())
                    std = float(finite.std())
                    scaling[col] = (med, center, std if std > 1e-12 else 1.0, "standard", gated)
                else:
                    lo, hi = float(finite.min()), float(finite.max())
                    span = hi - lo if hi > lo else 1.0
                    scaling[col] = (med, lo, span, self._numeric_scaling, gated)
                names.append(col)
        return {"columns": tuple(columns), "scaling": MappingProxyType(scaling), "levels": MappingProxyType(levels), "references": MappingProxyType(references), "input_names": tuple(names)}

    @staticmethod
    def _design(raw: Mapping[str, Any], schema: Mapping[str, Any]) -> np.ndarray:
        """Construit la matrice d'entrée avec les variables continues normalisées, binaires et indicatrices."""
        blocks: list[np.ndarray] = []
        for col in schema["columns"]:
            values = raw[col]
            if col in schema["levels"]:
                if isinstance(values, tuple):
                    u_labels, inv = values
                    n_rows = inv.size
                else:
                    uniq_v, inv = np.unique(values, return_inverse=True)
                    u_labels = [str(v) for v in uniq_v.tolist()]
                    n_rows = values.size
                kept = schema["levels"][col]
                if not kept:
                    blocks.append(np.empty((n_rows, 0), dtype=np.float64))
                    continue
                # La modalité de référence reste connue : elle garde le vecteur nul.
                known = set(kept) | {schema.get("references", {}).get(col)}
                has_rare = _RARE_LEVEL in kept
                col_of = {lvl: idx for idx, lvl in enumerate(kept)}
                col_pos = np.full(len(u_labels), -1, dtype=np.int64)
                for u_idx, raw_lvl in enumerate(u_labels):
                    lvl = raw_lvl if (raw_lvl in known or not has_rare) else _RARE_LEVEL
                    if lvl in col_of:
                        col_pos[u_idx] = col_of[lvl]
                block = np.zeros((n_rows, len(kept)), dtype=np.float64)
                row_col = col_pos[inv]
                valid = np.flatnonzero(row_col >= 0)
                if valid.size:
                    block[valid, row_col[valid]] = 1.0
                blocks.append(block)
            else:
                sc = schema["scaling"][col]
                med, loc, scale = sc[0], sc[1], sc[2]
                mode = sc[3] if len(sc) > 3 else "minmax"
                gated = bool(sc[4]) if len(sc) > 4 else False
                finite_mask = np.isfinite(values)
                filled = np.where(finite_mask, values, med)
                if mode == "binary":
                    col_vec = np.clip(filled, 0.0, 1.0)
                elif mode == "standard":
                    col_vec = np.clip((filled - loc) / scale, -5.0, 5.0)
                elif mode == "symmetric":
                    col_vec = np.clip(2.0 * (filled - loc) / scale - 1.0, -2.0, 2.0)
                else:
                    # Compatible avec l'ancien format à 3 éléments (med, lo, hi).
                    denom = (scale - loc) if len(sc) == 3 else scale
                    col_vec = np.clip((filled - loc) / denom, -0.5, 1.5)
                if gated:
                    col_vec = np.where(finite_mask, col_vec, 0.0)
                blocks.append(col_vec[:, None])
        return np.hstack(blocks)

    def _prepare_fit_arrays(self, prepared_dataset: PolicyDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
        """Extrait et prépare les tableaux d'entraînement en lecture seule."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonNeuralNetworkFrequencyModel")
        volumes = self._volume(prepared_dataset)
        columns = self._columns(prepared_dataset)
        raw = self._raw_values(prepared_dataset, columns, fitting=True)
        schema = self._learn_schema(raw, columns, np.asarray(self._exposure(prepared_dataset), dtype=np.float64))
        x = self._design(raw, schema)
        log_v = np.log(volumes)
        x.flags.writeable = False
        y.flags.writeable = False
        log_v.flags.writeable = False
        return y, volumes, log_v, schema, x

    def _build_backend(
        self,
        schema: Mapping[str, Any],
        networks: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...],
        traces: tuple[Mapping[str, Any], ...],
        volumes: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
    ) -> dict[str, Any]:
        """Assemble les résultats d'un ensemble de réseaux ajustés."""
        backend: dict[str, Any] = {**schema, "activation": self._activation, "networks": networks, "traces": traces}
        mu_raw = volumes * np.mean([np.exp(np.clip(_forward(ws, x, self._activation)[0], -30.0, 30.0)) for ws in networks], axis=0)
        backend["balance_factor"] = float(y.sum() / mu_raw.sum())
        mu = np.maximum(backend["balance_factor"] * mu_raw, 1e-12)
        n = int(y.size)
        m = int(sum(w.size + b.size for w, b in networks[0]))
        n_total_params = len(networks) * m
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        backend["train_mean_deviance"] = mean_poisson_deviance(y, mu)
        backend["train_deviance"] = float(n * backend["train_mean_deviance"])
        backend["log_likelihood"] = loglik
        backend["aic"] = float(2.0 * n_total_params - 2.0 * loglik)
        backend["bic"] = float(math.log(max(n, 1)) * n_total_params - 2.0 * loglik)
        backend["n_weights"] = m
        backend["n_total_params"] = n_total_params
        return backend

    def _run_training(
        self,
        x: np.ndarray,
        y: np.ndarray,
        log_v: np.ndarray,
        rng: np.random.Generator,
        *,
        checkpoints: Optional[frozenset[int]] = None,
        held: Optional[np.ndarray] = None,
        max_epochs_override: Optional[int] = None,
        record_path: bool = True,
    ) -> Any:
        """Exécute la descente de gradient pour un réseau et collecte optionnellement des points d'époque."""
        if held is None:
            held = np.zeros(y.size, dtype=bool) if self._validation_fraction is None else _stratified_holdout(y, self._validation_fraction, rng)
        xf, yf, lf = (x, y, log_v) if not bool(held.any()) else (x[~held], y[~held], log_v[~held])
        xv, yv, lv = x[held], y[held], log_v[held]
        weights = _init_weights(x.shape[1], self._hidden_layers, math.log(yf.sum() / np.exp(lf).sum()), rng)
        if self._output_init == "zero":
            weights[-1] = (np.zeros_like(weights[-1][0]), weights[-1][1])
        moments = [(np.zeros_like(w), np.zeros_like(b), np.zeros_like(w), np.zeros_like(b)) for w, b in weights]

        need_eval = bool(yv.size) or record_path
        xe, ye, le = (xv, yv, lv) if yv.size else (xf, yf, lf)
        scorer_eval = _PoissonDevianceScorer(ye) if need_eval else None
        eval_buf = np.empty_like(ye, dtype=np.float64) if need_eval else None

        def valid_dev(ws: Sequence[tuple[np.ndarray, np.ndarray]]) -> float:
            """Calcule la déviance moyenne sur l'échantillon de validation ou, à défaut, d'entraînement."""
            assert scorer_eval is not None and eval_buf is not None
            return scorer_eval.from_eta(_forward(ws, xe, self._activation)[0] + le, buf=eval_buf)

        snapshots: dict[int, tuple[tuple[tuple[np.ndarray, np.ndarray], ...], Mapping[str, Any]]] = {}
        if checkpoints is not None and 0 in checkpoints:
            snapshots[0] = (_freeze_weights(weights), MappingProxyType({"best_epoch": 0, "validation_mean_deviance": math.nan, "validation_path": _freeze_array(()), "uses_holdout": False}))

        max_epochs = max(checkpoints) if checkpoints is not None else (self._max_epochs if max_epochs_override is None else int(max_epochs_override))
        has_valid = bool(yv.size)
        best = [(w.copy(), b.copy()) for w, b in weights] if (checkpoints is None and has_valid) else []
        best_dev, best_epoch, step, path = (valid_dev(weights) if (checkpoints is None and need_eval) else math.nan), 0, 0, []

        for epoch in range(1, max_epochs + 1):
            order = rng.permutation(yf.size)
            for start in range(0, yf.size, self._batch_size):
                idx = order[start : start + self._batch_size]
                step += 1
                _sgd_step(
                    weights, moments, xf[idx], yf[idx], lf[idx], step,
                    self._activation, self._l2_penalty, self._optimizer, self._learning_rate, self._momentum,
                )
            dev = valid_dev(weights) if need_eval else math.nan
            if record_path or has_valid:
                path.append(dev)
            if checkpoints is not None:
                if epoch in checkpoints:
                    snapshots[epoch] = (
                        _freeze_weights(weights),
                        MappingProxyType({"best_epoch": epoch, "validation_mean_deviance": math.nan, "validation_path": _freeze_array(path), "uses_holdout": False}),
                    )
            elif not has_valid:
                best_dev, best_epoch = dev, epoch
            elif dev < best_dev:
                best, best_dev, best_epoch = [(w.copy(), b.copy()) for w, b in weights], dev, epoch
            elif epoch - best_epoch >= self._patience:
                break

        if checkpoints is not None:
            return snapshots
        if not has_valid:
            best = [(w.copy(), b.copy()) for w, b in weights]
        frozen_best = list(_freeze_weights(best))
        trace = _freeze_array(path)
        return frozen_best, {"best_epoch": best_epoch, "validation_mean_deviance": best_dev if has_valid else math.nan, "validation_path": trace, "uses_holdout": has_valid}

    def _train_one(
        self,
        x: np.ndarray,
        y: np.ndarray,
        log_v: np.ndarray,
        rng: np.random.Generator,
        *,
        held: Optional[np.ndarray] = None,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
        """Ajuste un réseau avec arrêt anticipé et renvoie les meilleurs poids ainsi que la trajectoire."""
        return self._run_training(x, y, log_v, rng, checkpoints=None, held=held)

    def _network_mean(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la moyenne des fréquences annuelles des réseaux, avant équilibrage."""
        be = self._require_fitted()
        return np.mean([np.exp(np.clip(_forward(ws, x, be["activation"])[0], -30.0, 30.0)) for ws in be["networks"]], axis=0)

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le ou les réseaux sur les polices d'entraînement."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonNeuralNetworkFrequencyModel")
        volumes = self._volume(prepared_dataset)
        columns = self._columns(prepared_dataset)
        raw = self._raw_values(prepared_dataset, columns, fitting=True)
        exposures = np.asarray(self._exposure(prepared_dataset), dtype=np.float64)
        rng = np.random.default_rng(self._random_state)
        if self._validation_fraction is None:
            held = np.zeros(y.size, dtype=bool)
            schema = self._learn_schema(raw, columns, exposures)
        else:
            held = _stratified_holdout(y, self._validation_fraction, rng)
            fit_rows = np.flatnonzero(~held)
            fit_raw = {
                col: ((val[0], val[1][fit_rows]) if isinstance(val, tuple) else val[fit_rows])
                for col, val in raw.items()
            }
            schema = self._learn_schema(fit_raw, columns, exposures[fit_rows])
        x = self._design(raw, schema)
        log_v = np.log(volumes)
        x.flags.writeable = False
        y.flags.writeable = False
        log_v.flags.writeable = False
        child_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(self._n_networks)]
        with _threadpool_limits(limits=1):
            results = _run_parallel_networks(lambda s: self._train_one(x, y, log_v, np.random.default_rng(s), held=held), child_seeds)
            traces = tuple(MappingProxyType(trace) for _, trace in results)
            if bool(held.any()):
                # Réajuste sur 100 % des données pour le nombre d'époques retenu par l'arrêt anticipé.
                schema = self._learn_schema(raw, columns, exposures)
                x_full = self._design(raw, schema)
                x_full.flags.writeable = False
                no_held = np.zeros(y.size, dtype=bool)
                refit_specs = [(s, int(t["best_epoch"])) for s, t in zip(child_seeds, traces)]
                refit_results = _run_parallel_networks(
                    lambda item: self._run_training(
                        x_full, y, log_v, np.random.default_rng(item[0]),
                        checkpoints=None, held=no_held, max_epochs_override=item[1], record_path=False,
                    ),
                    refit_specs,
                )
                networks = tuple(tuple(ws) for ws, _ in refit_results)
                backend = self._build_backend(schema, networks, traces, volumes, y, x_full)
            else:
                networks = tuple(tuple(ws) for ws, _ in results)
                backend = self._build_backend(schema, networks, traces, volumes, y, x)
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend))

    def fit_epoch_checkpoints(self, dataset: PolicyDataset, epochs_list: Sequence[int]) -> dict[int, Self]:
        """Entraîne l'ensemble une seule fois jusqu'à `max(epochs_list)` et renvoie un modèle figé à chaque point d'époque.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            epochs_list: Nombres d'époques fixes demandés (>= 0) ; `validation_fraction` doit être `None`.

        Returns:
            Dictionnaire associant chaque nombre d'époques au modèle ajusté correspondant, équivalent à un appel séparé à `fit()` pour chaque époque.

        Raises:
            ValueError: Si `validation_fraction` n'est pas `None` ou si `epochs_list` est invalide.
        """
        if self._validation_fraction is not None:
            raise ValueError("fit_epoch_checkpoints requires validation_fraction=None")
        if not isinstance(epochs_list, Sequence) or isinstance(epochs_list, (str, bytes)) or not epochs_list:
            raise ValueError("epochs_list must be a non-empty sequence of non-negative integers")
        if not all(_is_int(ep, 0) for ep in epochs_list):
            raise ValueError("all entries in epochs_list must be integers >= 0")

        requested = tuple(dict.fromkeys(epochs_list))
        targets = frozenset(requested)
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        y, volumes, log_v, schema, x = working_self._prepare_fit_arrays(subset)
        rng = np.random.default_rng(working_self._random_state)
        child_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(working_self._n_networks)]
        with _threadpool_limits(limits=1):
            per_net = _run_parallel_networks(
                lambda s: working_self._run_training(x, y, log_v, np.random.default_rng(s), checkpoints=targets, record_path=False),
                child_seeds,
            )
        out: dict[int, Self] = {}
        for ep in requested:
            nets = tuple(res[ep][0] for res in per_net)
            traces = tuple(res[ep][1] for res in per_net)
            backend = working_self._build_backend(schema, nets, traces, volumes, y, x)
            fitted = working_self._fitted_copy(subset, _max_epochs=int(ep), _backend=MappingProxyType(backend))
            out[ep] = self._check_fitted_instance(fitted, dataset, n_before)
        return out

    @staticmethod
    def predict_checkpoints(
        models: Mapping[int, PoissonNeuralNetworkFrequencyModel],
        dataset: PolicyDataset,
    ) -> dict[int, np.ndarray]:
        """Prédit les sinistres attendus de chaque point d'époque en n'encodant `dataset` qu'une seule fois.

        Args:
            models: Dictionnaire `{epoque: modele}` issu de `fit_epoch_checkpoints`.
            dataset: Polices à prédire.

        Returns:
            Dictionnaire `{epoque: sinistres_attendus}` ordonné par époque croissante.
        """
        if not models:
            return {}
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("Cannot predict on an empty PolicyDataset.")
        ordered = sorted(models.items())
        last = ordered[-1][1]
        be_ref = last._require_fitted()
        x = last._design(last._raw_values(dataset, be_ref["columns"], fitting=False), be_ref)
        volumes = last._volume(dataset)
        return {
            ep: model._require_fitted()["balance_factor"] * volumes * model._network_mean(x)
            for ep, model in ordered
        }

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        be = self._require_fitted()
        x = self._design(self._raw_values(dataset, be["columns"], fitting=False), be)
        return be["balance_factor"] * self._volume(dataset) * self._network_mean(x)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un dictionnaire récapitulatif des diagnostics du réseau de neurones.

        Returns:
            Dictionnaire exposant `n_weights`, `train_deviance`, `train_mean_deviance`,
            `log_likelihood`, `aic`, `bic`, `balance_factor`, `best_epochs` et
            `validation_mean_deviances`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore ajusté.
        """
        be = self._require_fitted()
        traces = be["traces"]
        return {
            "n_weights": int(be["n_weights"]),
            "n_total_params": int(be.get("n_total_params", be["n_weights"])),
            "train_deviance": float(be["train_deviance"]),
            "train_mean_deviance": float(be["train_mean_deviance"]),
            "log_likelihood": float(be["log_likelihood"]),
            "aic": float(be["aic"]),
            "bic": float(be["bic"]),
            "balance_factor": float(be["balance_factor"]),
            "best_epochs": tuple(int(t["best_epoch"]) for t in traces),
            "validation_mean_deviances": tuple(float(t["validation_mean_deviance"]) for t in traces),
        }

    def partial_dependence(self, dataset: PolicyDataset, feature: str, grid: Optional[Sequence[Any]] = None, *, max_rows: int = 20000, random_state: int = 0) -> pd.DataFrame:
        """Calcule la dépendance partielle de la fréquence annuelle à une variable.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée.
            grid: Valeurs (ou modalités) à évaluer ; toutes les valeurs observées par défaut.
            max_rows: Nombre maximal de polices tirées pour la moyenne.
            random_state: Graine du tirage des polices.

        Returns:
            Tableau contenant les colonnes `value` et `annual_frequency`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si la variable n'est pas utilisée par le réseau.
        """
        be = self._require_fitted()
        if feature not in be["columns"]:
            raise KeyError(f"unknown feature {feature!r}; available: {list(be['columns'])}")
        if dataset.size() > max_rows:
            dataset = dataset.subset_by_indices(np.sort(np.random.default_rng(random_state).choice(dataset.size(), size=max_rows, replace=False)))
        raw = self._raw_values(dataset, be["columns"], fitting=False)
        categorical = _is_cat_column(feature)
        if grid is None:
            if categorical:
                u_labels, inv = raw[feature]
                cnts = np.bincount(inv, minlength=len(u_labels))
                grid = sorted({lbl for lbl, c in zip(u_labels, cnts.tolist()) if c > 0})
            else:
                grid = np.unique(raw[feature][np.isfinite(raw[feature])]).tolist()
        x_base = self._design(raw, be)
        offset = 0
        feat_width = 0
        for col in be["columns"]:
            width = len(be["levels"][col]) if col in be["levels"] else 1
            if col == feature:
                feat_width = width
                break
            offset += width
        feat_schema = {**be, "columns": (feature,)}
        xg = x_base.copy()
        single_val = np.empty(1, dtype=object if categorical else np.float64)
        has_base = self._base_model is not None
        cached_base_log: Optional[np.ndarray] = None
        geo_rep: Optional[dict[str, tuple[tuple[int, ...], tuple[float, ...]]]] = None
        if has_base:
            assert self._base_model is not None
            base_feats = set(self._base_model.features)
            if feature in _DERIVED_CATEGORICAL and _GEO_SOURCE in base_feats:
                fn = _region if feature == _GEO_REGION else _province
                pcs_all = np.asarray(dataset.column_array(_GEO_SOURCE), dtype=np.int64)
                expo_all = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
                uniq_pcs, inv = np.unique(pcs_all, return_inverse=True)
                expo_by_pc = np.bincount(inv, weights=expo_all, minlength=uniq_pcs.size)
                grouped: dict[str, list[tuple[int, float]]] = {}
                for pc, lbl, w in zip(uniq_pcs.tolist(), fn(uniq_pcs).tolist(), expo_by_pc.tolist()):
                    grouped.setdefault(str(lbl), []).append((int(pc), float(w)))
                geo_rep = {}
                for lbl, items in grouped.items():
                    total_w = sum(w for _, w in items)
                    if total_w > 0.0:
                        geo_rep[lbl] = (tuple(pc for pc, _ in items), tuple(w / total_w for _, w in items))
                    else:
                        geo_rep[lbl] = (tuple(pc for pc, _ in items), tuple(1.0 / len(items) for _ in items))
            else:
                affects_base = (feature in base_feats) or (feature == YEAR_COLUMN and self._base_model.include_risk_year)
                if not affects_base:
                    cached_base_log = np.asarray(self._base_log_offset(dataset), dtype=np.float64)
        rows = []
        for value in grid:
            single_val[0] = level_label(value) if categorical else float(value)
            encoded_col = self._design({feature: single_val}, feat_schema)[0]
            xg[:, offset:offset + feat_width] = encoded_col
            freq = be["balance_factor"] * self._network_mean(xg)
            if has_base:
                if cached_base_log is not None:
                    base_log = cached_base_log
                elif feature == YEAR_COLUMN:
                    base_log = np.asarray(self._base_log_offset(dataset.with_risk_year(int(value))), dtype=np.float64)
                elif feature in _DERIVED_CATEGORICAL and geo_rep is not None:
                    entry = geo_rep.get(level_label(value))
                    if entry is None:
                        base_log = np.asarray(self._base_log_offset(dataset), dtype=np.float64)
                    else:
                        pcs_g, w_g = entry
                        n_ds = dataset.size()
                        if len(pcs_g) == 1:
                            base_log = np.asarray(
                                self._base_log_offset(dataset._with_col_overrides({_GEO_SOURCE: np.full(n_ds, pcs_g[0], dtype=np.int64)})),
                                dtype=np.float64,
                            )
                        else:
                            acc = np.zeros(n_ds, dtype=np.float64)
                            for pc, w in zip(pcs_g, w_g):
                                acc += w * np.exp(
                                    np.asarray(
                                        self._base_log_offset(dataset._with_col_overrides({_GEO_SOURCE: np.full(n_ds, pc, dtype=np.int64)})),
                                        dtype=np.float64,
                                    )
                                )
                            base_log = np.log(np.maximum(acc, 1e-300))
                else:
                    raw_arr = dataset.column_array(feature)
                    if raw_arr.dtype.kind in ("U", "S", "O"):
                        fill_arr = np.full(dataset.size(), level_label(value), dtype=object)
                        base_log = np.asarray(self._base_log_offset(dataset._with_col_overrides({feature: fill_arr})), dtype=np.float64)
                    elif feature == "driv_y_add_flg":
                        lbl = level_label(value)
                        v_num = np.nan if lbl == _MISSING_LEVEL else float(lbl)
                        fill_arr = np.full(dataset.size(), v_num, dtype=np.float64)
                        base_log = np.asarray(self._base_log_offset(dataset._with_col_overrides({feature: fill_arr})), dtype=np.float64)
                    else:
                        try:
                            v_float = float(value)
                        except (TypeError, ValueError):
                            base_log = np.asarray(self._base_log_offset(dataset), dtype=np.float64)
                        else:
                            fill_arr = np.full(dataset.size(), v_float, dtype=np.float64)
                            base_log = np.asarray(self._base_log_offset(dataset._with_col_overrides({feature: fill_arr})), dtype=np.float64)
                freq = freq * np.exp(base_log)
            rows.append({"value": value, "annual_frequency": float(freq.mean())})
        return pd.DataFrame(rows)

    def _rep_ok(self) -> bool:
        """Vérifie les hyperparamètres du réseau puis ceux de la classe parente."""
        hidden = getattr(self, "_hidden_layers", (1,))
        min_epochs = 0 if getattr(self, "_is_fitted", False) else 1
        if not (
            isinstance(hidden, tuple) and len(hidden) >= 1 and all(_is_int(h, 1) for h in hidden)
            and getattr(self, "_activation", "tanh") in _ACTIVATIONS
            and getattr(self, "_numeric_scaling", "standard") in _SCALINGS
            and getattr(self, "_optimizer", "adam") in _OPTIMIZERS
            and getattr(self, "_output_init", "random") in _OUTPUT_INITS
            and _is_real(getattr(self, "_learning_rate", 0.001), 0.0, low_open=True)
            and _is_real(getattr(self, "_momentum", 0.9), 0.0, 1.0, high_open=True)
            and _is_int(getattr(self, "_batch_size", 1), 1)
            and _is_int(getattr(self, "_max_epochs", 1), min_epochs)
            and _is_int(getattr(self, "_patience", 1), 1)
            and _is_real(getattr(self, "_l2_penalty", 0.0), 0.0)
            and (getattr(self, "_validation_fraction", 0.15) is None or _is_real(self._validation_fraction, 0.0, 1.0, low_open=True, high_open=True))
            and _is_int(getattr(self, "_n_networks", 1), 1)
            and getattr(self, "_geo_granularity", "region") in _GEO_COLUMNS
            and _is_real(getattr(self, "_min_category_exposure", 0.0), 0.0)
            and (getattr(self, "_random_state", None) is None or _is_int(self._random_state, 0))
        ):
            return False
        if not super()._rep_ok():
            return False
        backend = getattr(self, "_backend", None)
        if not self._is_fitted:
            return backend is None
        return (
            isinstance(backend, Mapping)
            and len(backend.get("networks", ())) == self._n_networks
            and math.isfinite(backend["balance_factor"])
            and backend["balance_factor"] > 0.0
        )

NeuralNetFrequencyModel = PoissonNeuralNetworkFrequencyModel
