"""Analyses de dépendance et de colinéarité entre variables explicatives (Pearson, Spearman, V de Cramér et ACP)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
from scipy.stats import rankdata

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError
from actuarial_pricing.modeling.base import CATEGORICAL_FEATURES

__all__ = [
    "CorrelationMatrixResult",
    "DEFAULT_CRAMERS_CATEGORICAL_FEATURES",
    "DEFAULT_CRAMERS_NUMERIC_FEATURES",
    "DEFAULT_NUMERICAL_FEATURES",
    "DEFAULT_PCA_FEATURES",
    "audit_driver_age_by_year",
    "compute_correlation_matrix",
    "compute_cramers_v_matrix",
    "compute_pca_diagnostics",
    "compute_pearson_matrix",
    "compute_spearman_matrix",
]

DEFAULT_NUMERICAL_FEATURES: Final[tuple[str, ...]] = (
    "veh_age",
    "veh_power",
    "veh_value",
    "veh_weight",
    "veh_seats",
    "veh_years_claim_free",
    "cont_seniority",
    "driv_m_age",
    "driv_y_age",
)

DEFAULT_CRAMERS_CATEGORICAL_FEATURES: Final[tuple[str, ...]] = (
    "veh_fuel",
    "veh_make",
    "veh_type",
    "veh_use",
    "geo_postcode_2digits",
    "driv_y_add_flg",
    "admi_risk_year",
)

DEFAULT_CRAMERS_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "driv_m_age",
    "veh_age",
    "veh_power",
    "veh_value",
)

DEFAULT_PCA_FEATURES: Final[tuple[str, ...]] = (
    "veh_power",
    "veh_weight",
    "veh_value",
    "veh_age",
    "driv_m_age",
    "cont_seniority",
)

def _is_clean_str(x: object) -> bool:
    """Renvoie True si `x` est une chaîne non vide sans espaces superflus aux extrémités."""
    return isinstance(x, str) and bool(x) and x == x.strip()

@dataclass(frozen=True)
class CorrelationMatrixResult:
    """Résultat d'un calcul de matrice de corrélation ou d'association entre variables.

    Args:
        feature_names: Noms des variables correspondant aux lignes et colonnes.
        matrix: Matrice carrée symétrique (k, k) à valeurs dans [-1.0, 1.0].
    """

    feature_names: tuple[str, ...]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        """Stocke une copie en lecture seule de la matrice."""
        if isinstance(self.matrix, np.ndarray):
            arr = np.array(self.matrix, copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, "matrix", arr)

    def _rep_ok(self) -> bool:
        """Vérifie que les noms de variables sont uniques et que la matrice est carrée et symétrique."""
        if not isinstance(self.feature_names, tuple) or len(self.feature_names) == 0:
            return False
        if not all(_is_clean_str(name) for name in self.feature_names):
            return False
        if len(set(self.feature_names)) != len(self.feature_names):
            return False
        if not isinstance(self.matrix, np.ndarray) or self.matrix.ndim != 2:
            return False
        if not np.issubdtype(self.matrix.dtype, np.number) or np.issubdtype(self.matrix.dtype, np.bool_):
            return False
        n = len(self.feature_names)
        if self.matrix.shape != (n, n):
            return False
        if not bool(np.all(np.isfinite(self.matrix))):
            return False
        if not bool(np.all((self.matrix >= -1.0) & (self.matrix <= 1.0))):
            return False
        if not bool(np.allclose(self.matrix, self.matrix.T, rtol=1e-12, atol=1e-12)):
            return False
        return True

def _validate_col_names(cols: Sequence[str], param_name: str) -> tuple[str, ...]:
    """Vérifie qu'une séquence de noms de colonnes est non vide et sans doublons."""
    if isinstance(cols, (str, bytes)) or not isinstance(cols, Sequence):
        raise TypeError(f"{param_name} must be a sequence of column names, not {type(cols).__name__}")
    resolved = tuple(cols)
    if not resolved:
        raise ValueError(f"{param_name} must be a non-empty sequence of column names.")
    if not all(_is_clean_str(c) for c in resolved):
        raise ValueError(f"{param_name} must contain non-empty, whitespace-stripped string column names.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{param_name} contains duplicate column names: {resolved}")
    return resolved

def _filter_non_degenerate(dataset: PolicyDataset, col_names: tuple[str, ...]) -> tuple[str, ...]:
    """Ignore les colonnes dégénérées ; lève une erreur si aucune colonne ne subsiste."""
    deg = dataset.degenerate_columns()
    filtered = tuple(c for c in col_names if c not in deg)
    if not filtered:
        raise ValueError(f"All requested columns are degenerate on this dataset: {col_names}")
    return filtered

def _resolve_weights(dataset: PolicyDataset, weights: str | np.ndarray | None) -> np.ndarray | None:
    """Renvoie le vecteur de poids (`None` pour des poids égaux, `"exposure"` pour `admi_risk_exposure`)."""
    if weights is None:
        return None
    if isinstance(weights, str):
        if weights.strip().lower() != "exposure":
            raise ValueError(f"weights must be None, 'exposure' or an array, got {weights!r}.")
        w = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    if w.shape != (dataset.size(),) or not np.all(np.isfinite(w) & (w >= 0.0)) or w.sum() <= 0.0:
        raise ValueError("weights must be a finite, non-negative vector of length dataset.size().")
    return w

def _weighted_ranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Calcule les rangs pondérés moyens en attribuant le milieu du poids cumulé aux ex aequo."""
    order = np.argsort(x, kind="mergesort")
    xs, ws = x[order], w[order]
    _, start = np.unique(xs, return_index=True)
    group_w = np.add.reduceat(ws, start)
    before = np.concatenate([[0.0], np.cumsum(group_w)[:-1]])
    mid = before + group_w / 2.0
    ranks_sorted = np.repeat(mid, np.diff(np.append(start, xs.size)))
    out = np.empty_like(ranks_sorted)
    out[order] = ranks_sorted
    return out

def _freeze_array(arr: np.ndarray) -> np.ndarray:
    """Renvoie une copie en lecture seule du tableau flottant."""
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out

def compute_correlation_matrix(
    dataset: PolicyDataset,
    columns: Sequence[str] | None = None,
    method: str = "spearman",
    *,
    weights: str | np.ndarray | None = None,
) -> CorrelationMatrixResult:
    """Calcule la matrice de corrélation (Pearson ou Spearman) sur les variables numériques.

    Args:
        dataset: Jeu de données non vide.
        columns: Noms des colonnes numériques à analyser (par défaut toutes les variables numériques).
        method: Méthode de corrélation, `"pearson"` ou `"spearman"`.
        weights: Pondération (`None`, `"exposure"` ou tableau de poids explicite).

    Returns:
        Objet `CorrelationMatrixResult` contenant la matrice symétrique de corrélation.

    Raises:
        TypeError: Si `dataset`, `columns` ou `method` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si la méthode ou la liste de colonnes est invalide.
        KeyError: Si une colonne demandée n'existe pas dans le jeu de données.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot compute correlation on an empty PolicyDataset.")
    if not isinstance(method, str):
        raise TypeError(f"method must be a str, got {type(method).__name__}")
    method_norm = method.strip().lower()
    if method_norm not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', got {method!r}.")

    target_cols = DEFAULT_NUMERICAL_FEATURES if columns is None else columns
    col_names = _validate_col_names(target_cols, "columns")

    for name in col_names:
        arr = dataset.column_array(name)
        if arr.dtype.kind == "U":
            raise ValueError(f"Column {name!r} is categorical/string and cannot be used for {method_norm} correlation.")

    col_names = _filter_non_degenerate(dataset, col_names)
    raw_arrays = [dataset.column_array(name).astype(np.float64) for name in col_names]
    w_all = _resolve_weights(dataset, weights)

    k = len(col_names)
    mat = np.eye(k, dtype=np.float64)
    for i in range(k):
        xi = raw_arrays[i]
        for j in range(i + 1, k):
            xj = raw_arrays[j]
            valid = ~(np.isnan(xi) | np.isnan(xj))
            if int(valid.sum()) < 2 or (w_all is not None and float(w_all[valid].sum()) <= 0.0):
                corr_val = 0.0
            else:
                wv = np.ones(int(valid.sum())) if w_all is None else w_all[valid]
                if method_norm == "spearman":
                    if w_all is None:
                        ui = rankdata(xi[valid], method="average")
                        uj = rankdata(xj[valid], method="average")
                    else:
                        ui = _weighted_ranks(xi[valid], wv)
                        uj = _weighted_ranks(xj[valid], wv)
                else:
                    ui = xi[valid]
                    uj = xj[valid]
                ui_c = ui - np.average(ui, weights=wv)
                uj_c = uj - np.average(uj, weights=wv)
                denom = float(np.sqrt(np.dot(wv * ui_c, ui_c) * np.dot(wv * uj_c, uj_c)))
                if denom <= 1e-15:
                    corr_val = 0.0
                else:
                    corr_val = float(np.clip(np.dot(wv * ui_c, uj_c) / denom, -1.0, 1.0))
            mat[i, j] = corr_val
            mat[j, i] = corr_val

    res = CorrelationMatrixResult(feature_names=col_names, matrix=mat)
    assert res._rep_ok()
    return res

def compute_pearson_matrix(
    dataset: PolicyDataset,
    numerical_cols: Sequence[str] | None = None,
    *,
    columns: Sequence[str] | None = None,
    weights: str | np.ndarray | None = None,
) -> CorrelationMatrixResult:
    """Calcule la matrice de corrélation linéaire de Pearson sur les colonnes numériques.

    Args:
        dataset: Jeu de données non vide.
        numerical_cols: Noms des colonnes numériques à analyser (optionnel).
        columns: Alias optionnel pour `numerical_cols`.
        weights: Pondération (`None`, `"exposure"` ou tableau de poids explicite).

    Returns:
        Objet `CorrelationMatrixResult` contenant la matrice symétrique de Pearson.
    """
    target_cols = columns if columns is not None else numerical_cols
    return compute_correlation_matrix(dataset, columns=target_cols, method="pearson", weights=weights)

def compute_spearman_matrix(
    dataset: PolicyDataset,
    numerical_cols: Sequence[str] | None = None,
    *,
    columns: Sequence[str] | None = None,
    weights: str | np.ndarray | None = None,
) -> CorrelationMatrixResult:
    """Calcule la matrice de corrélation des rangs de Spearman sur les colonnes numériques.

    Args:
        dataset: Jeu de données non vide.
        numerical_cols: Noms des colonnes numériques à analyser (optionnel).
        columns: Alias optionnel pour `numerical_cols`.
        weights: Pondération (`None`, `"exposure"` ou tableau de poids explicite).

    Returns:
        Objet `CorrelationMatrixResult` contenant la matrice symétrique de Spearman.
    """
    target_cols = columns if columns is not None else numerical_cols
    return compute_correlation_matrix(dataset, columns=target_cols, method="spearman", weights=weights)

def _discretize_column_for_cramers_v(
    arr: np.ndarray,
    col_name: str,
    n_bins: int,
    explicit_edges: Sequence[float] | None = None,
) -> np.ndarray:
    """Convertit une colonne en codes entiers (>= 0, ou -1 si NaN) pour le calcul du V de Cramér."""
    if explicit_edges is not None:
        if isinstance(explicit_edges, (str, bytes)) or not isinstance(explicit_edges, Sequence):
            raise TypeError(f"Bin edges for {col_name!r} must be a sequence of floats.")
        edges = [float(e) for e in explicit_edges]
        if len(edges) < 2 or not all(np.isfinite(edges)):
            raise ValueError(f"Bin edges for {col_name!r} must contain at least 2 finite values.")
        if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
            raise ValueError(f"Bin edges for {col_name!r} must be strictly increasing.")
        if arr.dtype.kind == "U":
            raise ValueError(f"Cannot discretize string column {col_name!r} with numeric bin edges.")
        f_arr = arr.astype(np.float64)
        nan_mask = np.isnan(f_arr)
        codes = np.full(len(f_arr), -1, dtype=np.int64)
        if (~nan_mask).any():
            codes[~nan_mask] = np.digitize(f_arr[~nan_mask], bins=edges[1:-1], right=False)
        return codes

    if (
        arr.dtype.kind == "U"
        or col_name in CATEGORICAL_FEATURES
        or col_name in ("admi_risk_year", "geo_postcode_2digits", "driv_y_add_flg")
    ):
        if arr.dtype.kind == "U":
            miss = np.isin(np.char.strip(arr), ["", "NA", "NaN", "nan", "null", "NULL", "N/A"])
            codes = np.full(len(arr), -1, dtype=np.int64)
            if (~miss).any():
                _, inv = np.unique(arr[~miss], return_inverse=True)
                codes[~miss] = inv.astype(np.int64)
            return codes
        f_arr = arr.astype(np.float64)
        nan_mask = np.isnan(f_arr)
        codes = np.full(len(f_arr), -1, dtype=np.int64)
        if (~nan_mask).any():
            tokens = np.char.mod("%.6g", f_arr[~nan_mask])
            _, inv = np.unique(tokens, return_inverse=True)
            codes[~nan_mask] = inv.astype(np.int64)
        return codes

    # Discrétisation automatique par quantiles pour les colonnes numériques continues
    f_arr = arr.astype(np.float64)
    nan_mask = np.isnan(f_arr)
    valid = f_arr[~nan_mask]
    codes = np.full(len(f_arr), -1, dtype=np.int64)
    if valid.size == 0:
        return codes
    quantiles = np.quantile(valid, np.linspace(0.0, 1.0, n_bins + 1))
    internal_edges = np.unique(quantiles)[1:-1]
    if internal_edges.size == 0:
        _, inv = np.unique(valid, return_inverse=True)
        codes[~nan_mask] = inv.astype(np.int64)
    else:
        codes[~nan_mask] = np.digitize(valid, bins=internal_edges, right=True)
    return codes

def _pairwise_cramers_v(
    codes_a: np.ndarray,
    codes_b: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Calcule le V de Cramér corrigé du biais dans [0, 1], avec pondération optionnelle."""
    valid = (codes_a >= 0) & (codes_b >= 0)
    if weights is not None:
        valid = valid & (weights > 0.0)
    n = int(valid.sum())
    if n < 2:
        return 0.0
    ca = codes_a[valid]
    cb = codes_b[valid]
    _, a_idx = np.unique(ca, return_inverse=True)
    _, b_idx = np.unique(cb, return_inverse=True)
    r = int(a_idx.max()) + 1 if a_idx.size else 0
    k = int(b_idx.max()) + 1 if b_idx.size else 0
    if r <= 1 or k <= 1:
        return 0.0

    obs = np.zeros((r, k), dtype=np.float64)
    if weights is None:
        np.add.at(obs, (a_idx, b_idx), 1.0)
        total_w = float(n)
        n_eff = float(n)
    else:
        w = weights[valid]
        total_w = float(w.sum())
        w_sq_sum = float(np.sum(w * w))
        if total_w <= 0.0 or w_sq_sum <= 0.0:
            return 0.0
        np.add.at(obs, (a_idx, b_idx), w)
        # Taille d'échantillon effective invariante au changement d'échelle des poids
        n_eff = (total_w * total_w) / w_sq_sum
        if n_eff <= 1.0:
            return 0.0

    props = obs / total_w
    row_sums = props.sum(axis=1, keepdims=True)
    col_sums = props.sum(axis=0, keepdims=True)
    expected = row_sums * col_sums
    nonzero = expected > 0.0
    phi2 = float(np.sum(((props[nonzero] - expected[nonzero]) ** 2) / expected[nonzero]))
    denom_n = max(n_eff - 1.0, 1.0)
    phi2_raw = phi2 - float((k - 1) * (r - 1)) / denom_n
    # Évite qu'un résidu d'arrondi flottant (~1e-16) ne soit amplifié en ~1e-8 par sqrt()
    if phi2_raw <= 1e-14 * max(1.0, phi2):
        return 0.0
    rcorr = float(r) - float((r - 1) ** 2) / denom_n
    kcorr = float(k) - float((k - 1) ** 2) / denom_n
    denom = min(kcorr - 1.0, rcorr - 1.0)
    if denom <= 1e-15:
        return 0.0
    v = float(np.sqrt(phi2_raw / denom))
    return float(np.clip(v, 0.0, 1.0))

def compute_cramers_v_matrix(
    dataset: PolicyDataset,
    categorical_cols: Sequence[str] | None = None,
    discretized_num_cols: Mapping[str, Sequence[float]] | int | None = None,
    *,
    include_discretized_numeric: bool = True,
    n_bins: int = 5,
    columns: Sequence[str] | None = None,
    extra_arrays: Mapping[str, np.ndarray] | None = None,
    weights: str | np.ndarray | None = None,
) -> CorrelationMatrixResult:
    """Calcule la matrice d'association du V de Cramér dans [0, 1].

    Args:
        dataset: Jeu de données non vide.
        categorical_cols: Noms des colonnes catégorielles ou numériques à inclure (optionnel).
        discretized_num_cols: Bornes de discrétisation explicites par colonne, ou nombre de classes.
        include_discretized_numeric: Si `True`, ajoute les variables continues discrétisées en quantiles.
        n_bins: Nombre de classes quantiles pour les variables numériques (>= 2).
        columns: Alias optionnel pour `categorical_cols`.
        extra_arrays: Colonnes calculées hors du jeu de données (ex. indicatrices `flg_*`).
        weights: Pondération (`None`, `"exposure"` ou tableau de poids explicite).

    Returns:
        Objet `CorrelationMatrixResult` contenant les coefficients V de Cramér dans [0.0, 1.0].

    Raises:
        TypeError: Si `dataset`, `include_discretized_numeric` ou `n_bins` n'a pas le bon type.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si la liste de colonnes fournie est vide, contient des doublons ou si `n_bins < 2`.
        KeyError: Si une colonne demandée est absente du jeu de données.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot compute Cramér's V matrix on an empty PolicyDataset.")
    if not isinstance(include_discretized_numeric, bool):
        raise TypeError(f"include_discretized_numeric must be a bool, got {type(include_discretized_numeric).__name__}")

    explicit_bins_map: Mapping[str, Sequence[float]] | None = None
    if isinstance(discretized_num_cols, int) and not isinstance(discretized_num_cols, bool):
        n_bins = discretized_num_cols
    elif isinstance(discretized_num_cols, bool):
        raise TypeError("n_bins / discretized_num_cols must not be a bool.")
    elif discretized_num_cols is not None:
        if not isinstance(discretized_num_cols, Mapping):
            raise TypeError("discretized_num_cols must be a Mapping[str, Sequence[float]] or int n_bins.")
        explicit_bins_map = discretized_num_cols

    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise TypeError(f"n_bins must be an int, got {type(n_bins).__name__}")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")

    user_cols = columns if columns is not None else categorical_cols
    if user_cols is None:
        base_cols = list(DEFAULT_CRAMERS_CATEGORICAL_FEATURES)
        if include_discretized_numeric:
            base_cols.extend(c for c in DEFAULT_CRAMERS_NUMERIC_FEATURES if c not in base_cols)
    else:
        base_cols = list(user_cols)

    extra_cols = [c for c in (explicit_bins_map or {}) if c not in base_cols]
    all_cols_seq = base_cols + extra_cols
    if not all_cols_seq:
        raise ValueError("At least one categorical or discretized numerical column must be provided.")
    col_names = _validate_col_names(all_cols_seq, "columns")

    for name in col_names:
        dataset.column_array(name)  # Vérifie l'existence de la colonne avant filtrage

    col_names = _filter_non_degenerate(dataset, col_names)
    w_all = _resolve_weights(dataset, weights)

    coded_cols: list[np.ndarray] = []
    for name in col_names:
        arr = dataset.column_array(name)
        edges = explicit_bins_map.get(name) if explicit_bins_map is not None else None
        coded_cols.append(_discretize_column_for_cramers_v(arr, name, n_bins=n_bins, explicit_edges=edges))

    names_all = list(col_names)
    for extra_name, extra_arr in (extra_arrays or {}).items():
        arr_x = np.asarray(extra_arr)
        if not _is_clean_str(extra_name) or extra_name in names_all:
            raise ValueError(f"Invalid or duplicate extra column name {extra_name!r}.")
        if arr_x.shape != (dataset.size(),):
            raise ValueError(f"extra_arrays[{extra_name!r}] must have length {dataset.size()}.")
        if arr_x.dtype.kind in ("f", "c"):
            nan_mask = np.isnan(arr_x)
            valid_x = arr_x[~nan_mask]
            if np.unique(valid_x).size <= 1:
                continue
            codes_x = np.full(arr_x.size, -1, dtype=np.int64)
            codes_x[~nan_mask] = np.unique(valid_x, return_inverse=True)[1].astype(np.int64)
        else:
            tokens = arr_x.astype(str)
            miss_x = np.isin(np.char.strip(tokens), ["", "NA", "NaN", "nan", "null", "NULL", "N/A"])
            valid_tok = tokens[~miss_x]
            if np.unique(valid_tok).size <= 1:
                continue  # Colonne constante : aucune association mesurable
            codes_x = np.full(arr_x.size, -1, dtype=np.int64)
            codes_x[~miss_x] = np.unique(valid_tok, return_inverse=True)[1].astype(np.int64)
        names_all.append(extra_name)
        coded_cols.append(codes_x)

    col_names = tuple(names_all)
    k = len(col_names)
    mat = np.eye(k, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            v = _pairwise_cramers_v(coded_cols[i], coded_cols[j], weights=w_all)
            mat[i, j] = v
            mat[j, i] = v

    res = CorrelationMatrixResult(feature_names=col_names, matrix=mat)
    assert res._rep_ok()
    return res

def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Calcule la médiane pondérée d'un vecteur 1D."""
    if values.size == 0:
        return 0.0
    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        return float(np.median(values))
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cum_w, 0.5 * w_sum, side="left"))
    idx = min(max(idx, 0), values.size - 1)
    return float(v_sorted[idx])

def compute_pca_diagnostics(
    dataset: PolicyDataset,
    numerical_cols: Sequence[str] | None = None,
    n_components: int | None = None,
    *,
    columns: Sequence[str] | None = None,
    weights: str | np.ndarray | None = None,
) -> Mapping[str, np.ndarray]:
    """Réalise une Analyse en Composantes Principales (ACP) normée sur les variables numériques.

    Args:
        dataset: Jeu de données non vide.
        numerical_cols: Noms des colonnes numériques à analyser (par défaut `DEFAULT_PCA_FEATURES`).
        n_components: Nombre de composantes principales à retenir (toutes par défaut).
        columns: Alias optionnel pour `numerical_cols`.
        weights: Pondération (`None`, `"exposure"` ou tableau de poids explicite).

    Returns:
        Mapping en lecture seule contenant `eigenvalues`, `explained_variance_ratio`,
        `cumulative_variance_ratio`, `loadings`, `cos2` et `condition_indices`.

    Raises:
        TypeError: Si `dataset`, `numerical_cols` ou `n_components` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `n_components` est hors bornes ou si une colonne est textuelle ou invalide.
        KeyError: Si une colonne demandée est absente du jeu de données.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if n_components is not None and (isinstance(n_components, bool) or not isinstance(n_components, int)):
        raise TypeError(f"n_components must be an int, got {type(n_components).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot run PCA diagnostics on an empty PolicyDataset.")

    user_cols = columns if columns is not None else numerical_cols
    target_cols = DEFAULT_PCA_FEATURES if user_cols is None else user_cols
    col_names = _validate_col_names(target_cols, "numerical_cols")

    for name in col_names:
        arr = dataset.column_array(name)
        if arr.dtype.kind == "U":
            raise ValueError(f"Column {name!r} is string-typed and cannot be standardized for PCA.")

    col_names = _filter_non_degenerate(dataset, col_names)
    p = len(col_names)

    if n_components is None:
        k = p
    else:
        if n_components < 1 or n_components > p:
            raise ValueError(f"n_components must be in [1, {p}], got {n_components}.")
        k = n_components

    n = dataset.size()
    w = _resolve_weights(dataset, weights)
    z_mat = np.zeros((n, p), dtype=np.float64)
    zero_var_cols = 0
    for j, name in enumerate(col_names):
        arr = dataset.column_array(name)
        col_f = arr.astype(np.float64, copy=True)
        nan_mask = np.isnan(col_f)
        if nan_mask.any():
            valid = col_f[~nan_mask]
            if valid.size == 0:
                med = 0.0
            elif w is None:
                med = float(np.median(valid))
            else:
                med = _weighted_median(valid, w[~nan_mask])
            col_f[nan_mask] = med
        mean_j = float(col_f.mean()) if w is None else float(np.average(col_f, weights=w))
        std_j = float(col_f.std(ddof=0)) if w is None else float(np.sqrt(np.average((col_f - mean_j) ** 2, weights=w)))
        if std_j > 1e-12:
            z_mat[:, j] = (col_f - mean_j) / std_j
        else:
            z_mat[:, j] = 0.0
            zero_var_cols += 1

    cov = (z_mat.T @ z_mat) / float(max(n, 1)) if w is None else ((z_mat.T * w) @ z_mat) / float(w.sum())
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    total_var = float(eigvals.sum())
    if total_var > 1e-15:
        explained_ratio_full = eigvals / total_var
    else:
        explained_ratio_full = np.full(p, 1.0 / float(p), dtype=np.float64)
    cumulative_ratio_full = np.clip(np.cumsum(explained_ratio_full), 0.0, 1.0)

    circle_loadings = np.clip(eigvecs[:, :k] * np.sqrt(eigvals[:k]), -1.0, 1.0)
    cos2_mat = np.clip(circle_loadings ** 2, 0.0, 1.0)

    lambda_max = max(float(eigvals[0]), 1e-15)
    eigvals_cond = eigvals.copy()
    if zero_var_cols > 0:
        eigvals_cond[max(p - zero_var_cols, 0) :] = lambda_max
    condition_indices_full = np.sqrt(lambda_max / np.maximum(eigvals_cond, 1e-15))

    return MappingProxyType(
        {
            "eigenvalues": _freeze_array(eigvals[:k]),
            "explained_variance_ratio": _freeze_array(explained_ratio_full[:k]),
            "cumulative_variance_ratio": _freeze_array(cumulative_ratio_full[:k]),
            "loadings": _freeze_array(circle_loadings),
            "cos2": _freeze_array(cos2_mat),
            "condition_indices": _freeze_array(condition_indices_full[:k]),
        }
    )

def audit_driver_age_by_year(
    dataset: PolicyDataset,
    *,
    min_age: int = 18,
    max_age: int = 80,
) -> Mapping[int, Mapping[str, float | int]]:
    """Audite la distribution d'âge des conducteurs principal et additionnel par exercice.

    Args:
        dataset: Jeu de données non vide.
        min_age: Borne inférieure d'âge de référence (par défaut 18).
        max_age: Borne supérieure d'âge de référence (par défaut 80).

    Returns:
        Mapping en lecture seule indexé par exercice contenant les statistiques d'âge et de valeurs hors bornes.

    Raises:
        TypeError: Si `dataset`, `min_age` ou `max_age` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `min_age > max_age`.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot audit driver age by year on an empty PolicyDataset.")
    if isinstance(min_age, bool) or not isinstance(min_age, int):
        raise TypeError(f"min_age must be an int, got {type(min_age).__name__}")
    if isinstance(max_age, bool) or not isinstance(max_age, int):
        raise TypeError(f"max_age must be an int, got {type(max_age).__name__}")
    if min_age > max_age:
        raise ValueError(f"require min_age <= max_age, got [{min_age}, {max_age}].")

    years = dataset.column_array("admi_risk_year").astype(np.int64)
    exposures = dataset.column_array("admi_risk_exposure").astype(np.float64)
    m_ages = dataset.column_array("driv_m_age").astype(np.float64)
    y_ages = dataset.column_array("driv_y_age").astype(np.float64)
    y_flgs = dataset.column_array("driv_y_add_flg").astype(np.float64)

    unique_years = sorted(int(y) for y in np.unique(years))
    yearly_audit: dict[int, Mapping[str, float | int]] = {}

    for yr in unique_years:
        mask = years == yr
        n_policies = int(np.sum(mask))
        exp_yr = exposures[mask]
        m_yr = m_ages[mask]
        y_yr = y_ages[mask]
        flg_yr = y_flgs[mask]

        m_valid = m_yr[~np.isnan(m_yr)]
        exp_valid = exp_yr[~np.isnan(m_yr)]
        exp_sum = float(np.sum(exp_valid))
        m_mean = float(np.mean(m_valid)) if m_valid.size > 0 else float("nan")
        m_wmean = (
            float(np.average(m_valid, weights=exp_valid))
            if (m_valid.size > 0 and exp_sum > 0.0)
            else m_mean
        )
        m_std = float(np.std(m_valid, ddof=1)) if m_valid.size > 1 else 0.0
        m_min: int | float = int(np.min(m_valid)) if m_valid.size > 0 else float("nan")
        m_q25 = float(np.quantile(m_valid, 0.25)) if m_valid.size > 0 else float("nan")
        m_med = float(np.median(m_valid)) if m_valid.size > 0 else float("nan")
        m_q75 = float(np.quantile(m_valid, 0.75)) if m_valid.size > 0 else float("nan")
        m_max: int | float = int(np.max(m_valid)) if m_valid.size > 0 else float("nan")
        m_lt_min = int(np.sum(m_valid < float(min_age)))
        m_gt_max = int(np.sum(m_valid > float(max_age)))
        m_out = m_lt_min + m_gt_max
        m_out_pct = float(m_out / float(max(m_valid.size, 1)) * 100.0)

        n_flg_1 = int(np.sum(flg_yr == 1.0))
        n_flg_0 = int(np.sum(flg_yr == 0.0))
        n_flg_na = int(np.sum(np.isnan(flg_yr)))

        y_valid = y_yr[~np.isnan(y_yr)]
        n_y_obs = int(y_valid.size)
        y_mean = float(np.mean(y_valid)) if n_y_obs > 0 else float("nan")
        y_med = float(np.median(y_valid)) if n_y_obs > 0 else float("nan")
        y_min: int | float = int(np.min(y_valid)) if n_y_obs > 0 else float("nan")
        y_max: int | float = int(np.max(y_valid)) if n_y_obs > 0 else float("nan")
        y_lt_min = int(np.sum(y_valid < float(min_age)))
        y_gt_max = int(np.sum(y_valid > float(max_age)))

        yearly_audit[yr] = MappingProxyType(
            {
                "n_policies": n_policies,
                "exposure_sum": exp_sum,
                "driv_m_age_mean": m_mean,
                "driv_m_age_weighted_mean": m_wmean,
                "driv_m_age_std": m_std,
                "driv_m_age_min": m_min,
                "driv_m_age_q25": m_q25,
                "driv_m_age_median": m_med,
                "driv_m_age_q75": m_q75,
                "driv_m_age_max": m_max,
                "driv_m_age_below_min": m_lt_min,
                "driv_m_age_above_max": m_gt_max,
                "driv_m_age_out_of_bounds": m_out,
                "driv_m_age_out_of_bounds_pct": m_out_pct,
                "driv_y_add_flg_1_count": n_flg_1,
                "driv_y_add_flg_1_pct": float(n_flg_1 / float(n_policies) * 100.0),
                "driv_y_add_flg_0_count": n_flg_0,
                "driv_y_add_flg_0_pct": float(n_flg_0 / float(n_policies) * 100.0),
                "driv_y_add_flg_na_count": n_flg_na,
                "driv_y_add_flg_na_pct": float(n_flg_na / float(n_policies) * 100.0),
                "driv_y_age_observed_count": n_y_obs,
                "driv_y_age_missing_pct": float((n_policies - n_y_obs) / float(n_policies) * 100.0),
                "driv_y_age_mean": y_mean,
                "driv_y_age_median": y_med,
                "driv_y_age_min": y_min,
                "driv_y_age_max": y_max,
                "driv_y_age_below_min": y_lt_min,
                "driv_y_age_above_max": y_gt_max,
            }
        )

    return MappingProxyType(yearly_audit)