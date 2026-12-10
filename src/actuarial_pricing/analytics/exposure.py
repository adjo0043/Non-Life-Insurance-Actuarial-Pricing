"""Diagnostics de sinistralité par groupe : exposition, analyses univariées et croisements annuels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Optional

import numpy as np
from scipy import stats

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError

__all__ = [
    "DEFAULT_EXPOSURE_BAND_EDGES",
    "ExposureProportionalityAudit",
    "GroupedClaimsTable",
    "audit_exposure_proportionality",
    "claims_by_year_and_level",
    "one_way_claims_table",
    "severity_inflation_index",
    "summarize_claims_by_group",
]

# Bornes [a, b) des tranches d'exposition ; la dernière tranche isole les années complètes
# (365/365.25 = 0.99932 et 366/365.25 = 1.00205 en 2024).
DEFAULT_EXPOSURE_BAND_EDGES: Final[tuple[float, ...]] = (
    0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.999, 1.011,
)
_MISSING_LABEL: Final[str] = "Missing"

def _freeze(arr: np.ndarray, dtype: type = np.float64) -> np.ndarray:
    """Renvoie une copie en lecture seule du tableau NumPy."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out

def _observed_claims(dataset: PolicyDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Renvoie (exposition, nombre, montant, année) en vérifiant que les cibles sont observées."""
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot summarize claims on an empty PolicyDataset.")
    e = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    n = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    c = np.asarray(dataset.column_array("claim_amount"), dtype=np.float64)
    yr = np.asarray(dataset.column_array("admi_risk_year"), dtype=np.int64)
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(c))):
        raise ValueError("claim_number and claim_amount must be observed (train sample only).")
    if not np.all(np.isfinite(e) & (e > 0.0)):
        raise ValueError("admi_risk_exposure must be finite and > 0.")
    return e, n, c, yr

def _garwood_interval(claims: np.ndarray, exposure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcule l'intervalle de confiance exact à 95 % de la fréquence de Poisson `k / E`."""
    k = claims.astype(np.float64)
    lower = np.where(k > 0.0, stats.chi2.ppf(0.025, 2.0 * k) / 2.0, 0.0)
    upper = stats.chi2.ppf(0.975, 2.0 * k + 2.0) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(exposure > 0, lower / exposure, np.nan), np.where(exposure > 0, upper / exposure, np.nan)

def _severity_factors(years: np.ndarray, severity_index: Optional[Mapping[int, float]]) -> np.ndarray:
    """Calcule le facteur d'indexation de chaque police selon son exercice (1 partout sans indice)."""
    if severity_index is None:
        return np.ones(years.shape, dtype=np.float64)
    missing = sorted(set(int(y) for y in years.tolist()) - set(int(k) for k in severity_index))
    if missing:
        raise ValueError(f"severity_index has no factor for years {missing}.")
    factors = np.array([float(severity_index[int(y)]) for y in years.tolist()], dtype=np.float64)
    if not np.all(np.isfinite(factors) & (factors > 0.0)):
        raise ValueError("severity_index factors must be finite and > 0.")
    return factors

@dataclass(frozen=True)
class GroupedClaimsTable:
    """Sinistralité agrégée par groupe, à raison d'une ligne par modalité ou tranche.

    Args:
        variable: Nom de la variable ou du regroupement analysé.
        labels: Libellés uniques des groupes dans l'ordre d'affichage.
        n_policies: Nombre de polices par groupe.
        exposure: Exposition cumulée par groupe.
        claims: Nombre cumulé de sinistres par groupe.
        frequency: Fréquence observée (`claims / exposure`) par groupe.
        freq_ci_low: Borne inférieure de l'intervalle de confiance à 95 % de la fréquence.
        freq_ci_high: Borne supérieure de l'intervalle de confiance à 95 % de la fréquence.
        severity_mean: Coût moyen par sinistre dans chaque groupe.
        severity_median: Médiane des coûts moyens individuels des polices sinistrées.
        severity_se: Erreur-type estimée du coût moyen par groupe (optionnel).
    """

    variable: str
    labels: tuple[str, ...]
    n_policies: np.ndarray
    exposure: np.ndarray
    claims: np.ndarray
    frequency: np.ndarray
    freq_ci_low: np.ndarray
    freq_ci_high: np.ndarray
    severity_mean: np.ndarray
    severity_median: np.ndarray
    severity_se: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        """Gèle les tableaux internes en lecture seule et vérifie les invariants."""
        if self.severity_se is None:
            object.__setattr__(self, "severity_se", np.full(len(self.labels), np.nan))
        for name in (
            "n_policies", "exposure", "claims", "frequency", "freq_ci_low",
            "freq_ci_high", "severity_mean", "severity_median", "severity_se",
        ):
            dtype = np.int64 if name == "n_policies" else np.float64
            object.__setattr__(self, name, _freeze(getattr(self, name), dtype))
        assert self._rep_ok(), "GroupedClaimsTable violated its representation invariant."

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des dimensions, de l'unicité des libellés et des signes."""
        k = len(self.labels)
        if not (isinstance(self.variable, str) and self.variable and k > 0):
            return False
        if len(set(self.labels)) != k:
            return False
        arrays = (
            self.n_policies, self.exposure, self.claims, self.frequency,
            self.freq_ci_low, self.freq_ci_high, self.severity_mean, self.severity_median, self.severity_se,
        )
        if any(a.shape != (k,) for a in arrays):
            return False
        return bool(np.all(self.exposure >= 0.0) and np.all(self.claims >= 0.0) and np.all(self.n_policies >= 0))

    def to_records(self) -> list[dict[str, float | int | str]]:
        """Convertit le tableau en liste de dictionnaires pour l'affichage ou l'export CSV.

        Returns:
            Liste de dictionnaires contenant les statistiques agrégées de chaque groupe.
        """
        return [
            {
                "variable": self.variable,
                "group": self.labels[i],
                "n_policies": int(self.n_policies[i]),
                "exposure": float(self.exposure[i]),
                "claims": float(self.claims[i]),
                "frequency": float(self.frequency[i]),
                "freq_ci_low": float(self.freq_ci_low[i]),
                "freq_ci_high": float(self.freq_ci_high[i]),
                "severity_mean": float(self.severity_mean[i]),
                "severity_median": float(self.severity_median[i]),
                "severity_se": float(self.severity_se[i]),
            }
            for i in range(len(self.labels))
        ]

def summarize_claims_by_group(
    dataset: PolicyDataset,
    group_labels: Sequence[str] | np.ndarray,
    *,
    variable: str,
    order: Optional[Sequence[str]] = None,
    severity_index: Optional[Mapping[int, float]] = None,
) -> GroupedClaimsTable:
    """Agrège exposition, sinistres, fréquence et sévérité selon un vecteur de libellés de groupe.

    Args:
        dataset: Jeu de données contenant les cibles observées.
        group_labels: Libellé de groupe associé à chaque police.
        variable: Nom de la variable ou du regroupement analysé.
        order: Ordre d'affichage souhaité des groupes (ordre lexicographique par défaut).
        severity_index: Facteurs optionnels d'indexation des coûts par exercice.

    Returns:
        Tableau `GroupedClaimsTable` résumant la sinistralité par groupe.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `group_labels` n'a pas la taille du jeu de données ou si les cibles sont invalides.
    """
    e, n, c, yr = _observed_claims(dataset)
    c = c * _severity_factors(yr, severity_index)
    if isinstance(group_labels, np.ndarray) and group_labels.dtype.kind == "U":
        if group_labels.shape != e.shape:
            raise ValueError(f"group_labels must have length {e.size}, got {group_labels.size}.")
        uniq, inv = np.unique(group_labels, return_inverse=True)
        present = [str(v) for v in uniq.tolist()]
    else:
        str_list = [str(v) for v in group_labels]
        if len(str_list) != e.size:
            raise ValueError(f"group_labels must have length {e.size}, got {len(str_list)}.")
        labels_arr = np.asarray(str_list, dtype=object)
        uniq, inv = np.unique(labels_arr, return_inverse=True)
        present = uniq.tolist()

    if order is None:
        groups = present
    else:
        present_set = set(present)
        order_set = set(order)
        groups = [g for g in order if g in present_set] + [g for g in present if g not in order_set]
    k = len(groups)
    code_map = {g: idx for idx, g in enumerate(present)}
    perm = np.array([code_map[g] for g in groups], dtype=np.int64)
    inv_code = np.empty(len(present), dtype=np.int64)
    inv_code[perm] = np.arange(k, dtype=np.int64)
    grp_idx = inv_code[inv]

    n_pol = np.bincount(grp_idx, minlength=k).astype(np.int64)
    expo = np.bincount(grp_idx, weights=e, minlength=k).astype(np.float64)
    clm = np.bincount(grp_idx, weights=n, minlength=k).astype(np.float64)
    sev_mean = np.full(k, np.nan)
    sev_med = np.full(k, np.nan)
    sev_se = np.full(k, np.nan)

    pos_idx = np.flatnonzero(n >= 1.0)
    if pos_idx.size > 0:
        pos_grp = grp_idx[pos_idx]
        pos_n = n[pos_idx]
        pos_c = c[pos_idx]
        pos_avg = pos_c / pos_n
        c_sum = np.bincount(pos_grp, weights=pos_c, minlength=k)
        n_sum = np.bincount(pos_grp, weights=pos_n, minlength=k)
        m_pos_arr = np.bincount(pos_grp, minlength=k)
        order_pos = np.argsort(pos_grp, kind="mergesort")
        sorted_grp = pos_grp[order_pos]
        sorted_avg = pos_avg[order_pos]
        sorted_n = pos_n[order_pos]
        grp_range = np.arange(k)
        starts = np.searchsorted(sorted_grp, grp_range, side="left")
        ends = np.searchsorted(sorted_grp, grp_range, side="right")
        for j in range(k):
            if m_pos_arr[j] > 0:
                mean_j = float(c_sum[j] / n_sum[j])
                sev_mean[j] = mean_j
                avg_slice = sorted_avg[starts[j]:ends[j]]
                sev_med[j] = float(np.median(avg_slice))
                if m_pos_arr[j] > 1 and n_sum[j] > 1.0:
                    n_slice = sorted_n[starts[j]:ends[j]]
                    spread = float(np.sum(n_slice * (avg_slice - mean_j) ** 2) / float(m_pos_arr[j] - 1))
                    sev_se[j] = math.sqrt(spread / float(n_sum[j]))

    with np.errstate(divide="ignore", invalid="ignore"):
        freq = np.where(expo > 0.0, clm / expo, np.nan)
    lo, hi = _garwood_interval(clm, expo)
    return GroupedClaimsTable(
        variable=variable,
        labels=tuple(groups),
        n_policies=n_pol,
        exposure=expo,
        claims=clm,
        frequency=freq,
        freq_ci_low=lo,
        freq_ci_high=hi,
        severity_mean=sev_mean,
        severity_median=sev_med,
        severity_se=sev_se,
    )

def _band_labels(values: np.ndarray, edges: Sequence[float], *, digits: int = 4) -> tuple[np.ndarray, list[str]]:
    """Discrétise des valeurs numériques en tranches [a, b) en mappant les NaN vers `Missing`."""
    e_arr = np.asarray(edges, dtype=np.float64)
    if e_arr.ndim != 1 or e_arr.size < 2 or np.any(np.diff(e_arr) <= 0.0):
        raise ValueError("edges must be a strictly increasing sequence of at least 2 values.")
    names = [f"[{e_arr[i]:.{digits}g}, {e_arr[i + 1]:.{digits}g})" for i in range(e_arr.size - 1)]
    nan_mask = np.isnan(values)
    if bool(np.any(~nan_mask & ((values < e_arr[0]) | (values >= e_arr[-1])))):
        raise ValueError("Some values fall outside [edges[0], edges[-1]).")
    idx = np.clip(np.searchsorted(e_arr, np.where(nan_mask, e_arr[0], values), side="right") - 1, 0, e_arr.size - 2)
    out = np.asarray(names, dtype=object)[idx]
    out[nan_mask] = _MISSING_LABEL
    order = names + ([_MISSING_LABEL] if nan_mask.any() else [])
    return out, order

@dataclass(frozen=True)
class ExposureProportionalityAudit:
    """Résultat du test de proportionnalité `E[N_i] = λ · e_i` sous-jacent à l'offset `log(exposition)`.

    Args:
        table: Table de sinistralité par tranche d'exposition.
        pearson_contribution: Contribution de chaque tranche à la statistique du chi-deux de Pearson.
        pearson_share: Part relative de chaque tranche dans la statistique de Pearson totale.
        lambda_hat: Fréquence moyenne globale estimée sur le portefeuille.
        phi_pearson: Paramètre de dispersion de Pearson.
        beta_log_exposure: Élasticité estimée de la fréquence par rapport à `log(exposition)`.
        se_beta_log_exposure: Erreur-type de `beta_log_exposure`.
        deviance_offset: Déviance du modèle de Poisson avec offset fixé à 1.
        deviance_free: Déviance du modèle de Poisson avec coefficient libre sur `log(exposition)`.
        lr_statistic: Statistique du test du rapport de vraisemblance (`deviance_offset - deviance_free`).
        lr_p_value: p-valeur du test du rapport de vraisemblance (chi-deux à 1 degré de liberté).
    """

    table: GroupedClaimsTable
    pearson_contribution: np.ndarray
    pearson_share: np.ndarray
    lambda_hat: float
    phi_pearson: float
    beta_log_exposure: float
    se_beta_log_exposure: float
    deviance_offset: float
    deviance_free: float
    lr_statistic: float
    lr_p_value: float

    def __post_init__(self) -> None:
        """Gèle les tableaux internes en lecture seule et vérifie les invariants."""
        object.__setattr__(self, "pearson_contribution", _freeze(self.pearson_contribution))
        object.__setattr__(self, "pearson_share", _freeze(self.pearson_share))
        assert self._rep_ok(), "ExposureProportionalityAudit violated its representation invariant."

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des dimensions, bornes et finitude des statistiques d'audit."""
        k = len(self.table.labels)
        finite_scalars = (
            self.lambda_hat, self.phi_pearson,
            self.deviance_offset, self.deviance_free, self.lr_statistic, self.lr_p_value,
        )
        return (
            self.pearson_contribution.shape == (k,)
            and self.pearson_share.shape == (k,)
            and all(math.isfinite(x) for x in finite_scalars)
            and all(
                isinstance(x, (int, float)) and not isinstance(x, bool)
                for x in (self.beta_log_exposure, self.se_beta_log_exposure)
            )
            and self.lambda_hat >= 0.0
            and (math.isnan(self.se_beta_log_exposure) or self.se_beta_log_exposure >= 0.0)
            and 0.0 <= self.lr_p_value <= 1.0
            and bool(np.isclose(self.pearson_share.sum(), 1.0) or self.pearson_share.sum() == 0.0)
        )

def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Calcule la déviance de Poisson totale entre observations et prédictions."""
    pos = y > 0.0
    dev = np.zeros_like(mu, dtype=np.float64)
    if pos.any():
        dev[pos] = y[pos] * np.log(y[pos] / np.maximum(mu[pos], 1e-300))
    return float(2.0 * np.sum(dev - (y - mu)))

def _fit_poisson_log_exposure(
    y: np.ndarray,
    log_e: np.ndarray,
    *,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[float, float, float]:
    """Ajuste `log(mu) = a + b * log(e)` par Newton-Raphson et renvoie `(b, se(b), déviance)`."""
    y_sum = float(np.sum(y))
    if y_sum <= 0.0:
        return float("nan"), float("nan"), 0.0
    e_sum = float(np.sum(np.exp(log_e)))
    if e_sum <= 0.0 or float(np.ptp(log_e)) <= 1e-12:
        mu_const = (y_sum / max(e_sum, 1e-300)) * np.exp(log_e)
        return float("nan"), float("nan"), _poisson_deviance(y, mu_const)
    X = np.column_stack([np.ones_like(log_e), log_e])
    beta = np.array([math.log(y_sum / e_sum), 1.0], dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        hess = (X.T * mu) @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return float(beta[1]), float("nan"), _poisson_deviance(y, mu)
        if not np.all(np.isfinite(step)):
            return float(beta[1]), float("nan"), _poisson_deviance(y, mu)
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = np.exp(eta)
    hess = (X.T * mu) @ X
    try:
        cov = np.linalg.inv(hess)
        se_1 = float(math.sqrt(cov[1, 1])) if cov[1, 1] >= 0.0 and math.isfinite(cov[1, 1]) else float("nan")
    except np.linalg.LinAlgError:
        se_1 = float("nan")
    return float(beta[1]), se_1, _poisson_deviance(y, mu)

def audit_exposure_proportionality(
    dataset: PolicyDataset,
    band_edges: Sequence[float] = DEFAULT_EXPOSURE_BAND_EDGES,
) -> ExposureProportionalityAudit:
    """Teste l'hypothèse de proportionnalité de la fréquence à l'exposition.

    Args:
        dataset: Jeu de données contenant les cibles observées.
        band_edges: Bornes strictement croissantes des tranches d'exposition.

    Returns:
        Objet `ExposureProportionalityAudit` contenant la table par tranche, les contributions
        de Pearson et les résultats du test du rapport de vraisemblance.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide.
        ValueError: Si `band_edges` est invalide ou ne couvre pas toutes les expositions.
    """
    e, n, _, _ = _observed_claims(dataset)
    labels, order = _band_labels(e, band_edges)
    table = summarize_claims_by_group(dataset, labels, variable="admi_risk_exposure", order=order)

    lam = float(n.sum() / e.sum())
    mu0 = lam * e
    with np.errstate(divide="ignore", invalid="ignore"):
        pearson_i = np.where(mu0 > 0.0, (n - mu0) ** 2 / mu0, 0.0)
    contrib = np.array([pearson_i[labels == g].sum() for g in table.labels])
    x2 = float(pearson_i.sum())
    share = contrib / x2 if x2 > 0.0 else np.zeros_like(contrib)

    beta, se, dev_free = _fit_poisson_log_exposure(n, np.log(e))
    dev_offset = _poisson_deviance(n, mu0)
    lr = max(dev_offset - dev_free, 0.0)
    return ExposureProportionalityAudit(
        table=table,
        pearson_contribution=contrib,
        pearson_share=share,
        lambda_hat=lam,
        phi_pearson=x2 / float(max(e.size - 1, 1)),
        beta_log_exposure=beta,
        se_beta_log_exposure=se,
        deviance_offset=dev_offset,
        deviance_free=dev_free,
        lr_statistic=lr,
        lr_p_value=float(stats.chi2.sf(lr, df=1)),
    )

def _categorical_labels(arr: np.ndarray) -> np.ndarray:
    """Convertit une colonne catégorielle ou entière en libellés textuels (NaN mappé vers `Missing`)."""
    if arr.dtype.kind in ("U", "S"):
        uniq, inv = np.unique(arr, return_inverse=True)
        mapped = np.array(
            [
                _MISSING_LABEL if str(v).strip() in ("", "nan") else str(v)
                for v in uniq.tolist()
            ],
            dtype=object,
        )
        return mapped[inv]
    if arr.dtype.kind == "O":
        return np.asarray(
            [_MISSING_LABEL if (v is None or str(v).strip() in ("", "nan")) else str(v) for v in arr],
            dtype=object,
        )
    f = arr.astype(np.float64, copy=False)
    uniq, inv = np.unique(f, return_inverse=True)
    mapped = np.array(
        [_MISSING_LABEL if math.isnan(v) else (str(int(v)) if float(v).is_integer() else f"{v:g}") for v in uniq.tolist()],
        dtype=object,
    )
    return mapped[inv]

def one_way_claims_table(
    dataset: PolicyDataset,
    column: str,
    *,
    bin_edges: Optional[Sequence[float]] = None,
    values: Optional[np.ndarray] = None,
    severity_index: Optional[Mapping[int, float]] = None,
) -> GroupedClaimsTable:
    """Calcule la table univariée de fréquence et de sévérité selon une variable tarifaire.

    Args:
        dataset: Jeu de données contenant les cibles observées.
        column: Nom de la colonne à analyser.
        bin_edges: Bornes optionnelles pour discrétiser une variable numérique.
        values: Vecteur externe remplaçant la colonne du jeu de données (optionnel).
        severity_index: Facteurs optionnels d'indexation des coûts par exercice.

    Returns:
        Tableau `GroupedClaimsTable` résumant la sinistralité par modalité ou tranche.

    Raises:
        ValueError: Si `values` n'a pas la taille du jeu de données ou si `bin_edges` est invalide.
        KeyError: Si `column` est absente du jeu de données lorsque `values` vaut `None`.
    """
    arr = np.asarray(values) if values is not None else np.asarray(dataset.column_array(column))
    if arr.shape != (dataset.size(),):
        raise ValueError(f"values for {column!r} must have length {dataset.size()}.")
    if bin_edges is not None:
        labels, order = _band_labels(arr.astype(np.float64), bin_edges)
        return summarize_claims_by_group(dataset, labels, variable=column, order=order, severity_index=severity_index)
    labels = _categorical_labels(arr)
    if arr.dtype.kind not in ("U", "S", "O"):
        numeric = sorted({float(v) for v in labels if v != _MISSING_LABEL})
        order = [str(int(v)) if v.is_integer() else f"{v:g}" for v in numeric] + [_MISSING_LABEL]
    else:
        order = None
    return summarize_claims_by_group(dataset, labels, variable=column, order=order, severity_index=severity_index)

def claims_by_year_and_level(
    dataset: PolicyDataset,
    column: str,
    *,
    values: Optional[np.ndarray] = None,
) -> GroupedClaimsTable:
    """Croise `admi_risk_year` avec une variable catégorielle ou une indicatrice.

    Args:
        dataset: Jeu de données contenant les cibles observées.
        column: Nom de la variable croisée avec l'exercice.
        values: Vecteur externe remplaçant la colonne du jeu de données (optionnel).

    Returns:
        Tableau `GroupedClaimsTable` contenant les statistiques pour chaque couple année-modalité.

    Raises:
        ValueError: Si `values` n'a pas la taille du jeu de données.
        KeyError: Si `column` est absente du jeu de données lorsque `values` vaut `None`.
    """
    _, _, _, yr = _observed_claims(dataset)
    arr = np.asarray(values) if values is not None else np.asarray(dataset.column_array(column))
    if arr.shape != yr.shape:
        raise ValueError(f"values for {column!r} must have length {yr.size}.")
    lvl = _categorical_labels(arr)
    uniq_y, yr_inv = np.unique(yr, return_inverse=True)
    yr_strs = [str(int(y)) for y in uniq_y.tolist()]
    uniq_l, lvl_inv = np.unique(lvl, return_inverse=True)
    lvl_strs = uniq_l.tolist()
    pair_lut = np.array([f"{y} | {l}" for y in yr_strs for l in lvl_strs], dtype=object)
    labels = pair_lut[yr_inv * len(lvl_strs) + lvl_inv]
    levels = sorted(lvl_strs, key=lambda s: (s == _MISSING_LABEL, s))
    order = [f"{y} | {l}" for y in yr_strs for l in levels]
    return summarize_claims_by_group(dataset, labels, variable=f"admi_risk_year x {column}", order=order)

def severity_inflation_index(
    dataset: PolicyDataset,
    *,
    base_year: int = 2024,
    cap_quantile: Optional[float] = None,
) -> Mapping[int, float]:
    """Calcule les facteurs d'indexation des sévérités au niveau de `base_year` (`S_base / S_t`).

    Args:
        dataset: Jeu de données à cibles observées.
        base_year: Exercice de référence ramené au facteur 1,0.
        cap_quantile: Quantile optionnel dans `(0, 1)` (ex. `0.95`) plafonnant les coûts
            unitaires `S_i = C_i / N_i` exercice par exercice avant le calcul de `S_t` afin d'éviter
            qu'un plafond nominal unique ne biaise l'indice ou que quelques sinistres extrêmes ne
            dominent un exercice. `None` conserve la moyenne brute.

    Returns:
        Mapping en lecture seule `{exercice: facteur}`.

    Raises:
        ValueError: Si `base_year` est absente, `cap_quantile` invalide ou une année sans sinistre.
    """
    _, n, c, yr = _observed_claims(dataset)
    years = sorted(set(int(y) for y in yr.tolist()))
    if base_year not in years:
        raise ValueError(f"base_year {base_year} is not present in the dataset (years: {years}).")

    if cap_quantile is not None:
        if (
            isinstance(cap_quantile, bool)
            or not isinstance(cap_quantile, (int, float))
            or not math.isfinite(float(cap_quantile))
            or not (0.0 < float(cap_quantile) < 1.0)
        ):
            raise ValueError(f"cap_quantile must be in (0, 1), got {cap_quantile!r}.")
        pos = n >= 1.0
        if not bool(np.any(pos)):
            raise ValueError("No positive claim found: cannot build a capped severity index.")

    def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
        if values.size == 1:
            return float(values[0])
        order = np.argsort(values, kind="mergesort")
        v_s = values[order]
        w_s = weights[order]
        if np.allclose(w_s, w_s[0]):
            return float(np.quantile(v_s, q))
        cdf = (np.cumsum(w_s) - 0.5 * w_s) / max(float(np.sum(w_s)), 1e-12)
        return float(np.interp(q, cdf, v_s))

    sev: dict[int, float] = {}
    for y in years:
        m = yr == y
        n_sum = float(n[m].sum())
        if n_sum <= 0.0:
            raise ValueError(f"No claim in year {y}: cannot build a severity index.")
        if cap_quantile is not None:
            m_pos = m & (n >= 1.0)
            unit_y = c[m_pos] / n[m_pos]
            w_y = n[m_pos]
            cap_y = _weighted_quantile(unit_y, w_y, float(cap_quantile))
            sev_y = float(np.sum(w_y * np.minimum(unit_y, cap_y)) / n_sum)
        else:
            sev_y = float(c[m].sum() / n_sum)
        if sev_y <= 0.0:
            raise ValueError(f"Non-positive severity in year {y}: cannot build a severity index.")
        sev[y] = sev_y
    return MappingProxyType({y: sev[base_year] / sev[y] for y in years})