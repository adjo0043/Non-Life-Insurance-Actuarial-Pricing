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
_Z_95: Final[float] = 1.959963984540054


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
    """Intervalle de confiance exact (Garwood) à 95 % de la fréquence de Poisson k / E."""
    k = claims.astype(np.float64)
    lower = np.where(k > 0.0, stats.chi2.ppf(0.025, 2.0 * k) / 2.0, 0.0)
    upper = stats.chi2.ppf(0.975, 2.0 * k + 2.0) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(exposure > 0, lower / exposure, np.nan), np.where(exposure > 0, upper / exposure, np.nan)


def _severity_factors(years: np.ndarray, severity_index: Optional[Mapping[int, float]]) -> np.ndarray:
    """Facteur d'indexation de chaque police selon son exercice (1 partout sans indice)."""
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
    """Sinistralité agrégée par groupe (une ligne par modalité ou tranche).

    Args:
        variable: Nom de la variable de regroupement.
        labels: Libellés des groupes, dans l'ordre d'affichage.
        n_policies: Nombre de polices par groupe.
        exposure: Exposition cumulée ``sum e_i`` (années-police).
        claims: Nombre de sinistres ``sum N_i``.
        frequency: Fréquence annualisée ``sum N_i / sum e_i``.
        freq_ci_low, freq_ci_high: IC exact de Poisson (Garwood) à 95 % de la fréquence.
        severity_mean: Sévérité moyenne pondérée ``sum C_i / sum N_i`` (NaN sans sinistre).
        severity_median: Médiane du coût moyen ``S_i = C_i / N_i`` des polices sinistrées.
        severity_se: Erreur standard de la sévérité moyenne, pondérée par le nombre de sinistres
            (NaN avec moins de deux sinistres ; rempli de NaN s'il n'est pas fourni).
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
        """Renvoie le tableau sous forme de liste de dictionnaires (affichage, export CSV)."""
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
    """Agrège exposition, sinistres et sévérité selon un vecteur de libellés de groupe.

    Args:
        dataset: Jeu de données à cibles observées.
        group_labels: Libellé de groupe de chaque police (longueur ``dataset.size()``).
        variable: Nom affiché de la variable de regroupement.
        order: Ordre d'affichage des groupes (par défaut : ordre lexicographique).
        severity_index: Facteur par exercice appliqué aux montants avant le calcul des sévérités.

    Returns:
        GroupedClaimsTable.

    Raises:
        ValueError: Si ``severity_index`` ne couvre pas un exercice présent ou contient un facteur non positif.
    """
    e, n, c, yr = _observed_claims(dataset)
    c = c * _severity_factors(yr, severity_index)
    labels_arr = np.asarray([str(v) for v in group_labels], dtype=object)
    if labels_arr.shape != e.shape:
        raise ValueError(f"group_labels must have length {e.size}, got {labels_arr.size}.")
    present = sorted(set(labels_arr.tolist()))
    if order is None:
        groups = present
    else:
        groups = [g for g in order if g in present] + [g for g in present if g not in set(order)]
    k = len(groups)
    n_pol = np.zeros(k, dtype=np.int64)
    expo = np.zeros(k)
    clm = np.zeros(k)
    sev_mean = np.full(k, np.nan)
    sev_med = np.full(k, np.nan)
    sev_se = np.full(k, np.nan)
    for j, g in enumerate(groups):
        m = labels_arr == g
        n_pol[j] = int(m.sum())
        expo[j] = float(e[m].sum())
        clm[j] = float(n[m].sum())
        pos = m & (n >= 1.0)
        if pos.any():
            sev_mean[j] = float(c[pos].sum() / n[pos].sum())
            sev_med[j] = float(np.median(c[pos] / n[pos]))
            m_pos = int(pos.sum())
            if m_pos > 1 and n[pos].sum() > 1.0:
                spread = float(np.sum(n[pos] * (c[pos] / n[pos] - sev_mean[j]) ** 2) / float(m_pos - 1))
                sev_se[j] = math.sqrt(spread / float(n[pos].sum()))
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
    """Discrétise des valeurs en tranches [a, b) ; NaN -> ``Missing``."""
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
    """Test de la proportionnalité ``E[N_i] = lambda * e_i`` sous-jacente à l'offset ``log(exposition)``.

    Sous le modèle homogène ``mu_i = lambda_hat * e_i`` avec ``N_i`` binaire, la statistique de
    Pearson vaut ``X2 = sum_{N_i = 1} 1 / (lambda_hat * e_i) - sum N_i`` ; sous la proportionnalité,
    ``E[sum_i N_i / (lambda * e_i)] = n``, d'où ``phi_P ~ 1``. La colonne
    ``pearson_share`` indique quelles tranches produisent l'excès.

    Args:
        table: Sinistralité par tranche d'exposition.
        pearson_contribution: Contribution de chaque tranche à ``X2`` (modèle homogène).
        pearson_share: Part de ``X2`` (dans [0, 1]) par tranche.
        lambda_hat: Fréquence homogène ``sum N / sum e``.
        phi_pearson: ``X2 / (n - 1)`` sous le modèle homogène.
        beta_log_exposure: Coefficient estimé de ``log(e_i)`` dans ``N ~ Poisson(exp(a + b * log(e)))``.
        se_beta_log_exposure: Erreur-type de Poisson de ce coefficient.
        deviance_offset: Déviance du modèle à offset fixé (b = 1).
        deviance_free: Déviance du modèle à coefficient libre.
        lr_statistic: ``deviance_offset - deviance_free`` (khi-deux à 1 ddl sous b = 1).
        lr_p_value: p-valeur du test.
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
        object.__setattr__(self, "pearson_contribution", _freeze(self.pearson_contribution))
        object.__setattr__(self, "pearson_share", _freeze(self.pearson_share))
        assert self._rep_ok(), "ExposureProportionalityAudit violated its representation invariant."

    def _rep_ok(self) -> bool:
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


def _fit_poisson_log_exposure(y: np.ndarray, log_e: np.ndarray, *, max_iter: int = 100, tol: float = 1e-10) -> tuple[float, float, float]:
    """Ajuste ``log(mu) = a + b * log(e)`` par Newton-Raphson et renvoie (b, se(b), déviance)."""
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
        dataset: Jeu de données à cibles observées.
        band_edges: Bornes [a, b) des tranches d'exposition.

    Returns:
        ExposureProportionalityAudit.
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
    """Libellés textuels d'une colonne catégorielle ou entière (NaN -> ``Missing``)."""
    if arr.dtype.kind in ("U", "S", "O"):
        return np.asarray([_MISSING_LABEL if (v is None or str(v).strip() in ("", "nan")) else str(v) for v in arr], dtype=object)
    f = arr.astype(np.float64)
    return np.asarray(
        [_MISSING_LABEL if math.isnan(v) else (str(int(v)) if float(v).is_integer() else f"{v:g}") for v in f],
        dtype=object,
    )


def one_way_claims_table(
    dataset: PolicyDataset,
    column: str,
    *,
    bin_edges: Optional[Sequence[float]] = None,
    values: Optional[np.ndarray] = None,
    severity_index: Optional[Mapping[int, float]] = None,
) -> GroupedClaimsTable:
    """Analyse univariée de la fréquence et de la sévérité selon une variable tarifaire.

    Args:
        dataset: Jeu de données à cibles observées.
        column: Nom de la variable (lue dans ``dataset`` sauf si ``values`` est fourni).
        bin_edges: Bornes [a, b) pour discrétiser une variable continue ; None pour une
            variable catégorielle ou discrète (une ligne par valeur).
        values: Valeurs explicites (ex. indicatrice calculée par un extracteur).
        severity_index: Facteur par exercice appliqué aux montants (None : montants bruts).

    Returns:
        GroupedClaimsTable.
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
    """Croise ``admi_risk_year`` avec une variable catégorielle ou une indicatrice.

    Les libellés sont de la forme ``"2021 | 1"``. Sert à mesurer la confusion entre l'année
    d'exercice et la collecte des données (``flg_missing_ycf``, ``driv_y_add_flg``).
    """
    _, _, _, yr = _observed_claims(dataset)
    arr = np.asarray(values) if values is not None else np.asarray(dataset.column_array(column))
    if arr.shape != yr.shape:
        raise ValueError(f"values for {column!r} must have length {yr.size}.")
    lvl = _categorical_labels(arr)
    labels = np.asarray([f"{int(y)} | {l}" for y, l in zip(yr.tolist(), lvl.tolist())], dtype=object)
    levels = sorted(set(lvl.tolist()), key=lambda s: (s == _MISSING_LABEL, s))
    order = [f"{y} | {l}" for y in sorted(set(yr.tolist())) for l in levels]
    return summarize_claims_by_group(dataset, labels, variable=f"admi_risk_year x {column}", order=order)


def severity_inflation_index(dataset: PolicyDataset, *, base_year: int = 2024) -> Mapping[int, float]:
    """Facteurs d'indexation des sévérités au niveau de ``base_year`` : ``S_base / S_t``.

    ``S_t = sum C_i / sum N_i`` sur l'exercice t. Indice naïf :
    il sert à rendre comparables les années dans l'analyse des valeurs extrêmes.

    Raises:
        ValueError: Si ``base_year`` est absente ou si une année n'a aucun sinistre.
    """
    _, n, c, yr = _observed_claims(dataset)
    years = sorted(set(int(y) for y in yr.tolist()))
    if base_year not in years:
        raise ValueError(f"base_year {base_year} is not present in the dataset (years: {years}).")
    sev: dict[int, float] = {}
    for y in years:
        m = yr == y
        if n[m].sum() <= 0.0:
            raise ValueError(f"No claim in year {y}: cannot build a severity index.")
        sev[y] = float(c[m].sum() / n[m].sum())
    return MappingProxyType({y: sev[base_year] / sev[y] for y in years})
