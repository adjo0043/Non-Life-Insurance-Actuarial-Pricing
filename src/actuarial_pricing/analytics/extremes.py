"""Diagnostics de valeurs extrêmes (excès moyen, Hill), test de surdispersion de Cameron-Trivedi et ratio coût/valeur."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError

__all__ = [
    "CameronTrivediTestResult",
    "audit_claim_to_value_ratio",
    "cameron_trivedi_test",
    "compute_hill_estimator",
    "compute_mean_excess",
]

def _is_finite_real(x: object) -> bool:
    """Renvoie True si `x` est un nombre réel fini hors booléen."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _freeze_array(arr: np.ndarray, dtype: type = np.float64) -> np.ndarray:
    """Renvoie une copie en lecture seule du tableau NumPy."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out

def _weighted_quantile_grid(values: np.ndarray, weights: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Évalue une grille de quantiles pondérés sur des valeurs déjà triées."""
    if values.size == 1 or np.allclose(weights, weights[0]):
        return np.quantile(values, probs)
    cdf = (np.cumsum(weights) - 0.5 * weights) / max(float(np.sum(weights)), 1e-12)
    return np.interp(probs, cdf, values)

def _extract_positive_severities_and_weights(
    dataset: PolicyDataset,
    inflation_index: Mapping[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrait les coûts moyens strictement positifs et leurs poids en nombre de sinistres."""
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot run extreme value diagnostics on an empty PolicyDataset.")

    pos_ds = dataset.filter_positive_claims()
    if pos_ds.size() == 0:
        raise EmptyDatasetError("No positive claims found in dataset.")

    counts = np.asarray(pos_ds.column_array("claim_number"), dtype=np.float64)
    amounts = np.asarray(pos_ds.column_array("claim_amount"), dtype=np.float64)
    severities = amounts / counts
    if inflation_index is not None:
        years = pos_ds.column_array("admi_risk_year").astype(np.int64)
        missing = sorted(set(int(y) for y in years.tolist()) - set(int(k) for k in inflation_index))
        if missing:
            raise ValueError(f"inflation_index has no factor for years {missing}.")
        factors = np.array([float(inflation_index[int(y)]) for y in years.tolist()])
        if not np.all(np.isfinite(factors) & (factors > 0.0)):
            raise ValueError("inflation_index factors must be finite and > 0.")
        severities = severities * factors
    valid = np.isfinite(severities) & (severities > 0.0) & np.isfinite(counts) & (counts > 0.0)
    severities = severities[valid]
    weights = counts[valid]
    if severities.size == 0:
        raise ValueError("No strictly positive claim severities found.")
    if bool(np.any(weights > 1.0 + 1e-9)):
        warnings.warn(
            "Les diagnostics de valeurs extrêmes supposent une granularité sinistre individuel (claim_number == 1).",
            UserWarning,
            stacklevel=3,
        )
    return severities, weights

def compute_mean_excess(
    dataset: PolicyDataset,
    thresholds: Sequence[float] | None = None,
    *,
    min_exceedances: int = 30,
    inflation_index: Mapping[int, float] | None = None,
) -> Mapping[str, np.ndarray]:
    """Calcule la fonction d'excès moyen empirique et son intervalle de confiance à 95 %.

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        thresholds: Grille optionnelle de seuils positifs à évaluer.
        min_exceedances: Nombre minimal d'excès requis au-dessus de `u` (par défaut 30).
        inflation_index: Facteurs d'indexation par exercice (optionnel).

    Returns:
        Mapping en lecture seule contenant `thresholds`, `mean_excess`, `ci_lower`, `ci_upper`,
        `ci_half_width`, `exceedance_counts`, `hill_at_threshold` et `ci_reliable`.

    Raises:
        TypeError: Si `dataset` ou `min_exceedances` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide ou sans sinistre positif.
        ValueError: Si `min_exceedances < 1` ou si la grille de seuils est invalide.
    """
    if isinstance(min_exceedances, bool) or not isinstance(min_exceedances, int):
        raise TypeError(f"min_exceedances must be an int, got {type(min_exceedances).__name__}")
    if min_exceedances < 1:
        raise ValueError(f"min_exceedances must be >= 1, got {min_exceedances}.")

    raw_sev, raw_w = _extract_positive_severities_and_weights(dataset, inflation_index)
    order = np.argsort(raw_sev, kind="mergesort")
    severities = raw_sev[order]
    weights = raw_w[order]

    if thresholds is None:
        raw_grid = np.unique(_weighted_quantile_grid(severities, weights, np.linspace(0.10, 0.985, 45)))
        candidate_u = [float(u) for u in raw_grid if float(u) > 0.0]
    else:
        if not isinstance(thresholds, Sequence) or isinstance(thresholds, (str, bytes)):
            raise TypeError("thresholds must be a Sequence of positive floats.")
        if len(thresholds) == 0:
            raise ValueError("thresholds must not be empty.")
        candidate_u = []
        for u in thresholds:
            if not _is_finite_real(u) or float(u) <= 0.0:
                raise ValueError(f"Every threshold must be a finite float > 0, got {u!r}.")
            candidate_u.append(float(u))
        candidate_u = sorted(set(candidate_u))

    valid_u: list[float] = []
    mean_ex: list[float] = []
    ci_half: list[float] = []
    ci_low: list[float] = []
    ci_high: list[float] = []
    counts: list[int] = []
    hill_u: list[float] = []

    for u in candidate_u:
        mask = severities > u
        exceed = severities[mask] - u
        w_exc = weights[mask]
        k_w = float(np.sum(w_exc))
        if k_w >= float(min_exceedances):
            m_u = float(np.sum(w_exc * exceed) / k_w)
            s_u = float(np.sqrt(np.sum(w_exc * (exceed - m_u) ** 2) / max(k_w - 1.0, 1.0))) if k_w > 1.0 else 0.0
            hw = 1.96 * s_u / math.sqrt(k_w)
            valid_u.append(u)
            mean_ex.append(m_u)
            ci_half.append(hw)
            ci_low.append(m_u - hw)
            ci_high.append(m_u + hw)
            counts.append(int(round(k_w)))
            hill_u.append(float(np.sum(w_exc * np.log(severities[mask] / u)) / k_w))

    return MappingProxyType(
        {
            "thresholds": _freeze_array(np.asarray(valid_u, dtype=np.float64)),
            "mean_excess": _freeze_array(np.asarray(mean_ex, dtype=np.float64)),
            "ci_lower": _freeze_array(np.asarray(ci_low, dtype=np.float64)),
            "ci_upper": _freeze_array(np.asarray(ci_high, dtype=np.float64)),
            "ci_half_width": _freeze_array(np.asarray(ci_half, dtype=np.float64)),
            "exceedance_counts": _freeze_array(np.asarray(counts, dtype=np.int64), dtype=np.int64),
            "hill_at_threshold": _freeze_array(np.asarray(hill_u, dtype=np.float64)),
            "ci_reliable": _freeze_array(np.asarray(hill_u, dtype=np.float64) < 0.5, dtype=bool),
        }
    )

def compute_hill_estimator(
    dataset: PolicyDataset,
    *,
    min_k: int = 30,
    max_k: int = 400,
    inflation_index: Mapping[int, float] | None = None,
) -> Mapping[str, np.ndarray]:
    """Calcule l'indice de queue de Hill sur les `k` plus grands coûts moyens de sinistres.

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        min_k: Ordre minimal `k` (par défaut 30).
        max_k: Ordre maximal `k` (par défaut 400).
        inflation_index: Facteurs d'indexation par exercice (optionnel).

    Returns:
        Mapping en lecture seule contenant `k_values`, `hill_estimates` et `thresholds`.

    Raises:
        TypeError: Si `dataset`, `min_k` ou `max_k` n'a pas le bon type.
        EmptyDatasetError: Si le jeu de données est vide ou sans sinistre positif.
        ValueError: Si `min_k < 1` ou `max_k < min_k`.
    """
    if isinstance(min_k, bool) or not isinstance(min_k, int):
        raise TypeError(f"min_k must be an int, got {type(min_k).__name__}")
    if isinstance(max_k, bool) or not isinstance(max_k, int):
        raise TypeError(f"max_k must be an int, got {type(max_k).__name__}")
    if min_k < 1:
        raise ValueError(f"min_k must be >= 1, got {min_k}.")
    if max_k < min_k:
        raise ValueError(f"max_k must be >= min_k, got max_k={max_k} < min_k={min_k}.")

    raw_s, raw_w = _extract_positive_severities_and_weights(dataset, inflation_index)
    if bool(np.any(raw_w > 1.0 + 1e-9)):
        s = np.sort(np.repeat(raw_s, np.maximum(np.round(raw_w).astype(np.int64), 1)))
    else:
        s = np.sort(raw_s)
    log_s = np.log(s)
    upper_k = min(max_k, int(s.size) - 1)

    k_list: list[int] = []
    hill_list: list[float] = []
    thresh_list: list[float] = []

    if upper_k >= min_k:
        for k in range(min_k, upper_k + 1):
            xi_k = float(np.mean(log_s[-k:] - log_s[-k - 1]))
            k_list.append(k)
            hill_list.append(max(1e-6, xi_k))
            thresh_list.append(float(s[-k - 1]))

    return MappingProxyType(
        {
            "k_values": _freeze_array(np.asarray(k_list, dtype=np.int64), dtype=np.int64),
            "hill_estimates": _freeze_array(np.asarray(hill_list, dtype=np.float64)),
            "thresholds": _freeze_array(np.asarray(thresh_list, dtype=np.float64)),
        }
    )

def audit_claim_to_value_ratio(
    dataset: PolicyDataset,
    *,
    ratio_threshold: float = 1.0,
) -> Mapping[str, float | int | np.ndarray]:
    """Audite le ratio `average_severity / veh_value` sur les polices sinistrées au-delà d'un seuil.

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        ratio_threshold: Seuil de ratio à auditer (par défaut 1.0).

    Returns:
        Mapping en lecture seule contenant `n_claiming_policies`, `n_exceeding`,
        `pct_exceeding`, `max_ratio`, `median_ratio`, `ratios`, `severities` et `veh_values`.

    Raises:
        TypeError: Si `dataset` n'est pas un `PolicyDataset`.
        EmptyDatasetError: Si le jeu de données est vide ou sans sinistre positif.
        ValueError: Si `ratio_threshold <= 0`.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot audit claim-to-value ratio on an empty PolicyDataset.")
    if not _is_finite_real(ratio_threshold) or float(ratio_threshold) <= 0.0:
        raise ValueError(f"ratio_threshold must be a finite float > 0, got {ratio_threshold!r}.")

    pos_ds = dataset.filter_positive_claims()
    if pos_ds.size() == 0:
        raise EmptyDatasetError("No positive claims found in dataset.")

    counts = pos_ds.column_array("claim_number")
    amounts = pos_ds.column_array("claim_amount")
    veh_values = pos_ds.column_array("veh_value")

    severities = amounts / counts
    valid_mask = np.isfinite(severities) & (severities > 0.0) & np.isfinite(veh_values) & (veh_values > 0.0)
    if not bool(valid_mask.any()):
        raise ValueError("No positive claims with strictly positive vehicle value found.")

    ratios = severities[valid_mask] / veh_values[valid_mask]
    exceed_mask = ratios > float(ratio_threshold)
    n_tot = int(ratios.size)
    n_over = int(np.sum(exceed_mask))
    pct_over = float(n_over / float(n_tot) * 100.0) if n_tot > 0 else 0.0

    return MappingProxyType(
        {
            "n_claiming_policies": n_tot,
            "n_exceeding": n_over,
            "pct_exceeding": pct_over,
            "max_ratio": float(np.max(ratios)),
            "median_ratio": float(np.median(ratios)),
            "ratios": _freeze_array(ratios),
            "severities": _freeze_array(severities[valid_mask]),
            "veh_values": _freeze_array(veh_values[valid_mask]),
        }
    )

_VALID_CT_FORMS: frozenset[str] = frozenset({"linear", "quadratic"})

def _normal_survival(z: float) -> float:
    """Calcule `P(Z > z) = 1 - Φ(z)` pour une loi normale centrée réduite."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))

@dataclass(frozen=True)
class CameronTrivediTestResult:
    """Résultat du test de surdispersion par régression auxiliaire de Cameron-Trivedi.

    Args:
        form: Spécification de la fonction de variance (`"linear"` ou `"quadratic"`).
        n_observations: Nombre d'observations utilisées dans la régression auxiliaire (>= 2).
        alpha_hat: Coefficient de surdispersion estimé par moindres carrés sans constante.
        std_error: Erreur-type de `alpha_hat` (>= 0).
        t_statistic: Statistique t `alpha_hat / std_error`.
        p_value_one_sided: p-valeur unilatérale à droite `P(Z >= t_statistic)`.
        p_value_two_sided: p-valeur bilatérale `2 * P(Z >= |t_statistic|)`.
        pearson_phi: Estimateur de dispersion de Pearson `(1 / (n - 1)) * sum((N_i - mu_i)^2 / mu_i)`.
        var_mean_ratio: Ratio empirique `Var(N) / Mean(N)` (> 0).
        is_overdispersed: Indique le rejet de `H0` en faveur d'une surdispersion significative.
        binary_response: `True` si `max(N_i) <= 1` (cas dégénéré où `is_overdispersed` vaut `False`).
    """

    form: str
    n_observations: int
    alpha_hat: float
    std_error: float
    t_statistic: float
    p_value_one_sided: float
    p_value_two_sided: float
    pearson_phi: float
    var_mean_ratio: float
    is_overdispersed: bool
    binary_response: bool = False

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des statistiques du test de Cameron-Trivedi."""
        if self.form not in _VALID_CT_FORMS:
            return False
        if isinstance(self.n_observations, bool) or not isinstance(self.n_observations, int) or self.n_observations < 2:
            return False
        if not (
            _is_finite_real(self.alpha_hat)
            and _is_finite_real(self.std_error)
            and float(self.std_error) >= 0.0
            and _is_finite_real(self.t_statistic)
            and _is_finite_real(self.p_value_one_sided)
            and 0.0 <= float(self.p_value_one_sided) <= 1.0
            and _is_finite_real(self.p_value_two_sided)
            and 0.0 <= float(self.p_value_two_sided) <= 1.0
            and _is_finite_real(self.pearson_phi)
            and float(self.pearson_phi) >= 0.0
            and _is_finite_real(self.var_mean_ratio)
            and float(self.var_mean_ratio) >= 0.0
            and isinstance(self.is_overdispersed, bool)
            and isinstance(self.binary_response, bool)
            and not (self.binary_response and self.is_overdispersed)
        ):
            return False
        return True

def cameron_trivedi_test(
    dataset: PolicyDataset,
    mu_hat: Sequence[float] | np.ndarray | None = None,
    *,
    form: str = "linear",
    alpha_level: float = 0.05,
) -> CameronTrivediTestResult:
    """Exécute le test de surdispersion de Cameron-Trivedi sur le comptage de sinistres.

    Args:
        dataset: Jeu de données contenant au moins 2 polices et un sinistre positif.
        mu_hat: Espérances de sinistres prédites `mu_i > 0` pour chaque police (optionnel).
        form: `"linear"` (par défaut) ou `"quadratic"`.
        alpha_level: Seuil de significativité dans `(0, 1)` (par défaut 0.05).

    Returns:
        Objet `CameronTrivediTestResult` contenant `alpha_hat`, la statistique t et les p-valeurs.

    Raises:
        TypeError: Si `dataset` ou `mu_hat` n'a pas le type attendu.
        EmptyDatasetError: Si `dataset` est vide.
        ValueError: Si `dataset.size() < 2`, si `form` ou `alpha_level` est invalide ou sans sinistre.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    n = dataset.size()
    if n == 0:
        raise EmptyDatasetError("Cannot run Cameron-Trivedi test on an empty PolicyDataset.")
    if n < 2:
        raise ValueError(f"Cameron-Trivedi test requires at least 2 observations, got {n}.")
    if not isinstance(form, str) or form not in _VALID_CT_FORMS:
        raise ValueError(f"form must be one of {sorted(_VALID_CT_FORMS)}, got {form!r}.")
    if not _is_finite_real(alpha_level) or not (0.0 < float(alpha_level) < 1.0):
        raise ValueError(f"alpha_level must be in (0, 1), got {alpha_level!r}.")

    counts = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    exposures = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    if not bool(np.all(np.isfinite(counts))) or float(np.sum(counts)) <= 0.0:
        raise ValueError("claim_number must contain finite values with strictly positive sum.")

    if mu_hat is None:
        lambda_bar = float(np.sum(counts) / np.sum(exposures))
        mu = lambda_bar * exposures
    else:
        if isinstance(mu_hat, (str, bytes)):
            raise TypeError("mu_hat must be a sequence or 1D array of positive floats.")
        mu = np.asarray(mu_hat, dtype=np.float64)
        if mu.ndim != 1 or len(mu) != n:
            raise ValueError(f"mu_hat must be a 1D array of length {n}, got shape {mu.shape}.")
        if not bool(np.all(np.isfinite(mu) & (mu > 0.0))):
            raise ValueError("mu_hat must contain strictly positive finite floats.")

    y_aux = ((counts - mu) ** 2 - counts) / mu
    x_aux = np.ones(n, dtype=np.float64) if form == "linear" else mu

    denom_xx = float(np.sum(x_aux * x_aux))
    alpha_hat = float(np.sum(x_aux * y_aux) / denom_xx)
    residuals = y_aux - alpha_hat * x_aux
    s2 = float(np.sum(residuals * residuals) / float(n - 1))
    std_error = math.sqrt(max(0.0, s2 / denom_xx))

    if std_error > 0.0:
        t_stat = float(alpha_hat / std_error)
    else:
        t_stat = 0.0

    p_one_sided = float(np.clip(_normal_survival(t_stat), 0.0, 1.0))
    p_two_sided = float(np.clip(2.0 * _normal_survival(abs(t_stat)), 0.0, 1.0))
    pearson_phi = float(np.sum(((counts - mu) ** 2) / mu) / float(n - 1))
    var_mean_ratio = float(np.var(counts, ddof=1) / np.mean(counts))
    binary_response = bool(np.max(counts) <= 1.0)
    is_overdispersed = bool(t_stat > 0.0 and p_one_sided < float(alpha_level) and not binary_response)

    res = CameronTrivediTestResult(
        form=form,
        n_observations=n,
        alpha_hat=alpha_hat,
        std_error=std_error,
        t_statistic=t_stat,
        p_value_one_sided=p_one_sided,
        p_value_two_sided=p_two_sided,
        pearson_phi=pearson_phi,
        var_mean_ratio=var_mean_ratio,
        is_overdispersed=is_overdispersed,
        binary_response=binary_response,
    )
    assert res._rep_ok(), "CameronTrivediTestResult violated representation invariant."
    return res
