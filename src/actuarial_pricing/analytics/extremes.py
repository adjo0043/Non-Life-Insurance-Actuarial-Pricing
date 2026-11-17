"""Diagnostics de valeurs extrêmes, test de surdispersion de Cameron-Trivedi, choix du seuil d'écrêtement et ratio coût/valeur."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError

__all__ = [
    "CameronTrivediTestResult",
    "ExtremeThresholdDiagnostics",
    "audit_claim_to_value_ratio",
    "cameron_trivedi_test",
    "compute_hill_estimator",
    "compute_mean_excess",
    "select_extreme_claim_threshold",
]


def _is_finite_real(x: object) -> bool:
    """Renvoie True si x est un nombre réel fini (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _freeze_array(arr: np.ndarray, dtype: type = np.float64) -> np.ndarray:
    """Renvoie une copie en lecture seule du tableau NumPy."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _extract_positive_severities(
    dataset: PolicyDataset,
    inflation_index: Mapping[int, float] | None = None,
) -> np.ndarray:
    """Extrait les coûts moyens strictement positifs des polices sinistrées."""
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot run extreme value diagnostics on an empty PolicyDataset.")

    pos_ds = dataset.filter_positive_claims()
    if pos_ds.size() == 0:
        raise EmptyDatasetError("No positive claims found in dataset.")

    counts = pos_ds.column_array("claim_number")
    amounts = pos_ds.column_array("claim_amount")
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
    severities = severities[np.isfinite(severities) & (severities > 0.0)]
    if severities.size == 0:
        raise ValueError("No strictly positive claim severities found.")
    return severities


@dataclass(frozen=True)
class ExtremeThresholdDiagnostics:
    """Résultats d'analyse des excès moyens et de l'indice de queue de Hill sur une grille de seuils.

    Args:
        candidate_thresholds: Grille strictement croissante de seuils candidats (en euros).
        mean_excess_values: Valeurs d'excès moyen empirique ``e(u) = moyenne(S - u | S > u) >= 0``.
        hill_estimates: Estimations de l'indice de Hill ``xi(u) > 0`` pour chaque seuil.
        recommended_threshold: Seuil d'écrêtement recommandé parmi ``candidate_thresholds``.
        exceedance_counts: Nombre d'excès ``k(u)`` au-dessus de chaque seuil candidat.
    """

    candidate_thresholds: tuple[float, ...]
    mean_excess_values: tuple[float, ...]
    hill_estimates: tuple[float, ...]
    recommended_threshold: float
    exceedance_counts: tuple[int, ...] = ()

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence des tuples de diagnostics et du seuil recommandé."""
        if not (
            isinstance(self.candidate_thresholds, tuple)
            and isinstance(self.mean_excess_values, tuple)
            and isinstance(self.hill_estimates, tuple)
        ):
            return False
        k = len(self.candidate_thresholds)
        if k == 0 or len(self.mean_excess_values) != k or len(self.hill_estimates) != k:
            return False
        if not all(_is_finite_real(u) and u > 0.0 for u in self.candidate_thresholds):
            return False
        if any(self.candidate_thresholds[i] >= self.candidate_thresholds[i + 1] for i in range(k - 1)):
            return False
        if not all(_is_finite_real(e) and e >= 0.0 for e in self.mean_excess_values):
            return False
        if not all(_is_finite_real(h) and h > 0.0 for h in self.hill_estimates):
            return False
        if not (_is_finite_real(self.recommended_threshold) and self.recommended_threshold > 0.0):
            return False
        if self.recommended_threshold not in self.candidate_thresholds:
            return False
        if self.exceedance_counts and (
            len(self.exceedance_counts) != k
            or not all(isinstance(c, int) and c >= 0 for c in self.exceedance_counts)
        ):
            return False
        return True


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
        min_exceedances: Nombre minimal d'excès requis au-dessus de ``u`` (par défaut 30).
        inflation_index: Facteurs d'indexation par exercice (optionnel).

    Returns:
        Dictionnaire en lecture seule contenant ``thresholds``, ``mean_excess`` et intervalles.

    Raises:
        TypeError: Si ``dataset`` ou ``min_exceedances`` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide ou sans sinistre positif.
        ValueError: Si ``min_exceedances < 1`` ou si la grille de seuils est invalide.
    """
    if isinstance(min_exceedances, bool) or not isinstance(min_exceedances, int):
        raise TypeError(f"min_exceedances must be an int, got {type(min_exceedances).__name__}")
    if min_exceedances < 1:
        raise ValueError(f"min_exceedances must be >= 1, got {min_exceedances}.")

    severities = np.sort(_extract_positive_severities(dataset, inflation_index))

    if thresholds is None:
        raw_grid = np.unique(np.quantile(severities, np.linspace(0.10, 0.985, 45)))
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
        exceed = severities[severities > u] - u
        k_u = int(exceed.size)
        if k_u >= min_exceedances:
            m_u = float(np.mean(exceed))
            s_u = float(np.std(exceed, ddof=1)) if k_u >= 2 else 0.0
            hw = 1.96 * s_u / math.sqrt(float(k_u))
            valid_u.append(u)
            mean_ex.append(m_u)
            ci_half.append(hw)
            ci_low.append(m_u - hw)
            ci_high.append(m_u + hw)
            counts.append(k_u)
            hill_u.append(float(np.mean(np.log(severities[severities > u] / u))))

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
    """Calcule l'indice de queue de Hill sur les ``k`` plus grands coûts moyens de sinistres.

    Évalue l'estimateur de Hill pour ``k`` allant de ``min_k = 30`` à ``min(max_k, n_claims - 1)``.

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        min_k: Ordre minimal ``k`` (par défaut 30).
        max_k: Ordre maximal ``k`` (par défaut 400).

    Returns:
        Dictionnaire en lecture seule contenant ``k_values``, ``hill_estimates`` et ``thresholds``.

    Raises:
        TypeError: Si ``dataset``, ``min_k`` ou ``max_k`` n'a pas le bon type.
        EmptyDatasetError: Si le jeu de données est vide ou sans sinistre positif.
        ValueError: Si ``min_k < 1`` ou ``max_k < min_k``.
    """
    if isinstance(min_k, bool) or not isinstance(min_k, int):
        raise TypeError(f"min_k must be an int, got {type(min_k).__name__}")
    if isinstance(max_k, bool) or not isinstance(max_k, int):
        raise TypeError(f"max_k must be an int, got {type(max_k).__name__}")
    if min_k < 1:
        raise ValueError(f"min_k must be >= 1, got {min_k}.")
    if max_k < min_k:
        raise ValueError(f"max_k must be >= min_k, got max_k={max_k} < min_k={min_k}.")

    s = np.sort(_extract_positive_severities(dataset, inflation_index))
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
    """Calcule le ratio ``average_severity / veh_value`` sur les polices sinistrées.

    Retourne le nombre et le pourcentage de sinistrés où ce ratio dépasse ``ratio_threshold``
    (par défaut ``1.0``, c'est-à-dire un coût de sinistre supérieur à la valeur du véhicule).

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        ratio_threshold: Seuil de ratio à auditer (par défaut 1.0).

    Returns:
        Dictionnaire en lecture seule contenant ``n_claiming_policies``, ``n_exceeding``,
        ``pct_exceeding``, ``max_ratio``, ``median_ratio`` et ``ratios``.

    Raises:
        TypeError: Si ``dataset`` n'est pas un PolicyDataset.
        EmptyDatasetError: Si le jeu de données est vide ou sans sinistre positif.
        ValueError: Si ``ratio_threshold <= 0``.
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


def select_extreme_claim_threshold(
    dataset: PolicyDataset,
    candidate_thresholds: Sequence[float] | None = None,
    *,
    min_exceedances: int = 30,
    inflation_index: Mapping[int, float] | None = None,
) -> ExtremeThresholdDiagnostics:
    """Évalue l'excès moyen et l'estimateur de Hill sur une grille de seuils et recommande un plafond.

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        candidate_thresholds: Séquence strictement croissante de seuils positifs en euros (optionnel).
        min_exceedances: Nombre minimal d'excès requis pour stabiliser le choix du seuil (30).
        inflation_index: Facteurs d'indexation par exercice (optionnel).

    Returns:
        Objet ExtremeThresholdDiagnostics résumant les indicateurs et le seuil retenu.

    Raises:
        TypeError: Si ``dataset`` ou ``candidate_thresholds`` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide ou ne comporte aucun sinistre positif.
        ValueError: Si la grille de seuils est invalide ou si aucun seuil ne respecte ``min_exceedances``.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot select an extreme claim threshold on an empty PolicyDataset.")
    if isinstance(min_exceedances, bool) or not isinstance(min_exceedances, int) or min_exceedances < 1:
        raise ValueError(f"min_exceedances must be an int >= 1, got {min_exceedances!r}.")

    severities = _extract_positive_severities(dataset, inflation_index)

    if candidate_thresholds is None:
        q_grid = np.unique(np.quantile(severities, np.linspace(0.80, 0.99, 15)))
        thresholds = [float(u) for u in q_grid if float(u) > 0.0]
        if not thresholds:
            thresholds = [float(np.median(severities))]
    else:
        if not isinstance(candidate_thresholds, Sequence) or isinstance(candidate_thresholds, (str, bytes)):
            raise TypeError("candidate_thresholds must be a Sequence of positive floats.")
        if len(candidate_thresholds) == 0:
            raise ValueError("candidate_thresholds must not be empty.")

        thresholds = []
        for u in candidate_thresholds:
            if not _is_finite_real(u) or float(u) <= 0.0:
                raise ValueError(f"Every candidate threshold must be a finite float > 0, got {u!r}.")
            thresholds.append(float(u))

        for i in range(len(thresholds) - 1):
            if thresholds[i] >= thresholds[i + 1]:
                raise ValueError(
                    f"candidate_thresholds must be strictly increasing; found {thresholds[i]} >= {thresholds[i + 1]}."
                )

    log_sev = np.log(severities)
    fallback_hill = max(float(np.std(log_sev)) if log_sev.size > 1 else 0.25, 0.05)

    mean_excess_list: list[float] = []
    hill_list: list[float] = []
    exceedance_counts: list[int] = []

    for u in thresholds:
        exceedances = severities[severities > u]
        k_u = int(exceedances.size)
        exceedance_counts.append(k_u)
        if k_u >= 1:
            e_u = float(np.mean(exceedances - u))
            xi_u = float(np.mean(np.log(exceedances / u)))
            mean_excess_list.append(max(0.0, e_u))
            hill_list.append(max(1e-6, xi_u))
        else:
            # Valeur de repli lorsque le seuil dépasse le maximum observé sur un petit échantillon
            mean_excess_list.append(0.0)
            hill_list.append(hill_list[-1] if hill_list else fallback_hill)

    eligible = [idx for idx, k_u in enumerate(exceedance_counts) if k_u >= min_exceedances]
    if not eligible:
        raise ValueError(
            f"No candidate threshold leaves at least {min_exceedances} exceedances "
            f"(max k(u) = {max(exceedance_counts)})."
        )

    m = len(thresholds)
    m_elig = len(eligible)
    if m_elig == 1 or m == 1:
        recommended = thresholds[eligible[0]]
    else:
        hill_arr = np.asarray(hill_list, dtype=np.float64)
        me_arr = np.asarray(mean_excess_list, dtype=np.float64)
        u_arr = np.asarray(thresholds, dtype=np.float64)
        elig_idx = np.asarray(eligible, dtype=np.int64)

        # Pentes locales de la fonction d'excès moyen e(u) sur les seuils éligibles
        slopes = np.zeros(m, dtype=np.float64)
        for pos_i, i in enumerate(eligible):
            if 0 < pos_i < m_elig - 1:
                i_prev, i_next = eligible[pos_i - 1], eligible[pos_i + 1]
                slopes[i] = (me_arr[i_next] - me_arr[i_prev]) / (u_arr[i_next] - u_arr[i_prev])
            elif pos_i == 0:
                i_next = eligible[1]
                slopes[i] = (me_arr[i_next] - me_arr[i]) / (u_arr[i_next] - u_arr[i])
            else:
                i_prev = eligible[m_elig - 2]
                slopes[i] = (me_arr[i] - me_arr[i_prev]) / (u_arr[i] - u_arr[i_prev])

        hill_scale = max(float(np.std(hill_arr[elig_idx])), 1e-6)
        slope_scale = max(float(np.std(slopes[elig_idx])), 1e-6)
        du_diffs = np.diff(u_arr[elig_idx])
        du_scale = max(float(np.median(du_diffs[du_diffs > 0.0])) if np.any(du_diffs > 0.0) else 1.0, 1e-12)

        best_idx = eligible[0]
        best_score = math.inf
        for pos_i, idx in enumerate(eligible):
            neighbors = [eligible[p] for p in (pos_i - 1, pos_i + 1) if 0 <= p < m_elig]
            hill_rates = []
            slope_rates = []
            for j in neighbors:
                step_j = max(abs(float(u_arr[idx] - u_arr[j])) / du_scale, 1e-12)
                hill_rates.append(abs(float(hill_arr[idx] - hill_arr[j])) / step_j)
                slope_rates.append(abs(float(slopes[idx] - slopes[j])) / step_j)
            hill_instab = float(np.mean(hill_rates)) / hill_scale
            slope_instab = float(np.mean(slope_rates)) / slope_scale
            score = hill_instab + slope_instab
            if score < best_score:
                best_score = score
                best_idx = idx
        recommended = thresholds[best_idx]

    diag = ExtremeThresholdDiagnostics(
        candidate_thresholds=tuple(thresholds),
        mean_excess_values=tuple(mean_excess_list),
        hill_estimates=tuple(hill_list),
        recommended_threshold=float(recommended),
        exceedance_counts=tuple(int(k) for k in exceedance_counts),
    )
    assert diag._rep_ok()
    return diag


_VALID_CT_FORMS: frozenset[str] = frozenset({"linear", "quadratic"})


def _normal_survival(z: float) -> float:
    """Calcule ``P(Z > z) = 1 - Phi(z)`` pour une loi normale centrée réduite."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class CameronTrivediTestResult:
    """Résultat du test de surdispersion par régression auxiliaire de Cameron et Trivedi.

    Args:
        form: Spécification de la fonction de variance (``"linear"`` ou ``"quadratic"``).
        n_observations: Nombre d'observations utilisées dans la régression auxiliaire (>= 2).
        alpha_hat: Coefficient de surdispersion estimé ``alpha_hat`` par MCO sans constante.
        std_error: Erreur-type de ``alpha_hat`` (>= 0).
        t_statistic: Statistique t ``alpha_hat / std_error``.
        p_value_one_sided: p-valeur unilatérale à droite ``P(Z >= t_statistic)``.
        p_value_two_sided: p-valeur bilatérale ``2 * P(Z >= |t_statistic|)``.
        pearson_phi: Estimateur de dispersion de Pearson ``(1 / (n - 1)) * sum((N_i - mu_i)^2 / mu_i)``.
        var_mean_ratio: Ratio empirique ``Var(N) / Mean(N)`` (> 0).
        is_overdispersed: Booléen indiquant le rejet de ``H0`` en faveur d'une surdispersion significative.
        binary_response: True si ``max(N_i) <= 1`` (cas dégénéré où ``is_overdispersed`` vaut False).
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
        mu_hat: Espérances de sinistres prédites ``mu_i > 0`` pour chaque police (optionnel).
        form: ``"linear"`` (par défaut) ou ``"quadratic"``.
        alpha_level: Seuil de significativité dans ``(0, 1)`` (par défaut 0.05).

    Returns:
        Objet CameronTrivediTestResult contenant l'estimation ``alpha_hat``, la statistique t et les p-valeurs.

    Raises:
        TypeError: Si ``dataset`` ou ``mu_hat`` n'a pas le type attendu.
        EmptyDatasetError: Si ``dataset`` est vide.
        ValueError: Si ``dataset.size() < 2``, si ``form`` ou ``alpha_level`` est invalide ou sans sinistre.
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
