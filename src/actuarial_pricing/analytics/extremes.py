"""Diagnostics de valeurs extrêmes et choix du seuil d'écrêtement des grands sinistres."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError

__all__ = [
    "ExtremeThresholdDiagnostics",
    "select_extreme_claim_threshold",
]


def _is_finite_real(x: object) -> bool:
    """Renvoie True si x est un nombre réel fini (hors booléen)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class ExtremeThresholdDiagnostics:
    """Résultats d'analyse des excès moyens et de l'indice de queue de Hill sur une grille de seuils.

    Args:
        candidate_thresholds: Grille strictement croissante de seuils candidats (en euros).
        mean_excess_values: Valeurs d'excès moyen empirique ``e(u) = moyenne(S - u | S > u) >= 0``.
        hill_estimates: Estimations de l'indice de Hill ``xi(u) > 0`` pour chaque seuil.
        recommended_threshold: Seuil d'écrêtement recommandé parmi ``candidate_thresholds``.
    """

    candidate_thresholds: tuple[float, ...]
    mean_excess_values: tuple[float, ...]
    hill_estimates: tuple[float, ...]
    recommended_threshold: float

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
        return True


def select_extreme_claim_threshold(
    dataset: PolicyDataset,
    candidate_thresholds: Sequence[float],
) -> ExtremeThresholdDiagnostics:
    """Évalue l'excès moyen et l'estimateur de Hill sur une grille de seuils et recommande un plafond.

    Args:
        dataset: Jeu de données contenant des sinistres positifs.
        candidate_thresholds: Séquence strictement croissante de seuils positifs (en euros).

    Returns:
        Objet ExtremeThresholdDiagnostics résumant les indicateurs et le seuil retenu.

    Raises:
        TypeError: Si ``dataset`` ou ``candidate_thresholds`` n'a pas le type attendu.
        EmptyDatasetError: Si le jeu de données est vide ou ne comporte aucun sinistre positif.
        ValueError: Si la grille de seuils est vide, non positive ou non strictement croissante.
    """
    if not isinstance(dataset, PolicyDataset):
        raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
    if dataset.size() == 0:
        raise EmptyDatasetError("Cannot select an extreme claim threshold on an empty PolicyDataset.")
    if not isinstance(candidate_thresholds, Sequence) or isinstance(candidate_thresholds, (str, bytes)):
        raise TypeError("candidate_thresholds must be a Sequence of positive floats.")
    if len(candidate_thresholds) == 0:
        raise ValueError("candidate_thresholds must not be empty.")

    thresholds: list[float] = []
    for u in candidate_thresholds:
        if not _is_finite_real(u) or float(u) <= 0.0:
            raise ValueError(f"Every candidate threshold must be a finite float > 0, got {u!r}.")
        thresholds.append(float(u))

    for i in range(len(thresholds) - 1):
        if thresholds[i] >= thresholds[i + 1]:
            raise ValueError(
                f"candidate_thresholds must be strictly increasing; found {thresholds[i]} >= {thresholds[i + 1]}."
            )

    pos_ds = dataset.filter_positive_claims()
    if pos_ds.size() == 0:
        raise EmptyDatasetError("No positive claims found in dataset.")

    counts = pos_ds.column_array("claim_number")
    amounts = pos_ds.column_array("claim_amount")
    severities = amounts / counts
    severities = severities[np.isfinite(severities) & (severities > 0.0)]
    if severities.size == 0:
        raise ValueError("No strictly positive claim severities found.")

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

    min_guard = 30
    eligible = [idx for idx, k_u in enumerate(exceedance_counts) if k_u >= min_guard]
    if not eligible:
        eligible = [idx for idx, k_u in enumerate(exceedance_counts) if k_u >= 1]
    if not eligible:
        eligible = list(range(len(thresholds)))

    m = len(thresholds)
    if len(eligible) == 1 or m == 1:
        recommended = thresholds[eligible[0]]
    else:
        hill_arr = np.asarray(hill_list, dtype=np.float64)
        me_arr = np.asarray(mean_excess_list, dtype=np.float64)
        u_arr = np.asarray(thresholds, dtype=np.float64)

        # Pentes locales de la fonction d'excès moyen e(u)
        slopes = np.zeros(m, dtype=np.float64)
        for i in range(m):
            if 0 < i < m - 1:
                slopes[i] = (me_arr[i + 1] - me_arr[i - 1]) / (u_arr[i + 1] - u_arr[i - 1])
            elif i == 0:
                slopes[i] = (me_arr[1] - me_arr[0]) / (u_arr[1] - u_arr[0])
            else:
                slopes[i] = (me_arr[m - 1] - me_arr[m - 2]) / (u_arr[m - 1] - u_arr[m - 2])

        hill_scale = max(float(np.std(hill_arr)), 1e-6)
        slope_scale = max(float(np.std(slopes)), 1e-6)

        best_idx = eligible[0]
        best_score = math.inf
        for idx in eligible:
            neighbors = [j for j in (idx - 1, idx + 1) if 0 <= j < m]
            hill_instab = float(np.mean([abs(hill_arr[idx] - hill_arr[j]) for j in neighbors])) / hill_scale
            slope_instab = float(np.mean([abs(slopes[idx] - slopes[j]) for j in neighbors])) / slope_scale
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
    )
    assert diag._rep_ok()
    return diag
