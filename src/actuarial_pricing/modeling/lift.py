"""Mesures de lift et courbes de concentration et de Lorenz pour comparer des tarifs de fréquence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

__all__ = [
    "LiftCurves",
    "bootstrap_lift",
    "lift_curves",
    "lift_summary",
    "ordered_lorenz",
    "ordered_gini",
    "poisson_deviance_terms",
]


def _readonly(values: np.ndarray) -> np.ndarray:
    """Renvoie une copie float64 en lecture seule."""
    out = np.array(values, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _check_inputs(claims: np.ndarray, expected: np.ndarray, exposure: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vérifie les tableaux et renvoie sinistres, nombres attendus et expositions."""
    y = np.asarray(claims, dtype=np.float64)
    mu = np.asarray(expected, dtype=np.float64)
    e = np.ones_like(mu) if exposure is None else np.asarray(exposure, dtype=np.float64)
    if y.ndim != 1 or y.shape != mu.shape or y.shape != e.shape or y.size == 0:
        raise ValueError("claims, expected and exposure must be 1D arrays of the same non-zero length.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(e))):
        raise ValueError("claims, expected and exposure must be finite.")
    if np.any(y < 0.0) or np.any(mu <= 0.0) or np.any(e <= 0.0):
        raise ValueError("claims must be >= 0, expected and exposure must be > 0.")
    if y.sum() <= 0.0:
        raise ValueError("at least one claim is needed to build a concentration curve.")
    return y, mu, e


def _rank_score(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Score de classement log(numérateur / dénominateur), arrondi pour regrouper les égalités dues aux arrondis."""
    return np.round(np.log(numerator) - np.log(denominator), 10)


def _group_starts(sorted_scores: np.ndarray) -> np.ndarray:
    """Renvoie le début de chaque groupe de scores égaux dans un tableau trié."""
    return np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])


def _cumulative_shares(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Somme les valeurs par groupe puis renvoie les parts cumulées, en partant de 0."""
    sums = np.add.reduceat(values, starts)
    total = sums.sum()
    return np.r_[0.0, np.cumsum(sums)] / total


def _area(x: np.ndarray, y: np.ndarray) -> float:
    """Aire sous une courbe linéaire par morceaux (méthode des trapèzes, exacte ici)."""
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1])) / 2.0)


def poisson_deviance_terms(claims: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Calcule la contribution de chaque police à la déviance de Poisson.

    Args:
        claims: Nombres de sinistres observés.
        expected: Nombres de sinistres attendus (strictement positifs).

    Returns:
        Tableau des termes ``2 * (y * log(y / mu) - (y - mu))``.
    """
    y = np.asarray(claims, dtype=np.float64)
    mu = np.maximum(np.asarray(expected, dtype=np.float64), 1e-12)
    term = np.zeros_like(mu)
    pos = y > 0.0
    term[pos] = y[pos] * np.log(y[pos] / mu[pos])
    return 2.0 * (term - (y - mu))


@dataclass(frozen=True)
class LiftCurves:
    """Courbe de concentration et courbe de Lorenz d'un tarif.

    Les points sont donnés aux frontières des groupes de polices de même
    fréquence prédite. Entre deux points, les courbes sont linéaires.

    Args:
        alpha: Part cumulée de l'exposition, de 0 à 1.
        concentration: Part cumulée des sinistres observés.
        lorenz: Part cumulée des primes (nombres attendus).
    """

    alpha: np.ndarray
    concentration: np.ndarray
    lorenz: np.ndarray

    def __post_init__(self) -> None:
        """Fige les tableaux et vérifie l'invariant."""
        for name in ("alpha", "concentration", "lorenz"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        if not self._rep_ok():
            raise ValueError("LiftCurves: invalid curves.")

    def _rep_ok(self) -> bool:
        """Les trois courbes partent de 0, finissent à 1 et sont croissantes."""
        arrays = (self.alpha, self.concentration, self.lorenz)
        if len({a.size for a in arrays}) != 1 or self.alpha.size < 2:
            return False
        for a in arrays:
            if not np.isclose(a[0], 0.0) or not np.isclose(a[-1], 1.0) or np.any(np.diff(a) < -1e-12):
                return False
        return True

    @property
    def icc(self) -> float:
        """Aire sous la courbe de concentration (plus petite = meilleure)."""
        return _area(self.alpha, self.concentration)

    @property
    def ilc(self) -> float:
        """Aire sous la courbe de Lorenz."""
        return _area(self.alpha, self.lorenz)

    @property
    def abc(self) -> float:
        """Aire entre la courbe de concentration et la courbe de Lorenz, égale à ICC - ILC."""
        return self.icc - self.ilc

    @property
    def gini(self) -> float:
        """Indice de Gini du tarif : 1 - 2 ILC."""
        return 1.0 - 2.0 * self.ilc

    def on_grid(self, grid: np.ndarray) -> pd.DataFrame:
        """Évalue les courbes et leurs intégrales partielles sur une grille de alpha.

        Args:
            grid: Valeurs de alpha croissantes dans [0, 1].

        Returns:
            Tableau avec alpha, cc, lc, icc, ilc et abc, où icc, ilc et abc
            sont intégrés de 0 à alpha.
        """
        grid = np.asarray(grid, dtype=np.float64)
        if np.any(grid < 0.0) or np.any(grid > 1.0) or np.any(np.diff(grid) < 0.0):
            raise ValueError("grid must be increasing within [0, 1].")
        out = {"alpha": grid}
        for key, curve in (("cc", self.concentration), ("lc", self.lorenz)):
            cum = np.r_[0.0, np.cumsum(np.diff(self.alpha) * (curve[1:] + curve[:-1]) / 2.0)]
            out[key] = np.interp(grid, self.alpha, curve)
            out["i" + key] = np.interp(grid, self.alpha, cum)
        frame = pd.DataFrame(out)
        frame["abc"] = frame["icc"] - frame["ilc"]
        return frame


def lift_curves(claims: np.ndarray, expected: np.ndarray, exposure: Optional[np.ndarray] = None) -> LiftCurves:
    """Construit la courbe de concentration et la courbe de Lorenz d'un tarif.

    Les polices sont classées par fréquence annuelle prédite croissante.
    Les polices de même fréquence forment un seul groupe, sans ordre arbitraire.

    Args:
        claims: Nombres de sinistres observés.
        expected: Nombres de sinistres attendus sur l'exposition de chaque police.
        exposure: Expositions (1 pour chaque police si None).

    Returns:
        Objet LiftCurves.

    Raises:
        ValueError: Si les tableaux sont invalides.
    """
    y, mu, e = _check_inputs(claims, expected, exposure)
    score = _rank_score(mu, e)
    order = np.argsort(score, kind="mergesort")
    starts = _group_starts(score[order])
    return LiftCurves(
        alpha=_cumulative_shares(e[order], starts),
        concentration=_cumulative_shares(y[order], starts),
        lorenz=_cumulative_shares(mu[order], starts),
    )


def lift_summary(claims: np.ndarray, expected: np.ndarray, exposure: Optional[np.ndarray] = None) -> dict[str, float]:
    """Résume un tarif par sa déviance moyenne et ses mesures de lift.

    Args:
        claims: Nombres de sinistres observés.
        expected: Nombres de sinistres attendus.
        exposure: Expositions (1 pour chaque police si None).

    Returns:
        Dictionnaire avec deviance, icc, ilc, abc, gini et le rapport
        sinistres observés sur sinistres attendus.
    """
    y, mu, e = _check_inputs(claims, expected, exposure)
    curves = lift_curves(y, mu, e)
    return {
        "deviance": float(np.mean(poisson_deviance_terms(y, mu))),
        "icc": curves.icc,
        "ilc": curves.ilc,
        "abc": curves.abc,
        "gini": curves.gini,
        "observed_over_expected": float(y.sum() / mu.sum()),
    }


def ordered_lorenz(claims: np.ndarray, base_expected: np.ndarray, new_expected: np.ndarray) -> pd.DataFrame:
    """Construit la courbe de Lorenz ordonnée d'un nouveau tarif face au tarif existant.

    Les polices sont classées par relativité R = nouveau / existant croissante.
    Pour chaque part des polices de plus faible R, on lit la part des primes
    existantes et la part des sinistres observés.

    Args:
        claims: Nombres de sinistres observés.
        base_expected: Nombres attendus selon le tarif existant.
        new_expected: Nombres attendus selon le nouveau tarif.

    Returns:
        Tableau avec premium_share (axe horizontal) et loss_share (axe vertical).
    """
    y, base, _ = _check_inputs(claims, base_expected, None)
    _, new, _ = _check_inputs(claims, new_expected, None)
    ratio = _rank_score(new, base)
    order = np.argsort(ratio, kind="mergesort")
    starts = _group_starts(ratio[order])
    return pd.DataFrame({
        "premium_share": _cumulative_shares(base[order], starts),
        "loss_share": _cumulative_shares(y[order], starts),
    })


def ordered_gini(claims: np.ndarray, base_expected: np.ndarray, new_expected: np.ndarray) -> float:
    """Deux fois l'aire entre la diagonale et la courbe de Lorenz ordonnée.

    Une valeur positive signifie que le nouveau tarif repère des polices
    surtarifées par le tarif existant.

    Args:
        claims: Nombres de sinistres observés.
        base_expected: Nombres attendus selon le tarif existant.
        new_expected: Nombres attendus selon le nouveau tarif.

    Returns:
        Indice de Gini ordonné.
    """
    curve = ordered_lorenz(claims, base_expected, new_expected)
    return 2.0 * (0.5 - _area(curve["premium_share"].to_numpy(), curve["loss_share"].to_numpy()))


class _SortedTariff:
    """Tarif trié une fois pour toutes, pour rejouer le calcul sur des tirages bootstrap."""

    def __init__(self, score: np.ndarray) -> None:
        """Mémorise l'ordre de tri et les groupes de scores égaux."""
        self.order = np.argsort(score, kind="mergesort")
        self.starts = _group_starts(score[self.order])

    def area(self, x_values: np.ndarray, y_values: np.ndarray) -> float:
        """Aire sous la courbe des parts cumulées de y_values selon x_values."""
        x = _cumulative_shares(x_values[self.order], self.starts)
        y = _cumulative_shares(y_values[self.order], self.starts)
        return _area(x, y)

    def area_from_ordered(self, x_ordered: np.ndarray, y_ordered: np.ndarray) -> float:
        """Aire sous la courbe à partir de tableaux déjà ordonnés selon ``self.order``."""
        x = _cumulative_shares(x_ordered, self.starts)
        y = _cumulative_shares(y_ordered, self.starts)
        return _area(x, y)


def bootstrap_lift(
    claims: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    exposure: np.ndarray,
    *,
    n_boot: int = 200,
    base: Optional[str] = None,
    random_state: Optional[int] = 42,
) -> pd.DataFrame:
    """Rééchantillonne les polices avec remise et recalcule les mesures de chaque tarif.

    Le même tirage sert à tous les tarifs : les écarts entre tarifs sont donc
    mesurés sur les mêmes polices.

    Args:
        claims: Nombres de sinistres observés.
        predictions: Nombres attendus par tarif, indexés par le nom du tarif.
        exposure: Expositions.
        n_boot: Nombre de tirages (>= 1).
        base: Nom du tarif existant pour l'indice de Gini ordonné (None pour l'omettre).
        random_state: Graine aléatoire.

    Returns:
        Tableau long avec replicate, model, deviance, icc, ilc, abc, gini
        et, si base est donné, ordered_gini.

    Raises:
        ValueError: Si n_boot < 1 ou si base n'est pas un tarif fourni.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if base is not None and base not in predictions:
        raise ValueError(f"base {base!r} is not among the predictions.")
    checked = {name: _check_inputs(claims, mu, exposure) for name, mu in predictions.items()}
    y, _, e = next(iter(checked.values()))
    n = y.size
    tariffs = {name: _SortedTariff(_rank_score(mu, e)) for name, (_, mu, _) in checked.items()}
    terms = {name: poisson_deviance_terms(y, mu) for name, (_, mu, _) in checked.items()}
    rel = {name: _SortedTariff(_rank_score(mu, checked[base][1])) for name, (_, mu, _) in checked.items() if base is not None and name != base}
    y_ord = {name: y[t.order] for name, t in tariffs.items()}
    e_ord = {name: e[t.order] for name, t in tariffs.items()}
    mu_ord = {name: checked[name][1][t.order] for name, t in tariffs.items()}
    if base is not None:
        base_mu = checked[base][1]
        rel_base_ord = {name: base_mu[t.order] for name, t in rel.items()}
        rel_y_ord = {name: y[t.order] for name, t in rel.items()}
    else:
        rel_base_ord = {}
        rel_y_ord = {}
    rng = np.random.default_rng(random_state)
    rows = []
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        if np.dot(y, counts) <= 0.0:
            continue
        for name in checked:
            t = tariffs[name]
            c_ord = counts[t.order]
            ec_ord = e_ord[name] * c_ord
            yc_ord = y_ord[name] * c_ord
            mc_ord = mu_ord[name] * c_ord
            icc = t.area_from_ordered(ec_ord, yc_ord)
            ilc = t.area_from_ordered(ec_ord, mc_ord)
            row = {"replicate": b, "model": name, "deviance": float(np.dot(counts, terms[name]) / n),
                   "icc": icc, "ilc": ilc, "abc": icc - ilc, "gini": 1.0 - 2.0 * ilc}
            if name in rel:
                rc_ord = counts[rel[name].order]
                row["ordered_gini"] = 2.0 * (
                    0.5 - rel[name].area_from_ordered(rel_base_ord[name] * rc_ord, rel_y_ord[name] * rc_ord)
                )
            rows.append(row)
    return pd.DataFrame(rows)
