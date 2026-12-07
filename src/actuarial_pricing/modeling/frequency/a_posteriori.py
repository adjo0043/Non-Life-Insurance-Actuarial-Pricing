"""Tarification a posteriori de la fréquence par modèle Poisson-Gamma à fréquences a priori figées."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy import optimize, special, stats

__all__ = [
    "AEstimate",
    "LOG_A_BOUNDS",
    "estimate_a",
    "exposure_recalibration",
    "loglik_a",
    "posterior_factor",
]

Method = Literal["moments", "nb2", "censure"]

# Au-delà de 1e6, la loi binomiale négative ne se distingue plus numériquement de la loi de Poisson.
LOG_A_BOUNDS = (math.log(1e-4), math.log(1e6))

@dataclass(frozen=True)
class AEstimate:
    """Résultat de l'estimation du paramètre de forme `a` de l'effet aléatoire Gamma.

    Args:
        method: Méthode d'estimation utilisée (`moments`, `nb2` ou `censure`).
        a: Estimation ponctuelle de `a` (`+inf` à la borne Poisson).
        ci_low: Borne inférieure de l'intervalle à 95 % par profil de vraisemblance (`nan` pour `moments`).
        ci_high: Borne supérieure de l'intervalle à 95 % (`+inf` si la loi de Poisson reste admissible).
        loglik_gain: Gain de log-vraisemblance par rapport au modèle de Poisson (`nan` pour `moments`).
        n: Nombre de polices utilisées.
        claims: Somme des sinistres observés.
    """

    method: str
    a: float
    ci_low: float
    ci_high: float
    loglik_gain: float
    n: int
    claims: float

    @property
    def at_boundary(self) -> bool:
        """Indique si l'estimation atteint la borne Poisson (aucune hétérogénéité résiduelle détectée).

        Returns:
            Vrai si `a` vaut `+inf`, faux sinon.
        """
        return math.isinf(self.a)

def exposure_recalibration(claims: np.ndarray, mu: np.ndarray, exposure: np.ndarray, n_bands: int) -> np.ndarray:
    """Recale les fréquences attendues `mu` par tranche quantile d'exposition.

    Args:
        claims: Nombres de sinistres observés par police.
        mu: Nombres de sinistres attendus a priori.
        exposure: Durées d'exposition par police.
        n_bands: Nombre de tranches quantiles d'exposition (>= 1).

    Returns:
        Tableau des espérances recalées par le rapport observé sur attendu de chaque tranche.

    Raises:
        ValueError: Si `n_bands` est inférieur à 1 ou si les tailles diffèrent.
    """
    if n_bands < 1:
        raise ValueError("n_bands doit être supérieur ou égal à 1")
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    e = np.asarray(exposure, dtype=np.float64)
    if not (k.shape == m.shape == e.shape) or k.size == 0:
        raise ValueError("claims, mu et exposure doivent être non vides et de même forme")
    quantiles = np.quantile(e, np.linspace(0.0, 1.0, n_bands + 1))
    edges = np.unique(quantiles)
    if edges.size < 2:
        band = np.zeros(e.size, dtype=np.int64)
        n_eff = 1
    else:
        band = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, edges.size - 2)
        # Isole la masse ponctuelle éventuelle à l'exposition maximale (ex. polices pleines à 1 an).
        if quantiles.size >= 2 and quantiles[-2] == quantiles[-1]:
            band = np.where(e == edges[-1], edges.size - 1, band)
            n_eff = edges.size
        else:
            n_eff = edges.size - 1
    obs = np.bincount(band, weights=k, minlength=n_eff)
    exp_ = np.bincount(band, weights=m, minlength=n_eff)
    # Conserve un facteur neutre sur les tranches sans sinistre afin de maintenir mu strictement positif.
    ratio = np.where((obs > 0.0) & (exp_ > 0.0), obs / np.maximum(exp_, 1e-300), 1.0)
    return m * ratio[band]

def posterior_factor(a: float, claims: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Calcule le facteur multiplicatif a posteriori `(a + k) / (a + mu)` (vaut 1 si `a = +inf`).

    Args:
        a: Paramètre de forme de la loi Gamma (`> 0` ou `+inf`).
        claims: Nombres de sinistres observés par police.
        mu: Nombres de sinistres attendus a priori.

    Returns:
        Tableau des facteurs a posteriori alignés sur `mu`.
    """
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    if math.isinf(a):
        return np.ones_like(m)
    return (a + k) / (a + m)

def _p0(a: float, mu: np.ndarray) -> np.ndarray:
    """Calcule `ln P(N = 0) = -a * ln(1 + mu / a)` (vaut `-mu` à la limite Poisson)."""
    if math.isinf(a):
        return -mu
    return -a * np.log1p(mu / a)

def loglik_a(a: float, claims: np.ndarray, mu: np.ndarray, method: Method) -> float:
    """Évalue la log-vraisemblance en `a` à `mu` figés, hors constantes indépendantes de `a`.

    Args:
        a: Paramètre de forme (`> 0` ou `+inf` pour la limite Poisson).
        claims: Nombres de sinistres observés.
        mu: Nombres de sinistres attendus a priori (strictement positifs).
        method: Vraisemblance utilisée (`nb2` ou `censure`).

    Returns:
        Valeur de la log-vraisemblance.

    Raises:
        ValueError: Si `method` ne correspond pas à une vraisemblance.
    """
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    if method == "censure":
        ln_p0 = _p0(a, m)
        pos = k > 0
        return float(ln_p0[~pos].sum() + np.log(-np.expm1(ln_p0[pos])).sum())
    if method == "nb2":
        if math.isinf(a):
            pos = k > 0
            return float(np.sum(k[pos] * np.log(m[pos])) - np.sum(m))
        # Utilise log1p(m / a) et simplifie k = 0 ou 1 pour éviter la perte de précision quand a est grand.
        total = float(np.sum(-(a + k) * np.log1p(m / a)))
        pos = k > 0
        if np.any(pos):
            kp = k[pos]
            total += float(np.sum(kp * np.log(m[pos])))
            other = kp != 1.0
            if np.any(other):
                ko = kp[other]
                total += float(np.sum(special.gammaln(a + ko) - special.gammaln(a) - ko * np.log(a)))
        return total
    raise ValueError(f"méthode sans vraisemblance : {method!r}")

def _profile_bounds(a_hat: float, ll_hat: float, claims: np.ndarray, mu: np.ndarray, method: Method) -> tuple[float, float]:
    """Calcule les bornes de l'intervalle à 95 % par profil de vraisemblance en ln(a)."""
    drop = 0.5 * float(stats.chi2.ppf(0.95, 1))

    def gap(log_a: float) -> float:
        """Évalue l'écart au seuil de profil de vraisemblance pour `log_a`."""
        return ll_hat - loglik_a(math.exp(log_a), claims, mu, method) - drop

    lo_b, hi_b = LOG_A_BOUNDS
    centre = math.log(a_hat) if math.isfinite(a_hat) else hi_b
    low = math.exp(lo_b) if (gap(lo_b) <= 0.0 or gap(centre) >= 0.0) else math.exp(optimize.brentq(gap, lo_b, centre))
    if math.isinf(a_hat) or ll_hat - loglik_a(math.inf, claims, mu, method) <= drop or gap(hi_b) <= 0.0 or gap(centre) >= 0.0:
        high = math.inf
    else:
        high = math.exp(optimize.brentq(gap, centre, hi_b))
    return float(low), float(high)

def estimate_a(claims: np.ndarray, mu: np.ndarray, method: Method, mask: Optional[np.ndarray] = None) -> AEstimate:
    """Estime le paramètre de forme `a` à fréquences a priori `mu` figées.

    Args:
        claims: Nombres de sinistres observés par police.
        mu: Nombres de sinistres attendus a priori.
        method: Estimateur (`moments`, `nb2` ou `censure`).
        mask: Masque booléen optionnel sélectionnant un sous-ensemble de polices.

    Returns:
        Estimation `AEstimate` contenant le point, l'intervalle à 95 % et le gain sur le Poisson.

    Raises:
        ValueError: Si les entrées sont vides, de formes incompatibles, négatives ou ont un `mu <= 0`.
    """
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    if k.shape != m.shape:
        raise ValueError("claims et mu doivent avoir la même forme")
    if mask is not None:
        k, m = k[mask], m[mask]
    if k.size == 0:
        raise ValueError("aucune observation disponible pour estimer a")
    if np.any(k < 0):
        raise ValueError("les nombres de sinistres doivent être positifs ou nuls")
    if np.any(m <= 0):
        raise ValueError("les fréquences a priori mu doivent être strictement positives")
    if method == "moments":
        inv_a = float(np.sum((k - m) ** 2 - k) / np.sum(m**2))
        a = 1.0 / inv_a if inv_a > 0 else math.inf
        return AEstimate("moments", a, math.nan, math.nan, math.nan, int(k.size), float(k.sum()))
    res = optimize.minimize_scalar(
        lambda la: -loglik_a(math.exp(la), k, m, method),
        bounds=LOG_A_BOUNDS,
        method="bounded",
        options={"xatol": 1e-6},
    )
    a_hat, ll_hat = math.exp(float(res.x)), -float(res.fun)
    ll_poisson = loglik_a(math.inf, k, m, method)
    if ll_poisson >= ll_hat or res.x >= LOG_A_BOUNDS[1] - 1e-3:
        a_hat, ll_hat = math.inf, ll_poisson
    low, high = _profile_bounds(a_hat, ll_hat, k, m, method)
    return AEstimate(method, a_hat, low, high, ll_hat - ll_poisson, int(k.size), float(k.sum()))
