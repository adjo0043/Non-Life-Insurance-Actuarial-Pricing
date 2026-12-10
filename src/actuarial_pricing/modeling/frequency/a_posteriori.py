"""Tarification a posteriori de la fréquence par modèle Poisson-Gamma à fréquences a priori figées."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy import integrate, optimize, special, stats

__all__ = [
    "AEstimate",
    "BOUNDARY_LR_CRIT_95",
    "ExposureRecalibration",
    "LOG_A_BOUNDS",
    "aggregate_policy_history",
    "apply_exposure_recalibration",
    "estimate_a",
    "exposure_recalibration",
    "fit_exposure_recalibration",
    "loglik_a",
    "posterior_factor",
    "posterior_factor_panel",
]

Method = Literal["moments", "nb2", "censure"]

# Au-delà de 1e6, la loi binomiale négative ne se distingue plus numériquement de la loi de Poisson.
LOG_A_BOUNDS = (math.log(1e-4), math.log(1e6))
# Valeur critique à 5 % du test du rapport de vraisemblance au bord (mélange 50/50 delta_0 et chi2_1).
BOUNDARY_LR_CRIT_95: float = float(stats.chi2.ppf(0.90, 1))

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
        lr_pvalue: p-valeur asymptotique au bord du test `H0 : 1/a = 0` (`nan` pour `moments`).
        binary_response: Vrai si les comptages observés sont binaires (`max(claims) <= 1`).
        ci_low_at_bound: Vrai si la borne inférieure de l'IC profilé sature sur la grille basse.
    """

    method: str
    a: float
    ci_low: float
    ci_high: float
    loglik_gain: float
    n: int
    claims: float
    lr_pvalue: float = math.nan
    binary_response: bool = False
    ci_low_at_bound: bool = False

    @property
    def at_boundary(self) -> bool:
        """Indique si l'estimation atteint la borne Poisson (aucune hétérogénéité résiduelle détectée).

        Returns:
            Vrai si `a` vaut `+inf`, faux sinon.
        """
        return math.isinf(self.a)

@dataclass(frozen=True)
class ExposureRecalibration:
    """Paramètres appris pour le recalage des fréquences attendues par tranche d'exposition."""

    edges: np.ndarray
    isolate_max: bool
    band_map: np.ndarray
    ratios: np.ndarray

def _assign_exposure_bands(exposure: np.ndarray, edges: np.ndarray, isolate_max: bool) -> np.ndarray:
    """Associe chaque durée d'exposition à son indice de tranche brute."""
    e = np.asarray(exposure, dtype=np.float64)
    if edges.size < 2:
        return np.zeros(e.size, dtype=np.int64)
    band = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, edges.size - 2)
    if isolate_max:
        band = np.where(e >= edges[-1], edges.size - 1, band)
    return band

def fit_exposure_recalibration(
    claims: np.ndarray,
    mu: np.ndarray,
    exposure: np.ndarray,
    n_bands: int,
) -> ExposureRecalibration:
    """Apprend un recalage par tranches quantiles d'exposition en fusionnant les tranches sans sinistre.

    Args:
        claims: Nombres de sinistres observés par police.
        mu: Nombres de sinistres attendus a priori.
        exposure: Durées d'exposition par police.
        n_bands: Nombre cible de tranches quantiles d'exposition (>= 1).

    Returns:
        Objet `ExposureRecalibration` prêt à être appliqué à des prédictions.

    Raises:
        ValueError: Si `n_bands < 1` ou si les entrées sont vides ou incompatibles.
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
    isolate_max = bool(edges.size >= 2 and quantiles.size >= 2 and quantiles[-2] == quantiles[-1])
    band = _assign_exposure_bands(e, edges, isolate_max)
    n_eff = 1 if edges.size < 2 else (edges.size if isolate_max else edges.size - 1)

    # Regroupe toute tranche sans sinistre ou sans espérance avec une tranche adjacente afin de préserver l'équilibre global.
    groups: list[list[int]] = [[b] for b in range(n_eff)]
    obs_g = [float(np.sum(k[band == b])) for b in range(n_eff)]
    exp_g = [float(np.sum(m[band == b])) for b in range(n_eff)]
    while len(groups) > 1:
        bad = [i for i in range(len(groups)) if obs_g[i] <= 0.0 or exp_g[i] <= 0.0]
        if not bad:
            break
        idx = bad[0]
        if idx == 0:
            nbr = 1
        elif idx == len(groups) - 1:
            nbr = idx - 1
        else:
            nbr = idx - 1 if exp_g[idx - 1] <= exp_g[idx + 1] else idx + 1
        lo_i, hi_i = (nbr, idx) if nbr < idx else (idx, nbr)
        groups[lo_i] = groups[lo_i] + groups[hi_i]
        obs_g[lo_i] += obs_g[hi_i]
        exp_g[lo_i] += exp_g[hi_i]
        del groups[hi_i], obs_g[hi_i], exp_g[hi_i]

    band_map = np.zeros(n_eff, dtype=np.int64)
    for g_idx, members in enumerate(groups):
        for b in members:
            band_map[b] = g_idx
    ratios = np.array(
        [o / ex if (o > 0.0 and ex > 0.0) else 1.0 for o, ex in zip(obs_g, exp_g)],
        dtype=np.float64,
    )
    return ExposureRecalibration(edges=edges, isolate_max=isolate_max, band_map=band_map, ratios=ratios)

def apply_exposure_recalibration(
    recal: ExposureRecalibration,
    mu: np.ndarray,
    exposure: np.ndarray,
) -> np.ndarray:
    """Applique un recalage d'exposition appris à un vecteur d'espérances `mu`.

    Args:
        recal: Objet `ExposureRecalibration` appris sur un échantillon d'entraînement.
        mu: Nombres de sinistres attendus a priori.
        exposure: Durées d'exposition associées.

    Returns:
        Tableau des espérances recalées.
    """
    m = np.asarray(mu, dtype=np.float64)
    e = np.asarray(exposure, dtype=np.float64)
    if m.shape != e.shape or m.size == 0:
        raise ValueError("mu et exposure doivent être non vides et de même forme")
    band = _assign_exposure_bands(e, recal.edges, recal.isolate_max)
    mapped = recal.band_map[band]
    return m * recal.ratios[mapped]

def exposure_recalibration(claims: np.ndarray, mu: np.ndarray, exposure: np.ndarray, n_bands: int) -> np.ndarray:
    """Recale les fréquences attendues `mu` par tranche quantile d'exposition en préservant l'équilibre global.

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
    recal = fit_exposure_recalibration(claims, mu, exposure, n_bands)
    return apply_exposure_recalibration(recal, mu, exposure)

def _validate_a(a: float) -> float:
    """Valide que le paramètre `a` est un réel strictement positif ou `+inf`."""
    if isinstance(a, bool) or not isinstance(a, (int, float)):
        raise ValueError(f"a doit être un réel strictement positif ou +inf, reçu {a!r}")
    a_f = float(a)
    if math.isnan(a_f) or a_f <= 0.0:
        raise ValueError(f"a doit être strictement positif ou +inf, reçu {a!r}")
    return a_f

def _censored_positive_factor(a: float, mu_pos: np.ndarray) -> np.ndarray:
    """Calcule `E[Theta | N >= 1]` de façon numériquement stable pour `mu_pos > 0`."""
    u = np.log1p(mu_pos / a)
    au = a * u
    a1u = (a + 1.0) * u
    out = np.empty_like(mu_pos, dtype=np.float64)
    tiny = au < 1e-10
    huge = au > 500.0
    mid = ~tiny & ~huge
    out[tiny] = (a + 1.0) / a
    out[huge] = 1.0
    if np.any(mid):
        out[mid] = (-np.expm1(-a1u[mid])) / (-np.expm1(-au[mid]))
    return out

def posterior_factor(
    a: float,
    claims: np.ndarray,
    mu: np.ndarray,
    *,
    censored: bool = False,
) -> np.ndarray:
    """Calcule le facteur multiplicatif a posteriori `E[Theta | historique]` (vaut 1 si `a = +inf`).

    Args:
        a: Paramètre de forme de la loi Gamma (`> 0` ou `+inf`).
        claims: Nombres de sinistres observés par police (ou indicatrice `{0, 1}` si `censored=True`).
        mu: Nombres de sinistres attendus a priori (`>= 0`).
        censored: Si `True`, applique l'espérance bayésienne exacte sous censure binaire à 1 (`N >= 1`).

    Returns:
        Tableau des facteurs a posteriori alignés sur `mu`.

    Raises:
        ValueError: Si `a`, `claims` ou `mu` sont invalides ou incompatibles.
    """
    a_f = _validate_a(a)
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    if k.shape != m.shape:
        raise ValueError("claims et mu doivent avoir la même forme")
    if not (bool(np.all(np.isfinite(k))) and bool(np.all(np.isfinite(m)))):
        raise ValueError("claims et mu doivent contenir uniquement des valeurs finies")
    if bool(np.any(k < 0.0)) or bool(np.any(m < 0.0)):
        raise ValueError("claims et mu doivent être positifs ou nuls")
    if bool(np.any((m == 0.0) & (k > 0.0))):
        raise ValueError("impossible d'observer des sinistres positifs avec mu == 0")
    if censored and bool(np.any((k != 0.0) & (k != 1.0))):
        raise ValueError("en mode censuré binaire, claims doit contenir uniquement 0 ou 1")

    if math.isinf(a_f):
        return np.ones_like(m)
    if not censored:
        return np.where((m == 0.0) & (k == 0.0), 1.0, (a_f + k) / (a_f + m))

    out = np.ones_like(m, dtype=np.float64)
    zero_pos_m = (k == 0.0) & (m > 0.0)
    pos_k = k == 1.0
    if np.any(zero_pos_m):
        out[zero_pos_m] = a_f / (a_f + m[zero_pos_m])
    if np.any(pos_k):
        out[pos_k] = _censored_positive_factor(a_f, m[pos_k])
    return out

def aggregate_policy_history(
    policy_ids: np.ndarray,
    claims: np.ndarray,
    mu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Agrège l'historique multi-périodes d'un portefeuille par identifiant d'assuré.

    Args:
        policy_ids: Identifiants d'assuré ou de contrat (une entrée par période observée).
        claims: Nombres de sinistres observés sur chaque période.
        mu: Nombres de sinistres attendus a priori sur chaque période.

    Returns:
        Quadruplet `(unique_ids, total_claims, total_mu, n_periods)` ordonné par identifiant.

    Raises:
        ValueError: Si les entrées sont vides, de tailles incompatibles ou négatives.
    """
    pids = np.asarray(policy_ids)
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    if not (pids.shape == k.shape == m.shape) or pids.ndim != 1:
        raise ValueError("policy_ids, claims et mu doivent être des vecteurs 1D de même longueur")
    if pids.size == 0:
        raise ValueError("l'historique de panel ne doit pas être vide")
    if not (bool(np.all(np.isfinite(k))) and bool(np.all(np.isfinite(m)))):
        raise ValueError("claims et mu doivent contenir uniquement des valeurs finies")
    if bool(np.any(k < 0.0)) or bool(np.any(m < 0.0)):
        raise ValueError("claims et mu doivent être positifs ou nuls")

    unique_ids, inv = np.unique(pids, return_inverse=True)
    n_u = unique_ids.size
    total_claims = np.bincount(inv, weights=k, minlength=n_u).astype(np.float64)
    total_mu = np.bincount(inv, weights=m, minlength=n_u).astype(np.float64)
    n_periods = np.bincount(inv, minlength=n_u).astype(np.int64)
    return unique_ids, total_claims, total_mu, n_periods

def _censored_panel_single(a: float, mu_zero: float, mu_pos_list: np.ndarray) -> float:
    """Calcule `E[Theta | I_1, ..., I_n]` pour un assuré observé en binaire sur `n` périodes."""
    n_pos = int(mu_pos_list.size)
    if n_pos == 0:
        return 1.0 if mu_zero == 0.0 else a / (a + mu_zero)
    if a > 1e6:
        return 1.0
    if n_pos == 1:
        mu_1 = float(mu_pos_list[0])
        delta = math.log1p(mu_1 / (a + mu_zero))
        ad = a * delta
        if ad < 1e-10:
            ratio = (a + 1.0) / a
        elif ad > 500.0:
            ratio = 1.0
        else:
            ratio = (-math.expm1(-(a + 1.0) * delta)) / (-math.expm1(-ad))
        return (a / (a + mu_zero)) * ratio

    c = mu_pos_list / (a + mu_zero)
    lo = max(0.0, a - 15.0 * math.sqrt(a)) if a > 200.0 else 0.0
    hi = (a + 15.0 * math.sqrt(a)) if a > 200.0 else math.inf

    def _prod_term(u: float) -> float:
        p = 1.0
        for ci in c:
            p *= -math.expm1(-ci * u)
        return p

    den, _ = integrate.quad(lambda u: float(stats.gamma.pdf(u, a)) * _prod_term(u), lo, hi, epsabs=1e-12, epsrel=1e-10)
    num, _ = integrate.quad(lambda u: float(stats.gamma.pdf(u, a + 1.0)) * _prod_term(u), lo, hi, epsabs=1e-12, epsrel=1e-10)
    if den <= 0.0 or not math.isfinite(num / den):
        return 1.0
    return float((a / (a + mu_zero)) * (num / den))

def posterior_factor_panel(
    a: float,
    policy_ids: np.ndarray,
    claims: np.ndarray,
    mu: np.ndarray,
    *,
    censored: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule le facteur a posteriori par assuré sur un panel longitudinal multi-périodes.

    Args:
        a: Paramètre de forme de la loi Gamma (`> 0` ou `+inf`).
        policy_ids: Identifiants d'assuré pour chaque ligne d'historique.
        claims: Sinistres observés par période (ou indicatrice `{0, 1}` si `censored=True`).
        mu: Sinistres attendus a priori par période.
        censored: Si `True`, applique la mise à jour bayésienne exacte sous censure binaire par période.

    Returns:
        Couple `(unique_ids, factors)` donnant le facteur a posteriori de chaque assuré.
    """
    a_f = _validate_a(a)
    pids = np.asarray(policy_ids)
    k = np.asarray(claims, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    unique_ids, total_claims, total_mu, _ = aggregate_policy_history(pids, k, m)
    if bool(np.any((m == 0.0) & (k > 0.0))):
        raise ValueError("impossible d'observer des sinistres positifs avec mu == 0")
    if censored and bool(np.any((k != 0.0) & (k != 1.0))):
        raise ValueError("en mode censuré binaire, claims doit contenir uniquement 0 ou 1")

    if math.isinf(a_f):
        return unique_ids, np.ones(unique_ids.size, dtype=np.float64)
    if not censored:
        return unique_ids, posterior_factor(a_f, total_claims, total_mu, censored=False)

    order = np.argsort(pids, kind="mergesort")
    pids_s = pids[order]
    k_s = k[order]
    m_s = m[order]
    _, starts, counts_u = np.unique(pids_s, return_index=True, return_counts=True)
    factors = np.empty(unique_ids.size, dtype=np.float64)
    for idx, (st, cnt) in enumerate(zip(starts.tolist(), counts_u.tolist())):
        ks = k_s[st : st + cnt]
        ms = m_s[st : st + cnt]
        mu_zero = float(np.sum(ms[ks == 0.0]))
        mu_pos = ms[ks == 1.0]
        factors[idx] = _censored_panel_single(a_f, mu_zero, mu_pos)
    return unique_ids, factors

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

def _profile_bounds(
    a_hat: float,
    ll_hat: float,
    claims: np.ndarray,
    mu: np.ndarray,
    method: Method,
) -> tuple[float, float, bool]:
    """Calcule les bornes de l'intervalle à 95 % par profil de vraisemblance en ln(a)."""
    drop = 0.5 * float(stats.chi2.ppf(0.95, 1))

    def gap(log_a: float) -> float:
        """Évalue l'écart au seuil de profil de vraisemblance pour `log_a`."""
        return ll_hat - loglik_a(math.exp(log_a), claims, mu, method) - drop

    lo_b, hi_b = LOG_A_BOUNDS
    centre = math.log(a_hat) if math.isfinite(a_hat) else hi_b
    low_at_bound = bool(gap(lo_b) <= 0.0 or gap(centre) >= 0.0)
    low = math.exp(lo_b) if low_at_bound else math.exp(optimize.brentq(gap, lo_b, centre))
    if math.isinf(a_hat) or ll_hat - loglik_a(math.inf, claims, mu, method) <= drop or gap(hi_b) <= 0.0 or gap(centre) >= 0.0:
        high = math.inf
    else:
        high = math.exp(optimize.brentq(gap, centre, hi_b))
    return float(low), float(high), low_at_bound

def estimate_a(claims: np.ndarray, mu: np.ndarray, method: Method, mask: Optional[np.ndarray] = None) -> AEstimate:
    """Estime le paramètre de forme `a` à fréquences a priori `mu` figées.

    Args:
        claims: Nombres de sinistres observés par police.
        mu: Nombres de sinistres attendus a priori.
        method: Estimateur (`moments`, `nb2` ou `censure`).
        mask: Masque booléen optionnel sélectionnant un sous-ensemble de polices.

    Returns:
        Estimation `AEstimate` contenant le point, l'intervalle à 95 %, le gain et la p-valeur au bord.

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

    binary_response = bool(np.max(k) <= 1.0)
    if binary_response and method in ("moments", "nb2"):
        warnings.warn(
            "Les estimateurs 'moments' et 'nb2' supposent des comptages non censurés ; "
            "sur une réponse binaire (max(claims) <= 1), utiliser method='censure'.",
            UserWarning,
            stacklevel=2,
        )

    if method == "moments":
        inv_a = float(np.sum((k - m) ** 2 - k) / np.sum(m**2))
        a = 1.0 / inv_a if inv_a > 0 else math.inf
        return AEstimate(
            "moments",
            a,
            math.nan,
            math.nan,
            math.nan,
            int(k.size),
            float(k.sum()),
            lr_pvalue=math.nan,
            binary_response=binary_response,
            ci_low_at_bound=False,
        )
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
    gain = max(ll_hat - ll_poisson, 0.0)
    lr_pvalue = 0.5 * float(stats.chi2.sf(2.0 * gain, 1)) if gain > 0.0 else 1.0
    low, high, low_at_bound = _profile_bounds(a_hat, ll_hat, k, m, method)
    return AEstimate(
        method,
        a_hat,
        low,
        high,
        gain,
        int(k.size),
        float(k.sum()),
        lr_pvalue=lr_pvalue,
        binary_response=binary_response,
        ci_low_at_bound=low_at_bound,
    )
