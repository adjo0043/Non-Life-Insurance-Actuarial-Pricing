"""Tests de la tarification a posteriori Poisson-Gamma : vraisemblances, recalage et estimation de `a`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special

from actuarial_pricing.modeling.frequency import (
    LOG_A_BOUNDS,
    estimate_a,
    exposure_recalibration,
    loglik_a,
    posterior_factor,
)
from actuarial_pricing.modeling.frequency.a_posteriori import _profile_bounds

def test_posterior_factor_values_and_poisson_limit():
    """Vérifie le facteur a posteriori fini et la limite neutre lorsque `a` tend vers +∞."""
    k = np.array([0.0, 1.0, 2.0])
    mu = np.array([0.1, 0.2, 0.5])
    np.testing.assert_allclose(posterior_factor(2.0, k, mu), (2.0 + k) / (2.0 + mu))
    np.testing.assert_allclose(posterior_factor(math.inf, k, mu), np.ones_like(mu))

def test_loglik_nb2_exact_and_large_a_precision():
    """Vérifie l'exactitude de la log-vraisemblance NB2 et sa précision numérique pour `a` grand."""
    k = np.array([0.0, 1.0, 2.0, 3.0])
    m = np.array([0.05, 0.2, 0.4, 0.8])
    a = 1.7
    expected = float(np.sum(special.gammaln(a + k) - special.gammaln(a) + a * np.log(a) - (a + k) * np.log(a + m) + k * np.log(m)))
    assert loglik_a(a, k, m, "nb2") == pytest.approx(expected, rel=1e-12)

    # Grand échantillon à a = 1e6 : l'écart au modèle de Poisson doit rester précis sans perte de chiffres.
    m_big = np.full(50_000, 0.05)
    k_big = np.zeros(50_000)
    a_big = 1e6
    diff = loglik_a(a_big, k_big, m_big, "nb2") - loglik_a(math.inf, k_big, m_big, "nb2")
    exact_diff = float(np.sum(-a_big * np.log1p(m_big / a_big) + m_big))
    assert diff == pytest.approx(exact_diff, rel=1e-9)

    with pytest.raises(ValueError):
        loglik_a(1.0, k, m, "moments")

def test_estimate_a_overdispersed_and_poisson_boundary():
    """Vérifie l'estimation de `a` sous surdispersion, à la borne Poisson et avec un masque."""
    rng = np.random.default_rng(123)
    n = 15_000
    mu = rng.uniform(0.05, 0.25, size=n)
    theta = rng.gamma(shape=1.0, scale=1.0, size=n)
    counts = rng.poisson(mu * theta).astype(np.float64)
    censored = (counts > 0).astype(np.float64)

    est_mom = estimate_a(counts, mu, "moments")
    est_nb2 = estimate_a(counts, mu, "nb2")
    est_cen = estimate_a(censored, mu, "censure")
    assert 0.5 < est_mom.a < 2.0 and math.isnan(est_mom.ci_low)
    assert 0.5 < est_nb2.a < 2.0 and est_nb2.ci_low < est_nb2.a < est_nb2.ci_high and est_nb2.loglik_gain > 0.0
    assert 0.2 < est_cen.a < 5.0 and est_cen.ci_low < est_cen.a < est_cen.ci_high and est_cen.loglik_gain > 0.0
    assert not est_nb2.at_boundary

    # Échantillon sous-dispersé (k ∈ {0, 1}, fréquence observée 0,5 > 1 - exp(-0,5)) : borne Poisson atteinte.
    k_under = np.tile([0.0, 1.0], 100)
    mu_under = np.full(200, 0.5)
    for method in ("moments", "nb2", "censure"):
        est_bound = estimate_a(k_under, mu_under, method)
        assert est_bound.at_boundary
        if method != "moments":
            assert math.isinf(est_bound.ci_high) and est_bound.loglik_gain == 0.0

    mask = np.arange(n) < 5_000
    est_masked = estimate_a(counts, mu, "nb2", mask=mask)
    assert est_masked.n == 5_000

    with pytest.raises(ValueError):
        estimate_a(np.array([0.0, 1.0]), np.array([0.1, 0.0]), "nb2")
    with pytest.raises(ValueError):
        estimate_a(np.array([-1.0, 1.0]), np.array([0.1, 0.2]), "nb2")
    with pytest.raises(ValueError):
        estimate_a(np.array([0.0]), np.array([0.1, 0.2]), "nb2")
    with pytest.raises(ValueError):
        estimate_a(np.array([0.0]), np.array([0.1]), "nb2", mask=np.array([False]))

def test_profile_bounds_handles_upper_bound_beyond_grid():
    """Vérifie que `_profile_bounds` renvoie +∞ sans erreur si la borne haute dépasse la grille."""
    k = np.array([0.0, 1.0, 0.0, 0.0])
    m = np.array([0.1, 0.2, 0.1, 0.1])
    # Force un écart négatif ou nul à la borne supérieure de la grille.
    ll_hi = loglik_a(math.exp(LOG_A_BOUNDS[1]), k, m, "censure")
    low, high = _profile_bounds(10.0, ll_hi + 0.1, k, m, "censure")
    assert math.isfinite(low) and math.isinf(high)

def test_exposure_recalibration_edge_cases():
    """Vérifie le recalage par tranches d'exposition dans les cas limites (tranche vide, exposition constante, masse à 1)."""
    # Tranche sans sinistre : les espérances recalées doivent rester strictement positives.
    k = np.array([0.0, 0.0, 1.0, 1.0])
    m = np.array([0.1, 0.1, 0.2, 0.2])
    e = np.array([0.2, 0.3, 0.8, 0.9])
    recal = exposure_recalibration(k, m, e, n_bands=2)
    assert np.all(recal > 0.0)
    assert float(recal[2:].sum()) == pytest.approx(2.0)

    # Exposition constante : une seule tranche est créée en préservant l'équilibre global.
    recal_const = exposure_recalibration(np.array([0.0, 1.0, 1.0]), np.array([0.2, 0.3, 0.5]), np.ones(3), n_bands=5)
    assert float(recal_const.sum()) == pytest.approx(2.0)

    # Masse ponctuelle à 1,0 : isolée dans sa propre tranche pour éviter de biaiser les autres.
    e_mass = np.concatenate([np.linspace(0.1, 0.9, 40), np.ones(60)])
    k_mass = np.where(e_mass == 1.0, 1.0, 2.0)
    m_mass = np.ones_like(e_mass)
    recal_mass = exposure_recalibration(k_mass, m_mass, e_mass, n_bands=5)
    np.testing.assert_allclose(recal_mass[e_mass == 1.0], 1.0)
    np.testing.assert_allclose(recal_mass[e_mass < 1.0], 2.0)

    with pytest.raises(ValueError):
        exposure_recalibration(k, m, e, n_bands=0)
