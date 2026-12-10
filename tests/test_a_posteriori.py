"""Tests de la tarification a posteriori Poisson-Gamma : vraisemblances, recalage et estimation de `a`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special

from actuarial_pricing.modeling.frequency import (
    BOUNDARY_LR_CRIT_95,
    LOG_A_BOUNDS,
    aggregate_policy_history,
    apply_exposure_recalibration,
    estimate_a,
    exposure_recalibration,
    fit_exposure_recalibration,
    loglik_a,
    posterior_factor,
    posterior_factor_panel,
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
    low, high, low_at_bound = _profile_bounds(10.0, ll_hi + 0.1, k, m, "censure")
    assert math.isfinite(low) and math.isinf(high) and isinstance(low_at_bound, bool)

def test_exposure_recalibration_edge_cases():
    """Vérifie le recalage par tranches d'exposition (fusion tranche vide, exposition constante, masse à 1)."""
    # Tranche sans sinistre fusionnée avec sa voisine : espérances positives et équilibre global exact.
    k = np.array([0.0, 0.0, 1.0, 1.0])
    m = np.array([0.1, 0.1, 0.2, 0.2])
    e = np.array([0.2, 0.3, 0.8, 0.9])
    recal_obj = fit_exposure_recalibration(k, m, e, n_bands=2)
    recal = apply_exposure_recalibration(recal_obj, m, e)
    assert np.all(recal > 0.0)
    assert float(recal.sum()) == pytest.approx(float(k.sum()))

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

def test_posterior_factor_censored_exact_balance_and_validation():
    """Vérifie la formule bayésienne exacte sous censure binaire, l'équilibre et la validation d'entrées."""
    a, mu_val = 1.0, 0.2
    fac = posterior_factor(a, np.array([0.0, 1.0]), np.array([mu_val, mu_val]), censored=True)
    assert fac[0] == pytest.approx(5.0 / 6.0, rel=1e-12)
    assert fac[1] == pytest.approx(11.0 / 6.0, rel=1e-12)
    assert fac[1] > (a + 1.0) / (a + mu_val)

    # Propriété d'équilibre bayésien exacte : P(N=0)*E[Theta|N=0] + P(N>=1)*E[Theta|N>=1] = 1
    p0 = (1.0 + mu_val / a) ** (-a)
    assert p0 * fac[0] + (1.0 - p0) * fac[1] == pytest.approx(1.0, rel=1e-12)

    # Limites : nouveau contrat (mu=0, k=0) -> 1,0 ; mu -> 0+ -> (a+1)/a ; a -> +inf -> 1,0
    assert posterior_factor(a, np.array([0.0]), np.array([0.0]), censored=True)[0] == pytest.approx(1.0)
    assert posterior_factor(a, np.array([0.0]), np.array([0.0]), censored=False)[0] == pytest.approx(1.0)
    assert posterior_factor(2.0, np.array([1.0]), np.array([1e-12]), censored=True)[0] == pytest.approx(1.5, rel=1e-6)
    np.testing.assert_allclose(posterior_factor(math.inf, np.array([0.0, 1.0]), np.array([0.2, 0.2]), censored=True), 1.0)

    for bad_a in (0.0, -1.0, math.nan, True):
        with pytest.raises(ValueError):
            posterior_factor(bad_a, np.array([0.0]), np.array([0.1]))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        posterior_factor(1.0, np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        posterior_factor(1.0, np.array([2.0]), np.array([0.2]), censored=True)
    with pytest.raises(ValueError):
        posterior_factor(1.0, np.array([-1.0]), np.array([0.2]))
    with pytest.raises(ValueError):
        posterior_factor(1.0, np.array([0.0]), np.array([-0.1]))

def test_panel_aggregation_and_posterior_factor_panel_uncensored_and_censored():
    """Vérifie l'agrégation de panel longitudinal et la mise à jour multi-périodes (complète et binaire)."""
    pids = np.array([10, 10, 20, 20, 20, 30])
    claims = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    mu = np.array([0.15, 0.25, 0.20, 0.30, 0.10, 0.0])

    uids, tot_k, tot_m, n_per = aggregate_policy_history(pids, claims, mu)
    np.testing.assert_array_equal(uids, np.array([10, 20, 30]))
    np.testing.assert_allclose(tot_k, np.array([1.0, 2.0, 0.0]))
    np.testing.assert_allclose(tot_m, np.array([0.40, 0.60, 0.0]))
    np.testing.assert_array_equal(n_per, np.array([2, 3, 1]))

    # Mode non censuré : formule (a + k_tot) / (a + mu_tot), et 1,0 pour contrat sans historique
    u_nc, f_nc = posterior_factor_panel(2.0, pids, claims, mu, censored=False)
    np.testing.assert_array_equal(u_nc, uids)
    np.testing.assert_allclose(f_nc, np.array([(2.0 + 1.0) / 2.40, (2.0 + 2.0) / 2.60, 1.0]))

    # Mode censuré binaire : vérification par Monte-Carlo direct pour 1 et 2 périodes sinistrées
    a = 1.5
    u_c, f_c = posterior_factor_panel(a, pids, claims, mu, censored=True)
    np.testing.assert_array_equal(u_c, uids)
    assert f_c[2] == pytest.approx(1.0)
    rng = np.random.default_rng(2026)
    theta_mc = rng.gamma(shape=a, scale=1.0 / a, size=400_000)
    w_id10 = np.exp(-0.15 * theta_mc) * (-np.expm1(-0.25 * theta_mc))
    w_id20 = np.exp(-0.10 * theta_mc) * (-np.expm1(-0.20 * theta_mc)) * (-np.expm1(-0.30 * theta_mc))
    mc_10 = float(np.sum(theta_mc * w_id10) / np.sum(w_id10))
    mc_20 = float(np.sum(theta_mc * w_id20) / np.sum(w_id20))
    assert f_c[0] == pytest.approx(mc_10, rel=1e-2)
    assert f_c[1] == pytest.approx(mc_20, rel=1e-2)

def test_boundary_lr_pvalue_binary_warning_and_oof_recalibration():
    """Vérifie le seuil au bord 50/50, l'avertissement sur réponse binaire et le recalage hors pli."""
    import sys
    from pathlib import Path

    assert BOUNDARY_LR_CRIT_95 == pytest.approx(2.70554345, rel=1e-5)

    k_bin = np.tile([0.0, 1.0], 50)
    m_bin = np.full(100, 0.5)
    with pytest.warns(UserWarning):
        est_mom = estimate_a(k_bin, m_bin, "moments")
    assert est_mom.binary_response
    with pytest.warns(UserWarning):
        est_nb2 = estimate_a(k_bin, m_bin, "nb2")
    assert est_nb2.binary_response and est_nb2.lr_pvalue == pytest.approx(1.0)

    pricing_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "pricing")
    if pricing_dir not in sys.path:
        sys.path.insert(0, pricing_dir)
    from run_a_posteriori import _oof_exposure_recalibration

    rng = np.random.default_rng(7)
    n = 200
    exp_arr = rng.uniform(0.1, 1.0, size=n)
    mu_arr = 0.2 * exp_arr
    clm_arr = (rng.random(n) < 0.15).astype(np.float64)
    folds = ((None, None, np.arange(0, 100)), (None, None, np.arange(100, 200)))
    recal_oof = _oof_exposure_recalibration(clm_arr, mu_arr, exp_arr, folds, n_bands=5)
    assert recal_oof.shape == mu_arr.shape and np.all(np.isfinite(recal_oof)) and np.all(recal_oof > 0.0)
