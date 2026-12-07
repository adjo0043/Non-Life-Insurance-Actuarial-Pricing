"""Tests des modèles de sévérité (GLM, GAM, composite GPD) et du moteur tarifaire multipéril."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel
from actuarial_pricing.modeling.severity import (
    BaselineMeanSeverityModel,
    CompositeSplicedSeverityModel,
    GAMSeverityModel,
    GammaGLMSeverityModel,
    load_severity_glm,
)
from actuarial_pricing.modeling.validation import cross_validate_model
from actuarial_pricing.pricing import MultiPerilTariffEngine, TechnicalTariffEngine

SEV_FEATS_MD = (
    "driv_m_age",
    "driv_y_add_flg",
    "driv_y_age",
    "veh_age",
    "veh_power",
    "veh_value",
    "veh_type",
    "flg_driv_m_age",
    "flg_veh_age",
    "flg_missing_ycf",
    "geo_postcode_2digits",
)
SEV_FEATS_BI = ("driv_m_age", "veh_type", "geo_postcode_2digits")

def test_gamma_and_lognormal_glm_severity_balance_and_persistence(portfolio, prepared_md, tmp_path):
    """Vérifie l'immuabilité, l'équilibre global des variantes GLM de sévérité et leur persistance JSON."""
    train_prep, game_prep = prepared_md
    clm_md = train_prep.for_peril("md").filter_positive_claims()
    obs_total_md = float(np.sum(clm_md.column_array("claim_amount")))
    weights_md = clm_md.column_array("claim_number")

    base_unfitted = GammaGLMSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        SEV_FEATS_MD,
        alpha=1e-3,
        geo_granularity="province",
        continuous_forms={"veh_value": "log", "driv_m_age": "quad"},
    )
    with pytest.raises(AttributeError):
        base_unfitted._alpha = 0.5  # type: ignore[misc]

    fitted_gamma = base_unfitted.fit(train_prep)
    assert not base_unfitted.is_fitted and fitted_gamma.is_fitted
    preds_clm = fitted_gamma.predict(clm_md)
    assert float(np.sum(weights_md * preds_clm)) == pytest.approx(obs_total_md, rel=1e-6)

    diag = fitted_gamma.diagnostics_summary()
    assert diag["converged"] and diag["deviance"] < diag["null_deviance"]
    coef_df = fitted_gamma.coefficient_table()
    assert "(constante)" in set(coef_df["term"])
    assert any(t.startswith("admi_risk_year[") for t in coef_df["term"])
    assert any(t.startswith("geo_postcode_2digits[") for t in coef_df["term"])

    spec_file = tmp_path / "sev_glm_md.json"
    fitted_gamma.to_json(spec_file)
    reloaded = load_severity_glm(spec_file).fit(train_prep)
    np.testing.assert_allclose(reloaded.predict(game_prep), fitted_gamma.predict(game_prep), rtol=1e-10)

    # Variantes LogNormal, ratio sur la valeur du véhicule et winsorisation recalibrée.
    for kw in (
        {"distribution_family": "lognormal"},
        {"model_value_ratio": True},
        {"winsorize_quantile": 0.99, "alpha": 5e-3, "l1_ratio": 0.5},
    ):
        m = GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, SEV_FEATS_MD, **kw).fit(train_prep)
        p_clm = m.predict(clm_md)
        assert float(np.sum(weights_md * p_clm)) == pytest.approx(obs_total_md, rel=1e-5)
        p_game = m.predict(game_prep)
        assert np.all(np.isfinite(p_game)) and np.all(p_game > 0.0)

def test_gam_severity_immutability_balance_and_bi_support(portfolio, standard_transformers):
    """Vérifie l'immuabilité, l'équilibre global et les effets lissés de `GAMSeverityModel` sur MD et BI."""
    from _common import apply_transformers

    train_raw, game_raw = portfolio
    for peril, feats in (("md", SEV_FEATS_MD), ("bi", SEV_FEATS_BI)):
        tr_p, ga_p = apply_transformers(standard_transformers(), train_raw.for_peril(peril), game_raw.for_peril(peril))
        clm_p = tr_p.filter_positive_claims()
        obs_tot = float(np.sum(clm_p.column_array("claim_amount")))
        w_p = clm_p.column_array("claim_number")

        gam_template = GAMSeverityModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            feats,
            n_splines=6 if peril == "md" else 5,
            smoothing_lambda=15.0,
            geo_granularity="region",
        )
        gam_fit = gam_template.fit(tr_p)
        assert not gam_template.is_fitted and gam_fit.is_fitted
        preds_clm = gam_fit.predict(clm_p)
        assert float(np.sum(w_p * preds_clm)) == pytest.approx(obs_tot, rel=1e-5)

        preds_game = gam_fit.predict(ga_p)
        assert preds_game.shape == (ga_p.size(),)
        assert np.all(np.isfinite(preds_game)) and np.all(preds_game > 0.0)

        eff = gam_fit.smooth_effect(tr_p, "driv_m_age", [25.0, 45.0, 65.0], reference=45.0)
        assert eff.loc[eff["x"] == 45.0, "relativity"].iloc[0] == pytest.approx(1.0)

def test_composite_gpd_and_multiperil_tariff_engine(portfolio, standard_transformers):
    """Vérifie la sévérité composite GPD et l'additivité MD + BI de `MultiPerilTariffEngine`."""
    from _common import apply_transformers

    train_raw, game_raw = portfolio
    tr_md, ga_md = apply_transformers(standard_transformers(), train_raw.for_peril("md"), game_raw.for_peril("md"))
    tr_bi, _ = apply_transformers(standard_transformers(), train_raw.for_peril("bi"), game_raw.for_peril("bi"))

    freq_spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "quad"), GLMTerm("geo_postcode_2digits", "region")))
    f_md = PoissonGLMFrequencyModel(freq_spec, name="F_MD").fit(tr_md)
    f_bi = PoissonGLMFrequencyModel(freq_spec, name="F_BI").fit(tr_bi)

    glm_md = GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, SEV_FEATS_MD, alpha=1e-3)
    comp_md = CompositeSplicedSeverityModel(glm_md, threshold_quantile=0.95).fit(tr_md)
    attr_m, prop_m, exc_m = comp_md.components

    # Vérifie l'équivalence entre CompositeSplicedSeverityModel et le moteur tarifaire à trois composantes.
    eng_md = TechnicalTariffEngine(
        freq_model=f_md,
        sev_model=attr_m,
        propensity_model=prop_m,
        excess_sev_model=exc_m,
        calibration_factor=comp_md.total_balance_factor,
    )
    np.testing.assert_allclose(
        eng_md.predict_severity(ga_md) * comp_md.total_balance_factor,
        comp_md.predict(ga_md),
        rtol=1e-10,
    )

    s_bi = GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, SEV_FEATS_BI, alpha=5e-3).fit(tr_bi)
    eng_bi = TechnicalTariffEngine(freq_model=f_bi, sev_model=s_bi, calibration_factor=1.0)

    multi = MultiPerilTariffEngine(md_engine=eng_md, bi_engine=eng_bi)
    assert multi._rep_ok()

    comp_period = multi.predict_technical_premium_components(ga_md)
    np.testing.assert_allclose(comp_period["total"], comp_period["md"] + comp_period["bi"], rtol=1e-12)
    np.testing.assert_allclose(multi.predict_technical_premium(ga_md), comp_period["total"], rtol=1e-12)

    comp_ann_2024 = multi.predict_annual_technical_premium_components(ga_md, risk_year=2024)
    np.testing.assert_allclose(comp_ann_2024["total"], comp_ann_2024["md"] + comp_ann_2024["bi"], rtol=1e-12)

    recal = multi.with_recalibrated_factors(md_factor=1.05 * eng_md.calibration_factor, bi_factor=0.95)
    np.testing.assert_allclose(
        recal.predict_technical_premium(ga_md),
        1.05 * comp_period["md"] + 0.95 * comp_period["bi"],
        rtol=1e-12,
    )

    # La validation croisée évalue la cible réelle sans altération par min_severity_floor.
    cv_rep = cross_validate_model(
        BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, min_severity_floor=10.0),
        tr_bi,
        n_splits=3,
    )
    assert cv_rep._rep_ok() and cv_rep.mean_score > 0.0

def test_resolve_severity_model_baseline_and_unknown(tmp_path):
    """Vérifie la résolution des modèles de référence de sévérité et le rejet des familles inconnues."""
    import sys
    from pathlib import Path

    pricing_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "pricing")
    if pricing_dir not in sys.path:
        sys.path.insert(0, pricing_dir)
    from run_game_tariff import _resolve_severity_model

    base_model, base_label = _resolve_severity_model("bi", tmp_path, "baseline")
    assert isinstance(base_model, BaselineMeanSeverityModel) and base_label == "Baseline"

    ann_model, ann_label = _resolve_severity_model("bi", tmp_path, "baseline_annuel")
    assert isinstance(ann_model, GammaGLMSeverityModel) and ann_label == "Baseline_Annuel"

    with pytest.raises(ValueError):
        _resolve_severity_model("bi", tmp_path, "composite_gpd")
    with pytest.raises(ValueError):
        _resolve_severity_model("md", tmp_path, "inexistant")
