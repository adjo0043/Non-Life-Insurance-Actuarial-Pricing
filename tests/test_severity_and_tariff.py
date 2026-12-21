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

def test_gam_severity_unit_scaling_bi_cv_unsupported_terms_and_smooth_effect(portfolio, standard_transformers):
    """Vérifie la stabilité CV du GAM en BI, le rejet des termes non supportés et smooth_effect avec offset/ratio."""
    from _common import apply_transformers

    with pytest.raises(NotImplementedError):
        GAMSeverityModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            SEV_FEATS_MD,
            tensor_terms=(("driv_m_age", "veh_value"),),
        )
    with pytest.raises(NotImplementedError):
        GAMSeverityModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            SEV_FEATS_BI,
            by_interactions={"driv_m_age": "veh_type"},
        )

    gam_cfg = GAMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, SEV_FEATS_BI)
    assert "by_interactions" in gam_cfg.hyperparameters

    train_raw, _ = portfolio
    tr_bi = apply_transformers(standard_transformers(), train_raw.for_peril("bi"))[0]
    gam_bi = GAMSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("veh_power", "driv_m_age"),
        spline_terms=("veh_power", "driv_m_age"),
        n_splines=5,
        smoothing_lambda=10.0,
    )
    fitted_bi = gam_bi.fit(tr_bi)
    xs = fitted_bi._design.build_smooth(tr_bi.filter_positive_claims(), unit_scale=True)
    assert xs is not None and float(xs.min()) >= 0.0 and float(xs.max()) <= 1.0

    cv_bi = cross_validate_model(gam_bi, tr_bi, n_splits=5, random_state=42)
    assert float(sum(cv_bi.fold_scores)) / len(cv_bi.fold_scores) < 6.0

    # Vérifie smooth_effect avec base_model (offset) et model_value_ratio=True sur veh_value
    tr_md = apply_transformers(standard_transformers(), train_raw.for_peril("md"))[0]
    base_p1 = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(tr_md)
    gam_off = GAMSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("driv_m_age", "veh_value"),
        spline_terms=("driv_m_age", "veh_value"),
        n_splines=6,
        smoothing_lambda=10.0,
        base_model=base_p1,
        model_value_ratio=True,
    ).fit(tr_md)
    eff_val = gam_off.smooth_effect(tr_md, "veh_value", [10000.0, 20000.0, 40000.0], reference=20000.0)
    assert eff_val["severity"].iloc[2] > eff_val["severity"].iloc[0]
    assert eff_val.loc[eff_val["x"] == 20000.0, "relativity"].iloc[0] == pytest.approx(1.0)

def test_dispersion_df_with_multiclaim_weights_and_exact_loglik(portfolio, prepared_md):
    """Vérifie df_resid = n_obs - edf sur polices multi-sinistrées, convergence L1, t_value et AIC/BIC exacts."""
    from actuarial_pricing.modeling.severity._design import fit_gamma_or_lognormal

    rng = np.random.default_rng(7)
    n = 60
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    w = np.full(n, 3.0)
    y = np.exp(7.0 + 0.2 * x[:, 1] + rng.normal(0.0, 0.25, size=n))
    off = np.zeros(n)

    res_g = fit_gamma_or_lognormal(x, y, y, w, off, distribution="gamma", alpha=0.0)
    mu_g = res_g.balance_multiplier * np.exp(x @ res_g.beta)
    expected_phi = float(np.sum(w * ((y - mu_g) / mu_g) ** 2) / (n - 2))
    assert res_g.dispersion == pytest.approx(expected_phi, rel=1e-6)
    assert res_g.effective_df == pytest.approx(2.0, rel=1e-6)
    assert np.isfinite(res_g.log_likelihood)

    with pytest.warns(UserWarning):
        res_ln = fit_gamma_or_lognormal(x, y, y, w, off, distribution="lognormal", alpha=0.05, l1_ratio=1.0, max_iter=1)
    assert res_ln.iterations == 1
    assert isinstance(res_ln.converged, bool)

    train_prep, _ = prepared_md
    glm_g = GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, ("driv_m_age", "veh_value"), model_value_ratio=True).fit(train_prep)
    diag_g = glm_g.diagnostics_summary()
    assert np.isfinite(diag_g["log_likelihood"]) and np.isfinite(diag_g["aic"]) and np.isfinite(diag_g["bic"])
    coef_df = glm_g.coefficient_table()
    assert "t_value" in coef_df.columns and "z_value" not in coef_df.columns

    # Modèle année seule via admi_risk_year
    glm_yr = GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, ("admi_risk_year",)).fit(train_prep)
    assert set(glm_yr.coefficient_table()["term"]) >= {"(constante)"}

def test_inflation_per_year_cap_composite_consistency_and_tariff_severity(portfolio, standard_transformers):
    """Vérifie le plafond annuel d'inflation, la cohérence GPD, la propagation composite et predict_severity tarifaire."""
    import importlib.util
    import sys
    from pathlib import Path
    from typing import get_type_hints

    from _common import apply_transformers
    from actuarial_pricing.analytics.exposure import severity_inflation_index
    from actuarial_pricing.modeling.severity.composite import GPDExcessSeverityModel, _compute_year_thresholds

    sev_common_path = Path(__file__).resolve().parents[1] / "scripts" / "severity" / "_common.py"
    spec = importlib.util.spec_from_file_location("sev_common_mod", sev_common_path)
    assert spec is not None and spec.loader is not None
    sev_common = importlib.util.module_from_spec(spec)
    sys.modules["sev_common_mod"] = sev_common
    spec.loader.exec_module(sev_common)
    hints = get_type_hints(sev_common.PerilSeverityData)
    assert "claiming_pos_map" in hints

    train_raw, game_raw = portfolio
    md = train_raw.for_peril("md")
    idx_md = severity_inflation_index(md, base_year=2024, cap_quantile=0.95)
    assert idx_md[2021] > 1.30 and idx_md[2024] == pytest.approx(1.0)

    # Split temporel sans l'exercice de référence 2024 : pas de repli silencieux à 1.0
    yr_arr = md.column_array("admi_risk_year").astype(int)
    md_pre24 = md.subset_by_indices(np.flatnonzero(yr_arr < 2024))
    u_ref, u_by_yr = _compute_year_thresholds(md_pre24, 0.95, reference_year=2024)
    assert u_ref > 0.0 and len(set(round(v, 4) for v in u_by_yr.values())) > 1

    # Cohérence exacte mean_excess_ref == sigma / (1 - xi) même sur queue lourde
    clm = md.filter_positive_claims()
    rng = np.random.default_rng(11)
    heavy = clm._with_col_overrides({"claim_amount": 500.0 * (rng.pareto(1.3, size=clm.size()) + 1.0)})
    gpd_heavy = GPDExcessSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, ("driv_m_age",), threshold_quantile=0.90).fit(heavy)
    gp = gpd_heavy.gpd_params
    assert gp["mean_excess_ref"] == pytest.approx(gp["sigma"] / (1.0 - gp["xi"]), rel=1e-6)

    # _fit_single_peril_engine conserve total_balance_factor dans predict_severity
    pricing_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "pricing")
    if pricing_dir not in sys.path:
        sys.path.insert(0, pricing_dir)
    from run_game_tariff import _fit_single_peril_engine

    tr_md, ga_md = apply_transformers(standard_transformers(), md, game_raw.for_peril("md"))
    freq_m = PoissonGLMFrequencyModel(GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "log"))))
    sev_m = CompositeSplicedSeverityModel(
        GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, ("driv_m_age", "geo_postcode_2digits"), geo_granularity="province", min_level_claims=25.0),
        threshold_quantile=0.95,
    )
    eng = _fit_single_peril_engine(freq_m, sev_m, tr_md, calibration_factor=1.02)
    sev_fit = sev_m.fit(tr_md)
    assert sev_fit.components[1].hyperparameters["geo_granularity"] == "province"
    assert sev_fit.components[1].hyperparameters["min_level_claims"] == pytest.approx(25.0)
    np.testing.assert_allclose(eng.predict_severity(ga_md), sev_fit.predict(ga_md), rtol=1e-10)

def test_severity_glm_profile_aicc_monotonicity_and_gam_from_glm(portfolio, standard_transformers):
    """Vérifie la monotonie d'AIC/AICc profilés en GLM MD et la stabilité P-spline GCV de `GAMSeverityModel.from_glm`."""
    from _common import apply_transformers

    train_raw, game_raw = portfolio
    tr_md, ga_md = apply_transformers(standard_transformers(), train_raw.for_peril("md"), game_raw.for_peril("md"))
    tr_bi, ga_bi = apply_transformers(standard_transformers(), train_raw.for_peril("bi"), game_raw.for_peril("bi"))

    glm_yr = GammaGLMSeverityModel(ModelingPhase.PHASE_3_GEOGRAPHIC, ("admi_risk_year",), include_risk_year=True).fit(tr_md)
    glm_age = GammaGLMSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("driv_m_age",),
        continuous_forms={"driv_m_age": "log"},
        include_risk_year=True,
    ).fit(tr_md)
    glm_md = GammaGLMSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("driv_m_age", "flg_missing_ycf"),
        continuous_forms={"driv_m_age": "log"},
        include_risk_year=True,
    ).fit(tr_md)

    d_yr, d_age, d_md = glm_yr.diagnostics_summary(), glm_age.diagnostics_summary(), glm_md.diagnostics_summary()
    assert d_md["log_likelihood"] > d_age["log_likelihood"] > d_yr["log_likelihood"]
    assert d_md["aicc"] < d_age["aicc"] < d_yr["aicc"]

    gam_md = GAMSeverityModel.from_glm(glm_md, n_splines=7, gamma_gcv=2.0, smoothing_method="gcv").fit(tr_md)
    diag_gam_md = gam_md.diagnostics_summary()
    assert diag_gam_md["converged"] and diag_gam_md["smoothing_method"] == "gcv"
    assert np.all(np.isfinite(gam_md.predict(ga_md))) and np.all(gam_md.predict(ga_md) > 0.0)

    glm_bi = GammaGLMSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("veh_value",),
        continuous_forms={"veh_value": "lin"},
        include_risk_year=False,
    )
    gam_bi = GAMSeverityModel.from_glm(glm_bi, n_splines=5, gamma_gcv=2.0, smoothing_method="gcv")
    cv_bi = cross_validate_model(gam_bi, tr_bi, n_splits=5, random_state=42)
    assert float(cv_bi.mean_score) < 3.80
    fit_bi = gam_bi.fit(tr_bi)
    assert np.all(np.isfinite(fit_bi.predict(ga_bi))) and np.all(fit_bi.predict(ga_bi) > 0.0)

def test_tariff_default_peril_specs_and_resolution(tmp_path):
    """Vérifie les spécifications par défaut (MD : GAM×GLM, BI : GLM×Baseline) et la résolution des surcharges."""
    import sys
    from pathlib import Path

    from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel

    pricing_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "pricing")
    if pricing_dir not in sys.path:
        sys.path.insert(0, pricing_dir)
    from run_game_tariff import (
        DEFAULT_FREQ_BY_PERIL,
        DEFAULT_SEV_BY_PERIL,
        _frequency_cache_name,
        _frequency_label,
        _resolve_frequency_model,
        _resolve_peril_family,
        _resolve_severity_model,
    )

    assert DEFAULT_FREQ_BY_PERIL == {"md": "gam", "bi": "glm"}
    assert DEFAULT_SEV_BY_PERIL == {"md": "glm", "bi": "baseline"}

    assert _resolve_peril_family("md", None, None, DEFAULT_FREQ_BY_PERIL) == "gam"
    assert _resolve_peril_family("bi", None, None, DEFAULT_FREQ_BY_PERIL) == "glm"
    assert _resolve_peril_family("md", None, "glm", DEFAULT_FREQ_BY_PERIL) == "glm"
    assert _resolve_peril_family("md", "boosted_glm", "glm", DEFAULT_FREQ_BY_PERIL) == "boosted_glm"

    f_md = _resolve_frequency_model("md", tmp_path, DEFAULT_FREQ_BY_PERIL["md"])
    f_bi = _resolve_frequency_model("bi", tmp_path, DEFAULT_FREQ_BY_PERIL["bi"])
    assert isinstance(f_md, PoissonGAMFrequencyModel) and _frequency_label(f_md) == "GAM"
    assert isinstance(f_bi, PoissonGLMFrequencyModel) and _frequency_label(f_bi) == "GLM"
    assert _frequency_cache_name(f_md) == "GAM" and _frequency_cache_name(f_bi) == "GLM"

    s_md, s_md_label = _resolve_severity_model("md", tmp_path, DEFAULT_SEV_BY_PERIL["md"])
    s_bi, s_bi_label = _resolve_severity_model("bi", tmp_path, DEFAULT_SEV_BY_PERIL["bi"])
    assert isinstance(s_md, GammaGLMSeverityModel) and s_md_label == "GLM"
    assert isinstance(s_bi, BaselineMeanSeverityModel) and s_bi_label == "Baseline"
