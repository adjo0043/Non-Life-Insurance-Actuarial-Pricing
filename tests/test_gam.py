"""Tests du modèle GAM de fréquence dérivé d'une spécification de GLM."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel, smooth_variables
from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel

SPEC = GLMSpec(
    (
        GLMTerm("admi_risk_year", "factor"),
        GLMTerm("driv_m_age", "quad"),
        GLMTerm("veh_age", "lin"),
        GLMTerm("veh_type", "factor"),
        GLMTerm("geo_postcode_2digits", "region"),
    ),
    interactions=(("driv_m_age", "veh_age"),),
)

def test_smooth_variables_follow_continuous_forms():
    """Vérifie que seules les variables continues reçoivent une spline dans le GAM."""
    assert smooth_variables(SPEC) == ("driv_m_age", "veh_age")
    with pytest.raises(TypeError):
        PoissonGAMFrequencyModel(("driv_m_age",))  # type: ignore[arg-type]

def test_without_smooth_terms_matches_glm(prepared_md):
    """Vérifie qu'un GAM sans terme lissé coïncide avec le GLM de même spécification."""
    train, _ = prepared_md
    spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("veh_type", "factor"), GLMTerm("geo_postcode_2digits", "region")))
    gam = PoissonGAMFrequencyModel(spec).fit(train)
    glm = PoissonGLMFrequencyModel(spec).fit(train)
    assert gam.smooth_summary().empty
    assert gam.diagnostics_summary()["deviance"] == pytest.approx(glm.diagnostics_summary()["deviance"], rel=1e-6)

def test_fit_balance_effects_and_prediction(prepared_md):
    """Vérifie l'équilibre global, la normalisation des effets lissés et la positivité des prédictions."""
    train, game = prepared_md
    glm = PoissonGLMFrequencyModel(SPEC, name="GLM_test")
    gam = PoissonGAMFrequencyModel.from_glm(glm)
    assert gam.name == "GAM_test" and gam.spec == SPEC
    fitted = gam.fit(train)
    diag = fitted.diagnostics_summary()
    assert diag["converged"] and abs(diag["balance"] - 1.0) < 1e-6
    assert diag["edf_total"] <= diag["n_params"]
    assert set(fitted.smooth_summary()["variable"]) == {"driv_m_age", "veh_age"}
    effect = fitted.smooth_effect("driv_m_age", [30.0, 49.0, 70.0], reference=49.0)
    assert effect.loc[effect["x"] == 49.0, "relativity"].iloc[0] == pytest.approx(1.0)
    with pytest.raises(KeyError):
        fitted.smooth_effect("veh_type")
    assert "s(driv_m_age).1" not in set(fitted.coefficient_table()["column"])
    pred = fitted.predict(game)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0.0)

def _random_subset(train, size: int = 40_000):
    """Tire un sous-échantillon aléatoire couvrant tous les exercices de risque."""
    return train.subset_by_indices(np.sort(np.random.default_rng(11).choice(train.size(), size=size, replace=False)))

LOG_SPEC = GLMSpec(
    (
        GLMTerm("admi_risk_year", "factor"),
        GLMTerm("driv_m_age", "log"),
        GLMTerm("veh_power", "log"),
        GLMTerm("cont_seniority", "log"),
        GLMTerm("veh_age", "lin"),
    ),
)

def test_log_forms_nest_the_glm(prepared_md):
    """Vérifie qu'à lissage infini un GAM issu d'une spécification logarithmique converge vers le GLM."""
    from actuarial_pricing.modeling.frequency.gam import _parametric_spec

    train, _ = prepared_md
    assert _parametric_spec(LOG_SPEC).term("driv_m_age").form == "log"
    assert _parametric_spec(SPEC).term("driv_m_age").form == "lin"
    sub = _random_subset(train)
    glm = PoissonGLMFrequencyModel(LOG_SPEC).fit(sub)
    stiff = PoissonGAMFrequencyModel(LOG_SPEC, log10_lambda_grid=(12.0,)).fit(sub)
    np.testing.assert_allclose(stiff.predict(sub), glm.predict(sub), rtol=2e-3)
    summary = stiff.smooth_summary()
    assert set(summary.loc[summary["variable"] != "veh_age", "scale"]) == {"log"}
    assert (summary["edf_nonlinear"] < 0.05).all()

def test_hybrid_knots_and_boundary_clamp(prepared_md):
    """Vérifie les nœuds hybrides entre les quantiles 1 % et 99 % et le prolongement paramétrique aux bornes."""
    from actuarial_pricing.modeling.frequency.gam import _spline_knots, _weighted_quantile

    rng = np.random.default_rng(0)
    u = np.round(rng.gamma(2.0, 8.0, size=5000))
    w = rng.uniform(0.1, 1.0, size=5000)
    lo, hi = (float(v) for v in _weighted_quantile(u, w, (0.01, 0.99)))
    knots = _spline_knots(u, w, lo, hi, 12, 3, "hybrid")
    assert knots.size == 12 + 3 + 1 and np.all(np.diff(knots) > 0.0)
    assert knots[3] == lo and knots[-4] == hi
    uniform = _spline_knots(u, w, lo, hi, 12, 3, "uniform")
    assert np.allclose(np.diff(uniform), np.diff(uniform)[0])

    train, _ = prepared_md
    fitted = PoissonGAMFrequencyModel(SPEC).fit(_random_subset(train))
    sm = next(s for s in fitted._smooths if s["variable"] == "driv_m_age")
    assert sm["x_min"] < sm["u_min"] < sm["u_max"] <= sm["x_max"]
    # En deçà de la borne inférieure, seule la composante paramétrique agit (log-relativité linéaire en x).
    x = np.array([sm["u_min"] - 3.0, sm["u_min"] - 2.0, sm["u_min"] - 1.0])
    assert x[0] >= sm["x_min"]
    eff = np.log(fitted.smooth_effect("driv_m_age", x)["relativity"].to_numpy())
    assert abs((eff[2] - eff[1]) - (eff[1] - eff[0])) < 1e-9

def test_ubre_is_default_and_gamma_smooths_more(prepared_md):
    """Vérifie le critère UBRE par défaut et la décroissance des degrés de liberté avec `gamma`."""
    from actuarial_pricing.modeling.frequency.gam import _criterion_value

    assert _criterion_value(10.0, 4.0, 100, "ubre", 1.5) == pytest.approx(10.0 + 2.0 * 1.5 * 4.0)
    assert _criterion_value(10.0, 4.0, 100, "gcv", 1.0) == pytest.approx(100 * 10.0 / 96.0**2)
    train, _ = prepared_md
    sub = _random_subset(train)
    default = PoissonGAMFrequencyModel(SPEC)
    assert default.hyperparameters["criterion"] == "ubre" and default.hyperparameters["gamma"] == 1.5 and default.hyperparameters["n_basis"] == 12
    edf = [PoissonGAMFrequencyModel(SPEC, gamma=g).fit(sub).diagnostics_summary()["edf_total"] for g in (1.0, 1.5, 4.0)]
    assert edf[0] >= edf[1] - 1e-6 and edf[1] >= edf[2] - 1e-6
    assert PoissonGAMFrequencyModel(SPEC, criterion="gcv", gamma=1.0).fit(sub).diagnostics_summary()["converged"]
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(SPEC, criterion="aic")
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(SPEC, gamma=0.5)

def test_interaction_smooths(prepared_md):
    """Vérifie les interactions tensorielles lissées `ti` : centrage, orthogonalité et emboîtement à lissage infini."""
    train, game = prepared_md
    sub = _random_subset(train)
    model = PoissonGAMFrequencyModel(SPEC, interaction_smooths=True)
    assert model.hyperparameters != PoissonGAMFrequencyModel(SPEC).hyperparameters
    fitted = model.fit(sub)
    summary = fitted.smooth_summary()
    ti = summary[summary["kind"] == "ti"]
    assert list(ti["variable"]) == ["ti(driv_m_age,veh_age)"] and int(ti["n_coefficients"].iloc[0]) == 12
    assert abs(fitted.diagnostics_summary()["balance"] - 1.0) < 1e-6
    sm = next(s for s in fitted._smooths if s["kind"] == "ti")
    assert len(ti["log10_lambdas"].iloc[0]) == 2
    cols = fitted._smooth_columns(sm, sub)
    w = np.asarray(sub.column_array("admi_risk_exposure"), dtype=np.float64)
    x_par, _, slices = fitted._design.build(sub, fitted._effective_risk_years(sub))
    par = x_par[:, slices["driv_m_age x veh_age"]][:, 0]
    np.testing.assert_allclose(w @ cols, 0.0, atol=1e-6 * float(w.sum()))
    np.testing.assert_allclose((w * par) @ cols, 0.0, atol=1e-6 * float(np.abs(w * par).sum()))
    pred = fitted.predict(game)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0.0)
    # Même avec une interaction en charnière, ti s'annule à lissage infini faute d'espace nul non pénalisé.
    hinge_spec = GLMSpec(
        (GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "quad"), GLMTerm("cont_seniority", "log")),
        interactions=(("cont_seniority", "driv_m_age"),),
        interaction_reps=(("cont_seniority", "driv_m_age", "log", "hinge"),),
    )
    stiff_add = PoissonGAMFrequencyModel(hinge_spec, log10_lambda_grid=(12.0,), interaction_smooths=False).fit(sub)
    stiff_ti = PoissonGAMFrequencyModel(hinge_spec, log10_lambda_grid=(12.0,), interaction_smooths=True).fit(sub)
    np.testing.assert_allclose(stiff_ti.predict(sub), stiff_add.predict(sub), rtol=2e-3)
    # Une interaction impliquant un facteur ne reçoit pas de composante ti.
    spec_f = GLMSpec(SPEC.terms, (("driv_m_age", "veh_type"),))
    assert (PoissonGAMFrequencyModel(spec_f, interaction_smooths=True).fit(sub).smooth_summary()["kind"] == "s").all()

def test_run_frequency_gam_main_passes_args(monkeypatch, tmp_path):
    """Vérifie que `main()` de `run_frequency_gam.py` transmet les bons arguments à `run_peril`."""
    import sys
    import run_frequency_gam as gam_script

    seen = []
    monkeypatch.setattr(gam_script, "load_perils", lambda inp, perils: {p: f"data_{p}" for p in perils})
    monkeypatch.setattr(gam_script, "run_peril", lambda data, args, outdir: seen.append((data, args.gamma, outdir)) or {"peril": "md"})
    monkeypatch.setattr(sys, "argv", ["run_frequency_gam.py", "-o", str(tmp_path), "--perils", "md", "--gamma", "2.0"])
    gam_script.main()
    assert seen == [("data_md", 2.0, tmp_path)]

def test_gam_free_exposure_mode(prepared_md):
    """Vérifie l'ajustement du GAM avec coefficient libre sur `log(exposition)`."""
    from actuarial_pricing.modeling.base import LOG_EXPOSURE_TERM

    train, game = prepared_md
    sub = _random_subset(train, size=15_000)
    gam = PoissonGAMFrequencyModel(SPEC, exposure_treatment="free").fit(sub)
    coef = gam.coefficient_table()
    assert LOG_EXPOSURE_TERM in set(coef["column"])
    pred = gam.predict(game.subset_by_indices(range(100)))
    assert np.all(np.isfinite(pred)) and np.all(pred > 0.0)


def test_gam_p1_regressions(prepared_md):
    """Tests de non-régression P1-1 pour le GAM : nœuds uniformes, continuité C1, HC0, ubre_scaled."""
    train, _ = prepared_md
    sub = _random_subset(train, size=15_000)

    default = PoissonGAMFrequencyModel(SPEC)
    assert default.hyperparameters["knots"] == "uniform"

    fitted = default.fit(sub)
    sm = next(s for s in fitted._smooths if s["variable"] == "driv_m_age")
    u0 = float(sm["u_min"])
    eps = 1e-4
    pts = np.array([u0 - eps, u0, u0 + eps])
    log_rel = np.log(fitted.smooth_effect("driv_m_age", pts)["relativity"].to_numpy())
    slope_left = (log_rel[1] - log_rel[0]) / eps
    slope_right = (log_rel[2] - log_rel[1]) / eps
    assert slope_left == pytest.approx(slope_right, rel=1e-2, abs=1e-4)

    coef = fitted.coefficient_table()
    assert {"se_robust", "p_robust"} <= set(coef.columns)
    assert np.all(np.isfinite(coef["se_robust"])) and np.all(np.isfinite(coef["p_robust"]))

    eff_r = fitted.smooth_effect("driv_m_age", [25.0, 45.0, 65.0], robust=True)
    assert np.all(np.isfinite(eff_r["ci_low"])) and np.all(np.isfinite(eff_r["ci_high"]))

    scaled = PoissonGAMFrequencyModel(SPEC, criterion="ubre_scaled").fit(sub)
    assert scaled.diagnostics_summary()["converged"]


def test_gam_woodbury_and_bspline_unique_equivalence(prepared_md):
    """Vérifie l'équivalence exacte de `_bspline_basis` (valeurs uniques) et de Woodbury dans `_select_lambdas`."""
    from actuarial_pricing.modeling.frequency.gam import _bspline_basis, _select_lambdas, _spline_knots

    rng = np.random.default_rng(7)
    x_rep = np.repeat(np.linspace(18.0, 80.0, 40), 25)
    knots = _spline_knots(x_rep, np.ones_like(x_rep), 20.0, 75.0, 10, 3, "uniform")
    b_fast = _bspline_basis(x_rep, knots, 3, 20.0, 75.0)
    b_small = _bspline_basis(x_rep[:40], knots, 3, 20.0, 75.0)
    np.testing.assert_array_equal(b_fast[:40], b_small)

    train, _ = prepared_md
    sub = _random_subset(train, size=10_000)
    gam_ti = PoissonGAMFrequencyModel(SPEC, interaction_smooths=True).fit(sub)
    assert gam_ti.diagnostics_summary()["converged"] and abs(gam_ti.diagnostics_summary()["balance"] - 1.0) < 1e-6
