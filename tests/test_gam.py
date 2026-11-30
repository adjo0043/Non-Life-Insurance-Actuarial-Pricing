"""Tests du GAM de fréquence dérivé d'une spécification de GLM."""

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
    """Seules les formes continues reçoivent une spline ; facteurs et géographie restent paramétriques."""
    assert smooth_variables(SPEC) == ("driv_m_age", "veh_age")
    with pytest.raises(TypeError):
        PoissonGAMFrequencyModel(("driv_m_age",))  # type: ignore[arg-type]


def test_without_smooth_terms_matches_glm(prepared_md):
    """Sans variable continue, le GAM est le GLM de même spécification."""
    train, _ = prepared_md
    spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("veh_type", "factor"), GLMTerm("geo_postcode_2digits", "region")))
    gam = PoissonGAMFrequencyModel(spec).fit(train)
    glm = PoissonGLMFrequencyModel(spec).fit(train)
    assert gam.smooth_summary().empty
    assert gam.diagnostics_summary()["deviance"] == pytest.approx(glm.diagnostics_summary()["deviance"], rel=1e-6)


def test_fit_balance_effects_and_prediction(prepared_md):
    """Équilibre global, effet lissé égal à 1 à la référence, prédictions game finies et positives."""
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
