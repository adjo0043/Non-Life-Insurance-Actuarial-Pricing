"""Tests du GLM de fréquence par phases : spécification, ajustement, persistance et règle de sélection."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.modeling.frequency.glm import (
    GLMSpec,
    GLMTerm,
    PhasedGLMSelection,
    PoissonGLMFrequencyModel,
    SelectionConfig,
    annual_stability,
    load_glm,
)
from actuarial_pricing.modeling.validation import prepare_cv_folds

SPEC = GLMSpec(
    (
        GLMTerm("admi_risk_year", "factor"),
        GLMTerm("driv_m_age", "quad"),
        GLMTerm("veh_age", "ns3"),
        GLMTerm("veh_type", "factor"),
        GLMTerm("geo_postcode_2digits", "region"),
    ),
    interactions=(("driv_m_age", "veh_age"),),
)


def test_spec_validation():
    """Une variable par terme, des formes admises, des parents présents et des interactions valides."""
    with pytest.raises(ValueError):
        GLMSpec((GLMTerm("driv_m_age", "lin"), GLMTerm("driv_m_age", "log")))
    with pytest.raises(ValueError):
        GLMTerm("driv_m_age", "region")
    with pytest.raises(ValueError):
        GLMTerm("driv_m_age", "lin", groups=(("a", "b"),))
    with pytest.raises(ValueError):
        GLMSpec((GLMTerm("veh_years_claim_free", "lin"),))
    with pytest.raises(ValueError):
        GLMSpec((GLMTerm("driv_m_age", "lin"),), interactions=(("driv_m_age", "veh_age"),))


def test_spec_without_cascades_and_round_trip():
    """Retirer un parent retire ses dépendants et leurs interactions ; to_dict/from_dict est exact."""
    spec = GLMSpec(
        (GLMTerm("flg_missing_ycf", "factor"), GLMTerm("veh_years_claim_free", "lin"), GLMTerm("driv_m_age", "lin")),
        interactions=(("driv_m_age", "veh_years_claim_free"),),
    )
    reduced = spec.without("flg_missing_ycf")
    assert reduced.variables == ("driv_m_age",) and reduced.interactions == ()
    assert GLMSpec.from_dict(SPEC.to_dict()) == SPEC


def test_fit_balance_and_persistence(prepared_md, tmp_path):
    """L'ajustement équilibre la charge observée et le JSON restitue les mêmes prédictions."""
    train, game = prepared_md
    model = PoissonGLMFrequencyModel(SPEC, name="GLM_test").fit(train)
    diag = model.diagnostics_summary()
    assert diag["converged"] and abs(diag["balance"] - 1.0) < 1e-6
    assert diag["deviance"] < diag["null_deviance"]
    pred = model.predict(game)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0.0)
    path = tmp_path / "glm.json"
    model.to_json(path)
    reloaded = load_glm(path)
    assert reloaded.spec == SPEC and reloaded.name == "GLM_test"
    np.testing.assert_allclose(reloaded.fit(train).predict(game), pred, rtol=1e-10)
    tests = model.term_tests()
    assert set(tests["term"]) >= {"driv_m_age", "driv_m_age x veh_age"}
    effect = model.continuous_effect("driv_m_age", [30.0, 40.0, 50.0], reference=40.0)
    assert effect.loc[effect["x"] == 40.0, "relativity"].iloc[0] == pytest.approx(1.0)
    with pytest.raises(KeyError):
        model.continuous_effect("veh_type")
    table, test = annual_stability(model, train)
    assert not table.empty and 0.0 <= test["p_value"] <= 1.0


def test_selection_rule_on_subsample(portfolio, standard_transformers):
    """Toute variable ajoutée améliore le modèle courant de plus d'une erreur-type et l'exercice reste en base."""
    train = portfolio[0]
    rng = np.random.default_rng(0)
    sample = train.subset_by_indices(np.sort(rng.choice(train.size(), size=60_000, replace=False)))
    folds = prepare_cv_folds(sample, 3, standard_transformers(), random_state=42)
    reference = folds[0][0]
    result = PhasedGLMSelection(folds, reference, config=SelectionConfig(max_interaction_df=6)).run()
    assert "admi_risk_year" in result.spec.variables
    path = result.path
    assert path.iloc[0]["action"] == "base"
    adds = path[path["action"].isin(["ajout", "interaction"])]
    assert (adds["delta_vs_previous"] < -adds["se_vs_previous"]).all()
    chosen = result.trace[result.trace["chosen"]]
    assert len(chosen) == result.trace["step"].nunique()
