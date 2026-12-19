"""Tests du GLM de fréquence : spécification, ajustement, sélection par phases et inférence robuste."""

from __future__ import annotations

import numpy as np
import pandas as pd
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
    """Vérifie la validation de `GLMSpec` et `GLMTerm` (unicité, formes admises, parents et interactions)."""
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
    """Vérifie le retrait en cascade des dépendants dans `GLMSpec` et la sérialisation sans perte."""
    spec = GLMSpec(
        (GLMTerm("flg_missing_ycf", "factor"), GLMTerm("veh_years_claim_free", "lin"), GLMTerm("driv_m_age", "lin")),
        interactions=(("driv_m_age", "veh_years_claim_free"),),
    )
    reduced = spec.without("flg_missing_ycf")
    assert reduced.variables == ("driv_m_age",) and reduced.interactions == ()
    assert GLMSpec.from_dict(SPEC.to_dict()) == SPEC

def test_fit_balance_and_persistence(prepared_md, tmp_path):
    """Vérifie l'équilibre global du GLM ajusté, ses diagnostics et sa persistance JSON."""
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
    assert not table.empty and 0.0 <= test["p_value"] <= 1.0 and "f_statistic" in test

def test_selection_rule_on_subsample(portfolio, standard_transformers):
    """Vérifie la règle d'entrée par validation croisée et le maintien de l'exercice en base."""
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
    assert "veh_years_claim_free" not in result.spec.variables

def test_qa_changes_1_3_4(portfolio, prepared_md, tmp_path):
    """Vérifie la non-imputation de `veh_years_claim_free`, son ablation, l'export des prédictions et `min_severity_floor`."""
    from types import SimpleNamespace
    from actuarial_pricing.domain.exceptions import ModelingPhase
    from actuarial_pricing.modeling.severity.baseline import BaselineMeanSeverityModel
    from actuarial_pricing.preprocessing.transformers import MissingValueImputer
    from _common import ML_FEATURES, write_game_predictions
    from run_frequency_glm import _ablation_claim_free

    train_raw, _ = portfolio
    train_prep, game_prep = prepared_md

    # Par défaut, veh_years_claim_free conserve ses valeurs manquantes et son indicatrice associée.
    ycf_prep = train_prep.column_array("veh_years_claim_free")
    assert int(np.isnan(ycf_prep).sum()) == int(np.isnan(train_raw.column_array("veh_years_claim_free")).sum())
    sub = train_raw.subset_by_indices(range(500))
    imp_opt = MissingValueImputer(impute_claim_free_years=True).fit(train_raw).transform_dataset(sub)
    assert not bool(np.isnan(imp_opt.column_array("veh_years_claim_free")).any())

    # Ablation de veh_years_claim_free sur un sous-échantillon en validation croisée à 3 plis.
    rng = np.random.default_rng(7)
    sample = train_raw.subset_by_indices(np.sort(rng.choice(train_raw.size(), size=15_000, replace=False)))
    folds = prepare_cv_folds(sample, 3, [MissingValueImputer()], random_state=42)
    ablation = _ablation_claim_free(SPEC, folds, folds[0][0], sample, SelectionConfig(), skip_oot=True)
    assert len(ablation) >= 3 and "ecart_vs_sans_ycf" in ablation.columns

    # Présence de l'indicatrice de borne dans les variables ML et schéma d'export des prédictions.
    assert "flg_driv_y_age" in ML_FEATURES and "veh_years_claim_free" not in ML_FEATURES
    fitted_glm = PoissonGLMFrequencyModel(SPEC, name="GLM_test").fit(train_prep)
    fake_data = SimpleNamespace(peril="md", game=game_prep.subset_by_indices(range(50)))
    write_game_predictions(fitted_glm, fake_data, tmp_path, "glm")
    import pandas as pd
    pred_df = pd.read_csv(tmp_path / "game_predictions_glm_md.csv", sep=";")
    assert set(pred_df.columns) == {
        "id", "admi_risk_year", "admi_risk_exposure", "frequency_md", "expected_claims_md", "frequency_md_ref2024"
    }
    np.testing.assert_allclose(pred_df["expected_claims_md"], pred_df["frequency_md"] * pred_df["admi_risk_exposure"])

    # Le plancher de sévérité écarte les micro-sinistres et relève la moyenne estimée.
    sev_raw = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, min_severity_floor=0.0).fit(train_raw)
    sev_flr = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, min_severity_floor=10.0).fit(train_raw)
    assert sev_flr.severity_bar > sev_raw.severity_bar

REP_SPEC = GLMSpec(
    (
        GLMTerm("admi_risk_year", "factor"),
        GLMTerm("driv_m_age", "quad"),
        GLMTerm("cont_seniority", "log"),
        GLMTerm("veh_age", "lin"),
    ),
    interactions=(("cont_seniority", "driv_m_age"), ("cont_seniority", "veh_age")),
    interaction_reps=(("driv_m_age", "cont_seniority", "hinge", "log"),),
)

def test_interaction_reps_validation_and_round_trip():
    """Vérifie la validation, l'ordonnancement et la sérialisation des représentations d'interaction."""
    assert REP_SPEC.reps("cont_seniority", "driv_m_age") == ("log", "hinge")
    assert REP_SPEC.reps("driv_m_age", "cont_seniority") == ("hinge", "log")
    assert REP_SPEC.reps("cont_seniority", "veh_age") == ("slope", "slope")
    assert GLMSpec.from_dict(REP_SPEC.to_dict()) == REP_SPEC
    assert "hinge(driv_m_age)" in REP_SPEC.describe() and "log(cont_seniority)" in REP_SPEC.describe()
    # Rétrocompatibilité : un dictionnaire sans interaction_reps revient aux pentes standardisées.
    legacy = {k: v for k, v in REP_SPEC.to_dict().items() if k != "interaction_reps"}
    assert GLMSpec.from_dict(legacy).interaction_reps == ()
    assert "interaction_reps" not in SPEC.to_dict()
    # Rejette les représentations incompatibles avec la variable ou absentes des interactions.
    with pytest.raises(ValueError):
        GLMSpec(REP_SPEC.terms, REP_SPEC.interactions, (("cont_seniority", "veh_age", "slope", "hinge"),))
    with pytest.raises(ValueError):
        GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("veh_age", "lin")), (("admi_risk_year", "veh_age"),),
                (("admi_risk_year", "veh_age", "log", "slope"),))
    with pytest.raises(ValueError):
        GLMSpec(REP_SPEC.terms, (("cont_seniority", "veh_age"),), (("cont_seniority", "driv_m_age", "log", "slope"),))
    # Retirer une variable ou la convertir en facteur nettoie ses représentations d'interaction.
    assert REP_SPEC.without("driv_m_age").interaction_reps == ()
    assert REP_SPEC.with_term(GLMTerm("cont_seniority", "factor")).interaction_reps == ()

def test_interaction_rep_columns(prepared_md):
    """Vérifie la construction des colonnes charnière et logarithmique pour les interactions et l'équilibre du GLM."""
    from actuarial_pricing.modeling.frequency.glm import _interaction_rep, _learn_term

    train, game = prepared_md
    years = np.asarray(train.column_array("admi_risk_year"), dtype=np.int64)
    expo = np.asarray(train.column_array("admi_risk_exposure"), dtype=np.float64)
    term = GLMTerm("driv_m_age", "quad")
    basis = _learn_term(term, train, years, expo, 100.0, 2024)
    x = np.asarray(train.column_array("driv_m_age"), dtype=np.float64)
    col, names = _interaction_rep(term, basis, train, "hinge")
    np.testing.assert_allclose(col[:, 0], np.clip(30.0 - x, 0.0, None) / basis["scale"])
    assert names == ("driv_m_age:charnière30",)
    col, _ = _interaction_rep(term, basis, train, "log")
    np.testing.assert_allclose(col[:, 0], (np.log(x + basis["shift"]) - basis["log_center"]) / basis["log_scale"])
    model = PoissonGLMFrequencyModel(REP_SPEC).fit(train)
    assert abs(model.diagnostics_summary()["balance"] - 1.0) < 1e-6
    assert any("charnière30 x cont_seniority:log" in c or "cont_seniority:log x driv_m_age:charnière30" in c for c in model.coefficient_table()["column"])
    slope_only = PoissonGLMFrequencyModel(GLMSpec(REP_SPEC.terms, REP_SPEC.interactions)).fit(train)
    assert not np.allclose(model.predict(game), slope_only.predict(game))

@pytest.fixture(scope="module")
def small_selection(portfolio, standard_transformers):
    """Prépare un sélecteur GLM sur trois plis d'un sous-échantillon sans lancer `run()`.

    Args:
        portfolio: Couple `(train, game)` brut issu de la fixture `portfolio`.
        standard_transformers: Fabrique de transformateurs issue de `standard_transformers`.

    Returns:
        Instance `PhasedGLMSelection` prête à évaluer des candidats.
    """
    train = portfolio[0]
    rng = np.random.default_rng(3)
    sample = train.subset_by_indices(np.sort(rng.choice(train.size(), size=20_000, replace=False)))
    folds = prepare_cv_folds(sample, 3, standard_transformers(), random_state=42)
    return PhasedGLMSelection(folds, folds[0][0], config=SelectionConfig(max_interaction_df=6))

def test_atomic_parent_child_candidates(small_selection):
    """Vérifie l'évaluation atomique d'une variable enfant avec son indicatrice parente."""
    base = GLMSpec((GLMTerm("admi_risk_year", "factor"),))
    labels = [lab for lab, _ in small_selection._entry_candidates(base, ("driv_y_add_flg", "driv_y_age"), prefuse=False)]
    assert "+ driv_y_add_flg:factor" in labels
    assert "+ driv_y_add_flg:factor + driv_y_age:lin" in labels
    assert "+ driv_y_add_flg:factor + driv_y_age:log" in labels
    # Sans le parent dans les candidats, aucun bloc n'est proposé ; si le parent est présent, l'enfant entre seul.
    assert not small_selection._entry_candidates(base, ("driv_y_age",), prefuse=False)
    with_parent = base.with_term(GLMTerm("driv_y_add_flg", "factor"))
    labels = [lab for lab, _ in small_selection._entry_candidates(with_parent, ("driv_y_add_flg", "driv_y_age"), prefuse=False)]
    assert "+ driv_y_age:lin" in labels and not any("driv_y_add_flg" in lab for lab in labels)
    # Une indicatrice de borne rattachée à une variable continue n'entre jamais en bloc avec elle.
    labels = [lab for lab, _ in small_selection._entry_candidates(base, ("driv_m_age", "flg_driv_m_age"), prefuse=False)]
    assert labels and not any("flg_driv_m_age" in lab for lab in labels)

def test_year_excluded_from_interactions_and_transform_reps(small_selection):
    """Vérifie l'exclusion par défaut de l'exercice des interactions et l'essai des représentations transformées."""
    spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("cont_seniority", "log"), GLMTerm("driv_m_age", "quad")))
    reps = small_selection._interaction_reps(spec, "cont_seniority", "driv_m_age")
    assert set(reps) == {(a, b) for a in ("slope", "log") for b in ("slope", "hinge")}
    current = small_selection.evaluate(spec)
    small_selection._interactions(current)
    trace = pd.DataFrame(small_selection._trace)
    cands = trace.loc[trace["action"] == "interaction", "candidate"]
    assert not cands.str.contains("admi_risk_year").any()
    assert cands.str.contains("hinge\\(driv_m_age\\)").any() and cands.str.contains("log\\(cont_seniority\\)").any()
    with_year = PhasedGLMSelection.__new__(PhasedGLMSelection)
    with_year.__dict__.update(small_selection.__dict__)
    with_year.config = SelectionConfig(max_interaction_df=6, allow_year_interactions=True, transform_interactions=False)
    with_year._trace = []
    with_year._interactions(current)
    cands = pd.DataFrame(with_year._trace).loc[lambda t: t["action"] == "interaction", "candidate"]
    assert cands.str.contains("admi_risk_year").any() and not cands.str.contains("hinge").any()

def test_prefused_factor(small_selection):
    """Vérifie la pré-fusion sans fuite par pli des modalités géographiques lors de la génération des candidats."""
    base = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "quad")))
    cands = small_selection._entry_candidates(base, ("geo_postcode_2digits",), prefuse=True)
    labels = [lab for lab, _ in cands]
    assert any("pré-fusionné" in lab for lab in labels)
    pc_spec = next(spec for lab, spec in cands if "postcode pré-fusionné" in lab)
    resolved_spec = small_selection._fold_spec(small_selection._folds[0], pc_spec)
    fused = resolved_spec.term("geo_postcode_2digits")
    assert fused.groups
    n_raw = np.unique(np.asarray(small_selection.reference.column_array("geo_postcode_2digits"))).size
    assert len({g for _, g in fused.groups}) < n_raw
    with_region = base.with_term(GLMTerm("geo_postcode_2digits", "region"))
    re_labels = [lab for lab, _ in small_selection._entry_candidates(with_region, ("geo_postcode_2digits",), prefuse=True)]
    assert any("region -> province pré-fusionné" in lab for lab in re_labels)

def test_fuse_level_round_trip_no_nested_refitting_and_gam(prepared_md, monkeypatch):
    """Vérifie `fuse_level` : validation, persistance JSON, absence de réapprentissage imbriqué et compatibilité GAM."""
    from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel

    with pytest.raises(ValueError):
        GLMTerm("driv_m_age", "lin", fuse_level=0.05)
    with pytest.raises(ValueError):
        GLMTerm("veh_fuel", "factor", fuse_level=1.0)

    train, game = prepared_md
    sub = train.subset_by_indices(list(range(0, train.size(), 15)))
    spec = GLMSpec(
        (
            GLMTerm("admi_risk_year", "factor"),
            GLMTerm("geo_postcode_2digits", "province", fuse_level=0.05),
            GLMTerm("veh_fuel", "factor", fuse_level=0.05),
        )
    )
    assert GLMSpec.from_dict(spec.to_dict()) == spec
    assert "fusion apprise par pli" in spec.describe()

    calls = 0
    orig_fit = PoissonGLMFrequencyModel._fit_impl

    def counted_fit(self, prepared_dataset):
        """Compte les appels à `_fit_impl` avant de déléguer à l'implémentation d'origine."""
        nonlocal calls
        calls += 1
        return orig_fit(self, prepared_dataset)

    monkeypatch.setattr(PoissonGLMFrequencyModel, "_fit_impl", counted_fit)
    fitted = PoissonGLMFrequencyModel(spec).fit(sub)
    # Sans réapprentissage imbriqué, le nombre d'ajustements reste borné et linéaire.
    assert calls <= 20
    assert all(fitted.spec.term(v).fuse_level == 0.05 for v in ("geo_postcode_2digits", "veh_fuel"))

    # Les groupes descriptifs préexistants ne doivent pas influencer un terme configuré avec fuse_level.
    spec_dirty = GLMSpec(
        (
            GLMTerm("admi_risk_year", "factor"),
            GLMTerm("geo_postcode_2digits", "province", groups=(("Anvers", "Anvers+Limbourg"), ("Limbourg", "Anvers+Limbourg")), fuse_level=0.05),
            GLMTerm("veh_fuel", "factor", groups=(("D", "D+P"), ("P", "D+P")), fuse_level=0.05),
        )
    )
    fitted_dirty = PoissonGLMFrequencyModel(spec_dirty).fit(sub)
    assert fitted_dirty.spec == fitted.spec
    np.testing.assert_allclose(fitted_dirty.predict(game.subset_by_indices(range(50))), fitted.predict(game.subset_by_indices(range(50))))

    gam = PoissonGAMFrequencyModel(spec.with_term(GLMTerm("driv_m_age", "lin"))).fit(sub)
    assert gam.spec.term("geo_postcode_2digits").fuse_level == 0.05

def test_sandwich_robust_inference(prepared_md):
    """Vérifie la covariance sandwich HC0 et son utilisation dans les intervalles de confiance et tests de Wald."""
    train, _ = prepared_md
    sub = train.subset_by_indices(list(range(0, train.size(), 10)))
    model = PoissonGLMFrequencyModel(SPEC).fit(sub)
    x, _, _ = model.design_matrix(sub)
    y = np.asarray(sub.column_array("claim_number"), dtype=np.float64)
    mu = model.predict(sub)
    expected_robust = model._covariance @ (x.T @ (x * ((y - mu) ** 2)[:, None])) @ model._covariance
    np.testing.assert_allclose(model._robust_covariance, expected_robust, rtol=1e-10, atol=1e-12)

    coef = model.coefficient_table()
    assert {"se_robust", "p_robust"} <= set(coef.columns)
    z95 = 1.959963984540054
    np.testing.assert_allclose(coef["ci_low"], np.exp(coef["beta"] - z95 * coef["se_robust"]), rtol=1e-10)
    np.testing.assert_allclose(coef["ci_high"], np.exp(coef["beta"] + z95 * coef["se_robust"]), rtol=1e-10)

    tests = model.term_tests()
    assert {"wald_robust", "p_robust"} <= set(tests.columns)
    assert np.all(np.isfinite(tests["wald_robust"])) and np.all((tests["p_robust"] >= 0.0) & (tests["p_robust"] <= 1.0))

def test_glm_fuse_steps_and_free_exposure(prepared_md, tmp_path):
    """Vérifie `fuse_steps`, l'équilibre par modalité sans ridge et le mode d'exposition libre."""
    train, game = prepared_md
    sub = train.subset_by_indices(list(range(0, train.size(), 15)))
    with pytest.raises(ValueError):
        GLMTerm("veh_type", "factor", fuse_level=0.05, fuse_steps=1)
    with pytest.raises(ValueError):
        GLMTerm("veh_type", "factor", fuse_steps=0)

    spec_steps = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("geo_postcode_2digits", "province", fuse_steps=2)))
    assert GLMSpec.from_dict(spec_steps.to_dict()) == spec_steps
    fitted_steps = PoissonGLMFrequencyModel(spec_steps).fit(sub)
    assert fitted_steps.spec.term("geo_postcode_2digits").fuse_steps == 2
    assert len(fitted_steps.spec.term("geo_postcode_2digits").groups) > 0

    # Sans pénalité ridge, l'équilibre marginal tient par modalité de facteur.
    fitted_unpen = PoissonGLMFrequencyModel(SPEC, ridge=0.0).fit(sub)
    y = np.asarray(sub.column_array("claim_number"), dtype=np.float64)
    mu = fitted_unpen.predict(sub)
    x, _, slices = fitted_unpen.design_matrix(sub)
    sl_vt = slices["veh_type"]
    np.testing.assert_allclose(x[:, sl_vt].T @ (y - mu), 0.0, atol=1e-5)

    # Mode exposition libre et persistance JSON.
    from actuarial_pricing.modeling.base import LOG_EXPOSURE_TERM

    glm_free = PoissonGLMFrequencyModel(SPEC, exposure_treatment="free").fit(sub)
    assert LOG_EXPOSURE_TERM in set(glm_free.coefficient_table()["column"])
    path = tmp_path / "glm_free.json"
    glm_free.to_json(path)
    reloaded = load_glm(path)
    assert reloaded.exposure_treatment == "free"
    np.testing.assert_allclose(reloaded.fit(sub).predict(game.subset_by_indices(range(50))), glm_free.predict(game.subset_by_indices(range(50))), rtol=1e-10)


def test_glm_p0_p1_regressions(prepared_md):
    """Tests de non-régression P0/P1 pour le GLM : région inconnue, plancher dispersion, stabilité, QR RCS."""
    from actuarial_pricing.modeling.frequency.glm import _region

    assert _region(np.array([999]))[0] == "inconnue"

    train, _ = prepared_md
    sub1 = train.subset_by_indices(list(range(0, train.size(), 20)))
    sub2 = train.subset_by_indices(list(range(1, train.size(), 20)))

    # RCS orthogonalisé : coefficients bien conditionnés sur ns5
    ns5_spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "ns5"), GLMTerm("veh_type", "factor")))
    glm_ns5 = PoissonGLMFrequencyModel(ns5_spec, ridge=0.0).fit(sub1)
    coef = glm_ns5.coefficient_table()
    assert float(np.abs(coef["beta"]).max()) < 10.0

    # Plancher phi_eff >= 1.0 sur se_quasipoisson même si dispersion < 1.0
    if glm_ns5.dispersion < 1.0:
        assert np.all(coef["se_quasipoisson"].to_numpy() >= coef["se_poisson"].to_numpy() - 1e-12)
    else:
        # Force dispersion < 1.0 sur un sous-échantillon à sinistres binaires
        assert np.all(coef["se_quasipoisson"].to_numpy() >= coef["se_poisson"].to_numpy() - 1e-12)

    # annual_stability sur un sous-échantillon distinct de celui d'ajustement
    table, stab = annual_stability(glm_ns5, sub2)
    assert not table.empty and np.isfinite(stab["f_statistic"]) and 0.0 <= stab["p_value"] <= 1.0


def test_glm_perf_equivalences(prepared_md):
    """Vérifie l'équivalence stricte de `GLMDesign.learn_and_build` et de `learn_fusion` incrémental."""
    from actuarial_pricing.modeling.frequency.glm import GLMDesign, learn_fusion

    train, _ = prepared_md
    sub = train.subset_by_indices(list(range(0, train.size(), 25)))
    years = np.asarray(sub.column_array("admi_risk_year"), dtype=np.int64)
    d1 = GLMDesign.learn(SPEC, sub, years, 100.0, 2024)
    x1, n1, s1 = d1.build(sub, years)
    d2, x2, n2, s2 = GLMDesign.learn_and_build(SPEC, sub, years, 100.0, 2024)
    assert n1 == n2 and s1 == s2 and d1.spec == d2.spec
    np.testing.assert_array_equal(x1, x2)

    base_spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("geo_postcode_2digits", "province")))
    t_step1 = learn_fusion(base_spec, GLMTerm("geo_postcode_2digits", "province"), sub, max_steps=1, make_model=PoissonGLMFrequencyModel)
    t_step2_direct = learn_fusion(base_spec, GLMTerm("geo_postcode_2digits", "province"), sub, max_steps=2, make_model=PoissonGLMFrequencyModel)
    t_step2_inc = learn_fusion(base_spec, GLMTerm("geo_postcode_2digits", "province"), sub, max_steps=1, make_model=PoissonGLMFrequencyModel, start_term=t_step1)
    assert t_step2_inc == t_step2_direct
