"""Tests du GLM de fréquence par phases : spécification, ajustement, persistance et règle de sélection."""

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
    assert "veh_years_claim_free" not in result.spec.variables


def test_qa_changes_1_3_4(portfolio, prepared_md, tmp_path):
    """Vérifie la non-imputation de veh_years_claim_free, l'ablation Q3, write_game_predictions et min_severity_floor."""
    from types import SimpleNamespace
    from actuarial_pricing.domain.exceptions import ModelingPhase
    from actuarial_pricing.modeling.severity.baseline import BaselineMeanSeverityModel
    from actuarial_pricing.preprocessing.transformers import MissingValueImputer
    from _common import ML_FEATURES, write_game_predictions
    from run_frequency_glm import _ablation_claim_free

    train_raw, _ = portfolio
    train_prep, game_prep = prepared_md

    # Changement 1 : veh_years_claim_free non imputé par défaut (~71 % de NaN préservés), flg_missing_ycf intact
    ycf_prep = train_prep.column_array("veh_years_claim_free")
    assert int(np.isnan(ycf_prep).sum()) == int(np.isnan(train_raw.column_array("veh_years_claim_free")).sum())
    sub = train_raw.subset_by_indices(range(500))
    imp_opt = MissingValueImputer(impute_claim_free_years=True).fit(train_raw).transform_dataset(sub)
    assert not bool(np.isnan(imp_opt.column_array("veh_years_claim_free")).any())

    # Ablation Q3 sur petit sous-ensemble 3-CV
    rng = np.random.default_rng(7)
    sample = train_raw.subset_by_indices(np.sort(rng.choice(train_raw.size(), size=15_000, replace=False)))
    folds = prepare_cv_folds(sample, 3, [MissingValueImputer()], random_state=42)
    ablation = _ablation_claim_free(SPEC, folds, folds[0][0], sample, SelectionConfig(), skip_oot=True)
    assert len(ablation) >= 3 and "ecart_vs_sans_ycf" in ablation.columns

    # Changement 3 & 4a : flg_driv_y_age dans ML_FEATURES et colonnes explicites dans game_predictions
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

    # Changement 4b : plancher min_severity_floor sur les micro-sinistres < 10 €
    sev_raw = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, min_severity_floor=0.0).fit(train_raw)
    sev_flr = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, min_severity_floor=10.0).fit(train_raw)
    assert sev_flr.severity_bar > sev_raw.severity_bar


# ---------------------------------------------------------------------------------------------
# Plan d'amélioration : blocs parent-enfant, représentations d'interaction, exercice, pré-fusion
# ---------------------------------------------------------------------------------------------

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
    """Les représentations sont rangées avec leur couple, validées, sérialisées et relues sans perte."""
    assert REP_SPEC.reps("cont_seniority", "driv_m_age") == ("log", "hinge")
    assert REP_SPEC.reps("driv_m_age", "cont_seniority") == ("hinge", "log")
    assert REP_SPEC.reps("cont_seniority", "veh_age") == ("slope", "slope")
    assert GLMSpec.from_dict(REP_SPEC.to_dict()) == REP_SPEC
    assert "hinge(driv_m_age)" in REP_SPEC.describe() and "log(cont_seniority)" in REP_SPEC.describe()
    # Ancien fichier sans la clé : pentes standardisées, et une spécification sans représentation n'écrit pas la clé.
    legacy = {k: v for k, v in REP_SPEC.to_dict().items() if k != "interaction_reps"}
    assert GLMSpec.from_dict(legacy).interaction_reps == ()
    assert "interaction_reps" not in SPEC.to_dict()
    # Charnière sur une variable sans charnière, logarithme d'un facteur, couple absent : refusés.
    with pytest.raises(ValueError):
        GLMSpec(REP_SPEC.terms, REP_SPEC.interactions, (("cont_seniority", "veh_age", "slope", "hinge"),))
    with pytest.raises(ValueError):
        GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("veh_age", "lin")), (("admi_risk_year", "veh_age"),),
                (("admi_risk_year", "veh_age", "log", "slope"),))
    with pytest.raises(ValueError):
        GLMSpec(REP_SPEC.terms, (("cont_seniority", "veh_age"),), (("cont_seniority", "driv_m_age", "log", "slope"),))
    # Retirer une variable retire aussi ses représentations ; passer en facteur les ramène à la pente.
    assert REP_SPEC.without("driv_m_age").interaction_reps == ()
    assert REP_SPEC.with_term(GLMTerm("cont_seniority", "factor")).interaction_reps == ()


def test_interaction_rep_columns(prepared_md):
    """Colonnes d'interaction : charnière max(0, 30 - âge) et logarithme standardisés, modèle ajusté et équilibré."""
    from actuarial_pricing.modeling.frequency.glm import _interaction_rep, _learn_term

    train, game = prepared_md
    years = np.asarray(train.column_array("admi_risk_year"), dtype=np.int64)
    expo = np.asarray(train.column_array("admi_risk_exposure"), dtype=np.float64)
    term = GLMTerm("driv_m_age", "quad")
    basis = _learn_term(term, train, years, expo, 100.0, 2024)
    x = np.asarray(train.column_array("driv_m_age"), dtype=np.float64)
    col, names = _interaction_rep(term, basis, train, years, "hinge")
    np.testing.assert_allclose(col[:, 0], np.clip(30.0 - x, 0.0, None) / basis["scale"])
    assert names == ("driv_m_age:charnière30",)
    col, _ = _interaction_rep(term, basis, train, years, "log")
    np.testing.assert_allclose(col[:, 0], (np.log(x + basis["shift"]) - basis["log_center"]) / basis["log_scale"])
    model = PoissonGLMFrequencyModel(REP_SPEC).fit(train)
    assert abs(model.diagnostics_summary()["balance"] - 1.0) < 1e-6
    assert any("charnière30 x cont_seniority:log" in c or "cont_seniority:log x driv_m_age:charnière30" in c for c in model.coefficient_table()["column"])
    slope_only = PoissonGLMFrequencyModel(GLMSpec(REP_SPEC.terms, REP_SPEC.interactions)).fit(train)
    assert not np.allclose(model.predict(game), slope_only.predict(game))


@pytest.fixture(scope="module")
def small_selection(portfolio, standard_transformers):
    """Sélection sur 3 plis d'un sous-échantillon (sans exécuter run())."""
    train = portfolio[0]
    rng = np.random.default_rng(3)
    sample = train.subset_by_indices(np.sort(rng.choice(train.size(), size=20_000, replace=False)))
    folds = prepare_cv_folds(sample, 3, standard_transformers(), random_state=42)
    return PhasedGLMSelection(folds, folds[0][0], config=SelectionConfig(max_interaction_df=6))


def test_atomic_parent_child_candidates(small_selection):
    """Sans son indicatrice parente, l'âge du conducteur additionnel est essayé en bloc avec elle."""
    base = GLMSpec((GLMTerm("admi_risk_year", "factor"),))
    labels = [lab for lab, _ in small_selection._entry_candidates(base, ("driv_y_add_flg", "driv_y_age"), prefuse=False)]
    assert "+ driv_y_add_flg:factor" in labels
    assert "+ driv_y_add_flg:factor + driv_y_age:lin" in labels
    assert "+ driv_y_add_flg:factor + driv_y_age:log" in labels
    # Parent absent de la liste (autre phase) : pas de bloc ; parent présent : l'enfant entre seul.
    assert not small_selection._entry_candidates(base, ("driv_y_age",), prefuse=False)
    with_parent = base.with_term(GLMTerm("driv_y_add_flg", "factor"))
    labels = [lab for lab, _ in small_selection._entry_candidates(with_parent, ("driv_y_add_flg", "driv_y_age"), prefuse=False)]
    assert "+ driv_y_age:lin" in labels and not any("driv_y_add_flg" in lab for lab in labels)
    # Une indicatrice de borne dont le parent est continu n'entre jamais en bloc avec lui.
    labels = [lab for lab, _ in small_selection._entry_candidates(base, ("driv_m_age", "flg_driv_m_age"), prefuse=False)]
    assert labels and not any("flg_driv_m_age" in lab for lab in labels)


def test_year_excluded_from_interactions_and_transform_reps(small_selection):
    """L'exercice n'entre dans aucune interaction par défaut ; les représentations cohérentes sont essayées."""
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
    """La pré-fusion regroupe des codes postaux indiscernables et propose aussi les provinces pré-fusionnées face à la région."""
    base = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "quad")))
    fused = small_selection._prefused(base, GLMTerm("geo_postcode_2digits", "postcode"))
    assert fused is not None and fused.groups
    n_raw = np.unique(np.asarray(small_selection.reference.column_array("geo_postcode_2digits"))).size
    assert len({g for _, g in fused.groups}) < n_raw
    labels = [lab for lab, _ in small_selection._entry_candidates(base, ("geo_postcode_2digits",), prefuse=True)]
    assert any("pré-fusionné" in lab for lab in labels)
    with_region = base.with_term(GLMTerm("geo_postcode_2digits", "region"))
    re_labels = [lab for lab, _ in small_selection._entry_candidates(with_region, ("geo_postcode_2digits",), prefuse=True)]
    assert any("region -> province pré-fusionné" in lab for lab in re_labels)
