"""Tests du gradient boosting de fréquence et du GLM boosté."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency._tree_features import mean_poisson_deviance
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel
from _common import ML_FEATURES

PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
BACKENDS = ("lightgbm", "sklearn")

@pytest.fixture(scope="module")
def md_split(prepared_md):
    """Construit deux sous-échantillons MD disjoints pour l'apprentissage et la validation.

    Args:
        prepared_md: Couple `(train, game)` préparé issu de la fixture `prepared_md`.

    Returns:
        Couple `(train, valid)` de taille réduite.
    """
    ds = prepared_md[0].for_peril("md")
    idx = np.random.default_rng(0).permutation(ds.size())
    return ds.subset_by_indices(np.sort(idx[:30000])), ds.subset_by_indices(np.sort(idx[30000:45000]))

def _gbm(backend: str, **kw) -> GBMFrequencyModel:
    """Instancie un modèle GBM de fréquence préconfiguré pour les tests."""
    params = dict(n_estimators=40, learning_rate=0.1, interaction_depth=2, min_child_samples=500, subsample=0.5,
                  colsample_bytree=0.8, min_sum_hessian_in_leaf=5.0, reg_lambda=10.0, random_state=7, n_jobs=2, backend=backend)
    params.update(kw)
    return GBMFrequencyModel(PHASE, ML_FEATURES, **params)

def _claims(ds) -> np.ndarray:
    """Extrait le vecteur du nombre de sinistres en flottants."""
    return np.asarray(ds.column_array("claim_number"), dtype=np.float64)

@pytest.mark.parametrize("backend", BACKENDS)
def test_early_stopping_selects_validation_minimum(md_split, backend):
    """Vérifie que l'arrêt précoce sélectionne l'itération minimisant la déviance de validation."""
    train, _ = md_split
    patience = 30
    m = _gbm(backend, n_estimators=600, learning_rate=0.1, validation_fraction=0.2, n_iter_no_change=patience).fit(train)
    path = m.deviance_path()
    valid = path["validation_mean_deviance"].to_numpy()
    assert m.best_iteration == int(np.argmin(valid)) + 1
    assert m.best_iteration > 1
    assert len(path) <= m.best_iteration + patience
    assert m._backend["validation_mean_deviance"] == pytest.approx(valid.min())

@pytest.mark.parametrize("backend", BACKENDS)
def test_noise_categorical_does_not_leak(md_split, backend):
    """Vérifie qu'une variable catégorielle purement aléatoire reste d'influence faible et ne dégrade pas la validation."""
    train, valid = md_split
    rng = np.random.default_rng(3)
    noisy_tr = train._with_col_overrides({"geo_postcode_2digits": rng.integers(10, 60, train.size())})
    noisy_va = valid._with_col_overrides({"geo_postcode_2digits": rng.integers(10, 60, valid.size())})
    no_geo = [f for f in ML_FEATURES if f != "geo_postcode_2digits"]
    kw = dict(geo_granularity="raw", min_category_exposure=0.0, n_estimators=60, learning_rate=0.05)
    with_noise = _gbm(backend, **kw).fit(noisy_tr)
    without = GBMFrequencyModel(PHASE, no_geo, **{**dict(n_estimators=60, learning_rate=0.05, interaction_depth=2, min_child_samples=500,
                                                       subsample=0.5, colsample_bytree=0.8, min_sum_hessian_in_leaf=5.0, reg_lambda=10.0,
                                                       random_state=7, n_jobs=2, backend=backend)}).fit(train)
    influence = with_noise.relative_influence().set_index("feature")["relative_influence"]
    assert influence["geo_postcode_2digits"] < 10.0
    y = _claims(valid)
    dev_noise = mean_poisson_deviance(y, with_noise.predict(noisy_va))
    dev_clean = mean_poisson_deviance(y, without.predict(valid))
    assert (dev_noise - dev_clean) * y.size < 3.0

@pytest.mark.parametrize("backend", BACKENDS)
def test_balance_offset_and_checkpoints(md_split, backend):
    """Vérifie l'équilibre global, la proportionnalité à l'exposition et la cohérence des points de contrôle."""
    train, valid = md_split
    ckpts = _gbm(backend, n_estimators=30).fit_tree_checkpoints(train, [10, 30])
    direct = _gbm(backend, n_estimators=10).fit(train)
    y = _claims(train)
    for model in (direct, ckpts[10], ckpts[30]):
        assert model.predict(train).sum() == pytest.approx(y.sum(), rel=1e-9)
    assert dict(direct.hyperparameters) == dict(ckpts[10].hyperparameters)
    np.testing.assert_allclose(direct.predict(valid), ckpts[10].predict(valid), rtol=1e-12)
    staged = GBMFrequencyModel.predict_checkpoints(ckpts, valid)
    for t, model in ckpts.items():
        np.testing.assert_allclose(staged[t], model.predict(valid), rtol=1e-10)
    half, full = ckpts[30].predict(valid.with_exposure(0.5)), ckpts[30].predict(valid.with_exposure(1.0))
    np.testing.assert_allclose(half, 0.5 * full, rtol=1e-10)
    np.testing.assert_allclose(full, ckpts[30].predict_annual_frequency(valid), rtol=1e-10)
    with pytest.raises(ValueError):
        _gbm(backend, validation_fraction=0.2).fit_tree_checkpoints(train, [10])

@pytest.mark.parametrize("backend", BACKENDS)
def test_structural_missing_and_monotone_constraints(md_split, backend):
    """Vérifie l'encodage des valeurs manquantes structurelles de `driv_y_age` et les contraintes de monotonie."""
    train, _ = md_split
    m = _gbm(backend, interaction_depth=3, monotone_constraints={"cont_seniority": -1}).fit(train)
    be = m._backend
    x = m._encode(train, be, fitting=False)
    a, _ = be["slices"][be["columns"].index("driv_y_age")]
    raw = np.asarray(train.column_array("driv_y_age"), dtype=np.float64)
    absent = ~np.isfinite(raw)
    assert absent.mean() > 0.5
    if backend == "lightgbm":
        assert np.isnan(x[absent, a]).all()
    else:
        assert (x[absent, a] == 999.0).all()
    assert np.isfinite(x[~absent, a]).all() and x[~absent, a].max() < 100.0
    pdp = m.partial_dependence(train, "cont_seniority", max_rows=3000)["annual_frequency"].to_numpy()
    assert np.all(np.diff(pdp) <= 1e-12)
    assert pdp[0] > pdp[-1]

@pytest.mark.parametrize("backend", BACKENDS)
def test_geography_schema_and_diagnostics(md_split, backend):
    """Vérifie la géographie dérivée, la trajectoire de déviance, l'influence relative et la dépendance partielle."""
    train, _ = md_split
    additive = _gbm(backend, interaction_depth=1, n_estimators=30).fit(train)
    assert "geo_region" in additive.feature_names and "geo_province" in additive.feature_names
    assert "geo_postcode_2digits" not in additive.feature_names
    path = additive.deviance_path()
    assert list(path.columns) == ["n_trees", "fit_mean_deviance", "validation_mean_deviance"]
    assert len(path) == 30
    influence = additive.relative_influence()
    assert list(influence.columns) == ["feature", "relative_influence"]
    assert influence["relative_influence"].sum() == pytest.approx(100.0)
    pdp = additive.partial_dependence(train, "geo_region", max_rows=1000)
    assert list(pdp.columns) == ["value", "annual_frequency"]
    assert len(pdp) == pdp["value"].nunique() > 1
    pdp_link = additive.partial_dependence(train, "geo_region", max_rows=1000, scale="link")
    assert list(pdp_link.columns) == ["value", "link_score"]
    assert np.all(np.isfinite(pdp_link["link_score"]))

def test_hyperparameter_contract_and_immutability(md_split):
    """Vérifie la validation des hyperparamètres et l'immuabilité du modèle avant et après ajustement."""
    for bad in (dict(n_iter_no_change=10), dict(monotone_constraints={"veh_make": 1}), dict(monotone_constraints={"cont_seniority": 2}),
                dict(geo_granularity="commune"), dict(colsample_bytree=0.0), dict(reg_lambda=-1.0), dict(n_jobs=0),
                dict(validation_fraction=1.0)):
        with pytest.raises(ValueError):
            _gbm("lightgbm", **bad)
    model = _gbm("lightgbm", n_estimators=5)
    with pytest.raises(AttributeError):
        model._n_estimators = 3
    fitted = model.fit(md_split[0])
    assert not model.is_fitted and fitted.is_fitted and fitted._rep_ok()
    assert model.hyperparameters["monotone_constraints"] is None
    assert model.hyperparameters["max_cat_to_onehot"] == 12
    assert fitted._lgb_params(fitted._backend, 0)["max_cat_to_onehot"] == 12

def test_select_1se_prefers_parsimony():
    """Vérifie que la règle à une erreur-type privilégie la profondeur la plus faible puis le moins d'arbres."""
    from types import SimpleNamespace

    from run_frequency_gbm import select_1se

    folds = tuple((None, None, np.arange(100)) for _ in range(5))
    data = SimpleNamespace(folds=folds)
    base = np.array([0.180, 0.181, 0.179, 0.182, 0.180])
    shifts = {
        (3, 500): np.zeros(5),  # minimum en validation croisée
        (2, 800): np.array([2e-4, -1e-4, 1e-4, -2e-4, 5e-5]),  # équivalent (écart moyen faible et bruité)
        (2, 400): np.array([3e-4, -2e-4, 1e-4, -1e-4, 0.0]),  # équivalent avec moins d'arbres
        (1, 900): np.full(5, 1e-2),  # nettement moins bon
    }
    rows = []
    for (depth, trees), shift in shifts.items():
        folds_dev = base + shift
        rows.append({"interaction_depth": depth, "min_leaf": 1000, "min_hessian": 5.0, "n_trees": trees, "dev_cv": float(folds_dev.mean()),
                     **{f"pli_{k + 1}": float(v) for k, v in enumerate(folds_dev)}})
    grid = pd.DataFrame(rows)
    enriched, best_min, best = select_1se(grid, data)
    assert int(best_min["interaction_depth"]) == 3
    assert (int(best["interaction_depth"]), int(best["n_trees"])) == (2, 400)
    assert enriched["chosen_1se"].sum() == 1 and enriched["chosen_min_cv"].sum() == 1

def _boosted(n_estimators: int = 30, spec=None):
    """Instancie un modèle GLM boosté préconfiguré pour les tests."""
    from actuarial_pricing.modeling.frequency.boosted_glm import BoostedGLMFrequencyModel
    from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel

    spec = spec or GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "quad"), GLMTerm("veh_age", "lin"),
                            GLMTerm("veh_type", "factor"), GLMTerm("geo_postcode_2digits", "region")))
    return BoostedGLMFrequencyModel(PoissonGLMFrequencyModel(spec), ML_FEATURES, n_estimators=n_estimators, learning_rate=0.1,
                                    interaction_depth=2, min_child_samples=500, subsample=0.5, colsample_bytree=0.8,
                                    min_sum_hessian_in_leaf=5.0, reg_lambda=10.0, random_state=7, n_jobs=2, backend="sklearn")

def test_boosted_glm_refits_glm_and_checkpoints(md_split):
    """Vérifie le réajustement du GLM en offset, le cas à zéro arbre et la cohérence des points de contrôle."""
    train, valid = md_split
    y = _claims(train)
    model = _boosted()
    ckpts = model.fit_tree_checkpoints(train, [0, 10, 30])
    assert not model.is_fitted and not model.glm.is_fitted
    glm_alone = model.glm.fit(train)
    np.testing.assert_allclose(ckpts[0].predict(valid), glm_alone.predict(valid), rtol=1e-10)
    assert ckpts[0].booster is None and ckpts[30].booster.base_model is ckpts[30].glm
    direct = _boosted(n_estimators=10).fit(train)
    np.testing.assert_allclose(direct.glm.predict(valid), glm_alone.predict(valid), rtol=1e-10)
    np.testing.assert_allclose(direct.predict(valid), ckpts[10].predict(valid), rtol=1e-10)
    assert dict(direct.hyperparameters) == dict(ckpts[10].hyperparameters)
    staged = type(model).predict_checkpoints(ckpts, valid)
    for t, m in ckpts.items():
        np.testing.assert_allclose(staged[t], m.predict(valid), rtol=1e-10)
        assert m.predict(train).sum() == pytest.approx(y.sum(), rel=1e-6)
    # Vérifie la fréquence annuelle sur un exercice de référence et sa proportionnalité à l'exposition.
    ref = valid.with_risk_year(2024)
    annual = ckpts[30].predict_annual_frequency(ref)
    assert np.all(np.isfinite(annual)) and np.all(annual > 0.0)
    np.testing.assert_allclose(ckpts[30].predict(ref.with_exposure(0.5)), 0.5 * annual, rtol=1e-10)
    # Le GLM doit être réestimé sur l'échantillon fourni sans réutiliser un ajustement antérieur.
    other = _boosted(n_estimators=10).fit(valid)
    assert not np.allclose(other.glm.predict(valid), direct.glm.predict(valid))

def test_boosted_glm_contract():
    """Vérifie l'inclusion de la spécification GLM dans les hyperparamètres et le rejet des réglages invalides."""
    from actuarial_pricing.modeling.frequency.boosted_glm import BoostedGLMFrequencyModel
    from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel

    a = dict(_boosted().hyperparameters)
    b = dict(_boosted(spec=GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "lin")))).hyperparameters)
    assert "glm_spec" in a and a["glm_spec"] != b["glm_spec"]
    assert a["n_estimators"] == 30 and a["validation_fraction"] is None
    glm = PoissonGLMFrequencyModel(GLMSpec((GLMTerm("driv_m_age", "lin"),)), reference_prediction_year=2023)
    for bad in (dict(n_estimators=-1), dict(learning_rate=0.0), dict(base_model=glm), dict(reference_prediction_year=2024)):
        with pytest.raises(ValueError):
            BoostedGLMFrequencyModel(glm, ML_FEATURES, **bad)
    b_ref = BoostedGLMFrequencyModel(glm, ML_FEATURES, n_estimators=5, backend="sklearn")
    assert b_ref.reference_prediction_year == 2023
    with pytest.raises(TypeError):
        BoostedGLMFrequencyModel(object(), ML_FEATURES)  # type: ignore[arg-type]

def test_boosted_glm_select_1se_falls_back_to_glm():
    """Vérifie que la règle à une erreur-type retient le GLM seul lorsqu'il reste équivalent au minimum."""
    from types import SimpleNamespace

    from run_frequency_boosted_glm import GRIDS, select_1se

    assert all(0 in g["trees"] and tuple(g["depth"]) == (1, 2, 3) for g in GRIDS.values())
    data = SimpleNamespace(folds=tuple((None, None, np.arange(100)) for _ in range(5)))
    base = np.array([0.0230, 0.0228, 0.0231, 0.0229, 0.0230])

    def grid(glm_shift):
        """Construit une grille synthétique de déviances par pli pour tester `select_1se`."""
        shifts = {(1, 0): glm_shift, (2, 300): np.zeros(5), (1, 500): np.array([1e-5, -1e-5, 2e-5, 0.0, -1e-5])}
        rows = []
        for (depth, trees), shift in shifts.items():
            dev = base + shift
            rows.append({"interaction_depth": depth, "n_trees": trees, "dev_cv": float(dev.mean()), **{f"pli_{k + 1}": float(v) for k, v in enumerate(dev)}})
        return pd.DataFrame(rows)

    _, _, best = select_1se(grid(np.array([2e-5, -1e-5, 1e-5, -2e-5, 1e-5])), data)
    assert int(best["n_trees"]) == 0
    _, best_min, best = select_1se(grid(np.full(5, 1e-3)), data)
    assert int(best_min["interaction_depth"]) == 2
    assert (int(best["interaction_depth"]), int(best["n_trees"])) == (1, 500)

def test_gbm_partial_dependence_with_base_model(md_split):
    """Vérifie que `partial_dependence` du GBM intègre le modèle de base en échelle réponse et lien."""
    train, valid = md_split
    fitted = _boosted(n_estimators=10).fit(train)
    assert fitted.booster is not None
    pdp_resp = fitted.booster.partial_dependence(valid, "driv_m_age", grid=[25.0, 45.0, 65.0], max_rows=1000, scale="response")
    pdp_link = fitted.booster.partial_dependence(valid, "driv_m_age", grid=[25.0, 45.0, 65.0], max_rows=1000, scale="link")
    pdp_reg = fitted.booster.partial_dependence(valid, "geo_region", grid=["Bruxelles", "Flandre", "Wallonie"], max_rows=1000, scale="response")
    assert float(pdp_resp["annual_frequency"].mean()) < 0.25
    assert float(pdp_link["link_score"].mean()) < -1.0
    assert set(pdp_reg["value"]) == {"Bruxelles", "Flandre", "Wallonie"} and float(pdp_reg["annual_frequency"].mean()) < 0.25
