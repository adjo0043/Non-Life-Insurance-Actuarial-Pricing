"""Tests de la forêt aléatoire de Poisson : encodage hors pli, géographie, feuilles et diagnostics hors sac."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency._tree_features import MISSING_SENTINEL, mean_poisson_deviance
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel
from _common import ML_FEATURES

PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC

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

def _rf(**kw) -> PoissonRandomForestFrequencyModel:
    """Instancie une forêt aléatoire de Poisson préconfigurée pour les tests."""
    params = dict(n_estimators=20, max_features=4, min_samples_leaf=300, min_leaf_exposure=30.0, leaf_prior_gamma=1.0,
                  min_category_exposure=300.0, cat_smooth=50.0, random_state=5, n_jobs=2)
    params.update(kw)
    return PoissonRandomForestFrequencyModel(PHASE, ML_FEATURES, **params)

def _claims(ds) -> np.ndarray:
    """Extrait le vecteur du nombre de sinistres en flottants."""
    return np.asarray(ds.column_array("claim_number"), dtype=np.float64)

def test_geography_rare_levels_and_structural_missing(md_split):
    """Vérifie la géographie dérivée, le regroupement des modalités rares et la sentinelle d'absence de `driv_y_age`."""
    train, valid = md_split
    rf = _rf().fit(train)
    be = rf._backend
    assert "geo_postcode_2digits" not in be["columns"]
    assert {"geo_region", "geo_province"} <= set(be["columns"])
    x = rf._encode(valid, be, fitting=False)
    assert x.shape == (valid.size(), len(be["columns"]))
    j = be["columns"].index("driv_y_age")
    absent = np.asarray(valid.column_array("driv_y_add_flg"), dtype=np.float64) == 0.0
    age = np.asarray(valid.column_array("driv_y_age"), dtype=np.float64)
    assert absent.any() and np.isnan(age[absent]).all()
    np.testing.assert_array_equal(x[np.isnan(age), j], MISSING_SENTINEL)
    np.testing.assert_allclose(x[np.isfinite(age), j], age[np.isfinite(age)], rtol=1e-6)
    pdp = rf.partial_dependence(valid, "driv_y_age", max_rows=2000)
    assert MISSING_SENTINEL not in set(pdp["value"].tolist())
    missing = rf.partial_dependence(valid, "driv_y_age", grid=[np.nan], max_rows=2000)
    assert np.isfinite(missing["annual_frequency"]).all()
    # Les modalités peu exposées rejoignent la catégorie rare, utilisée aussi pour les modalités inconnues.
    y = _claims(train)
    expo = np.asarray(train.column_array("admi_risk_exposure"), dtype=np.float64)
    schema = _rf(min_category_exposure=2000.0)._learn_schema(train, y, expo)
    make = schema["categorical"]["veh_make"]
    assert make["levels"][-1] == "_RARE_OR_UNSEEN_" and make["unseen"] == len(make["levels"]) - 1
    assert schema["category_defaults"]["veh_make"] == pytest.approx(make["values"][-1])
    assert "_RARE_OR_UNSEEN_" not in schema["category_codes"]["veh_make"]
    labels = np.asarray(train.column_array("veh_make")).astype(str)
    for level in make["levels"][:-1]:
        assert expo[labels == level].sum() >= 2000.0

def test_oof_encoding_ignores_own_claims(md_split):
    """Vérifie que l'encodage hors pli d'une police ne dépend pas de ses propres sinistres."""
    train, _ = md_split
    model = _rf()
    y = _claims(train)
    volumes = np.asarray(train.column_array("admi_risk_exposure"), dtype=np.float64)
    schema = model._learn_schema(train, y, volumes)
    x = model._training_matrix(train, schema, y, volumes, seed=11)
    full = model._encode(train, schema, fitting=False)
    oof_cols = [j for j, c in enumerate(schema["columns"]) if c in schema["categorical"] and schema["categorical"][c]["oof"]]
    two_level = [j for j, c in enumerate(schema["columns"]) if c in schema["categorical"] and not schema["categorical"][c]["oof"]]
    assert oof_cols and two_level
    assert not np.allclose(x[:, oof_cols], full[:, oof_cols])
    np.testing.assert_array_equal(x[:, two_level], full[:, two_level])
    # Modifier les sinistres d'une police ne doit pas changer son propre encodage hors pli.
    i = int(np.flatnonzero(y == 0)[0])
    y2 = y.copy()
    y2[i] = 5.0
    x2 = model._training_matrix(train, schema, y2, volumes, seed=11)
    np.testing.assert_array_equal(x2[i, oof_cols], x[i, oof_cols])

def test_noise_categorical_does_not_dominate(md_split):
    """Vérifie qu'une variable catégorielle purement aléatoire reste d'importance faible et ne dégrade pas la validation."""
    train, valid = md_split
    rng = np.random.default_rng(3)
    noisy_tr = train._with_col_overrides({"geo_postcode_2digits": rng.integers(10, 60, train.size())})
    noisy_va = valid._with_col_overrides({"geo_postcode_2digits": rng.integers(10, 60, valid.size())})
    no_geo = [f for f in ML_FEATURES if f != "geo_postcode_2digits"]
    kw = dict(geo_granularity="raw", min_category_exposure=0.0, n_estimators=30)
    with_noise = _rf(**kw).fit(noisy_tr)
    without = PoissonRandomForestFrequencyModel(PHASE, no_geo, **{**dict(n_estimators=30, max_features=4, min_samples_leaf=300,
                                                                       min_leaf_exposure=30.0, random_state=5, n_jobs=2)}).fit(train)
    importance = with_noise.permutation_importance(noisy_tr).set_index("feature")["importance_pct"]
    assert importance["geo_postcode_2digits"] < 10.0
    y = _claims(valid)
    dev_noise = mean_poisson_deviance(y, with_noise.predict(noisy_va))
    dev_clean = mean_poisson_deviance(y, without.predict(valid))
    assert (dev_noise - dev_clean) * y.size < 5.0

def test_leaves_balance_and_checkpoints(md_split):
    """Vérifie l'exposition minimale des feuilles, leur crédibilité, l'équilibre global et les points de contrôle."""
    train, valid = md_split
    y = _claims(train)
    ckpts = _rf(n_estimators=20).fit_tree_checkpoints(train, [8, 20])
    direct = _rf(n_estimators=8).fit(train)
    for model in (direct, ckpts[8], ckpts[20]):
        assert model.predict(train).sum() == pytest.approx(y.sum(), rel=1e-9)
    assert dict(direct.hyperparameters) == dict(ckpts[8].hyperparameters)
    np.testing.assert_allclose(direct.predict(valid), ckpts[8].predict(valid), rtol=1e-12)
    assert direct._backend["oob_mean_deviance"] == pytest.approx(ckpts[8]._backend["oob_mean_deviance"], rel=1e-12)
    staged = PoissonRandomForestFrequencyModel.predict_checkpoints(ckpts, valid)
    for t, model in ckpts.items():
        np.testing.assert_allclose(staged[t], model.predict(valid), rtol=1e-10)
    for tree in ckpts[20]._backend["trees"]:
        leaves = tree.tree_.children_left == -1
        assert tree.tree_.weighted_n_node_samples[leaves].min() >= 30.0 * (1.0 - 1e-9)
    half, full = ckpts[20].predict(valid.with_exposure(0.5)), ckpts[20].predict(valid.with_exposure(1.0))
    np.testing.assert_allclose(half, 0.5 * full, rtol=1e-10)
    # Une crédibilité plus forte resserre les prédictions vers la fréquence moyenne du tirage.
    raw = _rf(leaf_prior_gamma=0.0, n_estimators=8).fit(train).predict_annual_frequency(valid)
    shrunk = _rf(leaf_prior_gamma=50.0, n_estimators=8).fit(train).predict_annual_frequency(valid)
    assert np.std(np.log(shrunk)) < np.std(np.log(raw))

def test_oob_path_matches_backend(md_split):
    """Vérifie la cohérence entre la trajectoire de déviance hors sac et la déviance hors sac finale du modèle."""
    train, _ = md_split
    rf = _rf(n_estimators=15).fit(train)
    path = rf.oob_deviance_path(train)
    assert list(path["n_trees"]) == list(range(1, 16))
    assert path["oob_mean_deviance"].iloc[-1] == pytest.approx(rf._backend["oob_mean_deviance"], rel=1e-9)
    importance = rf.permutation_importance(train)
    assert set(importance["feature"]) == set(rf.feature_names)
    with pytest.raises(ValueError):
        rf.oob_deviance_path(train.subset_by_indices(np.arange(100)))

def test_hyperparameter_contract():
    """Vérifie l'exposition des hyperparamètres dans la signature du modèle et le rejet des valeurs invalides."""
    hp = dict(_rf().hyperparameters)
    for key in ("min_leaf_exposure", "leaf_prior_gamma", "geo_granularity", "min_category_exposure", "cat_smooth"):
        assert key in hp
    for bad in (dict(min_leaf_exposure=-1.0), dict(leaf_prior_gamma=-0.5), dict(geo_granularity="commune"),
                dict(cat_smooth=0.0), dict(min_category_exposure=float("nan")), dict(max_features=0)):
        with pytest.raises(ValueError):
            _rf(**bad)

def test_select_1se_prefers_large_leaves_then_small_mtry():
    """Vérifie que la règle à une erreur-type retient les feuilles les plus grandes puis le plus petit `mtry`."""
    import pandas as pd
    from types import SimpleNamespace

    from run_frequency_rf import CV_LEAF_SCALE, GRIDS, select_1se

    assert 1 in GRIDS["md"]["mtry"] and 1 in GRIDS["bi"]["mtry"] and CV_LEAF_SCALE == 0.8
    data = SimpleNamespace(folds=tuple((None, None, np.arange(100)) for _ in range(5)))
    base = np.array([0.180, 0.181, 0.179, 0.182, 0.180])
    shifts = {
        (6, 500): np.zeros(5),  # minimum en validation croisée
        (4, 1000): np.array([2e-4, -1e-4, 1e-4, -2e-4, 5e-5]),  # équivalent au minimum
        (2, 1000): np.array([3e-4, -2e-4, 1e-4, -1e-4, 0.0]),  # équivalent avec mtry plus petit
        (1, 5000): np.full(5, 1e-2),  # nettement moins bon
    }
    rows = []
    for (mtry, nodesize), shift in shifts.items():
        dev = base + shift
        rows.append({"mtry": mtry, "nodesize": nodesize, "dev_cv": float(dev.mean()), **{f"pli_{k + 1}": float(v) for k, v in enumerate(dev)}})
    enriched, best_min, best = select_1se(pd.DataFrame(rows), data)
    assert (int(best_min["mtry"]), int(best_min["nodesize"])) == (6, 500)
    assert (int(best["mtry"]), int(best["nodesize"])) == (2, 1000)
    assert enriched["chosen_1se"].sum() == 1 and not bool(enriched.loc[enriched["nodesize"] == 5000, "within_1se"].iloc[0])
