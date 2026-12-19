"""Tests de la forêt aléatoire de Poisson : tables de modalités par arbre, géographie, feuilles et tendances."""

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

def test_per_tree_modality_encoding_and_actuarial_trends(md_split):
    """Vérifie l'unicité d'encodage par modalité, l'indépendance hors sac et le respect des tendances observées."""
    from actuarial_pricing.modeling.frequency.glm import _region
    from actuarial_pricing.modeling.frequency.random_forest import _bootstrap_counts, _encode_tree_views

    train, valid = md_split
    rf = _rf(n_estimators=40, max_features=6, min_samples_leaf=250).fit(train)
    be = rf._backend
    y_tr, v_tr = _claims(train), np.asarray(train.column_array("admi_risk_exposure"), dtype=np.float64)
    x_base = rf._encode(train, be, fitting=True)
    cat_specs = rf._cat_specs(train, be)
    assert cat_specs and len(be["tree_tables"]) == 40

    # Pour les catégorielles jusqu'à 5 modalités, toutes les polices en sac d'une même modalité ont la même
    # valeur, indépendante de leurs propres sinistres ; au-delà, le découpage croisé disjoint évite le surajustement.
    seed0 = int(be["seeds"][0])
    rc = _bootstrap_counts(seed0, y_tr.size)
    rows, oob_idx = np.flatnonzero(rc), np.flatnonzero(rc == 0)
    c = rc[rows].astype(np.float64)
    xr, xo, tables, has_xfit = _encode_tree_views(x_base, rows, oob_idx, c, y_tr[rows], v_tr[rows], cat_specs, seed0)
    assert has_xfit
    for (col_idx, codes, n_levels, _), lut in zip(cat_specs, tables):
        if n_levels <= 5:
            for code in np.unique(codes[rows]):
                vals_in_level = np.unique(xr[codes[rows] == code, col_idx])
                assert vals_in_level.size == 1
        if oob_idx.size:
            expected_oob = lut[np.where(codes[oob_idx] >= 0, codes[oob_idx], lut.size - 1)]
            np.testing.assert_array_equal(xo[:, col_idx], expected_oob)

    if oob_idx.size:
        y_perturbed = y_tr.copy()
        y_perturbed[oob_idx[0]] += 10.0
        _, xo2, tables2, _ = _encode_tree_views(x_base, rows, oob_idx, c, y_perturbed[rows], v_tr[rows], cat_specs, seed0)
        for t1, t2 in zip(tables, tables2):
            np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(xo2, xo)

    # La forêt bat nettement le modèle homogène sur validation et restitue les tendances majeures.
    y_va = _claims(valid)
    v_va = np.asarray(valid.column_array("admi_risk_exposure"), dtype=np.float64)
    mu_va = rf.predict(valid)
    null_mu = (y_tr.sum() / v_tr.sum()) * v_va
    assert mean_poisson_deviance(y_va, mu_va) < mean_poisson_deviance(y_va, null_mu)
    assert 0.95 <= be["balance_factor"] <= 1.05

    ages = np.asarray(valid.column_array("driv_m_age"), dtype=np.float64)
    sen = np.asarray(valid.column_array("cont_seniority"), dtype=np.float64)
    regs = _region(np.asarray(valid.column_array("geo_postcode_2digits"), dtype=np.int64))
    uses = np.asarray(valid.column_array("veh_use")).astype(str)
    assert mu_va[ages <= 25].sum() / v_va[ages <= 25].sum() > mu_va[(ages >= 45) & (ages <= 60)].sum() / v_va[(ages >= 45) & (ages <= 60)].sum()
    assert mu_va[sen <= 1].sum() / v_va[sen <= 1].sum() > mu_va[sen >= 10].sum() / v_va[sen >= 10].sum()
    assert mu_va[regs == "Bruxelles"].sum() / v_va[regs == "Bruxelles"].sum() > mu_va[regs == "Flandre"].sum() / v_va[regs == "Flandre"].sum()
    assert mu_va[uses == "professional"].sum() / v_va[uses == "professional"].sum() > mu_va[uses == "personal"].sum() / v_va[uses == "personal"].sum()

    pdp_age = rf.partial_dependence(valid, "driv_m_age", grid=[20.0, 50.0], max_rows=2000)
    assert float(pdp_age.loc[pdp_age["value"] == 20.0, "annual_frequency"].iloc[0]) > float(pdp_age.loc[pdp_age["value"] == 50.0, "annual_frequency"].iloc[0])
    pdp_reg = rf.partial_dependence(valid, "geo_region", max_rows=2000).set_index("value")["annual_frequency"]
    assert float(pdp_reg["Bruxelles"]) > float(pdp_reg["Flandre"])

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

def test_rf_partial_dependence_with_base_model(md_split):
    """Vérifie que `partial_dependence` intègre l'offset d'un modèle de base."""
    from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel

    train, valid = md_split
    base = PoissonGLMFrequencyModel(
        GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "lin"), GLMTerm("geo_postcode_2digits", "region")))
    ).fit(train)
    rf_off = _rf(n_estimators=10, base_model=base).fit(train)
    pdp = rf_off.partial_dependence(valid, "driv_m_age", grid=[25.0, 45.0, 65.0], max_rows=1000)
    pdp_reg = rf_off.partial_dependence(valid, "geo_region", max_rows=1000)
    assert np.all(np.isfinite(pdp["annual_frequency"])) and np.all(pdp["annual_frequency"] > 0.0)
    assert set(pdp_reg["value"]) == {"Bruxelles", "Flandre", "Wallonie"} and float(pdp_reg["annual_frequency"].mean()) < 0.25
    # Sans modèle de base, le résidu seul serait centré autour de 1 et non autour de la fréquence du portefeuille.
    assert float(pdp["annual_frequency"].mean()) < 0.25

def test_select_cv_candidates_includes_parsimonious_nodesizes():
    """Vérifie que `select_cv_candidates` inclut le top OOB et le meilleur réglage de chaque `nodesize` plus grand."""
    import pandas as pd

    from run_frequency_rf import select_cv_candidates

    grid = pd.DataFrame([
        {"mtry": 4, "nodesize": 250, "dev_oob": 0.1800},
        {"mtry": 6, "nodesize": 250, "dev_oob": 0.1801},
        {"mtry": 3, "nodesize": 250, "dev_oob": 0.1802},
        {"mtry": 9, "nodesize": 250, "dev_oob": 0.1803},
        {"mtry": 4, "nodesize": 500, "dev_oob": 0.1804},
        {"mtry": 6, "nodesize": 500, "dev_oob": 0.1806},
        {"mtry": 4, "nodesize": 1000, "dev_oob": 0.1810},
        {"mtry": 2, "nodesize": 1000, "dev_oob": 0.1808},
        {"mtry": 3, "nodesize": 2500, "dev_oob": 0.1820},
        {"mtry": 6, "nodesize": 2500, "dev_oob": 0.1825},
        {"mtry": 4, "nodesize": 100, "dev_oob": 0.1830},
    ])
    cands = select_cv_candidates(grid, top_k=5)
    pairs = list(zip(cands["mtry"].astype(int), cands["nodesize"].astype(int)))
    assert len(pairs) == len(set(pairs))
    # Les 5 meilleurs OOB + meilleur mtry pour nodesize=1000 (mtry=2) et nodesize=2500 (mtry=3) ; pas nodesize=100.
    assert set(pairs) == {(4, 250), (6, 250), (3, 250), (9, 250), (4, 500), (2, 1000), (3, 2500)}
    assert cands["dev_oob"].is_monotonic_increasing


def test_rf_evaluate_oob_grid_matches_individual_fits(md_split):
    """Vérifie que `evaluate_oob_grid` reproduit exactement les déviances OOB des ajustements séparés."""
    train, _ = md_split
    pairs = [(3, 250), (6, 250), (3, 500)]
    template = _rf(n_estimators=12, random_state=17, n_jobs=1)
    grid_res = template.evaluate_oob_grid(train, pairs)
    assert len(grid_res) == len(pairs)
    for (mtry, nodesize), (oob_dev, elapsed_s) in zip(pairs, grid_res):
        ref = _rf(n_estimators=12, max_features=mtry, min_samples_leaf=nodesize, random_state=17, n_jobs=1).fit(train)
        assert np.isclose(oob_dev, ref._backend["oob_mean_deviance"], rtol=1e-12, atol=1e-14)
        assert elapsed_s >= 0.0


def test_rf_p0_p1_regressions(md_split):
    """Tests de non-régression P0/P1 pour la forêt aléatoire."""
    import warnings
    from actuarial_pricing.domain.exceptions import EmptyDatasetError
    from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel

    train, valid = md_split
    sub = train.subset_by_indices(np.sort(np.random.default_rng(1).choice(train.size(), size=4000, replace=False)))

    # permutation_importance déterministe quel que soit n_jobs
    rf1 = _rf(n_estimators=10, min_samples_leaf=100, min_leaf_exposure=10.0, n_jobs=1, random_state=9).fit(sub)
    rf2 = _rf(n_estimators=10, min_samples_leaf=100, min_leaf_exposure=10.0, n_jobs=2, random_state=9).fit(sub)
    imp1 = rf1.permutation_importance(sub, random_state=123).sort_values("feature")["importance"].to_numpy()
    imp2 = rf2.permutation_importance(sub, random_state=123).sort_values("feature")["importance"].to_numpy()
    np.testing.assert_allclose(imp1, imp2, rtol=1e-12, atol=1e-12)

    # predict_checkpoints rejette un dataset vide
    empty = sub.subset_by_indices([])
    with pytest.raises(EmptyDatasetError):
        PoissonRandomForestFrequencyModel.predict_checkpoints({10: rf1}, empty)

    # evaluate_oob_grid rejette leaf < 1
    with pytest.raises(ValueError):
        _rf(n_estimators=5).evaluate_oob_grid(sub, [(2, -5)])

    # oob_deviance_path sur n=2 n'émet aucun RuntimeWarning
    pos_idx = np.flatnonzero(_claims(sub) > 0.0)[:1]
    zero_idx = np.flatnonzero(_claims(sub) == 0.0)[:1]
    tiny = sub.subset_by_indices(np.concatenate([pos_idx, zero_idx]))
    rf_tiny = _rf(n_estimators=4, min_samples_leaf=1, min_leaf_exposure=0.0, min_category_exposure=0.0, compute_oob=False, n_jobs=1).fit(tiny)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        path_tiny = rf_tiny.oob_deviance_path(tiny)
    assert len(path_tiny) == 4
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # PDP geo_region avec base_model au niveau province
    base_prov = PoissonGLMFrequencyModel(
        GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("geo_postcode_2digits", "province")))
    ).fit(sub)
    rf_prov = _rf(n_estimators=8, min_samples_leaf=100, min_leaf_exposure=10.0, min_category_exposure=50.0, base_model=base_prov, n_jobs=1).fit(sub)
    pdp_reg = rf_prov.partial_dependence(valid.subset_by_indices(np.arange(1000)), "geo_region", max_rows=500)
    assert set(pdp_reg["value"]) == {"Bruxelles", "Flandre", "Wallonie"}
    assert np.all(np.isfinite(pdp_reg["annual_frequency"])) and np.all(pdp_reg["annual_frequency"] > 0.0)
