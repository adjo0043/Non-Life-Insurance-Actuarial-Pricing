"""Tests unitaires d'equivalence et de non-regression des optimisations de frequence."""

from __future__ import annotations

import dataclasses
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from actuarial_pricing.domain import (
    ClaimOutcome,
    DriverProfile,
    ModelingPhase,
    PolicyDataset,
    PolicyRecord,
    VehicleSpec,
)
from actuarial_pricing.modeling import (
    BaselineExposureFrequencyModel,
    GBMFrequencyModel,
    PoissonGLMFrequencyModel,
    cross_validate_model,
)
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel
from actuarial_pricing.modeling.validation import (
    build_cv_report,
    cross_validate_frequency_with_oof,
    out_of_fold_predictions,
    prepare_cv_folds,
)
from actuarial_pricing.modeling.oof_cache import (
    build_cv_signature,
    cached_cross_validate,
    cached_cross_validate_with_oof,
    cached_out_of_fold,
    load_cached_oof_cv,
    resolve_oof_cache_dir,
    save_cached_oof_cv,
)
from actuarial_pricing.preprocessing.transformers import (
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    QuantileClipper,
    UpperBoundCapper,
)


def _synthetic_dataset(n: int = 120, seed: int = 123) -> PolicyDataset:
    """Genere un jeu synthetique varie pour les verifications d'equivalence."""
    rng = np.random.default_rng(seed)
    records: list[PolicyRecord] = []
    years = (2021, 2022, 2023, 2024)
    fuels = ("gasoil", "petrol", "hybrid")
    makes = ("citroen", "renault", "peugeot", "bmw")
    vtypes = ("car", "van", "suv")
    uses = ("personal", "professional")
    postcodes = (1000, 2000, 4000, 6000)

    for i in range(n):
        yr = years[i % len(years)]
        expo = float(rng.uniform(0.25, 1.0))
        if i % 11 == 0:
            mage = 17
        elif i % 13 == 0:
            mage = 83
        else:
            mage = int(rng.integers(20, 75))
        if i % 7 == 0:
            yadd: bool | None = True
            yage: int | None = int(rng.integers(18, 25))
        elif i % 9 == 0:
            yadd, yage = None, None
        else:
            yadd, yage = False, None
        vage = 28 if i % 10 == 0 else int(rng.integers(0, 20))
        ycf: int | None = None if i % 4 == 0 else int(rng.integers(0, max(1, vage)))
        claims = 1 if (i % 6 == 0) else (2 if i % 29 == 0 else 0)
        amt = float(rng.uniform(200.0, 2000.0)) if claims > 0 else 0.0
        records.append(
            PolicyRecord(
                policy_id=10_000 + i,
                purpose="train",
                admi_risk_year=yr,
                admi_risk_exposure=expo,
                cont_seniority=int(rng.integers(0, 22)),
                geo_postcode_2digits=int(postcodes[i % len(postcodes)] // 100),
                driver=DriverProfile(driv_m_age=mage, driv_y_age=yage, driv_y_add_flg=yadd),
                vehicle=VehicleSpec(
                    veh_age=vage,
                    veh_power=float(rng.integers(45, 140)),
                    veh_value=float(rng.integers(8000, 38000)),
                    veh_weight=float(rng.integers(900, 2100)),
                    veh_seats=int(rng.choice([2, 4, 5])),
                    veh_fuel=fuels[i % len(fuels)],
                    veh_make=makes[i % len(makes)],
                    veh_type=vtypes[i % len(vtypes)],
                    veh_use=uses[i % len(uses)],
                    veh_years_claim_free=ycf,
                ),
                outcome=ClaimOutcome(claim_number=claims, claim_amount=amt),
            )
        )
    return PolicyDataset(records)


def _std_transformers() -> list:
    """Chaine standard de pretraitement sans fuite."""
    return [
        DriverAgeCapper(18, 80),
        QuantileClipper(),
        UpperBoundCapper({"veh_age": 25}),
        CategoryHarmonizer(min_exposure=5.0),
        MissingValueImputer(),
    ]


def test_p4_p5a_trusted_dataset_and_transformer_column_propagation() -> None:
    """Verifie P4 et P5a : coherence bit-a-bit des caches de colonnes apres transformation."""
    raw = _synthetic_dataset(100, seed=7)
    assert raw._rep_ok()

    # with_exposure / with_risk_year conservent les flags et mettent a jour les colonnes
    w_exp = raw.with_exposure(1.0)
    w_exp_ref = PolicyDataset(
        [dataclasses.replace(r, admi_risk_exposure=1.0) for r in raw]
    )
    assert np.array_equal(w_exp.column_array("admi_risk_exposure"), w_exp_ref.column_array("admi_risk_exposure"))
    assert np.array_equal(w_exp.column_array("flg_driv_m_age"), raw.column_array("flg_driv_m_age"))
    assert np.array_equal(w_exp.column_array("flg_veh_age"), raw.column_array("flg_veh_age"))
    assert np.array_equal(w_exp.column_array("flg_missing_ycf"), raw.column_array("flg_missing_ycf"))

    w_yr = raw.with_risk_year(2024)
    assert np.all(w_yr.column_array("admi_risk_year") == 2024)
    assert np.array_equal(w_yr.column_array("flg_missing_ycf"), raw.column_array("flg_missing_ycf"))

    # Transformateurs en chaine : chaque column_array coincide avec une reconstruction complete
    tr_ds = raw
    for tr in _std_transformers():
        tr_ds = tr.fit(tr_ds).transform_dataset(tr_ds)
    rebuilt = PolicyDataset(list(tr_ds))
    for col in (
        "driv_m_age", "driv_y_age", "driv_y_add_flg", "veh_age", "veh_years_claim_free",
        "veh_fuel", "veh_make", "cont_seniority", "admi_risk_exposure", "claim_number",
    ):
        a = tr_ds.column_array(col)
        b = rebuilt.column_array(col)
        if a.dtype.kind == "f":
            assert np.array_equal(a, b, equal_nan=True), f"ecart float sur {col}"
        else:
            assert np.array_equal(a, b), f"ecart sur {col}"

    # P4 : fit sur subset is dataset ne rejette pas
    base = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    _, subset = base._prepare_fit_subset(tr_ds)
    assert subset is tr_ds
    fitted_full = base.fit(tr_ds)
    assert fitted_full.predict(tr_ds).shape == (tr_ds.size(),)

    # Deserialisation IPC (Windows / Linux / macOS) : _rep_ok() et indicateurs preserves, caches redondants omis
    unpickled = pickle.loads(pickle.dumps(tr_ds))
    assert unpickled._rep_ok()
    assert set(unpickled._col_cache.keys()) <= {"flg_missing_ycf", "flg_driv_m_age", "flg_driv_y_age", "flg_veh_age"}
    for col in ("flg_missing_ycf", "flg_driv_m_age", "flg_driv_y_age", "flg_veh_age", "driv_m_age", "veh_make"):
        assert np.array_equal(unpickled.column_array(col), tr_ds.column_array(col))


def test_p1_prepared_folds_equivalence() -> None:
    """Verifie P1 : reutilisation des plis prepares bit-identique a la CV standard."""
    raw = _synthetic_dataset(120, seed=11)
    model = PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        features=("driv_m_age", "veh_age", "veh_fuel", "flg_missing_ycf"),
        kept_category_levels={"veh_fuel": ("petrol",)},
        include_quadratic_age=True,
    )
    prepared_folds = prepare_cv_folds(raw, n_splits=5, transformers=_std_transformers(), random_state=42)

    cv_ref = cross_validate_model(model, raw, n_splits=5, transformers=_std_transformers(), random_state=42)
    cv_prep = cross_validate_model(model, raw, n_splits=5, transformers=_std_transformers(), random_state=42, prepared_folds=prepared_folds)
    assert cv_ref.fold_scores == cv_prep.fold_scores

    oof_ref, fid_ref = out_of_fold_predictions(model, raw, n_splits=5, transformers=_std_transformers(), random_state=42)
    oof_prep, fid_prep = out_of_fold_predictions(model, raw, n_splits=5, transformers=_std_transformers(), random_state=42, prepared_folds=prepared_folds)
    assert np.array_equal(oof_ref, oof_prep)
    assert np.array_equal(fid_ref, fid_prep)

    cv_w, oof_w, fid_w = cross_validate_frequency_with_oof(model, raw, n_splits=5, transformers=_std_transformers(), random_state=42, prepared_folds=prepared_folds)
    assert cv_w.fold_scores == cv_ref.fold_scores
    assert np.array_equal(oof_w, oof_ref)
    assert np.array_equal(fid_w, fid_ref)


def test_p3_oof_cache_signature_hit_miss_and_isolation(tmp_path: Path) -> None:
    """Verifie P3 : hit, invalidation par chaine differente et ignorance de compute_oob."""
    raw = _synthetic_dataset(120, seed=19)
    cache_dir = resolve_oof_cache_dir(tmp_path / "frequence_rf")
    transformers = _std_transformers()
    rf_oob = PoissonRandomForestFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("driv_m_age", "veh_age", "veh_fuel", "flg_missing_ycf"),
        n_estimators=10,
        max_features=2,
        min_samples_leaf=10,
        compute_oob=True,
        random_state=42,
    )
    rf_no_oob = PoissonRandomForestFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ("driv_m_age", "veh_age", "veh_fuel", "flg_missing_ycf"),
        n_estimators=10,
        max_features=2,
        min_samples_leaf=10,
        compute_oob=False,
        random_state=42,
    )
    pf = prepare_cv_folds(raw, n_splits=5, transformers=transformers, random_state=42)

    cv1, oof1, fid1 = cached_cross_validate_with_oof(
        rf_oob,
        raw,
        cache_dir=cache_dir,
        model_key="RF",
        n_splits=5,
        transformers=transformers,
        random_state=42,
        prepared_folds=pf,
        ignore_hyperparams=frozenset({"compute_oob"}),
    )
    sig_no_oob = build_cv_signature(
        raw,
        rf_no_oob,
        transformers,
        n_splits=5,
        random_state=42,
        ignore_hyperparams=frozenset({"compute_oob"}),
    )
    loaded = load_cached_oof_cv(cache_dir, "RF", sig_no_oob, expected_size=raw.size(), require_oof=True)
    assert loaded is not None
    assert loaded[0].fold_scores == cv1.fold_scores
    assert np.array_equal(loaded[1], oof1)
    assert np.array_equal(loaded[2], fid1)

    oof2, fid2 = cached_out_of_fold(
        rf_no_oob,
        raw,
        cache_dir=cache_dir,
        model_key="RF",
        n_splits=5,
        transformers=transformers,
        random_state=42,
        ignore_hyperparams=frozenset({"compute_oob"}),
    )
    assert np.array_equal(oof1, oof2)
    assert np.array_equal(fid1, fid2)

    # Transformer different (comme run_frequency_glm_diagnostics sans QuantileClipper) -> miss garanti
    diag_transformers = [DriverAgeCapper(18, 80), CategoryHarmonizer(min_exposure=5.0), MissingValueImputer()]
    sig_diff = build_cv_signature(raw, rf_no_oob, diag_transformers, n_splits=5, random_state=42)
    assert sig_diff != sig_no_oob
    assert load_cached_oof_cv(cache_dir, "RF", sig_diff, expected_size=raw.size(), require_oof=False) is None


def test_p5b_column_overrides_and_coupled_indicator_permutation() -> None:
    """Verifie P5b : permutation post-transformation et PDP colonne bit-identiques."""
    freq_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "frequency")
    added = freq_dir not in sys.path
    if added:
        sys.path.insert(0, freq_dir)
    try:
        import run_frequency_interpretation as rfi

        raw = _synthetic_dataset(120, seed=31)
        fit_raw = raw.subset_by_indices(range(0, 80))
        val_raw = raw.subset_by_indices(range(80, 120))

        # Chaine appliquee sur fit et val
        fit_prep = fit_raw
        val_prep = val_raw
        for t_def in _std_transformers():
            ft = t_def.fit(fit_prep)
            fit_prep = ft.transform_dataset(fit_prep)
            val_prep = ft.transform_dataset(val_prep)

        fitted_chain = []
        cur = fit_raw
        for t_def in _std_transformers():
            ft = t_def.fit(cur)
            fitted_chain.append(ft)
            cur = ft.transform_dataset(cur)

        glm = PoissonGLMFrequencyModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            features=("driv_m_age", "driv_y_add_flg", "driv_y_age", "veh_age", "veh_years_claim_free", "flg_missing_ycf", "flg_driv_m_age", "flg_veh_age"),
            include_quadratic_age=True,
        ).fit(cur)

        for j, variable in enumerate(rfi.PERMUTED):
            order = np.random.default_rng([42, 0, j]).permutation(val_raw.size())
            slow = rfi._transform(fitted_chain, rfi._permuted(val_raw, variable, order))
            fast = rfi._permuted_prepared(val_prep, variable, order)
            assert np.array_equal(glm.predict(slow), glm.predict(fast)), f"ecart P5b sur {variable}"

        sample = cur.subset_by_indices(range(40))
        sample_unit = sample.with_exposure(1.0)
        for feat in rfi.TERMS:
            val = float(rfi._grid(sample, feat)[0])
            p_slow = glm.predict(rfi._with_value(sample, feat, val).with_exposure(1.0))
            p_fast = glm.predict(rfi._with_value_fast(sample_unit, feat, val))
            assert np.array_equal(p_slow, p_fast), f"ecart _with_value_fast sur {feat}"
    finally:
        if added and freq_dir in sys.path:
            sys.path.remove(freq_dir)


def test_rf_and_gbm_optimizations_consistency() -> None:
    """Verifie RF1-RF3 et G1-G3 : coherences fit/predict/OOB/path."""
    raw = _synthetic_dataset(120, seed=5)
    prep = raw
    for tr in _std_transformers():
        prep = tr.fit(prep).transform_dataset(prep)

    feats = ("driv_m_age", "veh_age", "veh_power", "veh_fuel", "flg_missing_ycf")
    rf1 = PoissonRandomForestFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC, feats, n_estimators=12, max_features=3, min_samples_leaf=10, random_state=0, n_jobs=1,
    ).fit(prep)
    rf2 = PoissonRandomForestFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC, feats, n_estimators=12, max_features=3, min_samples_leaf=10, random_state=0, n_jobs=2,
    ).fit(prep)
    rf2_b = PoissonRandomForestFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC, feats, n_estimators=12, max_features=3, min_samples_leaf=10, random_state=0, n_jobs=2,
    ).fit(prep)
    assert np.allclose(rf1.predict(prep), rf2.predict(prep), rtol=1e-14, atol=1e-15)
    assert math.isclose(rf1._backend["oob_mean_deviance"], rf2._backend["oob_mean_deviance"], rel_tol=1e-14, abs_tol=1e-15)
    assert np.array_equal(rf2.predict(prep), rf2_b.predict(prep))
    assert rf2._backend["oob_mean_deviance"] == rf2_b._backend["oob_mean_deviance"]
    path1 = rf1.oob_deviance_path(prep)
    path2 = rf2.oob_deviance_path(prep)
    assert np.allclose(path1["oob_mean_deviance"].to_numpy(), path2["oob_mean_deviance"].to_numpy(), rtol=1e-14, atol=1e-15)
    assert math.isclose(float(path1["oob_mean_deviance"].iloc[-1]), float(rf1._backend["oob_mean_deviance"]), rel_tol=1e-14, abs_tol=1e-15)
    assert len(path1) == 12

    gbm = GBMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        feats,
        n_estimators=20,
        learning_rate=0.05,
        interaction_depth=2,
        min_child_samples=10,
        subsample=0.6,
        validation_fraction=0.25,
        n_iter_no_change=5,
        random_state=0,
    ).fit(prep)
    preds = gbm.predict(prep)
    assert preds.shape == (prep.size(),) and np.all(preds > 0.0)
    dev_df = gbm.deviance_path()
    assert len(dev_df) >= gbm._backend["best_iteration"] >= 1


def test_gbm_lightgbm_backend_fit_predict_and_signature() -> None:
    """Verifie le moteur optionnel lightgbm de GBMFrequencyModel : equilibre, API et signature OOF."""
    raw = _synthetic_dataset(120, seed=9)
    prep = raw
    for tr in _std_transformers():
        prep = tr.fit(prep).transform_dataset(prep)

    feats = ("driv_m_age", "veh_age", "veh_power", "veh_fuel", "flg_missing_ycf")
    with pytest.raises(ValueError):
        GBMFrequencyModel(ModelingPhase.PHASE_3_GEOGRAPHIC, feats, backend="xgboost")  # type: ignore[arg-type]

    gbm_sk = GBMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC, feats, n_estimators=10, learning_rate=0.05,
        interaction_depth=2, min_child_samples=5, subsample=0.8, random_state=0, backend="sklearn",
    )
    gbm_lgb = GBMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC, feats, n_estimators=10, learning_rate=0.05,
        interaction_depth=2, min_child_samples=5, subsample=0.8, random_state=0, backend="lightgbm",
    )
    assert gbm_lgb.backend == "lightgbm"
    assert build_cv_signature(raw, gbm_sk, ()) != build_cv_signature(raw, gbm_lgb, ())

    fitted = gbm_lgb.fit(prep)
    assert fitted.is_fitted and fitted._rep_ok()
    preds = fitted.predict(prep)
    assert preds.shape == (prep.size(),) and np.all(np.isfinite(preds)) and np.all(preds > 0.0)
    assert math.isclose(float(preds.sum()), float(prep.column_array("claim_number").sum()), rel_tol=1e-10)
    assert len(fitted.deviance_path()) >= fitted._backend["best_iteration"] >= 1
    assert set(fitted.relative_influence()["feature"]) == set(fitted.feature_names)
    pdp = fitted.partial_dependence(prep, "driv_m_age")
    assert not pdp.empty and np.all(pdp["annual_frequency"] > 0.0)


def test_n1_n4_nn_checkpoints_bit_identical() -> None:
    """Verifie N1 (checkpoints) et N4 (ensemble parallele) pour le reseau de neurones."""
    raw = _synthetic_dataset(120, seed=17)
    prep = raw
    for tr in _std_transformers():
        prep = tr.fit(prep).transform_dataset(prep)

    feats = ("driv_m_age", "veh_age", "veh_power", "veh_fuel", "flg_missing_ycf")
    epochs = (2, 4, 6)
    base_nn_opts = dict(
        hidden_layers=(6,),
        activation="tanh",
        learning_rate=0.002,
        batch_size=32,
        l2_penalty=1e-4,
        n_networks=3,
        validation_fraction=None,
        random_state=42,
        min_category_exposure=5.0,
    )
    # N1 + N4 pour NN
    ckpt_nn = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC, feats, max_epochs=max(epochs), **base_nn_opts
    ).fit_epoch_checkpoints(prep, epochs)
    for ep in epochs:
        single_nn = PoissonNeuralNetworkFrequencyModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC, feats, max_epochs=ep, **base_nn_opts
        ).fit(prep)
        assert np.array_equal(ckpt_nn[ep].predict(prep), single_nn.predict(prep)), f"N1 NN ecart ep={ep}"


def test_m1_gam_lambda_selection() -> None:
    """Verifie M1 (GAM lambda selection)."""
    raw = _synthetic_dataset(120, seed=29)
    prep = raw
    for tr in _std_transformers():
        prep = tr.fit(prep).transform_dataset(prep)

    gam = PoissonGAMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        features=("driv_m_age", "veh_age", "cont_seniority", "veh_fuel", "flg_missing_ycf"),
        kept_category_levels={"veh_fuel": ("petrol",)},
    ).fit(prep)
    preds = gam.predict(prep)
    assert preds.shape == (prep.size(),) and np.all(preds > 0.0)
    assert len(gam.smooth_summary()) >= 2
