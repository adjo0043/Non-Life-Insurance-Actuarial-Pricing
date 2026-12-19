"""Tests du réseau de neurones de Poisson : normalisations, équilibre global et sélection à une erreur-type."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel
from _common import ML_FEATURES
from run_frequency_nn import _count_weights, _select_1se

def test_nn_scalings_and_binary_indicators(prepared_md):
    """Vérifie les trois modes de normalisation des variables continues tout en laissant les indicatrices dans {0, 1}."""
    ds_md = prepared_md[0].for_peril("md")
    idx = np.sort(np.random.default_rng(0).choice(ds_md.size(), size=5000, replace=False))
    sub = ds_md.subset_by_indices(idx)

    for mode in ("standard", "symmetric", "minmax"):
        nn = PoissonNeuralNetworkFrequencyModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            ML_FEATURES,
            hidden_layers=(4,),
            numeric_scaling=mode,
            max_epochs=3,
            validation_fraction=None,
            n_networks=2,
            min_category_exposure=500.0,
            random_state=42,
        ).fit(sub)

        y, _, _, schema, x = nn._prepare_fit_arrays(sub)
        preds = nn.predict(sub)
        assert preds.sum() == pytest.approx(float(y.sum()), rel=1e-9)

        names = list(schema["input_names"])
        flag_idx = names.index("flg_missing_ycf")
        age_idx = names.index("driv_m_age")
        assert set(np.unique(x[:, flag_idx]).tolist()).issubset({0.0, 1.0})
        if mode == "standard":
            assert abs(float(x[:, age_idx].mean())) < 1e-9
            assert float(x[:, age_idx].std()) == pytest.approx(1.0, rel=1e-3)
        elif mode == "symmetric":
            assert float(x[:, age_idx].min()) == pytest.approx(-1.0)
            assert float(x[:, age_idx].max()) == pytest.approx(1.0)
        else:
            assert float(x[:, age_idx].min()) == pytest.approx(0.0)
            assert float(x[:, age_idx].max()) == pytest.approx(1.0)

        diag = nn.diagnostics_summary()
        assert diag["n_weights"] == _count_weights(len(names), (4,))
        assert diag["n_total_params"] == 2 * diag["n_weights"]
        assert diag["aic"] < diag["bic"]
        # L'âge du conducteur secondaire absent est codé à 0.0 après normalisation.
        ya_idx = names.index("driv_y_age")
        absent_ya = ~np.isfinite(np.asarray(sub.column_array("driv_y_age"), dtype=np.float64))
        assert absent_ya.any() and np.all(x[absent_ya, ya_idx] == 0.0)

    with pytest.raises(ValueError):
        PoissonNeuralNetworkFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, numeric_scaling="unknown")

def test_nn_epoch_checkpoints_and_1se_selection(prepared_md):
    """Vérifie la reproductibilité de `fit_epoch_checkpoints` et le choix parcimonieux de `_select_1se`."""
    ds_md = prepared_md[0].for_peril("md")
    idx = np.sort(np.random.default_rng(1).choice(ds_md.size(), size=4000, replace=False))
    sub = ds_md.subset_by_indices(idx)
    base = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(4,),
        validation_fraction=None,
        max_epochs=4,
        n_networks=2,
        random_state=7,
    )
    ckpts = base.fit_epoch_checkpoints(sub, (0, 2, 4))
    assert ckpts[0].hyperparameters["max_epochs"] == 0 and ckpts[2].hyperparameters["max_epochs"] == 2
    direct = base.fit(sub)
    assert np.allclose(ckpts[4].predict(sub), direct.predict(sub))

    # Avec validation interne, le modèle s'ajuste sans erreur et produit des prédictions positives.
    nn_hold = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(4,),
        validation_fraction=0.2,
        max_epochs=6,
        patience=3,
        n_networks=2,
        random_state=7,
    ).fit(sub)
    assert np.all(np.isfinite(nn_hold.predict(sub))) and np.all(nn_hold.predict(sub) > 0.0)

    fake_folds = tuple((None, SimpleNamespace(size=lambda: 1000), None) for _ in range(5))
    fake_data = SimpleNamespace(folds=fake_folds)
    grid = pd.DataFrame(
        [
            {"layers": "20", "l2": 0.0, "epochs": 30, "dev_cv": 0.17800, "pli_1": 0.1780, "pli_2": 0.1780, "pli_3": 0.1780, "pli_4": 0.1780, "pli_5": 0.1780},
            {"layers": "5", "l2": 1e-4, "epochs": 0, "dev_cv": 0.17810, "pli_1": 0.1783, "pli_2": 0.1778, "pli_3": 0.1782, "pli_4": 0.1784, "pli_5": 0.1778},
            {"layers": "5", "l2": 0.0, "epochs": 15, "dev_cv": 0.18200, "pli_1": 0.1820, "pli_2": 0.1820, "pli_3": 0.1820, "pli_4": 0.1820, "pli_5": 0.1820},
        ]
    )
    enriched, chosen = _select_1se(grid, fake_data, n_in=50)
    assert chosen["layers"] == "5" and float(chosen["l2"]) == pytest.approx(1e-4)
    assert int(enriched["chosen_1se"].sum()) == 1 and int(enriched["chosen_min_cv"].sum()) == 1
    assert not bool(enriched.loc[2, "within_1se"])


def test_nn_geo_granularity_and_pdp(prepared_md):
    """Vérifie l'agrégation géographique en entrée du réseau et la dépendance partielle avec modèle de base."""
    from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel

    ds_md = prepared_md[0].for_peril("md")
    idx = np.sort(np.random.default_rng(2).choice(ds_md.size(), size=4000, replace=False))
    sub = ds_md.subset_by_indices(idx)

    nn_reg = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(3,),
        geo_granularity="region",
        max_epochs=2,
        validation_fraction=None,
        min_category_exposure=25.0,
        random_state=11,
    ).fit(sub)
    nn_raw = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(3,),
        geo_granularity="raw",
        max_epochs=2,
        validation_fraction=None,
        min_category_exposure=25.0,
        random_state=11,
    ).fit(sub)

    assert nn_reg.geo_granularity == "region" and nn_reg.hyperparameters["geo_granularity"] == "region"
    assert "geo_region" in nn_reg._backend["columns"] and "geo_postcode_2digits" not in nn_reg._backend["columns"]
    assert nn_reg.diagnostics_summary()["n_weights"] < nn_raw.diagnostics_summary()["n_weights"]

    pdp = nn_reg.partial_dependence(sub, "geo_region", max_rows=1000)
    assert set(pdp["value"]) == {"Bruxelles", "Flandre", "Wallonie"}
    assert np.all(np.isfinite(pdp["annual_frequency"])) and np.all(pdp["annual_frequency"] > 0.0)

    base_glm = PoissonGLMFrequencyModel(
        GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("geo_postcode_2digits", "region")))
    ).fit(sub)
    nn_off = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(3,),
        geo_granularity="region",
        max_epochs=2,
        validation_fraction=None,
        base_model=base_glm,
        random_state=11,
    ).fit(sub)
    pdp_off = nn_off.partial_dependence(sub, "geo_region", max_rows=1000)
    assert np.all(np.isfinite(pdp_off["annual_frequency"])) and float(pdp_off["annual_frequency"].mean()) < 0.25

    with pytest.raises(ValueError):
        PoissonNeuralNetworkFrequencyModel(ModelingPhase.PHASE_3_GEOGRAPHIC, ML_FEATURES, geo_granularity="commune")  # type: ignore[arg-type]


def test_nn_predict_checkpoints_matches_individual_predict(prepared_md):
    """Vérifie que `predict_checkpoints` reproduit exactement les prédictions individuelles par époque."""
    ds_md = prepared_md[0].for_peril("md")
    idx = np.sort(np.random.default_rng(0).choice(ds_md.size(), size=5000, replace=False))
    train = ds_md.subset_by_indices(idx[:3500])
    valid = ds_md.subset_by_indices(idx[3500:])
    model = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(4,),
        max_epochs=6,
        validation_fraction=None,
        min_category_exposure=25.0,
        random_state=19,
    )
    ckpts = model.fit_epoch_checkpoints(train, [2, 4, 6])
    batched = PoissonNeuralNetworkFrequencyModel.predict_checkpoints(ckpts, valid)
    assert set(batched.keys()) == {2, 4, 6}
    for ep, m in ckpts.items():
        ref = m.predict(valid)
        assert np.allclose(batched[ep], ref, rtol=1e-12, atol=1e-14)


def test_nn_p0_p1_regressions(prepared_md):
    """Tests de non-régression P0/P1 pour le réseau de neurones (PDP float, refit 100%, garde vide)."""
    from actuarial_pricing.domain.exceptions import EmptyDatasetError

    ds_md = prepared_md[0].for_peril("md")
    idx = np.sort(np.random.default_rng(5).choice(ds_md.size(), size=3000, replace=False))
    sub = ds_md.subset_by_indices(idx)
    y = np.asarray(sub.column_array("claim_number"), dtype=np.float64)

    # validation_fraction=0.2 réajuste sur 100% avec équilibre global exact
    nn = PoissonNeuralNetworkFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        ML_FEATURES,
        hidden_layers=(4,),
        max_epochs=6,
        validation_fraction=0.2,
        patience=3,
        n_networks=2,
        min_category_exposure=200.0,
        random_state=13,
    ).fit(sub)
    assert nn.predict(sub).sum() == pytest.approx(float(y.sum()), rel=1e-6)

    # PDP avec grille flottante [0.0, 1.0] coïncide avec ["0", "1"]
    pdp_f = nn.partial_dependence(sub, "driv_y_add_flg", grid=[0.0, 1.0], max_rows=500)["annual_frequency"].to_numpy()
    pdp_s = nn.partial_dependence(sub, "driv_y_add_flg", grid=["0", "1"], max_rows=500)["annual_frequency"].to_numpy()
    np.testing.assert_allclose(pdp_f, pdp_s, rtol=1e-12, atol=1e-12)

    # predict_checkpoints sur dataset vide lève EmptyDatasetError
    empty = sub.subset_by_indices([])
    with pytest.raises(EmptyDatasetError):
        PoissonNeuralNetworkFrequencyModel.predict_checkpoints({6: nn}, empty)
