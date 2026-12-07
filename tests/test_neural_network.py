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
        assert diag["aic"] < diag["bic"]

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
    ckpts = base.fit_epoch_checkpoints(sub, (2, 4))
    direct = base.fit(sub)
    assert np.allclose(ckpts[4].predict(sub), direct.predict(sub))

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
    assert int(enriched["chosen_1se"].sum()) == 1
    assert not bool(enriched.loc[2, "within_1se"])
