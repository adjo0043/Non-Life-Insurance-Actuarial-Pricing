"""Compare les 5 familles (GLM, GAM, forêt, GBM, réseau) avec et sans les années sans sinistre.

Usage :
    python scripts/frequency/run_frequency_ycf_check.py -i Data/sample_auto_ulb.csv -o outputs/frequence_ycf

Sortie : avec_sans_ycf.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import cached_cross_validate, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import cross_validate_model, prepare_cv_folds  # noqa: E402
from run_frequency_gbm import BAG_FRACTION, LEARNING_RATE, MAX_TREES, PATIENCE  # noqa: E402
from run_frequency_nn import COMMON, N_NETWORKS  # noqa: E402
from run_frequency_rf import (  # noqa: E402
    INTERACTIONS,
    M_FINAL_FEATURES,
    M_FINAL_KEPT_LEVELS,
    PHASE,
    RF_FEATURES,
    RF_FEATURES_WITH_YCF,
    _rf,
    _transformers,
)

M_FINAL_FEATURES_WITH_YCF: tuple[str, ...] = M_FINAL_FEATURES
M_FINAL_FEATURES_NO_YCF: tuple[str, ...] = tuple(f for f in M_FINAL_FEATURES if f != "veh_years_claim_free")


def _best_row(path: str, score: str, defaults: dict[str, object]) -> dict[str, object]:
    """Renvoie la ligne optimale d'une grille CSV si elle existe, sinon les réglages par défaut."""
    if not os.path.exists(path):
        return dict(defaults)
    grid = pd.read_csv(path, sep=";", encoding="utf-8")
    best = grid.loc[grid[score].idxmin()]
    return {k: best[k] for k in defaults}


def _models(glm_features: tuple[str, ...], tree_features: tuple[str, ...], outputs: str, seed: int) -> dict:
    """Les cinq familles avec leurs réglages retenus, sur les listes de variables données."""
    rf_top5 = os.path.join(outputs, "frequence_rf", "grille_rf_cv_top5.csv")
    if os.path.exists(rf_top5):
        rf = _best_row(rf_top5, "dev_cv", {"mtry": 3, "nodesize": 100})
    else:
        rf = _best_row(os.path.join(outputs, "frequence_rf", "grille_rf_oob.csv"), "dev_oob", {"mtry": 3, "nodesize": 100})
    gbm = _best_row(
        os.path.join(outputs, "frequence_gbm", "grille_gbm_cv.csv"),
        "dev_cv",
        {"interaction_depth": 4, "min_leaf": 500},
    )
    nn = _best_row(
        os.path.join(outputs, "frequence_nn", "grille_nn_cv.csv"),
        "dev_cv",
        {"architecture": "20-10", "l2": 1e-4, "epoques": 40},
    )
    epochs = int(nn["epoques"])
    stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
    glm_common = dict(
        features=glm_features,
        include_risk_year=True,
        interaction_terms=INTERACTIONS,
        kept_category_levels=M_FINAL_KEPT_LEVELS,
    )
    return {
        "GLM": PoissonGLMFrequencyModel(PHASE, include_quadratic_age=True, **glm_common),
        "GAM": PoissonGAMFrequencyModel(PHASE, **glm_common),
        "Forêt": _rf(min(int(rf["mtry"]), len(tree_features) + 1), int(rf["nodesize"]), 500, seed, features=tree_features, oob=False),
        "GBM": GBMFrequencyModel(
            PHASE,
            tree_features,
            n_estimators=MAX_TREES,
            learning_rate=LEARNING_RATE,
            interaction_depth=int(gbm["interaction_depth"]),
            min_child_samples=int(gbm["min_leaf"]),
            subsample=BAG_FRACTION,
            validation_fraction=0.2,
            n_iter_no_change=PATIENCE,
            random_state=seed,
            include_risk_year=True,
        ),
        "Réseau": PoissonNeuralNetworkFrequencyModel(
            PHASE,
            tree_features,
            hidden_layers=tuple(int(h) for h in str(nn["architecture"]).split("-")),
            l2_penalty=float(nn["l2"]),
            n_networks=N_NETWORKS,
            random_state=seed,
            include_risk_year=True,
            **stop,
            **COMMON,
        ),
    }


def main() -> None:
    """Évalue chaque famille avec et sans la variable veh_years_claim_free (en conservant flg_missing_ycf)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_ycf")
    parser.add_argument("--outputs", default="outputs", help="dossier des sorties des autres scripts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)
    cache_keys = {
        ("avec", "GLM"): ("M_final", frozenset()),
        ("avec", "GAM"): ("GAM_final", frozenset()),
        ("sans", "Forêt"): ("RF", frozenset({"compute_oob"})),
        ("sans", "GBM"): ("GBM", frozenset()),
        ("sans", "Réseau"): ("NN", frozenset()),
    }
    rows = []
    configs = (
        ("avec", M_FINAL_FEATURES_WITH_YCF, RF_FEATURES_WITH_YCF),
        ("sans", M_FINAL_FEATURES_NO_YCF, RF_FEATURES),
    )
    for label, glm_feats, tree_feats in configs:
        for name, model in _models(glm_feats, tree_feats, args.outputs, args.seed).items():
            start = time.time()
            if (label, name) in cache_keys:
                m_key, ig = cache_keys[(label, name)]
                cv = cached_cross_validate(
                    model,
                    train,
                    cache_dir=cache_dir,
                    model_key=m_key,
                    n_splits=5,
                    transformers=_transformers(),
                    random_state=42,
                    prepared_folds=prepared_folds,
                    ignore_hyperparams=ig,
                )
            else:
                cv = cross_validate_model(model, train, n_splits=5, transformers=_transformers(), prepared_folds=prepared_folds)
            rows.append({"modele": name, "annees_sans_sinistre": label, "dev_cv": cv.mean_score, **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}})
            print(f"{name:7s} {label} : déviance 5-CV = {cv.mean_score:.6f} ({time.time() - start:.0f} s)", flush=True)
    table = pd.DataFrame(rows)
    folds = [f"pli_{k}" for k in range(1, 6)]
    for name in table["modele"].unique():
        sub = table[table["modele"] == name].set_index("annees_sans_sinistre")
        gain = sub.loc["avec", folds].to_numpy(float) - sub.loc["sans", folds].to_numpy(float)
        print(f"{name:7s} gain du retrait par pli = {np.round(gain, 6).tolist()}  moyenne = {gain.mean():+.6f}", flush=True)
    table.to_csv(os.path.join(args.outdir, "avec_sans_ycf.csv"), sep=";", index=False, encoding="utf-8")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
