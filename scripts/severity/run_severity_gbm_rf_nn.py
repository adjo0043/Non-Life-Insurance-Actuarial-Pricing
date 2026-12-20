"""Entraîne GBM, Random Forest et Neural Net sur la sévérité avec les mêmes 5 plis que GLM/GAM."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.severity import (
    GBMSeverityModel,
    NeuralNetSeverityModel,
    RandomForestSeverityModel,
)
from _common import (
    PERILS,
    PHASE,
    PerilSeverityData,
    assess_severity,
    cross_validate_severity,
    load_severity_perils,
    null_severity_oof,
    phase_severity_candidates,
    save_table,
    selected_severity_glm,
    write_game_severity_predictions,
)

MODEL_TAGS = {"GBM": "gbm", "RandomForest": "rf", "NeuralNet": "nn"}


def _build_models(data, root):
    glm = selected_severity_glm(data.peril, root)
    hp = dict(glm.hyperparameters)
    features = tuple(
        dict.fromkeys([*(f for fs in phase_severity_candidates().values() for f in fs), "admi_risk_year"])
    )
    peril = data.peril
    common = dict(
        geo_granularity=str(hp.get("geo_granularity", "region")),
        min_level_claims=float(hp.get("min_level_claims", 15.0 if peril == "md" else 10.0)),
        continuous_forms=dict(hp.get("continuous_forms", {})),
        winsorize_quantile=float(hp.get("winsorize_quantile") or 0.99),
        recalibrate_balance=bool(hp.get("recalibrate_balance", True)),
        include_risk_year=glm.include_risk_year,
        reference_prediction_year=glm.reference_prediction_year,
        base_model=glm.base_model,
        model_value_ratio=glm.model_value_ratio,
        min_severity_floor=glm.min_severity_floor,
    )
    return {
        "GBM": GBMSeverityModel(
            PHASE, features, n_estimators=300, learning_rate=0.05, max_depth=5,
            num_leaves=31, min_child_samples=100, early_stopping_rounds=20,
            distribution_family="gamma", random_state=42, **common,
        ),
        "RandomForest": RandomForestSeverityModel(
            PHASE, features, n_estimators=300, max_depth=None, min_samples_leaf=20,
            min_samples_split=2, max_features="sqrt",
            distribution_family="gamma", random_state=42, **common,
        ),
        "NeuralNet": NeuralNetSeverityModel(
            PHASE, features, hidden_sizes=(8,), dropout=0.1, learning_rate=1e-3,
            epochs=100, batch_size=256, patience=10, n_starts=3,
            distribution_family="gamma", random_state=42, **common,
        ),
    }


def _eval_one(name, model, data, ref_fold_totals, null_total_dev, outdir):
    t0 = time.time()
    print(f"  [{data.tag}] {name} : CV…", flush=True)
    cv, oof_clm, _fids, fold_totals = cross_validate_severity(model, data)
    row, cal = assess_severity(name, cv, oof_clm, fold_totals, data, ref_fold_totals, null_total_dev=null_total_dev)
    save_table(outdir, f"sev_{MODEL_TAGS[name]}_{data.peril}_calibration_oof", cal)

    fitted_full = model.fit(data.prepared)
    diag = fitted_full.diagnostics_summary()
    row["n_params"] = int(diag.get("n_params", 0))
    row["n_trees"] = int(diag.get("n_trees", 0)) if "n_trees" in diag else None
    row["total_leaves"] = int(diag.get("total_leaves", 0)) if "total_leaves" in diag else None
    row["n_weights"] = int(diag.get("n_weights", 0)) if "n_weights" in diag else None

    write_game_severity_predictions(fitted_full, data, outdir, MODEL_TAGS[name])
    print(f"  [{data.tag}] {name} : dev={cv.mean_score:.4f} ± {cv.std_score:.4f} | n_params={row['n_params']} | {time.time() - t0:.1f}s", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--outdir", required=True)
    parser.add_argument("--perils", nargs="+", default=list(PERILS), choices=list(PERILS))
    parser.add_argument("--models", nargs="+", default=["GBM", "RandomForest", "NeuralNet"],
                        choices=["GBM", "RandomForest", "NeuralNet"])
    args = parser.parse_args()

    root = Path(args.outdir).resolve()
    perils_data = load_severity_perils(args.input, args.perils)

    summary_rows = []
    for peril, data in perils_data.items():
        print(f"\n=== Péril {data.tag} ===", flush=True)
        outdir = root / "severite_gbm_rf_nn"
        outdir.mkdir(parents=True, exist_ok=True)

        glm = selected_severity_glm(peril, root)
        cv_glm, oof_glm, _f, ref_fold_totals = cross_validate_severity(glm, data)
        _null_oof, _null_fids, null_fold_totals = null_severity_oof(data)
        null_total_dev = float(null_fold_totals.sum())

        models = _build_models(data, root)
        for name in args.models:
            row = _eval_one(name, models[name], data, ref_fold_totals, null_total_dev, outdir)
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    out_summary = root / "severite_gbm_rf_nn" / "summary_sev_gbm_rf_nn.csv"
    summary.to_csv(out_summary, sep=";", index=False, encoding="utf-8")
    print(f"\nSynthèse : {out_summary}")
    cols = [c for c in ["peril", "modele", "dev_gamma_cv", "dev_gamma_sd", "ecart_vs_glm", "verdict_vs_glm", "n_params"] if c in summary.columns]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
