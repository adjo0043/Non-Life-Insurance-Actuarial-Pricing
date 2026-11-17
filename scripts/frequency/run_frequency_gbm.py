"""Calibre le gradient boosting de fréquence en validation croisée, le compare au GLM M_final et trace ses effets.

Usage :
    python scripts/frequency/run_frequency_gbm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gbm [--jobs 2]

Sorties : grille en validation croisée, tableau comparatif, influence relative, courbe de déviance et figures.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import (  # noqa: E402
    build_cv_signature,
    cached_cross_validate,
    resolve_oof_cache_dir,
    save_cached_oof_cv,
)
from actuarial_pricing.modeling.validation import (  # noqa: E402
    build_cv_report,
    cross_validate_frequency_with_oof,
    prepare_cv_folds,
)
from run_frequency_rf import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, PHASE, RF_FEATURES, _plot_pdp, _transformers  # noqa: E402

DEPTH_GRID: tuple[int, ...] = (1, 2, 4, 6, 8)
MIN_LEAF_GRID: tuple[int, ...] = (100, 500, 1000, 2500)
LEARNING_RATE = 0.01
BAG_FRACTION = 0.5
MAX_TREES = 5000
PATIENCE = 400


def _gbm(depth: int, min_leaf: int, seed: int) -> GBMFrequencyModel:
    """Construit un gradient boosting de fréquence."""
    return GBMFrequencyModel(PHASE, RF_FEATURES, n_estimators=MAX_TREES, learning_rate=LEARNING_RATE, interaction_depth=depth, min_child_samples=min_leaf, subsample=BAG_FRACTION, validation_fraction=0.2, n_iter_no_change=PATIENCE, random_state=seed, include_risk_year=True)


def _cv_config(depth: int, min_leaf: int, seed: int, train: PolicyDataset, prepared_folds=None) -> tuple[dict, object, object]:
    """Évalue un couple (ID, taille minimale des feuilles) en validation croisée et renvoie (ligne, oof, plis)."""
    start = time.time()
    cv, oof, fids = cross_validate_frequency_with_oof(
        _gbm(depth, min_leaf, seed),
        train,
        n_splits=5,
        transformers=_transformers(),
        random_state=42,
        prepared_folds=prepared_folds,
    )
    row = {"interaction_depth": depth, "min_leaf": min_leaf, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score, "temps_cv_s": time.time() - start, **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}}
    print(f"ID={depth}  feuilles>={min_leaf:5d}  déviance 5-CV={cv.mean_score:.6f}  ({row['temps_cv_s']:.0f} s)", flush=True)
    return row, oof, fids


def _plot_path(path_df: pd.DataFrame, best: int, path: str) -> None:
    """Trace la déviance sur la part ajustée et sur la part tenue à l'écart selon le nombre d'arbres."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(path_df["n_trees"], path_df["validation_mean_deviance"], color="#0072B2", lw=1.6, label="Part tenue à l'écart (20 %)")
    ax2 = ax.twinx()
    ax2.plot(path_df["n_trees"], path_df["fit_mean_deviance"], color="#D55E00", lw=1.2, ls="--", label="Part ajustée (80 %)")
    ax.axvline(best, color="#7F7F7F", lw=0.8, ls=":")
    ax.set_xlabel("Nombre d'arbres T")
    ax.set_ylabel("Déviance moyenne, part tenue à l'écart")
    ax2.set_ylabel("Déviance moyenne, part ajustée")
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles, [h.get_label() for h in handles], fontsize=8, frameon=False, loc="upper right")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_influence(table: pd.DataFrame, path: str) -> None:
    """Trace l'influence relative des variables."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.barh(t["feature"], t["relative_influence"], color="#0072B2")
    ax.set_xlabel("Influence relative (%)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Choisit ID et la taille minimale des feuilles en validation croisée, puis ajuste et interprète le modèle retenu."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gbm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2, help="nombre de couples évalués en parallèle")
    parser.add_argument("--reuse-grid", action="store_true", help="relit la grille existante et refait seulement la validation croisée du couple retenu")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)
    grid_path = os.path.join(args.outdir, "grille_gbm_cv.csv")
    if args.reuse_grid and os.path.exists(grid_path):
        grid = pd.read_csv(grid_path, sep=";", encoding="utf-8")
        old = grid.loc[grid["dev_cv"].idxmin()]
        depth, min_leaf = int(old["interaction_depth"]), int(old["min_leaf"])
        best_row, best_oof, best_fids = _cv_config(depth, min_leaf, args.seed, train, prepared_folds=prepared_folds)
        best = pd.Series(best_row)
        print(f"Couple relu dans la grille ; déviance 5-CV avant {old['dev_cv']:.6f}, refaite {best['dev_cv']:.6f}", flush=True)
    else:
        configs = [(d, m) for m in MIN_LEAF_GRID for d in DEPTH_GRID]
        results = Parallel(n_jobs=args.jobs)(delayed(_cv_config)(d, m, args.seed, train, prepared_folds=prepared_folds) for d, m in configs)
        rows = [r for r, _, _ in results]
        grid = pd.DataFrame(rows).sort_values(["min_leaf", "interaction_depth"])
        grid.to_csv(grid_path, sep=";", index=False, encoding="utf-8")
        best = grid.loc[grid["dev_cv"].idxmin()]
        depth, min_leaf = int(best["interaction_depth"]), int(best["min_leaf"])
        best_pos = next(i for i, (d, m) in enumerate(configs) if d == depth and m == min_leaf)
        _, best_oof, best_fids = results[best_pos]

    best_model = _gbm(depth, min_leaf, args.seed)
    best_scores = tuple(float(best[f"pli_{k}"]) for k in range(1, 6))
    save_cached_oof_cv(
        cache_dir,
        "GBM",
        build_cv_signature(train, best_model, _transformers(), n_splits=5, random_state=42),
        build_cv_report(best_scores),
        best_oof,
        best_fids,
    )
    print(f"GBM retenu : ID={depth}, feuilles>={min_leaf}, déviance 5-CV={best['dev_cv']:.6f}", flush=True)
    prepared = train
    for tr in _transformers():
        prepared = tr.fit(prepared).transform_dataset(prepared)
    start = time.time()
    gbm = best_model.fit(prepared)
    fit_time = time.time() - start
    glm_start = time.time()
    glm = PoissonGLMFrequencyModel(PHASE, features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS, kept_category_levels=M_FINAL_KEPT_LEVELS, include_quadratic_age=True)
    glm_fit = glm.fit(prepared)
    glm_cv = cached_cross_validate(
        glm,
        train,
        cache_dir=cache_dir,
        model_key="M_final",
        n_splits=5,
        transformers=_transformers(),
        random_state=42,
        prepared_folds=prepared_folds,
    )
    be = gbm._backend
    table = pd.DataFrame([
        {"modele": "M_final (GLM)", "dev_cv": glm_cv.mean_score, "dev_cv_sd": glm_cv.std_score, "temps_s": time.time() - glm_start, **{f"pli_{k + 1}": s for k, s in enumerate(glm_cv.fold_scores)}},
        {"modele": f"GBM (ID={depth}, feuilles>={min_leaf}, tau={LEARNING_RATE})", "dev_cv": best["dev_cv"], "dev_cv_sd": best["dev_cv_sd"], "temps_s": best["temps_cv_s"] + fit_time, **{f"pli_{k}": best[f"pli_{k}"] for k in range(1, 6)},
         "T_retenu": be["best_iteration"], "T_parcouru": be["n_iterations_run"], "balance_avant_correction": be["balance_factor"], "dev_train": be["train_mean_deviance"], "dev_validation_interne": be["validation_mean_deviance"]},
    ])
    print(table.round(6).to_string(index=False))
    table.to_csv(os.path.join(args.outdir, "comparaison_gbm.csv"), sep=";", index=False, encoding="utf-8")
    influence = gbm.relative_influence()
    print(influence.round(3).to_string(index=False))
    influence.to_csv(os.path.join(args.outdir, "influence_gbm.csv"), sep=";", index=False, encoding="utf-8")
    path_df = gbm.deviance_path()
    path_df.to_csv(os.path.join(args.outdir, "trajectoire_gbm.csv"), sep=";", index=False, encoding="utf-8")
    _plot_path(path_df, be["best_iteration"], os.path.join(args.outdir, "fig_gbm_nombre_arbres.png"))
    _plot_influence(influence, os.path.join(args.outdir, "fig_gbm_influence.png"))
    _plot_pdp(gbm, glm_fit, prepared, os.path.join(args.outdir, "fig_gbm_dependance_partielle.png"), label="GBM (dépendance partielle)")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
