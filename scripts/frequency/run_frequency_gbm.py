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
from _common import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, PHASE, RF_FEATURES, _transformers  # noqa: E402
from run_frequency_rf import _plot_pdp  # noqa: E402

DEPTH_GRID: tuple[int, ...] = (1, 2, 4, 6, 8)
MIN_LEAF_GRID: tuple[int, ...] = (100, 500, 1000, 2500)
LEARNING_RATE = 0.01
SENSITIVITY_LR = 0.005
BAG_FRACTION = 0.5
MAX_TREES = 5000
PATIENCE = 400


def _gbm(
    depth: int,
    min_leaf: int,
    seed: int,
    *,
    learning_rate: float = LEARNING_RATE,
    max_trees: int | None = None,
    patience: int | None = None,
    backend: str = "sklearn",
) -> GBMFrequencyModel:
    """Construit un gradient boosting de fréquence."""
    scale = LEARNING_RATE / learning_rate
    n_est = MAX_TREES if max_trees is None else max_trees
    if max_trees is None and learning_rate < LEARNING_RATE:
        n_est = max(MAX_TREES, int(round(MAX_TREES * scale)))
    pat = PATIENCE if patience is None else patience
    if patience is None and learning_rate < LEARNING_RATE:
        pat = max(PATIENCE, int(round(PATIENCE * scale)))
    return GBMFrequencyModel(
        PHASE,
        RF_FEATURES,
        n_estimators=n_est,
        learning_rate=learning_rate,
        interaction_depth=depth,
        min_child_samples=min_leaf,
        subsample=BAG_FRACTION,
        validation_fraction=0.2,
        n_iter_no_change=pat,
        random_state=seed,
        include_risk_year=True,
        backend=backend,  # type: ignore[arg-type]
    )


def _cv_config(
    depth: int,
    min_leaf: int,
    seed: int,
    train: PolicyDataset,
    prepared_folds=None,
    *,
    backend: str = "sklearn",
) -> tuple[dict, object, object]:
    """Évalue un couple (ID, taille minimale des feuilles) en validation croisée et renvoie (ligne, oof, plis)."""
    start = time.time()
    cv, oof, fids = cross_validate_frequency_with_oof(
        _gbm(depth, min_leaf, seed, backend=backend),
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
    """Trace la déviance d'apprentissage et de validation sur le même axe vertical selon le nombre d'arbres."""
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(path_df["n_trees"], path_df["validation_mean_deviance"], color="#0072B2", lw=1.8, label="Validation interne (20 %)")
    ax.plot(path_df["n_trees"], path_df["fit_mean_deviance"], color="#D55E00", lw=1.4, ls="--", label="Apprentissage (80 %)")
    ax.axvline(best, color="#7F7F7F", lw=1.0, ls=":", label=f"Arrêt optimal (T = {best})")
    ax.set_xlabel("Nombre d'arbres T")
    ax.set_ylabel("Déviance moyenne de Poisson")
    ax.set_title("Trajectoire de déviance du gradient boosting", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_cv_grid(grid: pd.DataFrame, best_depth: int, best_min_leaf: int, path: str) -> None:
    """Trace la déviance 5-CV selon la profondeur d'interaction et la taille minimale de feuille."""
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
    markers = ("o", "s", "^", "D", "v")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    min_leaves = sorted(int(v) for v in grid["min_leaf"].unique())
    for idx, ml in enumerate(min_leaves):
        sub = grid[grid["min_leaf"] == ml].sort_values("interaction_depth")
        ax.plot(
            sub["interaction_depth"],
            sub["dev_cv"],
            marker=markers[idx % len(markers)],
            color=palette[idx % len(palette)],
            lw=1.7,
            ms=5.0,
            label=f"min_leaf = {ml}",
        )
    chosen = grid[(grid["interaction_depth"] == best_depth) & (grid["min_leaf"] == best_min_leaf)]
    if not chosen.empty:
        ax.scatter(
            [best_depth],
            [float(chosen["dev_cv"].iloc[0])],
            s=140,
            facecolors="none",
            edgecolors="#222222",
            lw=2.0,
            zorder=5,
            label=f"Retenu (ID={best_depth}, min_leaf={best_min_leaf})",
        )
    ax.set_xticks(sorted(int(v) for v in grid["interaction_depth"].unique()))
    ax.set_xlabel("Profondeur d'interaction (interaction_depth)")
    ax.set_ylabel("Déviance moyenne 5-CV")
    ax.set_title("Grille de validation croisée 5 plis du GBM", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, frameon=True, loc="upper right")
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gbm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2, help="nombre de couples évalués en parallèle")
    parser.add_argument("--backend", choices=("sklearn", "lightgbm"), default="sklearn", help="moteur d'entraînement du GBM")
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
        best_row, best_oof, best_fids = _cv_config(depth, min_leaf, args.seed, train, prepared_folds=prepared_folds, backend=args.backend)
        best = pd.Series(best_row)
        print(f"Couple relu dans la grille ; déviance 5-CV avant {old['dev_cv']:.6f}, refaite {best['dev_cv']:.6f}", flush=True)
    else:
        configs = [(d, m) for m in MIN_LEAF_GRID for d in DEPTH_GRID]
        results = Parallel(n_jobs=args.jobs)(delayed(_cv_config)(d, m, args.seed, train, prepared_folds=prepared_folds, backend=args.backend) for d, m in configs)
        rows = [r for r, _, _ in results]
        grid = pd.DataFrame(rows).sort_values(["min_leaf", "interaction_depth"])
        grid.to_csv(grid_path, sep=";", index=False, encoding="utf-8")
        best = grid.loc[grid["dev_cv"].idxmin()]
        depth, min_leaf = int(best["interaction_depth"]), int(best["min_leaf"])
        best_pos = next(i for i, (d, m) in enumerate(configs) if d == depth and m == min_leaf)
        _, best_oof, best_fids = results[best_pos]

    best_model = _gbm(depth, min_leaf, args.seed, backend=args.backend)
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
    glm_fit_start = time.time()
    glm = PoissonGLMFrequencyModel(PHASE, features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS, kept_category_levels=M_FINAL_KEPT_LEVELS, include_quadratic_age=True)
    glm_fit = glm.fit(prepared)
    glm_fit_time = time.time() - glm_fit_start
    glm_cv_start = time.time()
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
    glm_cv_time = time.time() - glm_cv_start

    sens_model = _gbm(depth, min_leaf, args.seed, learning_rate=SENSITIVITY_LR, backend=args.backend)
    sens_cv_start = time.time()
    sens_cv = cached_cross_validate(
        sens_model,
        train,
        cache_dir=cache_dir,
        model_key="GBM_lr0005",
        n_splits=5,
        transformers=_transformers(),
        random_state=42,
        prepared_folds=prepared_folds,
    )
    sens_cv_time = time.time() - sens_cv_start
    sens_fit_start = time.time()
    gbm_sens = sens_model.fit(prepared)
    sens_fit_time = time.time() - sens_fit_start
    be_sens = gbm_sens._backend
    print(
        f"Sensibilité taux={SENSITIVITY_LR} (ID={depth}, feuilles>={min_leaf}) : "
        f"déviance 5-CV={sens_cv.mean_score:.6f} (T_retenu={be_sens['best_iteration']})",
        flush=True,
    )

    be = gbm._backend
    table = pd.DataFrame([
        {
            "modele": "M_final (GLM)",
            "dev_cv": glm_cv.mean_score,
            "dev_cv_sd": glm_cv.std_score,
            "temps_fit_s": glm_fit_time,
            "temps_s": glm_fit_time + glm_cv_time,
            **{f"pli_{k + 1}": s for k, s in enumerate(glm_cv.fold_scores)},
        },
        {
            "modele": f"GBM (ID={depth}, feuilles>={min_leaf}, tau={LEARNING_RATE})",
            "dev_cv": best["dev_cv"],
            "dev_cv_sd": best["dev_cv_sd"],
            "temps_fit_s": fit_time,
            "temps_s": best["temps_cv_s"] + fit_time,
            **{f"pli_{k}": best[f"pli_{k}"] for k in range(1, 6)},
            "T_retenu": be["best_iteration"],
            "T_parcouru": be["n_iterations_run"],
            "balance_avant_correction": be["balance_factor"],
            "dev_train": be["train_mean_deviance"],
            "dev_validation_interne": be["validation_mean_deviance"],
        },
        {
            "modele": f"GBM sensibilité (ID={depth}, feuilles>={min_leaf}, tau={SENSITIVITY_LR})",
            "dev_cv": sens_cv.mean_score,
            "dev_cv_sd": sens_cv.std_score,
            "temps_fit_s": sens_fit_time,
            "temps_s": sens_fit_time + sens_cv_time,
            **{f"pli_{k + 1}": s for k, s in enumerate(sens_cv.fold_scores)},
            "T_retenu": be_sens["best_iteration"],
            "T_parcouru": be_sens["n_iterations_run"],
            "balance_avant_correction": be_sens["balance_factor"],
            "dev_train": be_sens["train_mean_deviance"],
            "dev_validation_interne": be_sens["validation_mean_deviance"],
        },
    ])
    print(table.round(6).to_string(index=False))
    table.to_csv(os.path.join(args.outdir, "comparaison_gbm.csv"), sep=";", index=False, encoding="utf-8")
    influence = gbm.relative_influence()
    print(influence.round(3).to_string(index=False))
    influence.to_csv(os.path.join(args.outdir, "influence_gbm.csv"), sep=";", index=False, encoding="utf-8")
    path_df = gbm.deviance_path()
    path_df.to_csv(os.path.join(args.outdir, "trajectoire_gbm.csv"), sep=";", index=False, encoding="utf-8")
    _plot_cv_grid(grid, depth, min_leaf, os.path.join(args.outdir, "fig_gbm_grille_cv.png"))
    _plot_path(path_df, be["best_iteration"], os.path.join(args.outdir, "fig_gbm_nombre_arbres.png"))
    _plot_influence(influence, os.path.join(args.outdir, "fig_gbm_influence.png"))
    _plot_pdp(gbm, glm_fit, prepared, os.path.join(args.outdir, "fig_gbm_dependance_partielle.png"), label="GBM (dépendance partielle)")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
