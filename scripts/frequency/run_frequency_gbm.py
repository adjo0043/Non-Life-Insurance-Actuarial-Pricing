"""Gradient boosting de fréquence pour les périls matériel (MD) et corporel (BI).

Usage :
    python scripts/frequency/run_frequency_gbm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gbm [--perils md bi] [--jobs 2]

Pour chaque péril : grille (profondeur d'interaction, taille minimale des feuilles) jugée en validation
croisée 5 plis, à taux d'apprentissage fixe et nombre d'arbres arrêté sur une validation interne ;
modèle retenu au minimum de la déviance 5-CV, comparaison appariée au GLM sélectionné, influence
relative, trajectoire de déviance, dépendances partielles et prédictions game. Chaque réglage de la
grille est mis en cache : une exécution interrompue reprend où elle s'est arrêtée.

Sorties par péril : gbm_<péril>_grid_cv.csv, gbm_<péril>_influence.csv, gbm_<péril>_path.csv,
gbm_<péril>_calibration_oof.csv, game_predictions_gbm_<péril>.csv et figures fig_gbm_<péril>_*.png ;
summary_gbm.csv pour l'ensemble des périls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    GREY,
    GRID,
    ML_FEATURES,
    ORANGE,
    PERILS,
    PHASE,
    PerilData,
    assess,
    cache_key,
    cross_validate,
    glm_benchmark,
    load_perils,
    plot_partial_dependence,
    save_table,
    write_game_predictions,
)

# Grilles par péril : la sinistralité BI, quinze fois plus rare, appelle des arbres plus courts et des feuilles plus grandes.
GRIDS: dict[str, dict[str, tuple[int, ...]]] = {
    "md": {"depth": (1, 2, 4, 6, 8), "min_leaf": (100, 500, 1000, 2500)},
    "bi": {"depth": (1, 2, 3, 4), "min_leaf": (1000, 2500, 5000, 10000)},
}
LEARNING_RATE = 0.01
BAG_FRACTION = 0.5
MAX_TREES = 5000
PATIENCE = 400


def _gbm(depth: int, min_leaf: int, seed: int, backend: str) -> GBMFrequencyModel:
    """Gradient boosting de fréquence sur les variables communes aux modèles d'apprentissage automatique."""
    return GBMFrequencyModel(PHASE, ML_FEATURES, n_estimators=MAX_TREES, learning_rate=LEARNING_RATE, interaction_depth=depth,
                             min_child_samples=min_leaf, subsample=BAG_FRACTION, validation_fraction=0.2, n_iter_no_change=PATIENCE,
                             random_state=seed, include_risk_year=True, backend=backend)  # type: ignore[arg-type]


def _evaluate(depth: int, min_leaf: int, data: PerilData, cache_dir: Path, seed: int, backend: str) -> dict:
    """Déviance 5-CV d'un réglage (relue dans le cache si elle y est)."""
    start = time.time()
    cv, _, _ = cross_validate(_gbm(depth, min_leaf, seed, backend), data, cache_dir, cache_key("GBM", data.peril))
    print(f"[{data.tag}] ID={depth}  feuilles>={min_leaf:5d}  déviance 5-CV={cv.mean_score:.6f}  ({time.time() - start:.0f} s)", flush=True)
    return {"interaction_depth": depth, "min_leaf": min_leaf, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
            **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}}


def plot_grid(data: PerilData, grid: pd.DataFrame, best: pd.Series, outdir: Path) -> None:
    """Déviance 5-CV selon la profondeur, une courbe par taille minimale de feuille ; réglage retenu entouré."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for ml, sub in grid.groupby("min_leaf"):
        sub = sub.sort_values("interaction_depth")
        ax.plot(sub["interaction_depth"], sub["dev_cv"], marker="o", ms=4, lw=1.5, label=f"min_leaf = {ml}")
    chosen = grid[(grid["interaction_depth"] == best["interaction_depth"]) & (grid["min_leaf"] == best["min_leaf"])]
    ax.scatter(chosen["interaction_depth"], chosen["dev_cv"], s=140, facecolors="none", edgecolors="#222222", lw=2, zorder=5,
               label=f"retenu (ID={int(best['interaction_depth'])}, min_leaf={int(best['min_leaf'])})")
    ax.set_xticks(sorted(grid["interaction_depth"].unique()))
    ax.set_xlabel("Profondeur d'interaction")
    ax.set_ylabel("Déviance moyenne 5-CV")
    ax.set_title(f"{data.tag} : grille de validation croisée du GBM", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_gbm_{data.peril}_grid.png", dpi=150)
    plt.close(fig)


def plot_path(data: PerilData, path_df: pd.DataFrame, best_iteration: int, outdir: Path) -> None:
    """Déviance d'apprentissage et de validation interne selon le nombre d'arbres."""
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(path_df["n_trees"], path_df["validation_mean_deviance"], color=BLUE, lw=1.8, label="Validation interne (20 %)")
    ax.plot(path_df["n_trees"], path_df["fit_mean_deviance"], color=ORANGE, lw=1.4, ls="--", label="Apprentissage (80 %)")
    ax.axvline(best_iteration, color=GREY, lw=1.0, ls=":", label=f"arrêt (T = {best_iteration})")
    ax.set_xlabel("Nombre d'arbres")
    ax.set_ylabel("Déviance moyenne de Poisson")
    ax.set_title(f"{data.tag} : trajectoire de déviance du GBM retenu", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_gbm_{data.peril}_path.png", dpi=150)
    plt.close(fig)


def plot_influence(data: PerilData, table: pd.DataFrame, outdir: Path) -> None:
    """Influence relative des variables."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(t) + 1.4))
    ax.barh(t["feature"], t["relative_influence"], color=BLUE)
    ax.set_xlabel("Influence relative (%)")
    ax.set_title(f"{data.tag} : influence relative", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_gbm_{data.peril}_influence.png", dpi=150)
    plt.close(fig)


def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> dict:
    """Calibration, validation croisée, diagnostics et prédictions game du GBM d'un péril."""
    start, peril = time.time(), data.peril
    cache_dir = resolve_oof_cache_dir(outdir)
    configs = [(d, m) for m in GRIDS[peril]["min_leaf"] for d in GRIDS[peril]["depth"]]
    rows = Parallel(n_jobs=args.jobs)(delayed(_evaluate)(d, m, data, cache_dir, args.seed, args.backend) for d, m in configs)
    grid = pd.DataFrame(rows)
    save_table(outdir, f"gbm_{peril}_grid_cv", grid, show=True)
    best = grid.loc[grid["dev_cv"].idxmin()]
    depth, min_leaf = int(best["interaction_depth"]), int(best["min_leaf"])
    model = _gbm(depth, min_leaf, args.seed, args.backend)
    cv, oof, _ = cross_validate(model, data, cache_dir, cache_key("GBM", peril))
    glm, glm_cv = glm_benchmark(data, outdir)
    gbm = model.fit(data.prepared)
    be = gbm._backend
    row, calibration = assess(f"GBM_{peril}", cv, oof, data, glm_cv)
    row |= {"interaction_depth": depth, "min_leaf": min_leaf, "learning_rate": LEARNING_RATE, "n_trees": be["best_iteration"]}
    save_table(outdir, f"gbm_{peril}_calibration_oof", calibration, show=True)
    influence = gbm.relative_influence()
    save_table(outdir, f"gbm_{peril}_influence", influence, show=True)
    path_df = gbm.deviance_path()
    save_table(outdir, f"gbm_{peril}_path", path_df)
    write_game_predictions(gbm, data, outdir, "gbm")
    plot_grid(data, grid, best, outdir)
    plot_path(data, path_df, int(be["best_iteration"]), outdir)
    plot_influence(data, influence, outdir)
    plot_partial_dependence(gbm, glm, data, outdir / f"fig_gbm_{peril}_partial_dependence.png", "GBM")
    print(f"[{data.tag}] GBM retenu : ID={depth}, feuilles>={min_leaf}, T={be['best_iteration']} ; terminé en {time.time() - start:.0f} s.", flush=True)
    return row


def main() -> None:
    """Exécute le GBM pour les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gbm")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2, help="réglages évalués en parallèle")
    parser.add_argument("--backend", choices=("sklearn", "lightgbm"), default="sklearn", help="moteur d'entraînement")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_gbm", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")


if __name__ == "__main__":
    main()
