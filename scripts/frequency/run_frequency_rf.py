"""Forêt aléatoire de fréquence pour les périls matériel (MD) et corporel (BI).

Usage :
    python scripts/frequency/run_frequency_rf.py -i Data/sample_auto_ulb.csv -o outputs/frequence_rf [--perils md bi]

Pour chaque péril : grille (mtry, taille minimale des feuilles), mtry = 1 compris (Slide 76), jugée par
l'erreur hors sac ; confirmation des cinq meilleurs couples en validation croisée 5 plis, avec des
feuilles réduites à 80 % de leur taille dans les plis, qui n'ont que 80 % des polices (Slide 46) ; forêt
retenue par la règle d'une erreur-type appariée (Slides 43, 50) : le couple le plus parcimonieux
(feuilles les plus grandes, puis mtry le plus petit) dont la déviance 5-CV reste à moins d'une
erreur-type du minimum. Suivent la comparaison appariée au GLM sélectionné, l'importance par
permutation hors sac, la trajectoire hors sac, les dépendances partielles et les prédictions game.

Sorties par péril : rf_<péril>_grid_oob.csv, rf_<péril>_grid_cv.csv, rf_<péril>_importance.csv,
rf_<péril>_oob_path.csv, game_predictions_rf_<péril>.csv et figures fig_rf_<péril>_*.png ;
summary_rf.csv pour l'ensemble des périls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import paired_fold_comparison  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    GREY,
    GRID,
    ML_FEATURES,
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

# Grilles par péril : la sinistralité BI, quinze fois plus rare, appelle des feuilles plus grandes, plus
# d'exposition par feuille, une crédibilité plus forte des feuilles et des modalités, des modalités regroupées plus tôt.
GRIDS: dict[str, dict[str, tuple[int, ...]]] = {
    "md": {"mtry": (1, 2, 3, 4, 6, 9, 13, 18), "nodesize": (100, 250, 500, 1000, 2500, 5000)},
    "bi": {"mtry": (1, 2, 3, 4, 6, 9, 13, 18), "nodesize": (500, 1000, 2500, 5000, 10000)},
}
SETTINGS: dict[str, dict[str, float]] = {
    "md": {"min_leaf_exposure": 50.0, "leaf_prior_gamma": 1.0, "min_category_exposure": 1000.0, "cat_smooth": 50.0},
    "bi": {"min_leaf_exposure": 250.0, "leaf_prior_gamma": 2.0, "min_category_exposure": 2500.0, "cat_smooth": 100.0},
}
GEO_GRANULARITY = "province_region"
# Un pli 5-CV n'a que 80 % des polices : les tailles minimales de feuille y sont réduites d'autant (Slide 46).
CV_LEAF_SCALE = 0.8
N_CONFIRMED = 5
# compute_oob et n_jobs ne changent pas les prédictions : ils restent hors de la signature du cache.
IGNORED = frozenset({"compute_oob", "n_jobs"})


def _rf(peril: str, mtry: int, nodesize: int, n_trees: int, seed: int, *, oob: bool, leaf_scale: float = 1.0) -> PoissonRandomForestFrequencyModel:
    """Forêt de fréquence sur les variables communes aux modèles d'apprentissage automatique.

    ``leaf_scale`` réduit la taille et l'exposition minimales des feuilles (0,8 dans les plis de validation croisée).
    """
    st = SETTINGS[peril]
    return PoissonRandomForestFrequencyModel(
        PHASE, ML_FEATURES, n_estimators=n_trees, max_features=mtry, min_samples_leaf=max(1, int(round(leaf_scale * nodesize))),
        min_leaf_exposure=leaf_scale * st["min_leaf_exposure"], leaf_prior_gamma=st["leaf_prior_gamma"],
        geo_granularity=GEO_GRANULARITY, min_category_exposure=st["min_category_exposure"], cat_smooth=st["cat_smooth"],
        compute_oob=oob, random_state=seed, include_risk_year=True,
    )


def oob_grid(data: PerilData, n_trees: int, seed: int) -> pd.DataFrame:
    """Erreur hors sac de chaque couple (mtry, nodesize) de la grille du péril."""
    rows = []
    for nodesize in GRIDS[data.peril]["nodesize"]:
        for mtry in GRIDS[data.peril]["mtry"]:
            start = time.time()
            be = _rf(data.peril, mtry, nodesize, n_trees, seed, oob=True).fit(data.prepared)._backend
            rows.append({"mtry": mtry, "nodesize": nodesize, "dev_oob": be["oob_mean_deviance"], "temps_s": time.time() - start})
            print(f"[{data.tag}] mtry={mtry:2d}  nodesize={nodesize:5d}  déviance hors sac={rows[-1]['dev_oob']:.6f}  ({rows[-1]['temps_s']:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def select_1se(cv_grid: pd.DataFrame, data: PerilData) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Minimum 5-CV et couple le plus parcimonieux à moins d'une erreur-type appariée de ce minimum.

    La parcimonie s'ordonne ainsi : feuilles les plus grandes, puis mtry le plus petit (arbres plus
    aléatoires, moins corrélés), puis déviance 5-CV.
    """
    fold_cols = [f"pli_{k + 1}" for k in range(len(data.folds))]
    fold_sizes = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    totals = cv_grid[fold_cols].to_numpy(dtype=np.float64) * fold_sizes[None, :]
    min_pos = int(np.argmin(cv_grid["dev_cv"].to_numpy(dtype=np.float64)))
    comps = [paired_fold_comparison(totals[pos], totals[min_pos], min_tolerance=0.0, n_std_errors=1.0) for pos in range(len(cv_grid))]
    out = cv_grid.copy()
    out["delta_vs_min"] = [c.delta for c in comps]
    out["se_vs_min"] = [c.std_error for c in comps]
    out["within_1se"] = [bool(c.delta <= c.tolerance) for c in comps]
    eligible = out.index[out["within_1se"]]
    best_idx = min(eligible, key=lambda i: (-int(out.at[i, "nodesize"]), int(out.at[i, "mtry"]), float(out.at[i, "dev_cv"])))
    min_idx = out.index[min_pos]
    out["chosen_min_cv"] = out.index == min_idx
    out["chosen_1se"] = out.index == best_idx
    return out, out.loc[min_idx], out.loc[best_idx]


def plot_grid(data: PerilData, grid: pd.DataFrame, best: pd.Series, outdir: Path) -> None:
    """Déviance hors sac selon mtry, une courbe par taille minimale de feuille ; couple retenu entouré."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for ns, sub in grid.groupby("nodesize"):
        sub = sub.sort_values("mtry")
        ax.plot(sub["mtry"], sub["dev_oob"], marker="o", ms=4, lw=1.5, label=f"nodesize = {ns}")
    chosen = grid[(grid["mtry"] == best["mtry"]) & (grid["nodesize"] == best["nodesize"])]
    ax.scatter(chosen["mtry"], chosen["dev_oob"], s=140, facecolors="none", edgecolors="#222222", lw=2, zorder=5,
               label=f"retenue en 5-CV, règle 1-SE (mtry={int(best['mtry'])}, nodesize={int(best['nodesize'])})")
    ax.set_xticks(sorted(grid["mtry"].unique()))
    ax.set_xlabel("Variables tirées par nœud (mtry)")
    ax.set_ylabel("Déviance moyenne hors sac")
    ax.set_title(f"{data.tag} : grille hors sac de la forêt", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_rf_{data.peril}_grid.png", dpi=150)
    plt.close(fig)


def plot_importance(data: PerilData, table: pd.DataFrame, outdir: Path) -> None:
    """Hausse de la déviance hors sac quand chaque variable est permutée."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(t) + 1.4))
    ax.barh(t["feature"], t["importance"] * 1e4, color=BLUE)
    ax.axvline(0.0, color="#222222", lw=0.8)
    ax.set_xlabel("Hausse de la déviance moyenne hors sac (x 10^-4)")
    ax.set_title(f"{data.tag} : importance par permutation", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_rf_{data.peril}_importance.png", dpi=150)
    plt.close(fig)


def plot_oob_path(data: PerilData, path_df: pd.DataFrame, outdir: Path) -> None:
    """Erreur hors sac selon le nombre d'arbres."""
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(path_df["n_trees"], path_df["oob_mean_deviance"], color=BLUE, lw=1.6)
    ax.axhline(float(path_df["oob_mean_deviance"].iloc[-1]), color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("Nombre d'arbres")
    ax.set_ylabel("Déviance moyenne hors sac")
    ax.set_title(f"{data.tag} : trajectoire hors sac de la forêt retenue", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_rf_{data.peril}_oob_path.png", dpi=150)
    plt.close(fig)


def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> dict:
    """Calibration, validation croisée, diagnostics et prédictions game de la forêt d'un péril."""
    start, peril = time.time(), data.peril
    cache_dir = resolve_oof_cache_dir(outdir)
    grid = oob_grid(data, args.grid_trees, args.seed)
    save_table(outdir, f"rf_{peril}_grid_oob", grid)
    rows = []
    for _, cand in grid.nsmallest(N_CONFIRMED, "dev_oob").iterrows():
        mtry, nodesize = int(cand["mtry"]), int(cand["nodesize"])
        model = _rf(peril, mtry, nodesize, args.trees, args.seed, oob=False, leaf_scale=CV_LEAF_SCALE)
        cv, _, _ = cross_validate(model, data, cache_dir, cache_key("RF", peril), ignore_hyperparams=IGNORED)
        rows.append({"mtry": mtry, "nodesize": nodesize, "nodesize_cv": model.hyperparameters["min_samples_leaf"],
                     "dev_oob": float(cand["dev_oob"]), "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
                     **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}})
        print(f"[{data.tag}] 5-CV mtry={mtry:2d}  nodesize={nodesize:5d}  déviance={cv.mean_score:.6f}", flush=True)
    cv_grid, best_min, best = select_1se(pd.DataFrame(rows), data)
    save_table(outdir, f"rf_{peril}_grid_cv", cv_grid, show=True)
    mtry, nodesize = int(best["mtry"]), int(best["nodesize"])
    # Relu dans le cache : la forêt retenue a déjà été validée ci-dessus.
    cv_model = _rf(peril, mtry, nodesize, args.trees, args.seed, oob=False, leaf_scale=CV_LEAF_SCALE)
    cv, oof, _ = cross_validate(cv_model, data, cache_dir, cache_key("RF", peril), ignore_hyperparams=IGNORED)
    glm, glm_cv = glm_benchmark(data, outdir)
    rf = _rf(peril, mtry, nodesize, args.trees, args.seed, oob=True).fit(data.prepared)
    row = assess(f"RF_{peril}", cv, oof, data, glm_cv)
    row |= {"mtry": mtry, "nodesize": nodesize, "nodesize_cv": int(best["nodesize_cv"]), "cv_leaf_scale": CV_LEAF_SCALE,
            "n_trees": args.trees, **SETTINGS[peril], "geo_granularity": GEO_GRANULARITY,
            "mtry_min_cv": int(best_min["mtry"]), "nodesize_min_cv": int(best_min["nodesize"]), "dev_cv_min": float(best_min["dev_cv"]),
            "dev_oob": rf._backend["oob_mean_deviance"]}
    importance = rf.permutation_importance(data.prepared, random_state=args.seed)
    save_table(outdir, f"rf_{peril}_importance", importance, show=True)
    path_df = rf.oob_deviance_path(data.prepared)
    save_table(outdir, f"rf_{peril}_oob_path", path_df)
    write_game_predictions(rf, data, outdir, "rf")
    plot_grid(data, grid, best, outdir)
    plot_importance(data, importance, outdir)
    plot_oob_path(data, path_df, outdir)
    plot_partial_dependence(rf, glm, data, outdir / f"fig_rf_{peril}_partial_dependence.png", "Forêt aléatoire")
    print(f"[{data.tag}] forêt retenue (1-SE) : mtry={mtry}, nodesize={nodesize} "
          f"(minimum 5-CV : mtry={int(best_min['mtry'])}, nodesize={int(best_min['nodesize'])}) ; terminé en {time.time() - start:.0f} s.", flush=True)
    return row


def main() -> None:
    """Exécute la forêt pour les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_rf")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--trees", type=int, default=500, help="arbres de la forêt retenue et des validations croisées")
    parser.add_argument("--grid-trees", type=int, default=200, help="arbres du criblage hors sac")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_rf", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")


if __name__ == "__main__":
    main()
