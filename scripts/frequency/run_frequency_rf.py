"""Forêt aléatoire de fréquence pour les périls matériel (MD) et corporel (BI).

Usage :
    python scripts/frequency/run_frequency_rf.py -i Data/sample_auto_ulb.csv -o outputs/frequence_rf [--perils md bi]

Pour chaque péril : grille (mtry, taille minimale des feuilles) jugée par l'erreur hors sac, confirmation
des cinq meilleurs couples en validation croisée 5 plis, forêt retenue au minimum de la déviance 5-CV,
comparaison appariée au GLM sélectionné, importance par permutation, trajectoire hors sac, dépendances
partielles et prédictions game.

Sorties par péril : rf_<péril>_grid_oob.csv, rf_<péril>_grid_cv.csv, rf_<péril>_importance.csv,
rf_<péril>_oob_path.csv, rf_<péril>_calibration_oof.csv, game_predictions_rf_<péril>.csv et figures
fig_rf_<péril>_*.png ; summary_rf.csv pour l'ensemble des périls.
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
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

# Grilles par péril : la sinistralité BI, quinze fois plus rare, appelle des feuilles plus grandes.
GRIDS: dict[str, dict[str, tuple[int, ...]]] = {
    "md": {"mtry": (2, 3, 4, 6, 9, 13, 18), "nodesize": (100, 250, 500, 1000, 2500, 5000)},
    "bi": {"mtry": (2, 3, 4, 6, 9, 13, 18), "nodesize": (500, 1000, 2500, 5000, 10000)},
}
N_CONFIRMED = 5
# compute_oob ne change pas les prédictions : il est ignoré dans la signature du cache (une entrée par réglage).
IGNORED = frozenset({"compute_oob"})


def _rf(mtry: int, nodesize: int, n_trees: int, seed: int, *, oob: bool) -> PoissonRandomForestFrequencyModel:
    """Forêt de fréquence sur les variables communes aux modèles d'apprentissage automatique."""
    return PoissonRandomForestFrequencyModel(PHASE, ML_FEATURES, n_estimators=n_trees, max_features=mtry, min_samples_leaf=nodesize,
                                             compute_oob=oob, random_state=seed, include_risk_year=True)


def oob_grid(data: PerilData, n_trees: int, seed: int) -> pd.DataFrame:
    """Erreur hors sac de chaque couple (mtry, nodesize) de la grille du péril."""
    rows = []
    for nodesize in GRIDS[data.peril]["nodesize"]:
        for mtry in GRIDS[data.peril]["mtry"]:
            start = time.time()
            be = _rf(mtry, nodesize, n_trees, seed, oob=True).fit(data.prepared)._backend
            rows.append({"mtry": mtry, "nodesize": nodesize, "dev_oob": be["oob_mean_deviance"], "temps_s": time.time() - start})
            print(f"[{data.tag}] mtry={mtry:2d}  nodesize={nodesize:5d}  déviance hors sac={rows[-1]['dev_oob']:.6f}  ({rows[-1]['temps_s']:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def plot_grid(data: PerilData, grid: pd.DataFrame, best: pd.Series, outdir: Path) -> None:
    """Déviance hors sac selon mtry, une courbe par taille minimale de feuille ; couple retenu entouré."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for ns, sub in grid.groupby("nodesize"):
        sub = sub.sort_values("mtry")
        ax.plot(sub["mtry"], sub["dev_oob"], marker="o", ms=4, lw=1.5, label=f"nodesize = {ns}")
    chosen = grid[(grid["mtry"] == best["mtry"]) & (grid["nodesize"] == best["nodesize"])]
    ax.scatter(chosen["mtry"], chosen["dev_oob"], s=140, facecolors="none", edgecolors="#222222", lw=2, zorder=5,
               label=f"retenue en 5-CV (mtry={int(best['mtry'])}, nodesize={int(best['nodesize'])})")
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
    rows, results = [], {}
    for _, cand in grid.nsmallest(N_CONFIRMED, "dev_oob").iterrows():
        mtry, nodesize = int(cand["mtry"]), int(cand["nodesize"])
        model = _rf(mtry, nodesize, args.trees, args.seed, oob=False)
        cv, oof, _ = cross_validate(model, data, cache_dir, cache_key("RF", peril), ignore_hyperparams=IGNORED)
        results[(mtry, nodesize)] = (cv, oof)
        rows.append({"mtry": mtry, "nodesize": nodesize, "dev_oob": float(cand["dev_oob"]), "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
                     **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}})
        print(f"[{data.tag}] 5-CV mtry={mtry:2d}  nodesize={nodesize:5d}  déviance={cv.mean_score:.6f}", flush=True)
    cv_grid = pd.DataFrame(rows)
    save_table(outdir, f"rf_{peril}_grid_cv", cv_grid, show=True)
    best = cv_grid.loc[cv_grid["dev_cv"].idxmin()]
    mtry, nodesize = int(best["mtry"]), int(best["nodesize"])
    cv, oof = results[(mtry, nodesize)]
    glm, glm_cv = glm_benchmark(data, outdir)
    rf = _rf(mtry, nodesize, args.trees, args.seed, oob=True).fit(data.prepared)
    row, calibration = assess(f"RF_{peril}", cv, oof, data, glm_cv)
    row |= {"mtry": mtry, "nodesize": nodesize, "n_trees": args.trees, "dev_oob": rf._backend["oob_mean_deviance"]}
    save_table(outdir, f"rf_{peril}_calibration_oof", calibration, show=True)
    importance = rf.permutation_importance(data.prepared, random_state=args.seed)
    save_table(outdir, f"rf_{peril}_importance", importance, show=True)
    path_df = rf.oob_deviance_path(data.prepared)
    save_table(outdir, f"rf_{peril}_oob_path", path_df)
    write_game_predictions(rf, data, outdir, "rf")
    plot_grid(data, grid, best, outdir)
    plot_importance(data, importance, outdir)
    plot_oob_path(data, path_df, outdir)
    plot_partial_dependence(rf, glm, data, outdir / f"fig_rf_{peril}_partial_dependence.png", "Forêt aléatoire")
    print(f"[{data.tag}] forêt retenue : mtry={mtry}, nodesize={nodesize} ; terminé en {time.time() - start:.0f} s.", flush=True)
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
