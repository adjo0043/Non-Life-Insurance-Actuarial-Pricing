"""Ajuste une forêt aléatoire de fréquence pour les périls matériel (MD) et corporel (BI).

Pour chaque péril, une grille sur `mtry` et la taille minimale des feuilles est criblée par
déviance hors sac (encodage en sac par arbre), puis les cinq meilleurs couples et le meilleur
`mtry` de chaque taille de feuille plus parcimonieuse sont confirmés en validation croisée 5 plis
avec mise à l'échelle des feuilles à 80 %. Le modèle retenu minimise la déviance moyenne de
validation croisée et produit `rf_<péril>_*.csv`, les figures `fig_rf_<péril>_*.png`,
`game_predictions_rf_<péril>.csv` et `summary_rf.csv`.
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
from actuarial_pricing.modeling.validation import fixed_1se_tolerance, paired_fold_comparison  # noqa: E402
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

# BI étant beaucoup moins sinistré que MD, sa grille impose des feuilles plus grandes, plus d'exposition par feuille et un lissage plus fort.
GRIDS: dict[str, dict[str, tuple[int, ...]]] = {
    "md": {"mtry": (1, 2, 3, 4, 6, 9, 13, 18, 20), "nodesize": (50, 100, 250, 500, 1000, 2500, 5000)},
    "bi": {"mtry": (1, 2, 3, 4, 6, 9, 13, 18, 20), "nodesize": (500, 1000, 2500, 5000, 10000, 20000)},
}
SETTINGS: dict[str, dict[str, float]] = {
    "md": {"min_leaf_exposure": 20.0, "leaf_prior_gamma": 1.0, "min_category_exposure": 1000.0, "cat_smooth": 50.0},
    "bi": {"min_leaf_exposure": 250.0, "leaf_prior_gamma": 2.0, "min_category_exposure": 2500.0, "cat_smooth": 100.0},
}
GEO_GRANULARITY = "province_region"
# Un pli 5-CV ne contenant que 80 % des polices, les tailles minimales de feuille sont réduites dans la même proportion.
CV_LEAF_SCALE = 0.8
N_CONFIRMED = 5
# compute_oob et n_jobs ne changent pas les prédictions : ils restent hors de la signature du cache.
IGNORED = frozenset({"compute_oob", "n_jobs"})

def _rf(peril: str, mtry: int, nodesize: int, n_trees: int, seed: int, *, oob: bool, leaf_scale: float = 1.0) -> PoissonRandomForestFrequencyModel:
    """Construit une forêt aléatoire de fréquence avec mise à l'échelle éventuelle des seuils de volume."""
    st = SETTINGS[peril]
    return PoissonRandomForestFrequencyModel(
        PHASE, ML_FEATURES, n_estimators=n_trees, max_features=mtry, min_samples_leaf=max(1, int(round(leaf_scale * nodesize))),
        min_leaf_exposure=leaf_scale * st["min_leaf_exposure"], leaf_prior_gamma=st["leaf_prior_gamma"],
        geo_granularity=GEO_GRANULARITY, min_category_exposure=leaf_scale * st["min_category_exposure"], cat_smooth=st["cat_smooth"],
        compute_oob=oob, random_state=seed, include_risk_year=True,
    )

def oob_grid(data: PerilData, n_trees: int, seed: int) -> pd.DataFrame:
    """Évalue la déviance hors sac de chaque couple (`mtry`, `nodesize`) de la grille du péril.

    Args:
        data: Données préparées du péril.
        n_trees: Nombre d'arbres utilisés pour le criblage hors sac.
        seed: Graine aléatoire pour la reproductibilité.

    Returns:
        DataFrame recensant la déviance hors sac et le temps de calcul par réglage.
    """
    pairs = [
        (mtry, nodesize)
        for nodesize in GRIDS[data.peril]["nodesize"]
        for mtry in GRIDS[data.peril]["mtry"]
    ]
    template = _rf(data.peril, pairs[0][0], pairs[0][1], n_trees, seed, oob=True)
    results = template.evaluate_oob_grid(data.prepared, pairs)
    rows = []
    for (mtry, nodesize), (dev_oob, temps_s) in zip(pairs, results):
        rows.append({"mtry": mtry, "nodesize": nodesize, "dev_oob": dev_oob, "temps_s": temps_s})
        print(f"[{data.tag}] mtry={mtry:2d}  nodesize={nodesize:5d}  déviance hors sac={dev_oob:.6f}  ({temps_s:.0f} s)", flush=True)
    return pd.DataFrame(rows)

def select_cv_candidates(grid: pd.DataFrame, top_k: int = N_CONFIRMED) -> pd.DataFrame:
    """Sélectionne les candidats à confirmer en 5-CV : top `top_k` hors sac et meilleurs réglages plus parcimonieux.

    Args:
        grid: Grille des déviances hors sac contenant les colonnes `mtry`, `nodesize` et `dev_oob`.
        top_k: Nombre minimal de meilleurs couples hors sac retenus globalement.

    Returns:
        Sous-ensemble dédupliqué et trié par déviance hors sac croissante.
    """
    min_ns = int(grid.loc[grid["dev_oob"].idxmin(), "nodesize"])
    parts = [grid.nsmallest(top_k, "dev_oob")]
    for ns in sorted(int(v) for v in grid["nodesize"].unique()):
        if ns > min_ns:
            sub = grid[grid["nodesize"] == ns]
            parts.append(sub.nsmallest(1, "dev_oob"))
    combined = pd.concat(parts, ignore_index=True)
    return combined.drop_duplicates(subset=["mtry", "nodesize"], keep="first").sort_values("dev_oob").reset_index(drop=True)

def select_1se(cv_grid: pd.DataFrame, data: PerilData) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Sélectionne le couple le plus parcimonieux à moins d'une erreur-type appariée du minimum 5-CV.

    L'ordre de parcimonie privilégie les feuilles les plus grandes, puis le plus petit `mtry`, puis la
    plus faible déviance 5-CV.

    Args:
        cv_grid: Tableau des résultats de validation croisée des candidats confirmés.
        data: Données et découpage en plis du péril évalué.

    Returns:
        Tuple contenant la grille enrichie des écarts appariés, la ligne du minimum 5-CV et la
        ligne retenue selon la règle d'une erreur-type.
    """
    fold_cols = [f"pli_{k + 1}" for k in range(len(data.folds))]
    fold_sizes = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    totals = cv_grid[fold_cols].to_numpy(dtype=np.float64) * fold_sizes[None, :]
    min_pos = int(np.argmin(cv_grid["dev_cv"].to_numpy(dtype=np.float64)))
    comps = [paired_fold_comparison(totals[pos], totals[min_pos], min_tolerance=0.0, n_std_errors=1.0) for pos in range(len(cv_grid))]
    deltas = np.array([c.delta for c in comps], dtype=np.float64)
    ses = np.array([c.std_error for c in comps], dtype=np.float64)
    tol = fixed_1se_tolerance(deltas, ses, n_std_errors=1.0)
    out = cv_grid.copy()
    out["delta_vs_min"] = deltas
    out["se_vs_min"] = ses
    out["se_1se_ref"] = tol
    out["within_1se"] = [bool(d <= tol) for d in deltas]
    eligible = out.index[out["within_1se"]]
    best_idx = min(eligible, key=lambda i: (-int(out.at[i, "nodesize"]), int(out.at[i, "mtry"]), float(out.at[i, "dev_cv"])))
    min_idx = out.index[min_pos]
    out["chosen_min_cv"] = out.index == min_idx
    out["chosen_1se"] = out.index == best_idx
    return out, out.loc[min_idx], out.loc[best_idx]

def plot_grid(data: PerilData, grid: pd.DataFrame, best: pd.Series, outdir: Path) -> None:
    """Trace la déviance hors sac selon `mtry` par taille minimale de feuille en marquant le couple retenu.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        grid: Grille des déviances hors sac.
        best: Ligne du couple retenu en validation croisée.
        outdir: Répertoire où enregistrer la figure PNG.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for ns, sub in grid.groupby("nodesize"):
        sub = sub.sort_values("mtry")
        ax.plot(sub["mtry"], sub["dev_oob"], marker="o", ms=4, lw=1.5, label=f"nodesize = {ns}")
    chosen = grid[(grid["mtry"] == best["mtry"]) & (grid["nodesize"] == best["nodesize"])]
    ax.scatter(chosen["mtry"], chosen["dev_oob"], s=140, facecolors="none", edgecolors="#222222", lw=2, zorder=5,
               label=f"retenue en 5-CV, minimum 5-CV (mtry={int(best['mtry'])}, nodesize={int(best['nodesize'])})")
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
    """Trace l'importance des variables par permutation hors sac.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        table: Table d'importance contenant les colonnes `feature` et `importance`.
        outdir: Répertoire où enregistrer la figure PNG.
    """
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
    """Trace l'évolution de la déviance hors sac selon le nombre d'arbres de la forêt retenue.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        path_df: Table contenant `n_trees` et `oob_mean_deviance`.
        outdir: Répertoire où enregistrer la figure PNG.
    """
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
    """Exécute le criblage hors sac, la validation croisée, les diagnostics et les prédictions de la forêt.

    Args:
        data: Données d'apprentissage, de jeu et plis de validation du péril.
        args: Arguments de ligne de commande.
        outdir: Répertoire de sortie des tables, figures et prédictions.

    Returns:
        Dictionnaire de synthèse des métriques et hyperparamètres retenus pour le péril.
    """
    start, peril = time.time(), data.peril
    cache_dir = resolve_oof_cache_dir(outdir)
    grid = oob_grid(data, args.grid_trees, args.seed)
    save_table(outdir, f"rf_{peril}_grid_oob", grid)
    candidates = select_cv_candidates(grid, N_CONFIRMED)
    print(f"[{data.tag}] confirmation 5-CV ({args.trees} arbres) sur {len(candidates)} candidats retenus ...", flush=True)
    rows = []
    for _, cand in candidates.iterrows():
        t_cv = time.time()
        mtry, nodesize = int(cand["mtry"]), int(cand["nodesize"])
        model = _rf(peril, mtry, nodesize, args.trees, args.seed, oob=False, leaf_scale=CV_LEAF_SCALE)
        cv, _, _ = cross_validate(model, data, cache_dir, cache_key("RF", peril), ignore_hyperparams=IGNORED)
        rows.append({"mtry": mtry, "nodesize": nodesize, "nodesize_cv": model.hyperparameters["min_samples_leaf"],
                     "dev_oob": float(cand["dev_oob"]), "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
                     **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}})
        print(f"[{data.tag}] 5-CV mtry={mtry:2d}  nodesize={nodesize:5d}  déviance={cv.mean_score:.6f}  ({time.time() - t_cv:.0f} s)", flush=True)
    cv_grid, best_min, best_1se = select_1se(pd.DataFrame(rows), data)
    save_table(outdir, f"rf_{peril}_grid_cv", cv_grid, show=True)
    mtry, nodesize = int(best_min["mtry"]), int(best_min["nodesize"])
    # Relu dans le cache : la forêt retenue a déjà été validée ci-dessus.
    cv_model = _rf(peril, mtry, nodesize, args.trees, args.seed, oob=False, leaf_scale=CV_LEAF_SCALE)
    cv, oof, _ = cross_validate(cv_model, data, cache_dir, cache_key("RF", peril), ignore_hyperparams=IGNORED)
    glm, glm_cv = glm_benchmark(data, outdir)
    rf = _rf(peril, mtry, nodesize, args.trees, args.seed, oob=True).fit(data.prepared)
    row = assess(f"RF_{peril}", cv, oof, data, glm_cv)
    row |= {"mtry": mtry, "nodesize": nodesize, "nodesize_cv": int(best_min["nodesize_cv"]), "cv_leaf_scale": CV_LEAF_SCALE,
            "n_trees": args.trees, **SETTINGS[peril], "geo_granularity": GEO_GRANULARITY, "selection": "min-CV",
            "mtry_min_cv": int(best_min["mtry"]), "nodesize_min_cv": int(best_min["nodesize"]), "dev_cv_min": float(best_min["dev_cv"]),
            "mtry_1se": int(best_1se["mtry"]), "nodesize_1se": int(best_1se["nodesize"]), "dev_cv_1se": float(best_1se["dev_cv"]),
            "train_mean_deviance": float(rf._backend["train_mean_deviance"]), "dev_oob": float(rf._backend["oob_mean_deviance"])}
    importance = rf.permutation_importance(data.prepared, random_state=args.seed)
    save_table(outdir, f"rf_{peril}_importance", importance, show=True)
    path_df = rf.oob_deviance_path(data.prepared)
    save_table(outdir, f"rf_{peril}_oob_path", path_df)
    write_game_predictions(rf, data, outdir, "rf")
    plot_grid(data, grid, best_min, outdir)
    plot_importance(data, importance, outdir)
    plot_oob_path(data, path_df, outdir)
    plot_partial_dependence(rf, glm, data, outdir / f"fig_rf_{peril}_partial_dependence.png", "Forêt aléatoire")
    print(f"[{data.tag}] forêt retenue (minimum 5-CV) : mtry={mtry}, nodesize={nodesize} "
          f"(règle 1-ET : mtry={int(best_1se['mtry'])}, nodesize={int(best_1se['nodesize'])}) ; terminé en {time.time() - start:.0f} s.", flush=True)
    return row

def main(argv: list[str] | None = None, *, peril_data: dict[str, PerilData] | None = None) -> None:
    """Lance l'ajustement de la forêt aléatoire pour les périls demandés en ligne de commande."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_rf")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--trees", type=int, default=500, help="arbres de la forêt retenue et des validations croisées")
    parser.add_argument("--grid-trees", type=int, default=200, help="arbres du criblage hors sac")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {p: peril_data[p] for p in args.perils} if peril_data is not None else load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_rf", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
