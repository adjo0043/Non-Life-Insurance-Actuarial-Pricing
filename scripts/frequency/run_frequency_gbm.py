"""Ajuste un modèle de gradient boosting de fréquence pour les périls matériel (MD) et corporel (BI).

Pour chaque péril, une grille sur la profondeur d'interaction, la taille minimale des feuilles
et la somme minimale des hessiennes est évaluée en validation croisée 5 plis sur toute la
trajectoire du nombre d'arbres, avec mise en cache par point. Le modèle retenu minimise la
déviance moyenne de validation croisée et produit les tables `gbm_<péril>_*.csv`, les figures
`fig_gbm_<péril>_*.png`, les prédictions `game_predictions_gbm_<péril>.csv` et `summary_gbm.csv`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import build_cv_signature, load_cached_oof_cv, resolve_oof_cache_dir, save_cached_oof_cv  # noqa: E402
from actuarial_pricing.modeling.validation import _poisson_deviance, build_cv_report, fixed_1se_tolerance, paired_fold_comparison  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    CV_SEED,
    GREY,
    GRID,
    ML_FEATURES,
    N_SPLITS,
    ORANGE,
    PERILS,
    PHASE,
    PerilData,
    _transformers,
    assess,
    cache_key,
    cross_validate,
    glm_benchmark,
    load_perils,
    plot_partial_dependence,
    save_table,
    write_game_predictions,
)

# BI étant beaucoup moins sinistré que MD, sa grille impose des arbres plus courts, des feuilles plus grandes et une régularisation plus forte.
GRIDS: dict[str, dict[str, Any]] = {
    "md": {"depth": (1, 2, 3, 4, 5), "min_leaf": (250, 500, 1000, 2500), "min_hessian": (5.0,),
           "reg_lambda": 10.0, "min_category_exposure": 1000.0, "colsample": 0.75,
           "trees": tuple(range(100, 3501, 100))},
    "bi": {"depth": (1, 2, 3), "min_leaf": (750, 1500, 3000), "min_hessian": (1.0, 2.5),
           "reg_lambda": 20.0, "min_category_exposure": 2500.0, "colsample": 1.0,
           "trees": tuple(range(100, 2501, 100))},
}
LEARNING_RATE = 0.01
BAG_FRACTION = 0.5
COLSAMPLE = 0.75
GEO_GRANULARITY = "province_region"
# Le nombre de fils d'exécution ne change pas le modèle : il reste hors de la clé du cache.
IGNORED_HYPERPARAMS = frozenset({"n_jobs"})

@dataclass(frozen=True)
class Setting:
    """Combinaison d'hyperparamètres de la grille hors nombre d'arbres."""

    depth: int
    min_leaf: int
    min_hessian: float

@dataclass(frozen=True)
class RunOptions:
    """Options d'exécution communes aux modèles évalués pour un péril."""

    peril: str
    seed: int
    backend: str
    threads: int
    monotone: tuple[tuple[str, int], ...]
    reg_lambda: float
    min_category_exposure: float
    trees: tuple[int, ...]
    colsample: float = COLSAMPLE

def _gbm(s: Setting, n_trees: int, opt: RunOptions) -> GBMFrequencyModel:
    """Construit un modèle GBM de fréquence pour un réglage et un nombre d'arbres donnés."""
    return GBMFrequencyModel(
        PHASE, ML_FEATURES, n_estimators=n_trees, learning_rate=LEARNING_RATE, interaction_depth=s.depth,
        min_child_samples=s.min_leaf, subsample=BAG_FRACTION, colsample_bytree=opt.colsample,
        min_sum_hessian_in_leaf=s.min_hessian, reg_lambda=opt.reg_lambda, validation_fraction=None,
        monotone_constraints=dict(opt.monotone) or None, geo_granularity=GEO_GRANULARITY,
        min_category_exposure=opt.min_category_exposure, random_state=opt.seed, n_jobs=opt.threads,
        include_risk_year=True, backend=opt.backend,  # type: ignore[arg-type]
    )

def _row(s: Setting, n_trees: int, report: Any) -> dict:
    """Formate une ligne de résultats de validation croisée pour un réglage et un nombre d'arbres."""
    fold_scores = tuple(report.fold_scores)
    return {"interaction_depth": s.depth, "min_leaf": s.min_leaf, "min_hessian": s.min_hessian, "n_trees": n_trees,
            "dev_cv": float(report.mean_score), "dev_cv_sd": float(report.std_score),
            **{f"pli_{k + 1}": v for k, v in enumerate(fold_scores)}}

def _evaluate_trajectory(
    s: Setting,
    data: PerilData,
    cache_dir: Path,
    opt: RunOptions,
    *,
    lgb_contexts: list[dict[str, Any]] | None = None,
) -> list[dict]:
    """Évalue en validation croisée 5 plis toute la trajectoire d'arbres d'un réglage."""
    start = time.time()
    trees = opt.trees
    key = cache_key("GBM", data.peril)
    sigs = {t: build_cv_signature(data.train, _gbm(s, t, opt), _transformers(), n_splits=N_SPLITS, random_state=CV_SEED,
                                  ignore_hyperparams=IGNORED_HYPERPARAMS) for t in trees}
    hits = {t: load_cached_oof_cv(cache_dir, key, sigs[t], expected_size=data.train.size(), require_oof=True) for t in trees}
    if any(h is None for h in hits.values()):
        oofs = {t: np.full(data.train.size(), np.nan) for t in trees}
        fids = np.full(data.train.size(), -1, dtype=np.int64)
        scores: dict[int, list[float]] = {t: [] for t in trees}
        for k, (tr_f, va_f, va_idx) in enumerate(data.folds):
            if lgb_contexts is not None:
                ctx = lgb_contexts[k]
                ckpts = _gbm(s, max(trees), opt)._fit_tree_checkpoints_with_lgb_context(tr_f, trees, ctx)
                preds = GBMFrequencyModel._predict_checkpoints_encoded(ckpts, ctx["x_va"], ctx["offset_va"])
            else:
                ckpts = _gbm(s, max(trees), opt).fit_tree_checkpoints(tr_f, trees)
                preds = GBMFrequencyModel.predict_checkpoints(ckpts, va_f)
            y_va = np.asarray(va_f.column_array("claim_number"), dtype=np.float64)
            fids[np.asarray(va_idx)] = k
            for t in trees:
                oofs[t][np.asarray(va_idx)] = preds[t]
                scores[t].append(float(_poisson_deviance(y_va, preds[t])))
        fold_weights = [len(va_idx) for _, _, va_idx in data.folds]
        for t in trees:
            report = build_cv_report(scores[t], fold_weights=fold_weights)
            save_cached_oof_cv(cache_dir, key, sigs[t], report, oofs[t], fids)
            hits[t] = (report, oofs[t], fids)
    rows = [_row(s, t, hits[t][0]) for t in trees]  # type: ignore[index]
    best = min(rows, key=lambda r: r["dev_cv"])
    print(f"[{data.tag}] ID={s.depth}  feuilles>={s.min_leaf:5d}  hessienne>={s.min_hessian:4.1f}  "
          f"meilleur T={best['n_trees']:4d}  déviance 5-CV={best['dev_cv']:.6f}  ({time.time() - start:.0f} s)", flush=True)
    return rows

def select_1se(grid: pd.DataFrame, data: PerilData) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Sélectionne le réglage le plus parcimonieux à moins d'une erreur-type appariée du minimum 5-CV.

    L'ordre de parcimonie privilégie la plus faible profondeur d'interaction, puis le moins d'arbres,
    puis des feuilles plus grandes et une somme minimale de hessiennes plus élevée.

    Args:
        grid: Tableau des résultats de validation croisée sur la grille.
        data: Données et découpage en plis du péril évalué.

    Returns:
        Tuple contenant la grille enrichie des écarts appariés, la ligne du minimum 5-CV et la
        ligne retenue selon la règle d'une erreur-type.
    """
    fold_cols = [f"pli_{k + 1}" for k in range(len(data.folds))]
    fold_sizes = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    totals = grid[fold_cols].to_numpy(dtype=np.float64) * fold_sizes[None, :]
    min_pos = int(np.argmin(grid["dev_cv"].to_numpy(dtype=np.float64)))
    comps = [paired_fold_comparison(totals[pos], totals[min_pos], min_tolerance=0.0, n_std_errors=1.0) for pos in range(len(grid))]
    deltas = np.array([c.delta for c in comps], dtype=np.float64)
    ses = np.array([c.std_error for c in comps], dtype=np.float64)
    tol = fixed_1se_tolerance(deltas, ses, n_std_errors=1.0)
    out = grid.copy()
    out["delta_vs_min"] = deltas
    out["se_vs_min"] = ses
    out["se_1se_ref"] = tol
    out["within_1se"] = [bool(d <= tol) for d in deltas]
    eligible = out.index[out["within_1se"]]
    best_idx = min(eligible, key=lambda i: (int(out.at[i, "interaction_depth"]), int(out.at[i, "n_trees"]),
                                            -int(out.at[i, "min_leaf"]), -float(out.at[i, "min_hessian"]), float(out.at[i, "dev_cv"])))
    min_idx = out.index[min_pos]
    out["chosen_min_cv"] = out.index == min_idx
    out["chosen_1se"] = out.index == best_idx
    return out, out.loc[min_idx], out.loc[best_idx]

def _setting(row: pd.Series) -> Setting:
    """Extrait un objet `Setting` depuis une ligne de grille."""
    return Setting(int(row["interaction_depth"]), int(row["min_leaf"]), float(row["min_hessian"]))

def _curve(grid: pd.DataFrame, s: Setting) -> pd.DataFrame:
    """Extrait la trajectoire de déviance 5-CV triée par nombre d'arbres pour un réglage."""
    m = (grid["interaction_depth"] == s.depth) & (grid["min_leaf"] == s.min_leaf) & np.isclose(grid["min_hessian"], s.min_hessian)
    return grid.loc[m].sort_values("n_trees")

def _style(ax: plt.Axes) -> None:
    """Applique la mise en forme graphique standard à un axe matplotlib."""
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)

def plot_grid(data: PerilData, grid: pd.DataFrame, best_min: pd.Series, best_1se: pd.Series, outdir: Path) -> None:
    """Trace la meilleure déviance 5-CV par profondeur d'interaction en marquant le minimum et le choix 1-ET.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        grid: Grille complète des déviances de validation croisée.
        best_min: Ligne correspondant au minimum 5-CV.
        best_1se: Ligne retenue selon la règle d'une erreur-type.
        outdir: Répertoire où enregistrer la figure PNG.
    """
    best_per = grid.loc[grid.groupby(["interaction_depth", "min_leaf", "min_hessian"])["dev_cv"].idxmin()]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for (ml, mh), sub in best_per.groupby(["min_leaf", "min_hessian"]):
        sub = sub.sort_values("interaction_depth")
        ax.plot(sub["interaction_depth"], sub["dev_cv"], marker="o", ms=4, lw=1.5, label=f"feuilles ≥ {ml}, sinistres attendus ≥ {mh:g}")
    ax.scatter([best_min["interaction_depth"]], [best_min["dev_cv"]], s=150, facecolors="none", edgecolors="#222222", lw=2, zorder=6,
               label=f"retenu, minimum 5-CV (ID={int(best_min['interaction_depth'])}, T={int(best_min['n_trees'])})")
    ax.scatter([best_1se["interaction_depth"]], [float(best_1se["dev_cv"])], marker="x", s=80, color="#555555", lw=1.8, zorder=5,
               label=f"règle 1-ET (ID={int(best_1se['interaction_depth'])}, T={int(best_1se['n_trees'])})")
    ax.set_xticks(sorted(grid["interaction_depth"].unique()))
    ax.set_xlabel("Profondeur d'interaction")
    ax.set_ylabel("Déviance moyenne 5-CV (meilleur T)")
    ax.set_title(f"{data.tag} : grille de validation croisée du GBM", loc="left", fontsize=11)
    _style(ax)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_gbm_{data.peril}_grid.png", dpi=150)
    plt.close(fig)

def plot_path(data: PerilData, path_df: pd.DataFrame, t_star: int, t_1se: int, outdir: Path) -> None:
    """Trace la trajectoire de déviance en validation croisée et en apprentissage selon le nombre d'arbres.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        path_df: Table des déviances par nombre d'arbres.
        t_star: Nombre d'arbres retenu au minimum de déviance 5-CV.
        t_1se: Nombre d'arbres correspondant à la règle d'une erreur-type.
        outdir: Répertoire où enregistrer la figure PNG.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.0))
    ax1.plot(path_df["n_trees"], path_df["dev_cv_retenu"], color=BLUE, lw=2.0, label="réglage retenu (minimum 5-CV)")
    if "dev_cv_1se" in path_df and not np.allclose(path_df["dev_cv_1se"], path_df["dev_cv_retenu"]):
        ax1.plot(path_df["n_trees"], path_df["dev_cv_1se"], color=GREY, lw=1.4, ls="--", label="réglage 1-ET")
    ax1.axvline(t_star, color=ORANGE, lw=1.4, label=f"retenu, minimum 5-CV (T = {t_star})")
    if t_1se != t_star:
        ax1.axvline(t_1se, color=GREY, lw=1.0, ls=":", label=f"règle 1-ET (T = {t_1se})")
    ax1.set_xlabel("Nombre d'arbres")
    ax1.set_ylabel("Déviance moyenne hors pli (5-CV)")
    ax1.set_title("(a) Validation croisée", loc="left", fontsize=10)
    _style(ax1)
    ax1.legend(fontsize=8, frameon=False)
    ax2.plot(path_df["n_trees"], path_df["train_mean_deviance"], color=BLUE, lw=2.0)
    ax2.axvline(t_star, color=ORANGE, lw=1.4)
    ax2.set_xlabel("Nombre d'arbres")
    ax2.set_ylabel("Déviance moyenne d'apprentissage")
    ax2.set_title("(b) Apprentissage sur tout train (réglage retenu)", loc="left", fontsize=10)
    _style(ax2)
    fig.suptitle(f"{data.tag} : trajectoire de déviance du GBM", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_gbm_{data.peril}_path.png", dpi=150)
    plt.close(fig)

def plot_influence(data: PerilData, table: pd.DataFrame, outdir: Path) -> None:
    """Trace l'influence relative des variables explicatives du GBM.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        table: Table d'influence relative contenant les colonnes `feature` et `relative_influence`.
        outdir: Répertoire où enregistrer la figure PNG.
    """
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
    """Exécute le réglage, la validation croisée, les diagnostics et les prédictions du GBM pour un péril.

    Args:
        data: Données d'apprentissage, de jeu et plis de validation du péril.
        args: Arguments de ligne de commande.
        outdir: Répertoire de sortie des tables, figures et prédictions.

    Returns:
        Dictionnaire de synthèse des métriques et hyperparamètres retenus pour le péril.
    """
    start, peril = time.time(), data.peril
    cache_dir = resolve_oof_cache_dir(outdir)
    g = GRIDS[peril]
    opt = RunOptions(peril, args.seed, args.backend, args.threads, tuple(sorted(args.monotone.items())),
                     float(g["reg_lambda"]), float(g["min_category_exposure"]), tuple(g["trees"]),
                     float(g.get("colsample", COLSAMPLE)))
    settings = [Setting(d, m, h) for h in g["min_hessian"] for m in g["min_leaf"] for d in g["depth"]]
    lgb_contexts: list[dict[str, Any]] | None = None
    if args.backend == "lightgbm":
        key = cache_key("GBM", peril)
        needs_fit = any(
            load_cached_oof_cv(
                cache_dir,
                key,
                build_cv_signature(data.train, _gbm(s, t, opt), _transformers(), n_splits=N_SPLITS, random_state=CV_SEED, ignore_hyperparams=IGNORED_HYPERPARAMS),
                expected_size=data.train.size(),
                require_oof=True,
            )
            is None
            for s in settings
            for t in opt.trees
        )
        if needs_fit:
            template = _gbm(settings[0], max(opt.trees), opt)
            lgb_contexts = [template._prepare_lgb_fold_context(tr_f, va_f) for tr_f, va_f, _ in data.folds]
    if args.backend == "lightgbm":
        results = Parallel(n_jobs=args.jobs, prefer="threads")(
            delayed(_evaluate_trajectory)(s, data, cache_dir, opt, lgb_contexts=lgb_contexts) for s in settings
        )
    else:
        results = Parallel(n_jobs=args.jobs)(delayed(_evaluate_trajectory)(s, data, cache_dir, opt) for s in settings)
    grid = pd.DataFrame([r for rows in results for r in rows]).sort_values(["interaction_depth", "min_leaf", "min_hessian", "n_trees"]).reset_index(drop=True)
    grid, best_min, best_1se = select_1se(grid, data)
    save_table(outdir, f"gbm_{peril}_grid_cv", grid)
    print(f"\n### gbm_{peril}_grid_cv (meilleur T de chaque réglage)\n"
          + grid.loc[grid.groupby(["interaction_depth", "min_leaf", "min_hessian"])["dev_cv"].idxmin()]
          .to_string(index=False, float_format=lambda v: f"{v:.5g}"), flush=True)

    chosen, t_star = _setting(best_min), int(best_min["n_trees"])
    model = _gbm(chosen, t_star, opt)
    cv, oof, _ = cross_validate(model, data, cache_dir, cache_key("GBM", peril), ignore_hyperparams=IGNORED_HYPERPARAMS)
    glm, glm_cv = glm_benchmark(data, outdir)
    trajectory = _gbm(chosen, max(g["trees"]), opt).fit_tree_checkpoints(data.prepared, sorted({t_star, *g["trees"]}))
    gbm = trajectory[t_star]

    row = assess(f"GBM_{peril}", cv, oof, data, glm_cv)

    path_df = pd.DataFrame({"n_trees": list(g["trees"])})
    path_df["dev_cv_retenu"] = _curve(grid, chosen)["dev_cv"].to_numpy()
    path_df["dev_cv_minimum"] = path_df["dev_cv_retenu"]
    path_df["dev_cv_1se"] = _curve(grid, _setting(best_1se))["dev_cv"].to_numpy()
    path_df["train_mean_deviance"] = [float(trajectory[t]._backend["train_mean_deviance"]) for t in g["trees"]]
    save_table(outdir, f"gbm_{peril}_path", path_df)

    influence = gbm.relative_influence()
    save_table(outdir, f"gbm_{peril}_influence", influence, show=True)

    write_game_predictions(gbm, data, outdir, "gbm")
    plot_grid(data, grid, best_min, best_1se, outdir)
    plot_path(data, path_df, t_star, int(best_1se["n_trees"]), outdir)
    plot_influence(data, influence, outdir)
    plot_partial_dependence(gbm, glm, data, outdir / f"fig_gbm_{peril}_partial_dependence.png", "GBM")

    row |= {
        "backend": args.backend,
        "interaction_depth": chosen.depth,
        "min_leaf": chosen.min_leaf,
        "min_sum_hessian_in_leaf": chosen.min_hessian,
        "n_trees": t_star,
        "learning_rate": LEARNING_RATE,
        "subsample": BAG_FRACTION,
        "colsample_bytree": opt.colsample,
        "reg_lambda": g["reg_lambda"],
        "min_category_exposure": g["min_category_exposure"],
        "geo_granularity": GEO_GRANULARITY,
        "monotone_constraints": json.dumps(dict(opt.monotone), sort_keys=True),
        "selection": "min-CV",
        "min_cv_interaction_depth": int(best_min["interaction_depth"]),
        "min_cv_min_leaf": int(best_min["min_leaf"]),
        "min_cv_min_hessian": float(best_min["min_hessian"]),
        "min_cv_n_trees": int(best_min["n_trees"]),
        "min_cv_dev_cv": float(best_min["dev_cv"]),
        "se1_interaction_depth": int(best_1se["interaction_depth"]),
        "se1_min_leaf": int(best_1se["min_leaf"]),
        "se1_min_hessian": float(best_1se["min_hessian"]),
        "se1_n_trees": int(best_1se["n_trees"]),
        "se1_dev_cv": float(best_1se["dev_cv"]),
        "train_mean_deviance": float(gbm._backend["train_mean_deviance"]),
    }
    print(f"[{data.tag}] GBM retenu (minimum 5-CV) : ID={chosen.depth}, feuilles>={chosen.min_leaf}, sinistres attendus>={chosen.min_hessian:g}, "
          f"T={t_star} ; règle 1-ET : ID={int(best_1se['interaction_depth'])}, T={int(best_1se['n_trees'])} ; "
          f"terminé en {time.time() - start:.0f} s.", flush=True)
    return row

def _default_backend() -> str:
    """Retourne `lightgbm` s'il est disponible, sinon `sklearn`."""
    return "lightgbm" if importlib.util.find_spec("lightgbm") is not None else "sklearn"

def _parse_monotone(items: list[str]) -> dict[str, int]:
    """Analyse les contraintes de monotonie au format `variable=signe` (-1, 0 ou 1)."""
    out: dict[str, int] = {}
    for item in items:
        name, _, sign = item.partition("=")
        if name not in ML_FEATURES or sign.strip() not in ("-1", "0", "1", "+1"):
            raise argparse.ArgumentTypeError(f"contrainte de monotonie invalide : {item!r} (attendu variable=-1|0|1)")
        out[name] = int(sign)
    return out

def main(argv: list[str] | None = None, *, peril_data: dict[str, PerilData] | None = None) -> None:
    """Lance l'ajustement du GBM de fréquence pour les périls demandés en ligne de commande."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gbm")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="réglages évalués en parallèle")
    parser.add_argument("--threads", type=int, default=None, help="fils d'exécution par modèle lightgbm (défaut : cœurs / jobs)")
    parser.add_argument("--backend", choices=("sklearn", "lightgbm"), default=_default_backend(), help="moteur d'entraînement")
    parser.add_argument("--monotone", nargs="*", default=[], metavar="VAR=SIGNE", help="contraintes de monotonie, par ex. cont_seniority=-1")
    args = parser.parse_args(argv)
    args.monotone = _parse_monotone(args.monotone)
    if args.threads is None:
        args.threads = max(1, (os.cpu_count() or 1) // max(1, args.jobs))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {p: peril_data[p] for p in args.perils} if peril_data is not None else load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_gbm", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
