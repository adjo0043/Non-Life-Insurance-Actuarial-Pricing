"""Ajuste un GLM boosté de fréquence pour les périls matériel (MD) et corporel (BI).

Pour chaque péril, le GLM retenu sert d'offset réestimé dans chaque pli de validation croisée,
puis un gradient boosting de Poisson corrige ses résidus. La sélection retient le réglage
minimisant la déviance moyenne de validation croisée (en incluant le GLM seul à 0 arbre) et
produit `summary_boosted_glm.csv` ainsi que `game_predictions_boosted_glm_<péril>.csv`.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.boosted_glm import BoostedGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import build_cv_signature, load_cached_oof_cv, resolve_oof_cache_dir, save_cached_oof_cv  # noqa: E402
from actuarial_pricing.modeling.validation import _poisson_deviance, build_cv_report, fixed_1se_tolerance, paired_fold_comparison  # noqa: E402
from _common import (  # noqa: E402
    CV_SEED,
    ML_FEATURES,
    N_SPLITS,
    PERILS,
    PerilData,
    _transformers,
    assess,
    cache_key,
    cross_validate,
    glm_benchmark,
    load_perils,
    outputs_root,
    save_table,
    selected_glm,
    write_game_predictions,
)

# BI étant beaucoup moins sinistré que MD, sa grille impose des feuilles plus grandes, une pénalité plus forte et moins d'arbres.
GRIDS: dict[str, dict[str, Any]] = {
    "md": {"depth": (1, 2, 3), "min_leaf": 1000, "min_hessian": 5.0, "reg_lambda": 10.0, "min_category_exposure": 1000.0,
           "colsample": 0.75, "trees": (0, *range(50, 2001, 50))},
    "bi": {"depth": (1, 2, 3), "min_leaf": 1500, "min_hessian": 1.5, "reg_lambda": 20.0, "min_category_exposure": 2500.0,
           "colsample": 1.0, "trees": (0, *range(50, 1501, 50))},
}
LEARNING_RATE = 0.01
BAG_FRACTION = 0.5
COLSAMPLE = 0.75
GEO_GRANULARITY = "province_region"
MODEL_KEY = "BoostedGLM"
# Le nombre de fils d'exécution ne change pas le modèle : il reste hors de la clé du cache.
IGNORED_HYPERPARAMS = frozenset({"n_jobs"})

@dataclass(frozen=True)
class RunOptions:
    """Options d'exécution communes aux modèles évalués pour un péril."""

    peril: str
    seed: int
    backend: str
    threads: int

def boosted_glm(glm: PoissonGLMFrequencyModel, peril: str, depth: int, n_trees: int, *, seed: int, backend: str, threads: int) -> BoostedGLMFrequencyModel:
    """Construit un modèle GLM boosté configuré pour un péril donné.

    Args:
        glm: Modèle GLM Poisson de référence utilisé comme offset.
        peril: Code du péril (`md` ou `bi`).
        depth: Profondeur d'interaction des arbres de boosting.
        n_trees: Nombre d'arbres à ajouter au GLM.
        seed: Graine aléatoire pour la reproductibilité.
        backend: Moteur d'entraînement (`lightgbm` ou `sklearn`).
        threads: Nombre de fils d'exécution alloués au moteur.

    Returns:
        Instance non ajustée de `BoostedGLMFrequencyModel`.
    """
    g = GRIDS[peril]
    colsample = float(g.get("colsample", COLSAMPLE))
    return BoostedGLMFrequencyModel(
        glm, ML_FEATURES, n_estimators=n_trees, learning_rate=LEARNING_RATE, interaction_depth=depth,
        min_child_samples=int(g["min_leaf"]), subsample=BAG_FRACTION, colsample_bytree=colsample,
        min_sum_hessian_in_leaf=float(g["min_hessian"]), reg_lambda=float(g["reg_lambda"]),
        geo_granularity=GEO_GRANULARITY, min_category_exposure=float(g["min_category_exposure"]),
        random_state=seed, n_jobs=threads, include_risk_year=True, backend=backend,
    )

def _evaluate_trajectory(
    depth: int,
    glm: PoissonGLMFrequencyModel,
    data: PerilData,
    cache_dir: Path,
    opt: RunOptions,
    *,
    glm_folds: list[PoissonGLMFrequencyModel] | None = None,
    glm_va_preds: list[np.ndarray] | None = None,
    lgb_contexts: list[dict[str, Any]] | None = None,
) -> list[dict]:
    """Évalue en validation croisée 5 plis toute la trajectoire d'arbres pour une profondeur donnée."""
    start = time.time()
    trees = tuple(GRIDS[opt.peril]["trees"])
    key = cache_key(MODEL_KEY, data.peril)

    def make(t: int) -> BoostedGLMFrequencyModel:
        """Instancie le GLM boosté pour un nombre d'arbres donné."""
        return boosted_glm(glm, opt.peril, depth, t, seed=opt.seed, backend=opt.backend, threads=opt.threads)

    sigs = {t: build_cv_signature(data.train, make(t), _transformers(), n_splits=N_SPLITS, random_state=CV_SEED,
                                  ignore_hyperparams=IGNORED_HYPERPARAMS) for t in trees}
    hits = {t: load_cached_oof_cv(cache_dir, key, sigs[t], expected_size=data.train.size(), require_oof=True) for t in trees}
    if any(h is None for h in hits.values()):
        oofs = {t: np.full(data.train.size(), np.nan) for t in trees}
        fids = np.full(data.train.size(), -1, dtype=np.int64)
        scores: dict[int, list[float]] = {t: [] for t in trees}
        for k, (tr_f, va_f, va_idx) in enumerate(data.folds):
            # Réestimation du GLM sur les seules polices d'apprentissage du pli (partagée entre profondeurs).
            if glm_folds is not None:
                ctx = None if lgb_contexts is None else lgb_contexts[k]
                ckpts = make(max(trees))._fit_tree_checkpoints_with_glm(tr_f, trees, glm_folds[k], lgb_ctx=ctx)
                if ctx is not None:
                    from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel

                    boosted_only = {t: m._booster for t, m in ckpts.items() if m._booster is not None}
                    preds = GBMFrequencyModel._predict_checkpoints_encoded(boosted_only, ctx["x_va"], ctx["offset_va"]) if boosted_only else {}
                    if 0 in ckpts:
                        preds[0] = glm_va_preds[k] if glm_va_preds is not None else glm_folds[k].predict(va_f)
                else:
                    preds = BoostedGLMFrequencyModel.predict_checkpoints(ckpts, va_f)
            else:
                ckpts = make(max(trees)).fit_tree_checkpoints(tr_f, trees)
                preds = BoostedGLMFrequencyModel.predict_checkpoints(ckpts, va_f)
            y_va = np.asarray(va_f.column_array("claim_number"), dtype=np.float64)
            fids[np.asarray(va_idx)] = k
            for t in trees:
                oofs[t][np.asarray(va_idx)] = preds[t]
                scores[t].append(float(_poisson_deviance(y_va, preds[t])))
            print(f"[{data.tag}] ID={depth}  pli {k + 1}/{len(data.folds)} terminé ({time.time() - start:.0f} s)", flush=True)
        fold_weights = [len(va_idx) for _, _, va_idx in data.folds]
        for t in trees:
            report = build_cv_report(scores[t], fold_weights=fold_weights)
            save_cached_oof_cv(cache_dir, key, sigs[t], report, oofs[t], fids)
            hits[t] = (report, oofs[t], fids)
    rows = []
    for t in trees:
        report = hits[t][0]  # type: ignore[index]
        fold_scores = tuple(report.fold_scores)
        rows.append({"interaction_depth": depth, "n_trees": t, "dev_cv": float(report.mean_score),
                     "dev_cv_sd": float(report.std_score), **{f"pli_{k + 1}": v for k, v in enumerate(fold_scores)}})
    best = min(rows, key=lambda r: r["dev_cv"])
    print(f"[{data.tag}] ID={depth}  meilleur T={best['n_trees']:4d}  déviance 5-CV={best['dev_cv']:.6f}  "
          f"(GLM seul : {rows[0]['dev_cv']:.6f} ; {time.time() - start:.0f} s)", flush=True)
    return rows

def select_1se(grid: pd.DataFrame, data: PerilData) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Sélectionne le réglage le plus parcimonieux à moins d'une erreur-type appariée du minimum 5-CV.

    L'ordre de parcimonie privilégie le GLM seul (0 arbre), puis la plus faible profondeur
    d'interaction, puis le moins d'arbres.

    Args:
        grid: Tableau des résultats de validation croisée par profondeur et nombre d'arbres.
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
    best_idx = min(eligible, key=lambda i: (int(out.at[i, "n_trees"]) > 0, int(out.at[i, "interaction_depth"]),
                                            int(out.at[i, "n_trees"]), float(out.at[i, "dev_cv"])))
    min_idx = out.index[min_pos]
    out["chosen_min_cv"] = out.index == min_idx
    out["chosen_1se"] = out.index == best_idx
    return out, out.loc[min_idx], out.loc[best_idx]

def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> dict:
    """Exécute la sélection, la validation croisée et les prédictions du GLM boosté pour un péril.

    Args:
        data: Données d'apprentissage, de jeu et plis de validation du péril.
        args: Arguments de ligne de commande.
        outdir: Répertoire de sortie des tables et prédictions.

    Returns:
        Dictionnaire de synthèse des métriques et hyperparamètres retenus pour le péril.
    """
    start, peril = time.time(), data.peril
    cache_dir = resolve_oof_cache_dir(outdir)
    glm = selected_glm(peril, outputs_root(outdir))
    opt = RunOptions(peril, args.seed, args.backend, args.threads)
    depths = tuple(GRIDS[peril]["depth"])
    trees = tuple(GRIDS[peril]["trees"])
    key = cache_key(MODEL_KEY, peril)
    needs_fit = any(
        load_cached_oof_cv(
            cache_dir,
            key,
            build_cv_signature(data.train, boosted_glm(glm, peril, d, t, seed=opt.seed, backend=opt.backend, threads=opt.threads),
                               _transformers(), n_splits=N_SPLITS, random_state=CV_SEED, ignore_hyperparams=IGNORED_HYPERPARAMS),
            expected_size=data.train.size(),
            require_oof=True,
        )
        is None
        for d in depths
        for t in trees
    )
    n_workers = max(1, min(args.jobs, len(depths)))
    glm_folds: list[PoissonGLMFrequencyModel] | None = None
    glm_va_preds: list[np.ndarray] | None = None
    lgb_contexts: list[dict[str, Any]] | None = None
    if needs_fit:
        print(
            f"[{data.tag}] GLM boosté (backend={args.backend}, profondeurs={depths}, T_max={max(trees)}, "
            f"workers={n_workers}, threads/worker={opt.threads}) : préparation des {len(data.folds)} plis...",
            flush=True,
        )
        glm_folds = [glm.fit(tr_f) for tr_f, _, _ in data.folds]
        glm_va_preds = [g_f.predict(va_f) for g_f, (_, va_f, _) in zip(glm_folds, data.folds)]
        if args.backend == "lightgbm":
            template_bm = boosted_glm(glm, peril, depths[0], max(trees), seed=opt.seed, backend=opt.backend, threads=opt.threads)
            lgb_contexts = [
                template_bm._booster_model(g_f, max(trees))._prepare_lgb_fold_context(tr_f, va_f)
                for g_f, (tr_f, va_f, _) in zip(glm_folds, data.folds)
            ]
    if args.backend == "lightgbm":
        results = Parallel(n_jobs=n_workers, prefer="threads")(
            delayed(_evaluate_trajectory)(d, glm, data, cache_dir, opt, glm_folds=glm_folds, glm_va_preds=glm_va_preds, lgb_contexts=lgb_contexts)
            for d in depths
        )
    else:
        results = Parallel(n_jobs=n_workers)(
            delayed(_evaluate_trajectory)(d, glm, data, cache_dir, opt, glm_folds=glm_folds, glm_va_preds=glm_va_preds)
            for d in depths
        )
    grid = pd.DataFrame([r for rows in results for r in rows])
    # Avec 0 arbre, toutes les profondeurs donnent le même GLM : une seule ligne est gardée.
    min_depth = min(GRIDS[peril]["depth"])
    grid = grid[(grid["n_trees"] > 0) | (grid["interaction_depth"] == min_depth)]
    grid = grid.sort_values(["interaction_depth", "n_trees"]).reset_index(drop=True)
    grid, best_min, best_1se = select_1se(grid, data)
    save_table(outdir, f"boosted_glm_{peril}_grid_cv", grid)
    print(f"\n### {data.tag} : meilleur T de chaque profondeur\n"
          + grid.loc[grid[grid["n_trees"] > 0].groupby("interaction_depth")["dev_cv"].idxmin(),
                     ["interaction_depth", "n_trees", "dev_cv", "delta_vs_min", "se_vs_min", "within_1se"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5g}"), flush=True)

    depth, t_star = int(best_min["interaction_depth"]), int(best_min["n_trees"])
    model = boosted_glm(glm, peril, depth, t_star, seed=args.seed, backend=args.backend, threads=args.threads)
    cv, oof, _ = cross_validate(model, data, cache_dir, cache_key(MODEL_KEY, peril), ignore_hyperparams=IGNORED_HYPERPARAMS)
    _, glm_cv = glm_benchmark(data, outdir)
    fitted = model.fit(data.prepared)
    write_game_predictions(fitted, data, outdir, "boosted_glm")

    g = GRIDS[peril]
    row = assess(f"GLM+GBM_{peril}", cv, oof, data, glm_cv)
    row |= {
        "backend": args.backend,
        "interaction_depth": depth,
        "n_trees": t_star,
        "min_leaf": int(g["min_leaf"]),
        "min_sum_hessian_in_leaf": float(g["min_hessian"]),
        "learning_rate": LEARNING_RATE,
        "subsample": BAG_FRACTION,
        "colsample_bytree": float(g.get("colsample", COLSAMPLE)),
        "reg_lambda": float(g["reg_lambda"]),
        "min_category_exposure": float(g["min_category_exposure"]),
        "geo_granularity": GEO_GRANULARITY,
        "selection": "min-CV",
        "glm_seul_dev_cv": float(grid.loc[grid["n_trees"] == 0, "dev_cv"].iloc[0]),
        "min_cv_interaction_depth": int(best_min["interaction_depth"]),
        "min_cv_n_trees": int(best_min["n_trees"]),
        "min_cv_dev_cv": float(best_min["dev_cv"]),
        "se1_interaction_depth": int(best_1se["interaction_depth"]),
        "se1_n_trees": int(best_1se["n_trees"]),
        "se1_dev_cv": float(best_1se["dev_cv"]),
    }
    label = "GLM seul" if t_star == 0 else f"ID={depth}, T={t_star}"
    se1_label = "GLM seul" if int(best_1se["n_trees"]) == 0 else f"ID={int(best_1se['interaction_depth'])}, T={int(best_1se['n_trees'])}"
    print(f"[{data.tag}] GLM boosté retenu (minimum 5-CV) : {label} ; règle 1-ET : {se1_label} ; "
          f"terminé en {time.time() - start:.0f} s.", flush=True)
    return row

def _default_backend() -> str:
    """Retourne `lightgbm` s'il est disponible, sinon `sklearn`."""
    return "lightgbm" if importlib.util.find_spec("lightgbm") is not None else "sklearn"

def main(argv: list[str] | None = None, *, peril_data: dict[str, PerilData] | None = None) -> None:
    """Lance l'ajustement du GLM boosté pour les périls demandés en ligne de commande."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_boosted_glm")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=3, help="profondeurs évaluées en parallèle")
    parser.add_argument("--threads", type=int, default=None, help="fils d'exécution par modèle lightgbm (défaut : cœurs / jobs)")
    parser.add_argument("--backend", choices=("sklearn", "lightgbm"), default=_default_backend(), help="moteur d'entraînement")
    args = parser.parse_args(argv)
    if args.threads is None:
        max_depths = max(len(GRIDS[p]["depth"]) for p in args.perils)
        eff_jobs = max(1, min(args.jobs, max_depths))
        args.threads = max(1, (os.cpu_count() or 1) // eff_jobs)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {p: peril_data[p] for p in args.perils} if peril_data is not None else load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_boosted_glm", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
