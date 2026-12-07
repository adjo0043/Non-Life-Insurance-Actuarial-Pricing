"""Ajuste un réseau de neurones de fréquence pour les périls matériel (MD) et corporel (BI).

Pour chaque péril, une grille sur l'architecture cachée, la pénalité L2 et la durée
d'apprentissage (nombre fixe d'époques ou arrêt anticipé sur 15 % des polices) est évaluée en
validation croisée 5 plis avec mise en cache. Le modèle retenu applique la règle de parcimonie à
une erreur-type appariée et produit `nn_<péril>_grid_cv.csv`, les figures `fig_nn_<péril>_*.png`,
`game_predictions_nn_<péril>.csv` et `summary_nn.csv`.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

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

from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import build_cv_signature, load_cached_oof_cv, resolve_oof_cache_dir, save_cached_oof_cv  # noqa: E402
from actuarial_pricing.modeling.validation import _poisson_deviance, build_cv_report, paired_fold_comparison  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    GRID,
    ML_FEATURES,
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

# Grilles par péril ; durée 0 : arrêt sur 15 % tenus à l'écart, sinon nombre fixe d'époques.
# L'échelle de la pénalité L2 suit celle de la déviance moyenne de Poisson (~0,18 en MD contre ~0,023 en BI),
# afin de régulariser les indicatrices sans écraser les poids vers zéro sur le péril corporel rare.
GRIDS: dict[str, dict[str, tuple]] = {
    "md": {"layers": ((5,), (10,), (20,), (10, 5)), "l2": (0.0, 1e-5, 1e-4), "epochs": (0, 15, 30)},
    "bi": {"layers": ((2,), (4,), (8,)), "l2": (0.0, 1e-6, 1e-5), "epochs": (0, 15, 30)},
}
N_NETWORKS = 5
COMMON = dict(
    activation="tanh",
    numeric_scaling="standard",
    learning_rate=0.003,
    batch_size=1024,
    patience=20,
    min_category_exposure=1000.0,
)

def _count_weights(n_in: int, layers: tuple[int, ...]) -> int:
    """Calcule le nombre exact de poids synaptiques (biais inclus) pour `n_in` entrées."""
    sizes = (n_in, *layers, 1)
    return sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:]))

def _select_1se(grid: pd.DataFrame, data: PerilData, n_in: int) -> tuple[pd.DataFrame, pd.Series]:
    """Sélectionne le réseau le plus parcimonieux à moins d'une erreur-type appariée du minimum 5-CV."""
    fold_cols = [f"pli_{k + 1}" for k in range(len(data.folds))]
    fold_sizes = np.array([va.size() for _, va, _ in data.folds], dtype=np.float64)
    fold_totals = grid[fold_cols].to_numpy(dtype=np.float64) * fold_sizes[None, :]
    min_pos = int(np.argmin(grid["dev_cv"].to_numpy(dtype=np.float64)))
    ref_totals = fold_totals[min_pos]

    enriched = grid.copy()
    n_weights_col, deltas, ses, within = [], [], [], []
    for pos, row in enumerate(enriched.itertuples(index=False)):
        layers_tup = tuple(int(h) for h in str(row.layers).split("-"))
        n_weights_col.append(_count_weights(n_in, layers_tup))
        comp = paired_fold_comparison(fold_totals[pos], ref_totals, min_tolerance=0.0, n_std_errors=1.0)
        deltas.append(float(comp.delta))
        ses.append(float(comp.std_error))
        within.append(bool(comp.delta <= comp.tolerance))

    enriched["n_weights"] = n_weights_col
    enriched["delta_vs_min"] = deltas
    enriched["se_vs_min"] = ses
    enriched["within_1se"] = within

    eligible = enriched[enriched["within_1se"]]
    best_idx = min(
        eligible.index,
        key=lambda idx: (
            int(enriched.loc[idx, "n_weights"]),
            len(str(enriched.loc[idx, "layers"]).split("-")),
            -float(enriched.loc[idx, "l2"]),
            float(enriched.loc[idx, "dev_cv"]),
        ),
    )
    enriched["chosen_1se"] = enriched.index == best_idx
    return enriched, enriched.loc[best_idx]

def _nn(layers: tuple[int, ...], l2: float, epochs: int, seed: int) -> PoissonNeuralNetworkFrequencyModel:
    """Construit un ensemble de réseaux de neurones de fréquence pour un réglage donné."""
    stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
    return PoissonNeuralNetworkFrequencyModel(PHASE, ML_FEATURES, hidden_layers=layers, l2_penalty=l2, n_networks=N_NETWORKS,
                                              random_state=seed, include_risk_year=True, **stop, **COMMON)

def _row(layers: tuple[int, ...], l2: float, epochs: int, cv) -> dict:
    """Formate une ligne de résultats de validation croisée pour un réglage du réseau."""
    return {"layers": "-".join(map(str, layers)), "l2": l2, "epochs": epochs, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
            **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}}

def _evaluate_stop(layers: tuple[int, ...], l2: float, data: PerilData, cache_dir: Path, seed: int) -> list[dict]:
    """Évalue en validation croisée 5 plis un réseau avec arrêt anticipé sur échantillon de validation."""
    cv, _, _ = cross_validate(_nn(layers, l2, 0, seed), data, cache_dir, cache_key("NN", data.peril))
    print(f"[{data.tag}] couches={'-'.join(map(str, layers)):6s}  l2={l2:g}  arrêt  déviance 5-CV={cv.mean_score:.6f}", flush=True)
    return [_row(layers, l2, 0, cv)]

def _evaluate_fixed(layers: tuple[int, ...], l2: float, epochs: tuple[int, ...], data: PerilData, cache_dir: Path, seed: int) -> list[dict]:
    """Évalue en validation croisée 5 plis toutes les durées fixes d'un couple couches et pénalité L2."""
    key = cache_key("NN", data.peril)
    sigs = {ep: build_cv_signature(data.train, _nn(layers, l2, ep, seed), _transformers()) for ep in epochs}
    hits = {ep: load_cached_oof_cv(cache_dir, key, sigs[ep], expected_size=data.train.size(), require_oof=True) for ep in epochs}
    if any(h is None for h in hits.values()):
        y_all = data.claims
        oofs = {ep: np.full(y_all.size, np.nan) for ep in epochs}
        fids = np.full(y_all.size, -1, dtype=np.int64)
        scores: dict[int, list[float]] = {ep: [] for ep in epochs}
        for k, (tr_f, va_f, va_idx) in enumerate(data.folds):
            ckpts = _nn(layers, l2, max(epochs), seed).fit_epoch_checkpoints(tr_f, epochs)
            fids[va_idx] = k
            for ep in epochs:
                pred = ckpts[ep].predict(va_f)
                oofs[ep][va_idx] = pred
                scores[ep].append(float(_poisson_deviance(ckpts[ep]._claim_counts(va_f), pred)))
        for ep in epochs:
            save_cached_oof_cv(cache_dir, key, sigs[ep], build_cv_report(scores[ep]), oofs[ep], fids)
            hits[ep] = (build_cv_report(scores[ep]), oofs[ep], fids)
    rows = []
    for ep in epochs:
        cv = hits[ep][0]
        print(f"[{data.tag}] couches={'-'.join(map(str, layers)):6s}  l2={l2:g}  époques={ep:3d}  déviance 5-CV={cv.mean_score:.6f}", flush=True)
        rows.append(_row(layers, l2, ep, cv))
    return rows

def plot_paths(data: PerilData, model: PoissonNeuralNetworkFrequencyModel, outdir: Path) -> None:
    """Trace la trajectoire de déviance et l'époque retenue pour chaque réseau de l'ensemble.

    Args:
        data: Données du péril pour le titre et le nom de fichier.
        model: Modèle de réseau de neurones ajusté contenant les traces d'apprentissage.
        outdir: Répertoire où enregistrer la figure PNG.
    """
    traces = model._backend["traces"]
    holdout = any(bool(t.get("uses_holdout", False)) for t in traces)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for i, trace in enumerate(traces):
        p = np.asarray(trace["validation_path"], dtype=np.float64)
        if p.size:
            ax.plot(range(1, p.size + 1), p, color=BLUE, lw=1.0, alpha=0.65, label="trajectoire par réseau" if i == 0 else None)
        best = int(trace["best_epoch"])
        y0 = float(p[best - 1]) if 1 <= best <= p.size else float(trace.get("validation_mean_deviance", math.nan))
        if math.isfinite(y0):
            ax.plot(best, y0, "o", color=ORANGE, ms=4.5, label="époque retenue" if i == 0 else None)
    ax.set_xlabel("Époque")
    ax.set_ylabel("Déviance moyenne (" + ("15 % tenus à l'écart" if holdout else "apprentissage") + ")")
    ax.set_title(f"{data.tag} : trajectoires d'apprentissage du réseau retenu", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_nn_{data.peril}_epochs.png", dpi=150)
    plt.close(fig)

def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> dict:
    """Exécute la sélection, la validation croisée, les diagnostics et les prédictions du réseau pour un péril.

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
    fixed = tuple(ep for ep in g["epochs"] if ep > 0)
    tasks = [delayed(_evaluate_stop)(h, l2, data, cache_dir, args.seed) for l2 in g["l2"] for h in g["layers"] if 0 in g["epochs"]]
    if fixed:
        tasks += [delayed(_evaluate_fixed)(h, l2, fixed, data, cache_dir, args.seed) for l2 in g["l2"] for h in g["layers"]]
    grid = pd.DataFrame([r for rows in Parallel(n_jobs=args.jobs)(tasks) for r in rows]).sort_values(["epochs", "l2", "layers"]).reset_index(drop=True)
    probe_n_in = len(_nn((2,), 0.0, 1, args.seed)._prepare_fit_arrays(data.prepared)[3]["input_names"])
    grid, best = _select_1se(grid, data, probe_n_in)
    save_table(outdir, f"nn_{peril}_grid_cv", grid, show=True)
    layers, l2, epochs = tuple(int(h) for h in str(best["layers"]).split("-")), float(best["l2"]), int(best["epochs"])
    model = _nn(layers, l2, epochs, args.seed)
    cv, oof, _ = cross_validate(model, data, cache_dir, cache_key("NN", peril))
    glm, glm_cv = glm_benchmark(data, outdir)
    nn = model.fit(data.prepared)
    diag = nn.diagnostics_summary()
    row = assess(f"NN_{peril}", cv, oof, data, glm_cv)
    row |= {
        "layers": best["layers"],
        "l2": l2,
        "epochs": epochs or "arrêt",
        "n_networks": N_NETWORKS,
        "n_weights": diag["n_weights"],
        "numeric_scaling": COMMON["numeric_scaling"],
        "learning_rate": COMMON["learning_rate"],
        "batch_size": COMMON["batch_size"],
        "min_category_exposure": COMMON["min_category_exposure"],
        "train_deviance": diag["train_deviance"],
        "aic": diag["aic"],
        "bic": diag["bic"],
        "median_best_epoch": float(np.median(diag["best_epochs"])),
    }
    write_game_predictions(nn, data, outdir, "nn")
    plot_paths(data, nn, outdir)
    plot_partial_dependence(nn, glm, data, outdir / f"fig_nn_{peril}_partial_dependence.png", "Réseau de neurones")
    print(f"[{data.tag}] réseau retenu : couches={layers}, l2={l2:g}, époques={epochs or 'arrêt'} ; terminé en {time.time() - start:.0f} s.", flush=True)
    return row

def main() -> None:
    """Lance l'ajustement du réseau de neurones pour les périls demandés en ligne de commande."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_nn")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2, help="réglages évalués en parallèle")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_nn", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
