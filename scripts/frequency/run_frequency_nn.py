"""Calibre le réseau de neurones de fréquence en validation croisée, le compare au GLM M_final et trace ses effets.

Usage :
    python scripts/frequency/run_frequency_nn.py -i Data/sample_auto_ulb.csv -o outputs/frequence_nn [--jobs 2]

Sorties : grille en validation croisée, tableau comparatif, trajectoires d'apprentissage et figures.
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import (  # noqa: E402
    build_cv_signature,
    cached_cross_validate,
    resolve_oof_cache_dir,
    save_cached_oof_cv,
)
from actuarial_pricing.modeling.validation import (  # noqa: E402
    _poisson_deviance,
    build_cv_report,
    cross_validate_frequency_with_oof,
    prepare_cv_folds,
)
from run_frequency_rf import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, PHASE, RF_FEATURES, _plot_pdp, _transformers  # noqa: E402

ARCHITECTURES: tuple[tuple[int, ...], ...] = ((20,), (20, 10))
L2_GRID: tuple[float, ...] = (0.0, 1e-4)
# Durée d'apprentissage : 0 signifie arrêt sur une part de 15 % tenue à l'écart ; sinon nombre fixe d'époques sur toutes les polices.
EPOCH_GRID: tuple[int, ...] = (0, 10, 20, 40)
N_NETWORKS = 5
COMMON = dict(activation="tanh", learning_rate=0.001, batch_size=5000, patience=20, min_category_exposure=100.0)


def _nn(hidden: tuple[int, ...], l2: float, epochs: int, seed: int) -> PoissonNeuralNetworkFrequencyModel:
    """Construit une moyenne de réseaux de fréquence."""
    stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
    return PoissonNeuralNetworkFrequencyModel(PHASE, RF_FEATURES, hidden_layers=hidden, l2_penalty=l2, n_networks=N_NETWORKS, random_state=seed, include_risk_year=True, **stop, **COMMON)


def _cv_config(hidden: tuple[int, ...], l2: float, epochs: int, seed: int, train: PolicyDataset, prepared_folds=None) -> tuple[dict, object, object]:
    """Évalue une architecture, une pénalité et une durée d'apprentissage en validation croisée."""
    start = time.time()
    cv, oof, fids = cross_validate_frequency_with_oof(
        _nn(hidden, l2, epochs, seed),
        train,
        n_splits=5,
        transformers=_transformers(),
        random_state=42,
        prepared_folds=prepared_folds,
    )
    row = {"architecture": "-".join(map(str, hidden)), "l2": l2, "epoques": epochs, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score, "temps_cv_s": time.time() - start, **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}}
    print(f"couches={row['architecture']:6s}  l2={l2:g}  époques={'arrêt' if epochs == 0 else epochs}  déviance 5-CV={cv.mean_score:.6f}  ({row['temps_cv_s']:.0f} s)", flush=True)
    return row, oof, fids


def _cv_checkpoints(
    hidden: tuple[int, ...],
    l2: float,
    epochs_seq: tuple[int, ...],
    seed: int,
    train: PolicyDataset,
    prepared_folds,
) -> dict[tuple[tuple[int, ...], float, int], tuple[dict, object, object]]:
    """Évalue en une seule passe par pli toutes les durées fixes d'époques pour un couple (couches, l2)."""
    start = time.time()
    spec = _nn(hidden, l2, max(epochs_seq), seed)
    fold_scores: dict[int, list[float]] = {ep: [] for ep in epochs_seq}
    oofs: dict[int, object] = {ep: np.full(train.size(), np.nan) for ep in epochs_seq}
    fids: dict[int, object] = {ep: np.full(train.size(), -1, dtype=np.int64) for ep in epochs_seq}
    for k, (tr_f, va_f, va_idx) in enumerate(prepared_folds):
        ckpts = spec.fit_epoch_checkpoints(tr_f, epochs_seq)
        for ep in epochs_seq:
            preds = ckpts[ep].predict(va_f)
            oofs[ep][va_idx] = preds
            fids[ep][va_idx] = k
            fold_scores[ep].append(float(_poisson_deviance(ckpts[ep]._claim_counts(va_f), preds)))
    elapsed = time.time() - start
    arch_str = "-".join(map(str, hidden))
    out: dict[tuple[tuple[int, ...], float, int], tuple[dict, object, object]] = {}
    for ep in epochs_seq:
        cv = build_cv_report(fold_scores[ep])
        oofs[ep].setflags(write=False)
        fids[ep].setflags(write=False)
        row = {
            "architecture": arch_str, "l2": l2, "epoques": ep, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
            "temps_cv_s": elapsed, **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)},
        }
        print(f"couches={arch_str:6s}  l2={l2:g}  époques={ep}  déviance 5-CV={cv.mean_score:.6f}  ({elapsed:.0f} s)", flush=True)
        out[(hidden, l2, ep)] = (row, oofs[ep], fids[ep])
    return out


def _plot_paths(model: PoissonNeuralNetworkFrequencyModel, path: str) -> None:
    """Trace, pour chaque réseau, la déviance suivie selon l'époque (part tenue à l'écart, ou part ajustée s'il n'y en a pas)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for trace in model._backend["traces"]:
        p = trace["validation_path"]
        ax.plot(range(1, p.size + 1), p - p.min(), color="#0072B2", lw=0.9, alpha=0.6)
        ax.plot(trace["best_epoch"], 0.0, "o", color="#D55E00", ms=3)
    ax.set_xlabel("Époque")
    ax.set_ylabel("Déviance suivie - son minimum")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Choisit l'architecture et la pénalité en validation croisée, puis ajuste et interprète le modèle retenu."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_nn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2, help="nombre de configurations évaluées en parallèle")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)
    configs = [(h, l2, e) for e in EPOCH_GRID for l2 in L2_GRID for h in ARCHITECTURES]
    stop_configs = [cfg for cfg in configs if cfg[2] == 0]
    fixed_epochs = tuple(sorted({e for _, _, e in configs if e > 0}))
    ckpt_pairs = list(dict.fromkeys((h, l2) for h, l2, e in configs if e > 0))
    tasks = [delayed(_cv_config)(h, l2, 0, args.seed, train, prepared_folds) for h, l2, _ in stop_configs]
    if fixed_epochs:
        tasks.extend(delayed(_cv_checkpoints)(h, l2, fixed_epochs, args.seed, train, prepared_folds) for h, l2 in ckpt_pairs)
    results = Parallel(n_jobs=args.jobs)(tasks)
    by_config: dict[tuple[tuple[int, ...], float, int], tuple[dict, object, object]] = {}
    for cfg, res in zip(stop_configs, results[:len(stop_configs)]):
        by_config[cfg] = res
    for ckpt_map in results[len(stop_configs):]:
        by_config.update(ckpt_map)
    grid = pd.DataFrame([by_config[cfg][0] for cfg in configs])
    grid.to_csv(os.path.join(args.outdir, "grille_nn_cv.csv"), sep=";", index=False, encoding="utf-8")
    best = grid.loc[grid["dev_cv"].idxmin()]
    hidden, l2, epochs = tuple(int(h) for h in str(best["architecture"]).split("-")), float(best["l2"]), int(best["epoques"])
    print(f"Réseau retenu : couches={hidden}, l2={l2:g}, époques={epochs}, déviance 5-CV={best['dev_cv']:.6f}", flush=True)
    best_cv = build_cv_report([float(best[f"pli_{k + 1}"]) for k in range(5)])
    _, best_oof, best_fids = by_config[(hidden, l2, epochs)]
    save_cached_oof_cv(
        cache_dir,
        "NN",
        build_cv_signature(train, _nn(hidden, l2, epochs, args.seed), _transformers(), n_splits=5, random_state=42),
        best_cv,
        oof_predictions=best_oof,
        fold_ids=best_fids,
    )
    prepared = train
    for tr in _transformers():
        prepared = tr.fit(prepared).transform_dataset(prepared)
    start = time.time()
    nn = _nn(hidden, l2, epochs, args.seed).fit(prepared)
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
    be = nn._backend
    stops = [t["best_epoch"] for t in be["traces"]]
    table = pd.DataFrame([
        {"modele": "M_final (GLM)", "dev_cv": glm_cv.mean_score, "dev_cv_sd": glm_cv.std_score, "temps_s": time.time() - glm_start, **{f"pli_{k + 1}": s for k, s in enumerate(glm_cv.fold_scores)}},
        {"modele": f"NN (couches={best['architecture']}, l2={l2:g}, époques={epochs or 'arrêt'}, {N_NETWORKS} réseaux)", "dev_cv": best["dev_cv"], "dev_cv_sd": best["dev_cv_sd"], "temps_s": best["temps_cv_s"] + fit_time, **{f"pli_{k}": best[f"pli_{k}"] for k in range(1, 6)},
         "n_entrees": len(be["input_names"]), "n_poids_par_reseau": be["n_weights"], "epoque_min": min(stops), "epoque_mediane": float(pd.Series(stops).median()), "epoque_max": max(stops),
         "balance_avant_correction": be["balance_factor"], "dev_train": be["train_mean_deviance"]},
    ])
    print(table.round(6).to_string(index=False))
    table.to_csv(os.path.join(args.outdir, "comparaison_nn.csv"), sep=";", index=False, encoding="utf-8")
    _plot_paths(nn, os.path.join(args.outdir, "fig_nn_epoques.png"))
    _plot_pdp(nn, glm_fit, prepared, os.path.join(args.outdir, "fig_nn_dependance_partielle.png"), label="Réseau de neurones (dépendance partielle)")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
