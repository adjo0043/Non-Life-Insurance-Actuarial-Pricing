"""Greffe un réseau de neurones sur le GAM de fréquence, lit sa correction et sélectionne GAM_2.

Usage :
    python scripts/frequency/run_frequency_cann.py -i Data/sample_auto_ulb.csv -o outputs/frequence_cann [--jobs 2]

Sorties : grille de validation croisée, importance, interactions, sélection de GAM_2, comparaison et figures.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, replace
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
from actuarial_pricing.modeling.base import CATEGORICAL_FEATURES  # noqa: E402
from actuarial_pricing.modeling.frequency.cann import CANNFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import DEFAULT_SMOOTH_TERMS, PoissonGAMFrequencyModel, SmoothTerm  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.lift import lift_summary, ordered_gini  # noqa: E402
from actuarial_pricing.modeling.oof_cache import (  # noqa: E402
    build_cv_signature,
    cached_out_of_fold,
    resolve_oof_cache_dir,
    save_cached_oof_cv,
)
from actuarial_pricing.modeling.validation import (  # noqa: E402
    _build_stratified_folds,
    _poisson_deviance,
    build_cv_report,
    cross_validate_frequency_with_oof,
    cross_validate_model,
    prepare_cv_folds,
)
from run_frequency_rf import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, PHASE, RF_FEATURES, _transformers  # noqa: E402

ARCHITECTURES: tuple[tuple[int, ...], ...] = ((20,), (20, 10))
# Durée d'apprentissage : 0 signifie arrêt sur une part de 15 % tenue à l'écart ; sinon nombre fixe d'époques.
EPOCH_GRID: tuple[int, ...] = (0, 5, 10, 20, 40)
COMMON = dict(activation="tanh", learning_rate=0.001, batch_size=5000, patience=20, l2_penalty=1e-4, n_networks=5, min_category_exposure=100.0)
# Paires d'interaction que la partie GLM sait construire.
SUPPORTED_PAIRS = ({"driv_m_age", "veh_power"}, {"driv_m_age", "veh_age"}, {"veh_type", "veh_use"}, {"driv_m_age", "flg_driv_m_age"})
MIN_SHARE = 0.05
N_TOP = 6
FLAG_COLUMNS = ("flg_driv_m_age", "flg_veh_age", "flg_missing_ycf")
YEAR = "admi_risk_year"
COLORS = {"GAM_final": "#2a78d6", "CANN": "#eb6834", "GAM_2": "#1baf7a"}


@dataclass(frozen=True)
class GamSpec:
    """Spécification d'un GAM : variables, modalités gardées, interactions et termes lisses."""

    features: tuple[str, ...]
    kept: tuple[tuple[str, tuple[str, ...]], ...]
    interactions: tuple[tuple[str, str], ...]
    smooth: tuple[SmoothTerm, ...]

    def gam(self) -> PoissonGAMFrequencyModel:
        """GAM correspondant."""
        return PoissonGAMFrequencyModel(PHASE, features=self.features, include_risk_year=True, interaction_terms=self.interactions, kept_category_levels=dict(self.kept) or None, smooth_terms=self.smooth)

    def glm(self) -> PoissonGLMFrequencyModel:
        """Partie paramétrique, avec le terme quadratique de l'âge à la place de sa spline (comme M_final)."""
        return PoissonGLMFrequencyModel(PHASE, features=self.features, include_risk_year=True, interaction_terms=self.interactions, kept_category_levels=dict(self.kept) or None, include_quadratic_age=True)


GAM_FINAL = GamSpec(M_FINAL_FEATURES, tuple(M_FINAL_KEPT_LEVELS.items()), INTERACTIONS, DEFAULT_SMOOTH_TERMS)


def _cann(hidden: tuple[int, ...], epochs: int, seed: int) -> CANNFrequencyModel:
    """Construit le modèle combiné GAM_final + réseau."""
    stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
    return CANNFrequencyModel(PHASE, RF_FEATURES, base=GAM_FINAL.gam(), network_options=dict(hidden_layers=hidden, random_state=seed, **stop, **COMMON))


def _cv_cann(
    hidden: tuple[int, ...],
    epochs: int,
    seed: int,
    train: PolicyDataset,
    prepared_folds=None,
    fold_gams=None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Évalue une architecture et une durée d'apprentissage en validation croisée."""
    start = time.time()
    spec = _cann(hidden, epochs, seed)
    if prepared_folds is None:
        cv, oof, fids = cross_validate_frequency_with_oof(spec, train, n_splits=5, transformers=_transformers(), random_state=42)
    else:
        fold_scores: list[float] = []
        oof = np.full(train.size(), np.nan)
        fids = np.full(train.size(), -1, dtype=np.int64)
        for k, (tr_f, va_f, va_idx) in enumerate(prepared_folds):
            fitted = spec.fit_with_fitted_base(tr_f, fold_gams[k]) if fold_gams is not None else spec.fit(tr_f)
            preds = fitted.predict(va_f)
            oof[va_idx] = preds
            fids[va_idx] = k
            fold_scores.append(float(_poisson_deviance(fitted._claim_counts(va_f), preds)))
        oof.setflags(write=False)
        fids.setflags(write=False)
        cv = build_cv_report(fold_scores)
    row = {"architecture": "-".join(map(str, hidden)), "epoques": epochs, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score, "temps_cv_s": time.time() - start, **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)}}
    print(f"CANN couches={row['architecture']:6s} époques={'arrêt' if epochs == 0 else epochs}  déviance 5-CV={cv.mean_score:.6f}  ({row['temps_cv_s']:.0f} s)", flush=True)
    return row, oof, fids


def _cv_cann_checkpoints(
    hidden: tuple[int, ...],
    epochs_seq: tuple[int, ...],
    seed: int,
    train: PolicyDataset,
    prepared_folds,
    fold_gams,
) -> dict[tuple[tuple[int, ...], int], tuple[dict, np.ndarray, np.ndarray]]:
    """Évalue en une seule passe par pli toutes les durées fixes d'époques pour une architecture."""
    start = time.time()
    spec = _cann(hidden, max(epochs_seq), seed)
    fold_scores: dict[int, list[float]] = {ep: [] for ep in epochs_seq}
    oofs: dict[int, np.ndarray] = {ep: np.full(train.size(), np.nan) for ep in epochs_seq}
    fids: dict[int, np.ndarray] = {ep: np.full(train.size(), -1, dtype=np.int64) for ep in epochs_seq}
    for k, (tr_f, va_f, va_idx) in enumerate(prepared_folds):
        ckpts = spec.fit_epoch_checkpoints(tr_f, epochs_seq, fitted_base=fold_gams[k])
        for ep in epochs_seq:
            preds = ckpts[ep].predict(va_f)
            oofs[ep][va_idx] = preds
            fids[ep][va_idx] = k
            fold_scores[ep].append(float(_poisson_deviance(ckpts[ep]._claim_counts(va_f), preds)))
    elapsed = time.time() - start
    arch_str = "-".join(map(str, hidden))
    out: dict[tuple[tuple[int, ...], int], tuple[dict, np.ndarray, np.ndarray]] = {}
    for ep in epochs_seq:
        cv = build_cv_report(fold_scores[ep])
        oofs[ep].setflags(write=False)
        fids[ep].setflags(write=False)
        row = {
            "architecture": arch_str, "epoques": ep, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
            "temps_cv_s": elapsed, **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)},
        }
        print(f"CANN couches={arch_str:6s} époques={ep}  déviance 5-CV={cv.mean_score:.6f}  ({elapsed:.0f} s)", flush=True)
        out[(hidden, ep)] = (row, oofs[ep], fids[ep])
    return out


def _prepare(data: PolicyDataset, fit_on: PolicyDataset) -> PolicyDataset:
    """Applique la chaîne de prétraitement ajustée sur fit_on."""
    out, ref = data, fit_on
    for tr in _transformers():
        fitted = tr.fit(ref)
        out, ref = fitted.transform_dataset(out), fitted.transform_dataset(ref)
    return out


def _candidates(spec: GamSpec, importance: pd.DataFrame, interactions: pd.DataFrame, prepared: PolicyDataset) -> list[tuple[str, GamSpec]]:
    """Traduit les variables et paires repérées par le réseau en extensions possibles du GAM."""
    out: list[tuple[str, GamSpec]] = []
    kept = dict(spec.kept)
    smoothed = {t.feature for t in spec.smooth if t.by is None}
    for feat in importance.loc[importance["share"] >= MIN_SHARE, "feature"]:
        if feat == YEAR:
            continue
        numeric = feat not in CATEGORICAL_FEATURES
        many_values = numeric and np.unique(prepared.column_array(feat)).size >= 20
        if feat not in spec.features:
            smooth = spec.smooth + ((SmoothTerm(feat),) if many_values else ())
            out.append((f"+ {feat}" + (" (linéaire + spline)" if many_values else ""), replace(spec, features=spec.features + (feat,), smooth=smooth)))
        elif feat in kept:
            out.append((f"{feat} : toutes les modalités", replace(spec, kept=tuple((k, v) for k, v in spec.kept if k != feat))))
        elif many_values and feat not in smoothed:
            out.append((f"+ s({feat})", replace(spec, smooth=spec.smooth + (SmoothTerm(feat),))))
    for _, row in interactions.head(3).iterrows():
        pair = (row["feature_1"], row["feature_2"])
        if set(pair) in SUPPORTED_PAIRS and set(pair) not in [set(p) for p in spec.interactions]:
            feats = spec.features + tuple(f for f in pair if f not in spec.features)
            out.append((f"+ {pair[0]} * {pair[1]}", replace(spec, features=feats, interactions=spec.interactions + (pair,))))
    return out


def _evaluate(
    label: str,
    cand: GamSpec,
    current: GamSpec,
    current_folds: np.ndarray,
    train: PolicyDataset,
    prepared: PolicyDataset,
    prepared_folds=None,
    current_glm=None,
) -> dict:
    """Validation croisée du GAM candidat et test F de sa partie paramétrique."""
    cv = cross_validate_model(cand.gam(), train, n_splits=5, transformers=_transformers(), prepared_folds=prepared_folds)
    gain = current_folds - np.array(cv.fold_scores)
    base_glm = current_glm if current_glm is not None else current.glm().fit(prepared)
    test = base_glm.compare_nested(cand.glm().fit(prepared))
    adds_parameters = test["delta_df"] > 0
    keep = bool(gain.mean() > 0 and (not adds_parameters or test["f_p_value_qp"] < 0.05))
    print(f"  {label:45s} gain 5-CV={gain.mean():+.6f}  plis gagnés={(gain > 0).sum()}/5  p_F={test['f_p_value_qp'] if adds_parameters else float('nan'):.4f}  {'GARDÉ' if keep else ''}", flush=True)
    row = {
        "terme": label, "dev_cv": cv.mean_score, "gain_cv": float(gain.mean()), "plis_gagnes": int((gain > 0).sum()),
        "delta_df": test["delta_df"], "f_stat": test["f_stat_qp"], "p_f": test["f_p_value_qp"] if adds_parameters else np.nan,
        "delta_aic_glm": test["delta_aic"], "garde": keep, "folds": np.array(cv.fold_scores), "spec": cand,
    }
    return row


def _style(ax: plt.Axes) -> None:
    """Grille discrète et axes sobres."""
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=8)


def _plot_grid(grid: pd.DataFrame, gam_cv: float, path: str) -> None:
    """Déviance de validation croisée du modèle combiné selon la durée d'apprentissage."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (arch, sub), color, marker in zip(grid.groupby("architecture"), ("#eb6834", "#6250d6"), ("o", "s")):
        sub = sub.sort_values("epoques")
        labels = ["arrêt" if e == 0 else str(e) for e in sub["epoques"]]
        ax.plot(labels, sub["dev_cv"], marker=marker, color=color, lw=2, label=f"GAM + réseau ({arch})")
    ax.axhline(gam_cv, color="#2a78d6", lw=1.5, ls="--", label="GAM_final seul")
    ax.set_xlabel("Époques (arrêt : part de 15 % tenue à l'écart)", fontsize=9)
    ax.set_ylabel("Déviance moyenne 5-CV", fontsize=9)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_diagnostics(model: CANNFrequencyModel, held: PolicyDataset, importance: pd.DataFrame, inter: pd.DataFrame, top: list[str], path: str) -> None:
    """Importance de la correction, dépendances partielles de la correction et statistique H."""
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 4, wspace=0.35, hspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    imp = importance.head(10).iloc[::-1]
    ax.barh(imp["feature"], 100 * imp["share"], color="#eb6834", height=0.6)
    ax.set_xlabel("Part de l'importance (%)", fontsize=9)
    ax.set_title("Ce que le réseau ajoute au GAM", fontsize=10, fontweight="bold")
    _style(ax)
    ax = fig.add_subplot(gs[1, 0])
    mat = pd.DataFrame(0.0, index=top, columns=top)
    for _, r in inter.iterrows():
        mat.loc[r["feature_1"], r["feature_2"]] = mat.loc[r["feature_2"], r["feature_1"]] = r["h_statistic"]
    ax.imshow(mat.to_numpy(), cmap="Oranges", vmin=0.0)
    ax.set_xticks(range(len(top)), top, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(top)), top, fontsize=7)
    for i in range(len(top)):
        for j in range(len(top)):
            if i != j:
                ax.text(j, i, f"{1000 * mat.iat[i, j]:.1f}", ha="center", va="center", fontsize=7, color="#0b0b0b")
    ax.set_title("Statistique H * 1000 (correction)", fontsize=10, fontweight="bold")
    slots = [gs[r, c] for r in (0, 1) for c in (1, 2, 3)]
    for feat, slot in zip(top, slots):
        ax = fig.add_subplot(slot)
        categorical = feat in CATEGORICAL_FEATURES or feat == YEAR
        grid = None
        if not categorical:
            values = held.column_array(feat).astype(float)
            values = values[np.isfinite(values)]
            uniq = np.unique(values)
            grid = uniq if uniq.size <= 40 else np.unique(np.quantile(values, np.linspace(0.01, 0.99, 40)))
        pdp = model.correction_partial_dependence(held, feat, grid, max_rows=5000)
        if categorical:
            ax.plot(range(len(pdp)), pdp["correction"], "o", color="#eb6834", ms=5)
            step = 1 if len(pdp) <= 15 else 5
            ax.set_xticks(range(0, len(pdp), step), [str(v) for v in pdp["value"]][::step], rotation=60, fontsize=7)
        else:
            ax.plot(pdp["value"], pdp["correction"], color="#eb6834", lw=2)
            ax2 = ax.twinx()
            ax2.hist(values[(values >= grid.min()) & (values <= grid.max())], bins=30, color="#9ec5f4", alpha=0.35)
            ax2.set_yticks([])
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
        ax.axhline(1.0, color="#52514e", lw=0.8)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_ylabel("Facteur de correction", fontsize=8)
        _style(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_new_smooths(gam2: PoissonGAMFrequencyModel, base_terms: set[str], path: str) -> bool:
    """Effets des termes lisses ajoutés au GAM ; renvoie False s'il n'y en a pas."""
    new = [s for s in gam2.smooth_summary()["term"] if s not in base_terms]
    if not new:
        return False
    fig, axes = plt.subplots(1, len(new), figsize=(5 * len(new), 3.8), squeeze=False)
    for ax, term in zip(axes[0], new):
        eff = gam2.smooth_effect(term)
        ax.fill_between(eff.x, eff.relativity_lower, eff.relativity_upper, color="#1baf7a", alpha=0.18, label="IC 95 % (Quasi-Poisson)")
        ax.plot(eff.x, eff.relativity, color="#1baf7a", lw=2, label="GAM_2")
        ax.axhline(1.0, color="#52514e", lw=0.8)
        ax.set_title(term, fontsize=10, fontweight="bold")
        ax.set_ylabel("Relativité (réf. médiane)", fontsize=8)
        _style(ax)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def _read_correction(
    train: PolicyDataset,
    hidden: tuple[int, ...],
    epochs: int,
    seed: int,
    outdir: str,
    *,
    prepared_folds=None,
    fold_gams=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ajuste le modèle combiné sans le dernier pli et lit sa correction sur ce pli."""
    if prepared_folds is not None:
        tr_f, held, _ = prepared_folds[4]
        spec = _cann(hidden, epochs, seed)
        diag = spec.fit_with_fitted_base(tr_f, fold_gams[4]) if fold_gams is not None else spec.fit(tr_f)
    else:
        fit_idx, held_idx = _build_stratified_folds(train, 5, 42)[4]
        fit_part = train.subset_by_indices(fit_idx)
        held = _prepare(train.subset_by_indices(held_idx), fit_part)
        diag = _cann(hidden, epochs, seed).fit(_prepare(fit_part, fit_part))
    importance = diag.correction_importance(held, n_repeats=3, random_state=seed)
    print(importance.round(6).to_string(index=False))
    print(f"Déviance du pli tenu à l'écart : GAM {importance.attrs['base_deviance']:.6f}, GAM + réseau {importance.attrs['model_deviance']:.6f}", flush=True)
    importance.to_csv(os.path.join(outdir, "importance_correction.csv"), sep=";", index=False, encoding="utf-8")
    top = [f for f in importance["feature"] if f != YEAR][:N_TOP]
    inter = diag.correction_interactions(held, top, max_rows=500, random_state=seed)
    print(inter.round(4).to_string(index=False))
    inter.to_csv(os.path.join(outdir, "interactions_correction.csv"), sep=";", index=False, encoding="utf-8")
    factor = diag.correction(held)
    quant = pd.Series(factor).quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    quant.to_csv(os.path.join(outdir, "quantiles_correction.csv"), sep=";", header=["facteur"], encoding="utf-8")
    print("Quantiles du facteur de correction :", quant.round(3).to_dict(), flush=True)
    _plot_diagnostics(diag, held, importance, inter, top, os.path.join(outdir, "fig_cann_correction.png"))
    return importance, inter


def main() -> None:
    """Enchaîne validation du modèle combiné, lecture de sa correction, sélection du nouveau GAM et comparaison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_cann")
    parser.add_argument("--lift-dir", default="outputs/frequence_lift", help="prédictions hors pli déjà calculées (GLM, GAM)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--reuse", action="store_true", help="relit la grille, l'importance et les interactions déjà calculées")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared = _prepare(train, train)
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)

    # 1. Validation croisée du modèle combiné.
    paths = {k: os.path.join(args.outdir, f) for k, f in (("grid", "grille_cann_cv.csv"), ("imp", "importance_correction.csv"), ("inter", "interactions_correction.csv"))}
    reuse = args.reuse and all(os.path.exists(v) for v in paths.values())
    gam_spec = GAM_FINAL.gam()
    if reuse:
        from actuarial_pricing.modeling.oof_cache import cached_cross_validate_with_oof
        fold_gams = None
        gam_cv, gam_oof, _ = cached_cross_validate_with_oof(
            gam_spec, train, cache_dir=cache_dir, model_key="GAM_final",
            n_splits=5, transformers=_transformers(), random_state=42, prepared_folds=prepared_folds,
        )
    else:
        fold_gams = [gam_spec.fit(tr_f) for tr_f, _, _ in prepared_folds]
        gam_fold_scores = []
        gam_oof = np.full(train.size(), np.nan)
        gam_fids = np.full(train.size(), -1, dtype=np.int64)
        for k, (_, va_f, va_idx) in enumerate(prepared_folds):
            preds = fold_gams[k].predict(va_f)
            gam_oof[va_idx] = preds
            gam_fids[va_idx] = k
            gam_fold_scores.append(float(_poisson_deviance(fold_gams[k]._claim_counts(va_f), preds)))
        gam_oof.setflags(write=False)
        gam_fids.setflags(write=False)
        gam_cv = build_cv_report(gam_fold_scores)
        save_cached_oof_cv(
            cache_dir,
            "GAM_final",
            build_cv_signature(train, gam_spec, _transformers(), n_splits=5, random_state=42),
            gam_cv,
            oof_predictions=gam_oof,
            fold_ids=gam_fids,
        )
    print(f"GAM_final : déviance 5-CV = {gam_cv.mean_score:.6f}", flush=True)
    best_cann_oof: np.ndarray | None = None
    if reuse:
        grid = pd.read_csv(paths["grid"], sep=";", encoding="utf-8")
    else:
        configs = [(h, e) for e in EPOCH_GRID for h in ARCHITECTURES]
        stop_configs = [cfg for cfg in configs if cfg[1] == 0]
        fixed_epochs = tuple(sorted({e for _, e in configs if e > 0}))
        ckpt_archs = list(dict.fromkeys(h for h, e in configs if e > 0))
        tasks = [delayed(_cv_cann)(h, 0, args.seed, train, prepared_folds, fold_gams) for h, _ in stop_configs]
        if fixed_epochs:
            tasks.extend(delayed(_cv_cann_checkpoints)(h, fixed_epochs, args.seed, train, prepared_folds, fold_gams) for h in ckpt_archs)
        results = Parallel(n_jobs=args.jobs)(tasks)
        by_config: dict[tuple[tuple[int, ...], int], tuple[dict, np.ndarray, np.ndarray]] = {}
        for cfg, res in zip(stop_configs, results[:len(stop_configs)]):
            by_config[cfg] = res
        for ckpt_map in results[len(stop_configs):]:
            by_config.update(ckpt_map)
        grid = pd.DataFrame([by_config[cfg][0] for cfg in configs])
        grid.to_csv(paths["grid"], sep=";", index=False, encoding="utf-8")
    best = grid.loc[grid["dev_cv"].idxmin()]
    hidden, epochs = tuple(int(h) for h in str(best["architecture"]).split("-")), int(best["epoques"])
    print(f"CANN retenu : couches={hidden}, époques={epochs}, déviance 5-CV={best['dev_cv']:.6f}", flush=True)
    if not reuse and (hidden, epochs) in by_config:
        _, best_cann_oof, best_cann_fids = by_config[(hidden, epochs)]
        best_cv = build_cv_report([float(best[f"pli_{k + 1}"]) for k in range(5)])
        save_cached_oof_cv(
            cache_dir,
            "CANN",
            build_cv_signature(train, _cann(hidden, epochs, args.seed), _transformers(), n_splits=5, random_state=42),
            best_cv,
            oof_predictions=best_cann_oof,
            fold_ids=best_cann_fids,
        )
    _plot_grid(grid, gam_cv.mean_score, os.path.join(args.outdir, "fig_cann_grille.png"))

    # 2. Lecture de la correction sur le dernier pli, tenu à l'écart.
    if reuse:
        importance = pd.read_csv(paths["imp"], sep=";", encoding="utf-8")
        inter = pd.read_csv(paths["inter"], sep=";", encoding="utf-8")
    else:
        importance, inter = _read_correction(train, hidden, epochs, args.seed, args.outdir, prepared_folds=prepared_folds, fold_gams=fold_gams)

    # 3. Sélection pas à pas du nouveau GAM.
    current, current_folds, steps = GAM_FINAL, np.array(gam_cv.fold_scores), []
    pending = _candidates(current, importance, inter, prepared)
    for step in range(1, 6):
        if not pending:
            break
        print(f"Étape {step} : {len(pending)} candidats", flush=True)
        current_glm = current.glm().fit(prepared)
        results = Parallel(n_jobs=args.jobs)(
            delayed(_evaluate)(lab, cand, current, current_folds, train, prepared, prepared_folds, current_glm)
            for lab, cand in pending
        )
        for r in results:
            steps.append({"etape": step, **{k: v for k, v in r.items() if k not in ("folds", "spec")}})
        kept = [r for r in results if r["garde"]]
        if not kept:
            break
        winner = max(kept, key=lambda r: r["gain_cv"])
        current, current_folds = winner["spec"], winner["folds"]
        print(f"-> ajouté : {winner['terme']} (déviance 5-CV {winner['dev_cv']:.6f})", flush=True)
        pending = _candidates(current, importance, inter, prepared)
    pd.DataFrame(steps).to_csv(os.path.join(args.outdir, "selection_gam2.csv"), sep=";", index=False, encoding="utf-8")
    gam2_spec = current

    # 4. Comparaison hors pli.
    ids = [r.policy_id for r in train]
    y, e = train.column_array("claim_number"), train.column_array("admi_risk_exposure")
    lift_path = os.path.join(args.lift_dir, "predictions_frequence.csv")
    if args.lift_dir == "outputs/frequence_lift" and not os.path.exists(lift_path):
        sibling_lift = Path(args.outdir).resolve().parent / "frequence_lift" / "predictions_frequence.csv"
        if sibling_lift.exists():
            lift_path = str(sibling_lift)
    lift_preds = pd.read_csv(lift_path, sep=";", encoding="utf-8") if os.path.exists(lift_path) else None
    if lift_preds is not None and lift_preds["id"].tolist() == ids:
        oof = {"GLM": lift_preds["hors_pli__GLM"].to_numpy(), "GAM_final": lift_preds["hors_pli__GAM"].to_numpy()}
    else:
        oof = {
            "GLM": cached_out_of_fold(GAM_FINAL.glm(), train, cache_dir=cache_dir, model_key="M_final", n_splits=5, transformers=_transformers(), random_state=42, prepared_folds=prepared_folds)[0],
            "GAM_final": gam_oof,
        }
    if best_cann_oof is not None:
        oof["CANN"] = best_cann_oof
    else:
        oof["CANN"] = cached_out_of_fold(_cann(hidden, epochs, args.seed), train, cache_dir=cache_dir, model_key="CANN", n_splits=5, transformers=_transformers(), random_state=42, prepared_folds=prepared_folds)[0]
    # La forme finale du GAM_2 est fixée par run_frequency_gam2_checks.py, à partir de la sélection ci-dessus.
    from run_frequency_gam2_checks import GAM_2_FINAL, GAM_2_START

    # Comparaison champ par champ : ce script, lancé directement, et le module importé ont chacun leur classe GamSpec.
    def _fields(spec: GamSpec) -> tuple:
        return spec.features, spec.kept, spec.interactions, tuple(t.name for t in spec.smooth)

    if _fields(gam2_spec) != _fields(GAM_2_START):
        print("ATTENTION : la sélection diffère du point de départ de run_frequency_gam2_checks.py ; relancer ce script.", flush=True)
    oof["GAM_2"] = cached_out_of_fold(GAM_2_FINAL.spec.gam(), train, cache_dir=cache_dir, model_key="GAM_2", n_splits=5, transformers=GAM_2_FINAL.transformers(), random_state=42)[0]
    rows = []
    for name, mu in oof.items():
        row = {"modele": name, **lift_summary(y, mu, e)}
        if name != "GLM":
            row["gini_ordonne_vs_glm"], row["gini_ordonne_glm_vs_modele"] = ordered_gini(y, oof["GLM"], mu), ordered_gini(y, mu, oof["GLM"])
        if name not in ("GLM", "GAM_final"):
            row["gini_ordonne_vs_gam"], row["gini_ordonne_gam_vs_modele"] = ordered_gini(y, oof["GAM_final"], mu), ordered_gini(y, mu, oof["GAM_final"])
        rows.append(row)
    comparison = pd.DataFrame(rows)
    gam2_spec = GAM_2_FINAL.spec
    gam2 = gam2_spec.gam().fit(GAM_2_FINAL.prepare(train))
    summary = gam2.diagnostics_summary()
    comparison.attrs["gam2"] = {k: summary[k] for k in ("edf_total", "aic", "bic", "deviance", "phi_pearson")}
    comparison.to_csv(os.path.join(args.outdir, "comparaison_cann_gam2.csv"), sep=";", index=False, encoding="utf-8")
    print(comparison.round(6).to_string(index=False))
    print("GAM_2 :", {k: round(float(v), 3) for k, v in comparison.attrs["gam2"].items()}, flush=True)
    print("GAM_2 variables :", gam2_spec.features, "modalités restreintes :", dict(gam2_spec.kept), "interactions :", gam2_spec.interactions, "lisses :", [t.name for t in gam2_spec.smooth], flush=True)
    pd.DataFrame(gam2.smooth_summary()).to_csv(os.path.join(args.outdir, "gam2_termes_lisses.csv"), sep=";", index=False, encoding="utf-8")
    _plot_new_smooths(gam2, {t.name for t in DEFAULT_SMOOTH_TERMS}, os.path.join(args.outdir, "fig_gam2_nouveaux_effets.png"))
    pd.DataFrame({"id": ids, "hors_pli__CANN": oof["CANN"], "hors_pli__GAM_2": oof["GAM_2"]}).to_csv(os.path.join(args.outdir, "predictions_hors_pli_cann_gam2.csv"), sep=";", index=False, encoding="utf-8")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
