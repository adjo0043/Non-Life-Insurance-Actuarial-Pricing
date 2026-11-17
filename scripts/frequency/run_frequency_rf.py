"""Calibre la forêt aléatoire de fréquence, la compare au GLM M_final en validation croisée et trace ses effets.

Usage :
    python scripts/frequency/run_frequency_rf.py -i Data/sample_auto_ulb.csv -o outputs/frequence_rf [--with-gam]

Sorties : grille hors sac, scores par pli, tableau comparatif, importance, trajectoire hors sac et figures.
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

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.base import cumulative_phase_features  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import cached_cross_validate, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import cross_validate_model, prepare_cv_folds  # noqa: E402
from actuarial_pricing.preprocessing.transformers import (  # noqa: E402
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    QuantileClipper,
    UpperBoundCapper,
)

PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
# Spécification de M_final (identique à run_frequency_gam.py).
M_FINAL_FEATURES: tuple[str, ...] = (
    "driv_m_age", "driv_y_add_flg", "driv_y_age", "veh_age", "veh_fuel", "veh_use",
    "cont_seniority", "veh_years_claim_free", "flg_missing_ycf", "geo_postcode_2digits",
)
M_FINAL_KEPT_LEVELS: dict[str, tuple[str, ...]] = {
    "geo_postcode_2digits": ("10", "11", "12", "20", "21", "41", "44", "60", "62"),
    "veh_fuel": ("petrol",),
    "veh_use": ("professional",),
}
INTERACTIONS = (("driv_m_age", "veh_age"),)
# Variables de la phase 3 et indicateurs. Les années sans sinistre valent l'âge du véhicule là où elles sont
# renseignées : seule leur disponibilité est gardée, par l'indicateur. L'exercice est ajouté par le modèle.
RF_FEATURES_WITH_YCF: tuple[str, ...] = cumulative_phase_features(PHASE) + ("flg_driv_m_age", "flg_veh_age", "flg_missing_ycf")
RF_FEATURES: tuple[str, ...] = tuple(f for f in RF_FEATURES_WITH_YCF if f != "veh_years_claim_free")
MTRY_GRID: tuple[int, ...] = (2, 3, 4, 6, 9, 13, 18)
NODESIZE_GRID: tuple[int, ...] = (100, 250, 500, 1000, 2500, 5000)
PDP_TERMS = {"driv_m_age": (49.0, "Âge du conducteur principal (ans)"), "veh_age": (6.0, "Âge du véhicule (ans)"), "cont_seniority": (3.0, "Ancienneté du contrat (ans)")}


def _transformers() -> list:
    """Renvoie la chaîne de prétraitement réajustée dans chaque pli."""
    return [DriverAgeCapper(18, 80), QuantileClipper(), UpperBoundCapper({"veh_age": 25}), CategoryHarmonizer(min_exposure=100.0), MissingValueImputer()]


def _rf(mtry: int, nodesize: int, n_trees: int, seed: int, *, features: tuple[str, ...] = RF_FEATURES, oob: bool = True) -> PoissonRandomForestFrequencyModel:
    """Construit une forêt de fréquence."""
    return PoissonRandomForestFrequencyModel(PHASE, features, n_estimators=n_trees, max_features=mtry, min_samples_leaf=nodesize, compute_oob=oob, random_state=seed, include_risk_year=True)


def _oob_grid(prepared: PolicyDataset, n_trees: int, seed: int) -> pd.DataFrame:
    """Calcule l'erreur hors sac pour chaque couple (mtry, nodesize)."""
    rows = []
    for nodesize in NODESIZE_GRID:
        for mtry in MTRY_GRID:
            start = time.time()
            fm = _rf(mtry, nodesize, n_trees, seed).fit(prepared)
            rows.append({"mtry": mtry, "nodesize": nodesize, "dev_oob": fm._backend["oob_mean_deviance"], "balance": fm._backend["balance_factor"], "temps_s": time.time() - start})
            print(f"mtry={mtry:2d}  nodesize={nodesize:5d}  déviance hors sac={rows[-1]['dev_oob']:.6f}  ({rows[-1]['temps_s']:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def _cv_row(
    name: str,
    model,
    train: PolicyDataset,
    prepared: PolicyDataset,
    *,
    prepared_folds=None,
    cache_dir=None,
    model_key: str | None = None,
    ignore_hyperparams: frozenset[str] = frozenset(),
) -> tuple[dict, object]:
    """Ajuste un modèle sur train, l'évalue en validation croisée et renvoie sa ligne de tableau."""
    start = time.time()
    fm = model.fit(prepared)
    if cache_dir is not None and model_key is not None:
        cv = cached_cross_validate(
            model,
            train,
            cache_dir=cache_dir,
            model_key=model_key,
            n_splits=5,
            transformers=_transformers(),
            random_state=42,
            prepared_folds=prepared_folds,
            ignore_hyperparams=ignore_hyperparams,
        )
    else:
        cv = cross_validate_model(model, train, n_splits=5, transformers=_transformers(), prepared_folds=prepared_folds)
    be = fm._backend
    row = {
        "modele": name, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
        "balance": float(prepared.column_array("claim_number").sum() / fm.predict(prepared).sum()),
        "dev_train": be.get("train_mean_deviance", be.get("mean_deviance", np.nan)),
        "dev_oob": be.get("oob_mean_deviance", np.nan), "temps_s": time.time() - start,
        **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)},
    }
    print(f"{name} : déviance 5-CV = {cv.mean_score:.6f}  plis = {[round(s, 6) for s in cv.fold_scores]}", flush=True)
    return row, fm


def _plot_importance(table: pd.DataFrame, path: str) -> None:
    """Trace l'importance des variables par permutation."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.barh(t["feature"], t["importance"] * 1e4, color="#0072B2")
    ax.set_xlabel("Hausse de la déviance moyenne hors sac (x 10^-4)")
    ax.axvline(0.0, color="#222222", lw=0.8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_oob_path(path_df: pd.DataFrame, path: str) -> None:
    """Trace l'erreur hors sac en fonction du nombre d'arbres."""
    d = path_df[path_df["oob_share"] >= 0.999]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(d["n_trees"], d["oob_mean_deviance"], color="#0072B2", lw=1.6)
    ax.set_xlabel("Nombre d'arbres B")
    ax.set_ylabel("Déviance moyenne hors sac")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_pdp(rf: PoissonRandomForestFrequencyModel, glm: PoissonGLMFrequencyModel, data: PolicyDataset, path: str, label: str = "Forêt aléatoire (dépendance partielle)") -> None:
    """Trace la dépendance partielle d'un modèle d'arbres face à l'effet du GLM M_final."""
    coef = glm.coefficients
    expo = data.column_array("admi_risk_exposure")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    plt.subplots_adjust(wspace=0.28)
    for ax, (col, (ref, xlabel)) in zip(axes, PDP_TERMS.items()):
        vals = data.column_array(col)
        grid = np.arange(vals.min(), vals.max() + 1.0)
        pdp = rf.partial_dependence(data, col, grid.tolist())
        ref_freq = float(pdp.loc[pdp["value"] == ref, "annual_frequency"].iloc[0])
        ax2 = ax.twinx()
        ax2.hist(vals, bins=np.arange(vals.min() - 0.5, vals.max() + 1.5), weights=expo, color="#56B4E9", alpha=0.25)
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(grid, pdp["annual_frequency"] / ref_freq, color="#0072B2", lw=2, label=label)
        eta = coef[col] * (grid - ref)
        if col == "driv_m_age":
            eta = eta + coef.get("driv_m_age_sq_centered", 0.0) * (((grid - 49) / 10) ** 2 - ((ref - 49) / 10) ** 2)
        ax.plot(grid, np.exp(eta), "--", color="#D55E00", lw=1.6, label="GLM M_final")
        ax.axhline(1.0, color="#222222", lw=0.8)
        ax.axvline(ref, color="#7F7F7F", lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"Relativité (réf. {ref:g} ans)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Calibre la forêt par l'erreur hors sac, la compare en validation croisée et trace ses effets."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_rf")
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-gam", action="store_true", help="refait aussi la validation croisée du GAM")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared = train
    for tr in _transformers():
        prepared = tr.fit(prepared).transform_dataset(prepared)
    grid = _oob_grid(prepared, args.trees, args.seed)
    grid.to_csv(os.path.join(args.outdir, "grille_rf_oob.csv"), sep=";", index=False, encoding="utf-8")
    best = grid.loc[grid["dev_oob"].idxmin()]
    mtry, nodesize = int(best["mtry"]), int(best["nodesize"])
    print(f"Forêt retenue : mtry={mtry}, nodesize={nodesize}", flush=True)
    common = dict(features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS, kept_category_levels=M_FINAL_KEPT_LEVELS)
    rf_champ_key = f"RF (mtry={mtry}, nodesize={nodesize})"
    models = {"M_final (GLM)": PoissonGLMFrequencyModel(PHASE, include_quadratic_age=True, **common)}
    if args.with_gam:
        models["GAM_final"] = PoissonGAMFrequencyModel(PHASE, **common)
    models[rf_champ_key] = _rf(mtry, nodesize, args.trees, args.seed)
    models["RF, variables de M_final"] = _rf(min(mtry, len(M_FINAL_FEATURES) + 1), nodesize, args.trees, args.seed, features=M_FINAL_FEATURES)
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)
    cache_map = {
        "M_final (GLM)": ("M_final", frozenset()),
        "GAM_final": ("GAM_final", frozenset()),
        rf_champ_key: ("RF", frozenset({"compute_oob"})),
    }
    rows, fitted = [], {}
    for name, model in models.items():
        m_key, ig = cache_map.get(name, (None, frozenset()))
        row, fitted[name] = _cv_row(
            name, model, train, prepared,
            prepared_folds=prepared_folds, cache_dir=cache_dir, model_key=m_key, ignore_hyperparams=ig,
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(os.path.join(args.outdir, "comparaison_rf.csv"), sep=";", index=False, encoding="utf-8")
    rf = fitted[f"RF (mtry={mtry}, nodesize={nodesize})"]
    importance = rf.permutation_importance(prepared, random_state=args.seed)
    print(importance.round(6).to_string(index=False))
    importance.to_csv(os.path.join(args.outdir, "importance_rf.csv"), sep=";", index=False, encoding="utf-8")
    path_df = rf.oob_deviance_path(prepared)
    path_df.to_csv(os.path.join(args.outdir, "trajectoire_oob_rf.csv"), sep=";", index=False, encoding="utf-8")
    _plot_importance(importance, os.path.join(args.outdir, "fig_rf_importance.png"))
    _plot_oob_path(path_df, os.path.join(args.outdir, "fig_rf_oob_arbres.png"))
    _plot_pdp(rf, fitted["M_final (GLM)"], prepared, os.path.join(args.outdir, "fig_rf_dependance_partielle.png"))
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
