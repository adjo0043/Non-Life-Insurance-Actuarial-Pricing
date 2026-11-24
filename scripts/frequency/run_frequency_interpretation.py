"""Compare les dépendances partielles des modèles de fréquence, leur importance par permutation et le rapport réel sur attendu.

Usage :
    python scripts/frequency/run_frequency_interpretation.py -i Data/sample_auto_ulb.csv -o outputs/frequence_interpretation

Sorties : dependances_partielles.csv, importance_permutation.csv, reel_attendu.csv et figures.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import dataclasses
import os
import sys
import time
from pathlib import Path
from typing import Any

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

from _common import _transformers  # noqa: E402
from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.validation import _poisson_deviance, prepare_cv_folds  # noqa: E402
from run_frequency_gam2_checks import GAM_2_FINAL  # noqa: E402
from run_game_audit import _models as _kept_models, _out_of_fold  # noqa: E402

# Couleurs et marqueurs fixes pour les modèles conservés (5 familles + variante GAM_2).
STYLE = {
    "GLM": ("#2a78d6", "o"),
    "GAM": ("#eb6834", "s"),
    "Forêt": ("#1baf7a", "^"),
    "GBM": ("#eda100", "D"),
    "Réseau": ("#e87ba4", "v"),
}
COLORS = {
    "GLM": "#0b0b0b",
    "GAM_final": "#2a78d6",
    "GAM_2": "#1baf7a",
    "Forêt": "#4a3aa8",
    "GBM": "#e0a100",
    "Réseau": "#d6336c",
}
AVE_STYLE = {
    "GLM": ("#2a78d6", "o"),
    "GAM_final": ("#eb6834", "s"),
    "GAM_2": ("#4a3aa8", "P"),
    "Forêt": ("#1baf7a", "^"),
    "GBM": ("#eda100", "D"),
    "Réseau": ("#e87ba4", "v"),
}


def _prepare(data: PolicyDataset, fit_on: PolicyDataset) -> PolicyDataset:
    """Applique la chaîne de prétraitement ajustée sur fit_on."""
    out, ref = data, fit_on
    for tr in _transformers():
        fitted = tr.fit(ref)
        out, ref = fitted.transform_dataset(out), fitted.transform_dataset(ref)
    return out


def _five_models(seed: int, outputs: str) -> dict:
    """Construit les cinq familles principales de modèles (GLM, GAM, Forêt, GBM, Réseau)."""
    all_models = _kept_models(seed, outputs)
    return {
        "GLM": all_models["GLM"][0],
        "GAM": all_models["GAM_final"][0],
        "Forêt": all_models["Forêt"][0],
        "GBM": all_models["GBM"][0],
        "Réseau": all_models["Réseau"][0],
    }

# Variable : (emplacement dans l'enregistrement, libellé, grille).
TERMS = {
    "driv_m_age": ("driver", "Âge du conducteur principal (ans)", np.arange(18, 81, 2)),
    "veh_age": ("vehicle", "Âge du véhicule (ans)", np.arange(0, 26)),
    "cont_seniority": (None, "Ancienneté du contrat (ans)", np.arange(0, 31)),
    "veh_years_claim_free": ("vehicle", "Années sans sinistre", None),
    "veh_power": ("vehicle", "Puissance du véhicule (kW)", None),
}
N_ROWS = 5000
# Variable permutée : (emplacement dans l'enregistrement, champs échangés ensemble).
PERMUTED = {
    "driv_m_age": ("driver", ("driv_m_age",)), "second conducteur": ("driver", ("driv_y_add_flg", "driv_y_age")),
    "veh_age": ("vehicle", ("veh_age",)), "veh_power": ("vehicle", ("veh_power",)), "veh_value": ("vehicle", ("veh_value",)),
    "veh_weight": ("vehicle", ("veh_weight",)), "veh_seats": ("vehicle", ("veh_seats",)), "veh_fuel": ("vehicle", ("veh_fuel",)),
    "veh_make": ("vehicle", ("veh_make",)), "veh_type": ("vehicle", ("veh_type",)), "veh_use": ("vehicle", ("veh_use",)),
    "veh_years_claim_free": ("vehicle", ("veh_years_claim_free",)), "cont_seniority": (None, ("cont_seniority",)),
    "geo_postcode_2digits": (None, ("geo_postcode_2digits",)), "admi_risk_year": (None, ("admi_risk_year",)),
}
AVE_VARIABLES = {"veh_type": "Type de véhicule", "veh_power": "Puissance du véhicule (kW)", "veh_weight": "Poids du véhicule (kg)"}
AVE_CLASSES = 8
INK, MUTED = "#0b0b0b", "#52514e"


def _with_value(data: PolicyDataset, feature: str, value: float) -> PolicyDataset:
    """Renvoie une copie des polices où la variable vaut value partout ; les indicateurs d'origine sont conservés."""
    part = TERMS[feature][0]
    records = []
    for r in data:
        if part is None:
            records.append(dataclasses.replace(r, **{feature: type(getattr(r, feature))(value)}))
        else:
            inner = getattr(r, part)
            old = getattr(inner, feature)
            new = int(round(value)) if isinstance(old, int) else float(value)
            records.append(dataclasses.replace(r, **{part: dataclasses.replace(inner, **{feature: new})}))
    out = PolicyDataset._from_trusted(records)
    out._propagate_unchanged_from(data, frozenset({feature}))
    return out


_PERMUTE_PAIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "driv_m_age": ("driv_m_age", "flg_driv_m_age"),
    "second conducteur": ("driv_y_add_flg", "driv_y_age"),
    "driv_y_add_flg": ("driv_y_add_flg", "driv_y_age"),
    "veh_age": ("veh_age", "flg_veh_age"),
    "veh_years_claim_free": ("veh_years_claim_free", "flg_missing_ycf"),
}


def _with_value_fast(dataset: PolicyDataset, feature: str, value: float) -> PolicyDataset:
    """Version colonnaire rapide de _with_value utilisant _with_col_overrides."""
    arr = dataset.column_array(feature)
    val = int(round(value)) if arr.dtype.kind in "iu" else float(value)
    return dataset._with_col_overrides({feature: np.full(dataset.size(), val, dtype=arr.dtype)})


def _permuted_prepared(dataset: PolicyDataset, variable: str, order: np.ndarray) -> PolicyDataset:
    """Version colonnaire post-transformation de _permuted conservant les indicateurs couplés."""
    cols = _PERMUTE_PAIRED_COLUMNS.get(variable, (variable,))
    overrides = {col: dataset.column_array(col)[order] for col in cols}
    return dataset._with_col_overrides(overrides)


def _grid(sample: PolicyDataset, feature: str) -> np.ndarray:
    """Grille de la variable : celle fixée, sinon 30 quantiles entre 1 % et 99 %."""
    fixed = TERMS[feature][2]
    if fixed is not None:
        return fixed
    values = sample.column_array(feature).astype(float)
    values = values[np.isfinite(values)]
    return np.unique(np.round(np.quantile(values, np.linspace(0.01, 0.99, 30))))


def _permuted(data: PolicyDataset, name: str, order: np.ndarray) -> PolicyDataset:
    """Renvoie les polices où la variable de chaque police est remplacée par celle de la police order[i]."""
    part, fields = PERMUTED[name]
    records = []
    for r, j in zip(data, order):
        donor = data[int(j)]
        if part is None:
            records.append(dataclasses.replace(r, **{f: getattr(donor, f) for f in fields}))
        else:
            records.append(dataclasses.replace(r, **{part: dataclasses.replace(getattr(r, part), **{f: getattr(getattr(donor, part), f) for f in fields})}))
    return PolicyDataset._from_trusted(records)


def _transform(fitted_chain: list, data: PolicyDataset) -> PolicyDataset:
    """Applique une chaîne de prétraitement déjà ajustée."""
    for tr in fitted_chain:
        data = tr.transform_dataset(data)
    return data


def _eval_perm_fold(
    k: int,
    fit_commune: PolicyDataset,
    val_commune: PolicyDataset,
    fit_gam2: PolicyDataset,
    val_gam2: PolicyDataset,
    models: Mapping[str, Any],
    chain_of: Mapping[str, str],
    seed: int,
) -> list[dict[str, Any]]:
    """Calcule la hausse de déviance par permutation des variables sur un pli."""
    start = time.time()
    y = val_commune.column_array("claim_number")
    fit_parts = {"commune": fit_commune, "gam2": fit_gam2}
    base_data = {"commune": val_commune, "gam2": val_gam2}
    fitted = {name: model.fit(fit_parts[chain_of[name]]) for name, model in models.items()}
    base = {name: _poisson_deviance(y, m.predict(base_data[chain_of[name]])) for name, m in fitted.items()}
    fold_rows: list[dict[str, Any]] = []
    for j, variable in enumerate(PERMUTED):
        order = np.random.default_rng([seed, k, j]).permutation(val_commune.size())
        data = {key: _permuted_prepared(ds, variable, order) for key, ds in base_data.items()}
        for name, m in fitted.items():
            fold_rows.append(
                {
                    "modele": name,
                    "variable": variable,
                    "pli": k,
                    "importance": _poisson_deviance(y, m.predict(data[chain_of[name]])) - base[name],
                }
            )
    print(f"pli {k + 1} : importance calculée en {time.time() - start:.0f} s", flush=True)
    return fold_rows


def permutation_importance_cv(
    train: PolicyDataset,
    seed: int,
    outputs: str,
    *,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Mesure, pour les modèles conservés, la hausse de déviance hors pli quand une variable est permutée.

    Args:
        train: Polices de train brutes.
        seed: Graine des modèles et des permutations.
        outputs: Dossier des sorties des autres scripts, où sont lus les réglages retenus.
        n_jobs: Nombre de plis traités en parallèle (``1`` pour séquentiel).

    Returns:
        Tableau modele, variable, pli, importance (hausse de la déviance moyenne du pli).
    """
    models = {name: model for name, (model, _) in _kept_models(seed, outputs).items()}
    chain_of = {name: "gam2" if name == "GAM_2" else "commune" for name in models}
    prepared_folds_commune = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    prepared_folds_gam2 = prepare_cv_folds(train, n_splits=5, transformers=GAM_2_FINAL.transformers(), random_state=42)
    if n_jobs == 1:
        fold_lists = [
            _eval_perm_fold(
                k,
                prepared_folds_commune[k][0],
                prepared_folds_commune[k][1],
                prepared_folds_gam2[k][0],
                prepared_folds_gam2[k][1],
                models,
                chain_of,
                seed,
            )
            for k in range(5)
        ]
    else:
        fold_lists = Parallel(n_jobs=n_jobs)(
            delayed(_eval_perm_fold)(
                k,
                prepared_folds_commune[k][0],
                prepared_folds_commune[k][1],
                prepared_folds_gam2[k][0],
                prepared_folds_gam2[k][1],
                models,
                chain_of,
                seed,
            )
            for k in range(5)
        )
    rows = [row for fold_rows in fold_lists for row in fold_rows]
    return pd.DataFrame(rows)


def _plot_importance(table: pd.DataFrame, path: str) -> None:
    """Un panneau par modèle : hausse moyenne de déviance par variable, avec l'étendue entre les plis."""
    mean = table.groupby(["modele", "variable"])["importance"].agg(["mean", "min", "max"]).reset_index()
    order = mean.groupby("variable")["mean"].mean().sort_values().index.tolist()
    names = list(COLORS)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4), sharex=True)
    plt.subplots_adjust(wspace=0.08, hspace=0.18)
    y = np.arange(len(order))
    for ax, name in zip(axes.flat, names):
        sub = mean[mean["modele"] == name].set_index("variable").reindex(order)
        ax.barh(y, 1e4 * sub["mean"], color=COLORS[name], height=0.62)
        ax.hlines(y, 1e4 * sub["min"], 1e4 * sub["max"], color=INK, lw=1.0)
        ax.axvline(0.0, color=MUTED, lw=0.8)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_yticks(y, order if ax in axes[:, 0] else [""] * len(order), fontsize=8)
        _style(ax)
    for ax in axes[1, :]:
        ax.set_xlabel("Hausse de la déviance hors pli (x 10^-4)", fontsize=9)
    fig.text(
        0.5,
        -0.02,
        "Barre : moyenne des 5 plis. Trait : minimum et maximum entre les plis. Une variable absente d'un modèle a une importance nulle.",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def observed_over_expected(train: PolicyDataset, outputs: str, *, seed: int = 42) -> pd.DataFrame:
    """Calcule le rapport sinistres observés sur sinistres prédits hors pli, par classe de trois variables du véhicule.

    Args:
        train: Polices de train brutes.
        outputs: Dossier des sorties des autres scripts, contenant le cache OOF ``.cache_oof``.
        seed: Graine des modèles pour la résolution de la signature du cache.

    Returns:
        Tableau variable, classe, modele, sinistres, rapport, demi_largeur (bruit d'échantillonnage à 95 %).
    """
    cols: dict[str, np.ndarray] = {}
    for name, (model, transformers) in _kept_models(seed, outputs).items():
        oof = _out_of_fold(train, name, outputs, model=model, transformers=transformers, seed=seed)
        if oof is not None:
            cols[name] = oof
    if not cols:
        return pd.DataFrame()
    y, e = train.column_array("claim_number"), train.column_array("admi_risk_exposure")
    rows = []
    for variable in AVE_VARIABLES:
        values = train.column_array(variable)
        if values.dtype.kind in "US":
            groups, labels = values, sorted(set(values.tolist()))
        else:
            order = np.argsort(values, kind="mergesort")
            share = np.cumsum(e[order]) / e.sum()
            cuts = np.unique([values[order][np.searchsorted(share, q)] for q in np.linspace(0, 1, AVE_CLASSES + 1)[1:-1]])
            codes = np.searchsorted(cuts, values, side="right")
            bounds = [values.min(), *cuts, values.max()]
            labels = [f"{bounds[i]:.0f} à {bounds[i + 1]:.0f}" for i in range(len(bounds) - 1)]
            groups = np.array(labels, dtype=object)[codes]
        for label in labels:
            m = groups == label
            for name, mu in cols.items():
                rows.append({"variable": variable, "classe": label, "modele": name, "exposition": e[m].sum(), "sinistres": y[m].sum(),
                             "rapport": y[m].sum() / mu[m].sum(), "demi_largeur": 1.96 / np.sqrt(y[m].sum())})
    return pd.DataFrame(rows)


def _plot_observed_over_expected(table: pd.DataFrame, path: str) -> None:
    """Un panneau par variable : rapport observé sur prédit de chaque modèle, et bruit d'échantillonnage autour de 1."""
    present = list(dict.fromkeys(table["modele"]))
    style = {name: AVE_STYLE[name] for name in present if name in AVE_STYLE}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1, 2.2, 2.2]})
    plt.subplots_adjust(wspace=0.2)
    for ax, variable in zip(axes, AVE_VARIABLES):
        sub = table[table["variable"] == variable]
        labels = list(dict.fromkeys(sub["classe"]))
        x = np.arange(len(labels))
        noise = sub.drop_duplicates("classe").set_index("classe").loc[labels, "demi_largeur"].to_numpy()
        if len(x) < 3:
            for k, half in zip(x, noise):
                ax.fill_between([k - 0.35, k + 0.35], 1 - half, 1 + half, color="#c9c8c3", alpha=0.45, label="Bruit d'échantillonnage (95 %)" if k == 0 else None)
        else:
            ax.fill_between(x, 1 - noise, 1 + noise, color="#c9c8c3", alpha=0.45, label="Bruit d'échantillonnage (95 %)")
        offset_center = 0.5 * (len(style) - 1)
        for k, (name, (color, marker)) in enumerate(style.items()):
            r = sub[sub["modele"] == name].set_index("classe").loc[labels, "rapport"]
            ax.plot(x + 0.06 * (k - offset_center), r, marker=marker, color=color, ms=5, lw=0.0 if len(x) < 3 else 1.0, label=name)
        ax.axhline(1.0, color=MUTED, lw=0.8)
        ax.set_xticks(x, labels, fontsize=7.5, rotation=0 if len(x) < 3 else 30, ha="center" if len(x) < 3 else "right")
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.set_xlabel(AVE_VARIABLES[variable], fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Sinistres observés / sinistres prédits hors pli", fontsize=9)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=len(style) + 1, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _style(ax: plt.Axes) -> None:
    """Grille discrète et axes sobres."""
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def main() -> None:
    """Ajuste les cinq modèles, calcule leurs dépendances partielles et trace la figure."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_interpretation")
    parser.add_argument("--rf-dir", default="outputs/frequence_rf")
    parser.add_argument("--gbm-dir", default="outputs/frequence_gbm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1, help="nombre de plis évalués en parallèle pour l'importance par permutation")
    parser.add_argument("--reuse", action="store_true", help="relit dependances_partielles.csv et importance_permutation.csv s'ils existent")
    parser.add_argument("--outputs", default="outputs", help="dossier des sorties des autres scripts")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared = _prepare(train, train)
    idx = np.sort(np.random.default_rng(args.seed).choice(prepared.size(), size=N_ROWS, replace=False))
    sample = prepared.subset_by_indices(idx)
    csv_path = os.path.join(args.outdir, "dependances_partielles.csv")
    if args.reuse and os.path.exists(csv_path):
        pdp = pd.read_csv(csv_path, sep=";", encoding="utf-8")[["feature", "value", "model", "annual_frequency"]]
    else:
        fitted = {}
        for name, model in _five_models(args.seed, args.outputs).items():
            start = time.time()
            fitted[name] = model.fit(prepared)
            print(f"{name:7s} ajusté en {time.time() - start:.0f} s", flush=True)
        sample_unit = sample.with_exposure(1.0)
        rows = []
        for feature in TERMS:
            for value in _grid(sample, feature):
                modified = _with_value_fast(sample_unit, feature, float(value))
                for name, model in fitted.items():
                    rows.append({"feature": feature, "value": float(value), "model": name, "annual_frequency": float(model.predict(modified).mean())})
            print(f"{feature} : dépendance partielle calculée", flush=True)
        pdp = pd.DataFrame(rows)
    references = {f: float(np.median(sample.column_array(f)[np.isfinite(sample.column_array(f))])) for f in TERMS}
    references.update({"driv_m_age": 49.0, "veh_age": 6.0, "cont_seniority": 3.0})
    pdp["reference"] = pdp["feature"].map(references)
    # Fréquence au point de référence, interpolée linéairement si ce point n'est pas sur la grille.
    ref_freq = {key: float(np.interp(references[key[0]], g["value"], g["annual_frequency"])) for key, g in pdp.groupby(["feature", "model"])}
    pdp["relativity"] = [r.annual_frequency / ref_freq[(r.feature, r.model)] for r in pdp.itertuples()]
    pdp.to_csv(csv_path, sep=";", index=False, encoding="utf-8")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    plt.subplots_adjust(wspace=0.42, hspace=0.38)
    for ax, feature in zip(axes.flat, TERMS):
        values = sample.column_array(feature).astype(float)
        grid = _grid(sample, feature)
        ax2 = ax.twinx()
        ax2.hist(values[(values >= grid.min()) & (values <= grid.max())], bins=30, color="#9ec5f4", alpha=0.35)
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for name, (color, marker) in STYLE.items():
            sub = pdp[(pdp["feature"] == feature) & (pdp["model"] == name)]
            ax.plot(sub["value"], sub["relativity"], color=color, lw=2, ls="--" if name == "GLM" else "-", label=name)
        ax.axhline(1.0, color=MUTED, lw=0.8)
        ax.axvline(references[feature], color=MUTED, lw=0.8, ls=":")
        ax.set_xlabel(TERMS[feature][1], fontsize=9)
        ax.set_ylabel(f"Relativité (réf. {references[feature]:g})", fontsize=9)
        _style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    ax = axes[1, 2]
    rf = pd.read_csv(os.path.join(args.rf_dir, "importance_rf.csv"), sep=";", encoding="utf-8").set_index("feature")["importance_pct"]
    gbm = pd.read_csv(os.path.join(args.gbm_dir, "influence_gbm.csv"), sep=";", encoding="utf-8").set_index("feature")["relative_influence"]
    order = (rf.add(gbm, fill_value=0.0)).sort_values(ascending=False).index[:10][::-1]
    y = np.arange(len(order))
    ax.barh(y + 0.2, gbm.reindex(order).fillna(0.0), height=0.38, color=STYLE["GBM"][0], label="GBM : influence relative")
    ax.barh(y - 0.2, rf.reindex(order).fillna(0.0), height=0.38, color=STYLE["Forêt"][0], label="Forêt : permutation hors sac")
    ax.set_yticks(y, order, fontsize=8)
    ax.set_xlabel("Part de l'importance (%)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _style(ax)
    fig.savefig(os.path.join(args.outdir, "fig_interpretation_frequence.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary = pdp.pivot_table(index=["feature", "value"], columns="model", values="relativity")
    print(summary.xs("driv_m_age", level="feature").iloc[[0, 1, -1]].round(3).to_string())

    importance_path = os.path.join(args.outdir, "importance_permutation.csv")
    if args.reuse and os.path.exists(importance_path):
        importance = pd.read_csv(importance_path, sep=";", encoding="utf-8")
    else:
        importance = permutation_importance_cv(train, args.seed, args.outputs, n_jobs=args.jobs)
        importance.to_csv(importance_path, sep=";", index=False, encoding="utf-8")
    _plot_importance(importance, os.path.join(args.outdir, "fig_importance_permutation.png"))
    print("\nHausse de déviance hors pli par permutation (x 10^-4, moyenne des plis) :")
    print((1e4 * importance.pivot_table(index="variable", columns="modele", values="importance")).round(2).sort_values("GLM", ascending=False).to_string())
    ave = observed_over_expected(train, args.outputs, seed=args.seed)
    if not ave.empty:
        ave.to_csv(os.path.join(args.outdir, "reel_attendu.csv"), sep=";", index=False, encoding="utf-8")
        _plot_observed_over_expected(ave, os.path.join(args.outdir, "fig_reel_attendu.png"))
        print("\nSinistres observés sur prédits hors pli :")
        print(ave.pivot_table(index=["variable", "classe"], columns="modele", values="rapport", sort=False).round(3).to_string())
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
