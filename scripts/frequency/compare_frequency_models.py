"""Comparaison uniformisée des modèles de fréquence (GLM, GAM, RF, GBM, NN) par péril.

Usage :
    python scripts/frequency/compare_frequency_models.py -i Data/sample_auto_ulb.csv -o outputs/frequence_comparaison
    python scripts/frequency/compare_frequency_models.py --fast          # Figures 1, 2, 3 et 5 depuis le cache seul
    python scripts/frequency/compare_frequency_models.py --with-oot      # Ajoute la validation hors temps

Lit les sorties des scripts individuels (glm_<péril>_spec.json, summary_*.csv, cache OOF,
game_predictions_*.csv) et génère pour chaque péril :
    - comparison_<péril>_summary.csv
    - comparison_<péril>_permutation_importance.csv (hors mode --fast)
    - fig_compare_<péril>_01_predictive.png
    - fig_compare_<péril>_02_calibration.png
    - fig_compare_<péril>_03_local_oof.png
    - fig_compare_<péril>_04_effects_importance.png (hors mode --fast)
    - fig_compare_<péril>_05_game.png
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.base import FrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency._tree_features import mean_poisson_deviance  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    CrossValidationReport,
    fold_deviance_totals,
    oof_calibration_table,
    oof_exposure_table,
    out_of_time_validation,
    paired_fold_comparison,
)
from _common import (  # noqa: E402
    DECIMAL_COMMA,
    ML_FEATURES,
    PDP_TERMS,
    PERILS,
    PHASE,
    PerilData,
    _transformers,
    cache_key,
    cross_validate,
    load_perils,
    outputs_root,
    plain_log_axis,
    save_table,
    selected_glm,
)

MODEL_ORDER: tuple[str, ...] = ("GLM", "GAM", "RF", "GBM", "NN")
MODEL_DIRS: dict[str, str] = {
    "GLM": "frequence_glm",
    "GAM": "frequence_gam",
    "RF": "frequence_rf",
    "GBM": "frequence_gbm",
    "NN": "frequence_nn",
}
MODEL_STYLE: dict[str, dict[str, Any]] = {
    "GLM": {"color": "#1b365d", "ls": "-", "marker": "s", "lw": 1.8},
    "GAM": {"color": "#56b4e9", "ls": "--", "marker": "^", "lw": 1.8},
    "RF": {"color": "#009e73", "ls": "-.", "marker": "D", "lw": 1.6},
    "GBM": {"color": "#d55e00", "ls": ":", "marker": "v", "lw": 2.0},
    "NN": {"color": "#cc79a7", "ls": "-", "marker": "P", "lw": 1.5},
}
INK, GREY, GRID, EXPO_BAR = "#191919", "#7a7a7a", "#e6e6e6", "#d9d9d9"

# Hyperparamètres constants repris des scripts individuels (pour garantir la correspondance du cache OOF).
_GBM_DEFAULTS = dict(n_estimators=5000, subsample=0.5, validation_fraction=0.2, n_iter_no_change=400)
_NN_COMMON = dict(
    activation="tanh",
    numeric_scaling="standard",
    learning_rate=0.003,
    batch_size=1024,
    patience=20,
    min_category_exposure=1000.0,
)
_RF_IGNORED = frozenset({"compute_oob"})


# ---------------------------------------------------------------------------------------------
# Utilitaires métier et proxy de jeu de données
# ---------------------------------------------------------------------------------------------


class _ColumnOverrideDataset(PolicyDataset):
    """Vue légère d'un PolicyDataset remplaçant une ou plusieurs colonnes sans copier tout le jeu."""

    def __init__(self, base: PolicyDataset, overrides: Mapping[str, np.ndarray]) -> None:
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_overrides", dict(overrides))

    def column_array(self, name: str) -> np.ndarray:
        """Renvoie la colonne remplacée si présente, sinon celle du jeu de base."""
        overrides = object.__getattribute__(self, "_overrides")
        if name in overrides:
            return overrides[name]
        return object.__getattribute__(self, "_base").column_array(name)

    def size(self) -> int:
        """Nombre de polices du jeu sous-jacent."""
        return int(object.__getattribute__(self, "_base").size())

    def subset_by_indices(self, indices: Sequence[int] | np.ndarray) -> _ColumnOverrideDataset:
        """Sous-ensemble par indices en conservant les remplacements."""
        idx = np.asarray(indices)
        base_sub = object.__getattribute__(self, "_base").subset_by_indices(idx)
        overrides = {k: np.asarray(v)[idx] for k, v in object.__getattribute__(self, "_overrides").items()}
        return _ColumnOverrideDataset(base_sub, overrides)

    def with_exposure(self, exposure: float) -> _ColumnOverrideDataset:
        """Renvoie une vue à exposition constante en conservant les remplacements."""
        base_unit = object.__getattribute__(self, "_base").with_exposure(exposure)
        overrides = dict(object.__getattribute__(self, "_overrides"))
        overrides.pop("admi_risk_exposure", None)
        return _ColumnOverrideDataset(base_unit, overrides)

    def with_risk_year(self, year: int) -> _ColumnOverrideDataset:
        """Renvoie une vue à exercice fixé en conservant les remplacements."""
        base_yr = object.__getattribute__(self, "_base").with_risk_year(year)
        overrides = dict(object.__getattribute__(self, "_overrides"))
        overrides.pop("admi_risk_year", None)
        return _ColumnOverrideDataset(base_yr, overrides)

    def __getattr__(self, item: str) -> Any:
        return getattr(object.__getattribute__(self, "_base"), item)


def _belgian_region(postcode_2digits: np.ndarray) -> np.ndarray:
    """Déduit la région belge (Bruxelles, Flandre, Wallonie) des deux premiers chiffres du code postal."""
    pc = np.asarray(postcode_2digits, dtype=np.int64)
    is_bxl = (pc >= 10) & (pc <= 12)
    is_wal = ((pc >= 13) & (pc <= 14)) | ((pc >= 40) & (pc <= 79))
    return np.where(is_bxl, "Bruxelles", np.where(is_wal, "Wallonie", "Flandre")).astype(object)


def _null_oof_predictions(ds: PolicyDataset, folds: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Prédictions hors pli du modèle homogène (fréquence moyenne de chaque pli d'apprentissage)."""
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    e = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
    mu, fids = np.empty_like(y), np.empty(y.size, dtype=np.int64)
    for k, (train_fold, _, val_idx) in enumerate(folds):
        rate = float(np.sum(train_fold.column_array("claim_number")) / np.sum(train_fold.column_array("admi_risk_exposure")))
        mu[val_idx] = rate * e[val_idx]
        fids[val_idx] = k
    return mu, fids


def _read_summary_row(root: Path, subdir: str, filename: str, peril: str) -> pd.Series | None:
    """Relit la ligne d'un péril dans un fichier summary_*.csv s'il existe."""
    path = root / subdir / filename
    if not path.exists():
        return None
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    col = "peril" if "peril" in df.columns else None
    if col is None:
        return None
    sub = df[df[col].astype(str).str.lower() == peril.lower()]
    return None if sub.empty else sub.iloc[0]


def _load_models(peril: str, root: Path, seed: int, gbm_backend: str) -> dict[str, tuple[FrequencyModel, dict[str, Any]]]:
    """Reconstruit les modèles retenus par les scripts individuels pour un péril.

    Returns:
        Dictionnaire ``nom -> (modèle non ajusté, options de cache)`` dans ``MODEL_ORDER``.
    """
    models: dict[str, tuple[FrequencyModel, dict[str, Any]]] = {}
    glm = selected_glm(peril, root)
    models["GLM"] = (glm, {})

    if (root / MODEL_DIRS["GAM"] / "summary_gam.csv").exists():
        models["GAM"] = (PoissonGAMFrequencyModel.from_glm(glm), {})

    rf_row = _read_summary_row(root, MODEL_DIRS["RF"], "summary_rf.csv", peril)
    if rf_row is not None:
        rf = PoissonRandomForestFrequencyModel(
            PHASE,
            ML_FEATURES,
            n_estimators=int(rf_row["n_trees"]),
            max_features=int(rf_row["mtry"]),
            min_samples_leaf=int(rf_row["nodesize"]),
            compute_oob=False,
            random_state=seed,
            include_risk_year=True,
        )
        models["RF"] = (rf, {"ignore_hyperparams": _RF_IGNORED})

    gbm_row = _read_summary_row(root, MODEL_DIRS["GBM"], "summary_gbm.csv", peril)
    if gbm_row is not None:
        gbm = GBMFrequencyModel(
            PHASE,
            ML_FEATURES,
            learning_rate=float(gbm_row["learning_rate"]),
            interaction_depth=int(gbm_row["interaction_depth"]),
            min_child_samples=int(gbm_row["min_leaf"]),
            random_state=seed,
            include_risk_year=True,
            backend=gbm_backend,  # type: ignore[arg-type]
            **_GBM_DEFAULTS,
        )
        models["GBM"] = (gbm, {})

    nn_row = _read_summary_row(root, MODEL_DIRS["NN"], "summary_nn.csv", peril)
    if nn_row is not None:
        layers = tuple(int(h) for h in str(nn_row["layers"]).split("-"))
        l2 = float(nn_row["l2"])
        raw_ep = str(nn_row["epochs"]).strip().lower()
        epochs = 0 if raw_ep in ("arrêt", "arret", "0", "0.0") else int(float(raw_ep))
        n_nets = int(nn_row["n_networks"]) if "n_networks" in nn_row.index else 5
        nn_common = dict(_NN_COMMON)
        if "numeric_scaling" in nn_row.index and pd.notna(nn_row["numeric_scaling"]):
            nn_common["numeric_scaling"] = str(nn_row["numeric_scaling"])
        if "learning_rate" in nn_row.index and pd.notna(nn_row["learning_rate"]):
            nn_common["learning_rate"] = float(nn_row["learning_rate"])
        if "batch_size" in nn_row.index and pd.notna(nn_row["batch_size"]):
            nn_common["batch_size"] = int(nn_row["batch_size"])
        if "min_category_exposure" in nn_row.index and pd.notna(nn_row["min_category_exposure"]):
            nn_common["min_category_exposure"] = float(nn_row["min_category_exposure"])
        stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
        nn = PoissonNeuralNetworkFrequencyModel(
            PHASE,
            ML_FEATURES,
            hidden_layers=layers,
            l2_penalty=l2,
            n_networks=n_nets,
            random_state=seed,
            include_risk_year=True,
            **stop,
            **nn_common,
        )
        models["NN"] = (nn, {})

    return {name: models[name] for name in MODEL_ORDER if name in models}


def _load_game_predictions(peril: str, root: Path, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Charge les fréquences annuelles prédites sur ``game`` alignées par identifiant de police."""
    out: dict[str, np.ndarray] = {}
    ref_ids: np.ndarray | None = None
    col = f"frequency_{peril}"
    for name in names:
        path = root / MODEL_DIRS[name] / f"game_predictions_{name.lower()}_{peril}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, sep=";", encoding="utf-8").sort_values("id")
        ids = df["id"].to_numpy()
        if ref_ids is None:
            ref_ids = ids
        elif not np.array_equal(ref_ids, ids):
            raise ValueError(f"identifiants game incohérents dans {path}")
        out[name] = df[col].to_numpy(dtype=np.float64)
    return out


# ---------------------------------------------------------------------------------------------
# Calculs agnostiques (PDP et importance par permutation hors échantillon)
# ---------------------------------------------------------------------------------------------


def _agnostic_pdp(
    model: FrequencyModel,
    dataset: PolicyDataset,
    feature: str,
    grid: np.ndarray,
    *,
    max_rows: int = 20000,
    seed: int = 0,
) -> np.ndarray:
    """Calcule la dépendance partielle de la fréquence annuelle par la même interface pour tout modèle."""
    sub = dataset
    if dataset.size() > max_rows:
        idx = np.sort(np.random.default_rng(seed).choice(dataset.size(), size=max_rows, replace=False))
        sub = dataset.subset_by_indices(idx)
    n = sub.size()
    dtype = np.asarray(sub.column_array(feature)).dtype
    out = np.empty(grid.size, dtype=np.float64)
    for k, val in enumerate(grid):
        proxy = _ColumnOverrideDataset(sub, {feature: np.full(n, val, dtype=dtype)})
        out[k] = float(np.mean(model.predict_annual_frequency(proxy)))
    return out


def _agnostic_permutation_importance(
    fitted_models: Mapping[str, FrequencyModel],
    val_dataset: PolicyDataset,
    features: Sequence[str],
    *,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Hausse moyenne de déviance de Poisson hors échantillon par permutation de chaque variable brute."""
    y = np.asarray(val_dataset.column_array("claim_number"), dtype=np.float64)
    n = y.size
    rng = np.random.default_rng(seed)
    base_dev = {name: mean_poisson_deviance(y, model.predict(val_dataset)) for name, model in fitted_models.items()}
    rows: list[dict[str, Any]] = []
    for feat in features:
        col_vals = np.asarray(val_dataset.column_array(feat))
        deltas: dict[str, list[float]] = {name: [] for name in fitted_models}
        for _ in range(n_repeats):
            perm = col_vals[rng.permutation(n)]
            proxy = _ColumnOverrideDataset(val_dataset, {feat: perm})
            for name, model in fitted_models.items():
                dev_p = mean_poisson_deviance(y, model.predict(proxy))
                deltas[name].append(dev_p - base_dev[name])
        for name, vals in deltas.items():
            rows.append({"feature": feat, "modele": name, "delta_deviance": float(np.mean(vals)), "delta_sd": float(np.std(vals))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Figures uniformisées (1 à 5)
# ---------------------------------------------------------------------------------------------


def plot_fig1_predictive(
    tag: str,
    summary: pd.DataFrame,
    fold_deltas: Mapping[str, np.ndarray],
    outdir: Path,
) -> None:
    """Figure 1 : gain relatif vs modèle nul (%) et écart apparié au GLM (Delta D +/- 1 ET)."""
    names = list(summary["modele"])
    challengers = [n for n in names if n != "GLM"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # (a) Gain relatif vs modèle nul
    y_pos = np.arange(len(names))[::-1]
    gains = summary["oof_gain_pct"].to_numpy(dtype=float)
    colors = [MODEL_STYLE[n]["color"] for n in names]
    ax1.barh(y_pos, gains, color=colors, height=0.58)
    span = max(float(np.max(gains)) - min(0.0, float(np.min(gains))), 0.5)
    for yi, g in zip(y_pos, gains):
        offset = 0.02 * span if g >= 0 else -0.02 * span
        ha = "left" if g >= 0 else "right"
        ax1.text(g + offset, yi, f"{g:+.2f} %".replace(".", ","), va="center", ha=ha, fontsize=8.5, color=INK)
    ax1.axvline(0.0, color=INK, lw=0.8)
    ax1.set_yticks(y_pos, names)
    ax1.set_xlim(min(0.0, float(np.min(gains)) - 0.15 * span), max(0.0, float(np.max(gains))) + 0.22 * span)
    ax1.set_xlabel("Gain relatif de déviance OOF vs modèle nul (%)")
    ax1.set_title("(a) Gain relatif vs modèle nul", loc="left", fontsize=10)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    # (b) Écart apparié vs GLM (Delta D +/- 1 ET et +/- 1,96 ET)
    ax2.axvline(0.0, color=INK, lw=1.0, ls="--", label="GLM (référence)")
    if challengers:
        yc = np.arange(len(challengers))[::-1]
        sub = summary.set_index("modele")
        xmin, xmax = 0.0, 0.0
        for yi, name in zip(yc, challengers):
            row = sub.loc[name]
            d = float(row["ecart_vs_glm"])
            se = float(row["et_vs_glm"])
            won = int(row["plis_gagnes_vs_glm"])
            c = MODEL_STYLE[name]["color"]
            # Points individuels mis à l'échelle totale (K * delta_k)
            pts = fold_deltas[name] * fold_deltas[name].size
            jitter = np.linspace(-0.14, 0.14, pts.size)
            ax2.scatter(pts, yi + jitter, color=c, alpha=0.35, s=22, zorder=2)
            ax2.plot([d - 1.96 * se, d + 1.96 * se], [yi, yi], color=c, lw=1.2, zorder=3)
            ax2.plot([d - se, d + se], [yi, yi], color=c, lw=3.6, solid_capstyle="round", zorder=4)
            ax2.scatter([d], [yi], color=c, edgecolor="white", s=55, zorder=5)
            xmin = min(xmin, d - 1.96 * se, float(np.min(pts)))
            xmax = max(xmax, d + 1.96 * se, float(np.max(pts)))
        pad = 0.12 * max(xmax - xmin, 1.0)
        ax2.set_xlim(xmin - pad, xmax + 2.8 * pad)
        for yi, name in zip(yc, challengers):
            won = int(sub.loc[name, "plis_gagnes_vs_glm"])
            verdict = str(sub.loc[name, "verdict_vs_glm"])
            ax2.text(xmax + 0.35 * pad, yi, f"{won}/5 plis ({verdict})", va="center", ha="left", fontsize=8, color=INK)
        ax2.set_yticks(yc, challengers)
    ax2.set_xlabel(r"$\Delta D_{\mathrm{OOF}}$ apparié vs GLM (négatif = meilleur ; barre épaisse $\pm 1\,\mathrm{ET}$, fine $\pm 1{,}96\,\mathrm{ET}$)")
    ax2.set_title("(b) Comparaison appariée pli par pli face au GLM", loc="left", fontsize=10)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"{tag} — Arbitrage prédictif hors pli (5-CV)", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_{tag.lower()}_01_predictive.png", dpi=150)
    plt.close(fig)


def plot_fig2_calibration(
    tag: str,
    calibrations: Mapping[str, pd.DataFrame],
    exposures: Mapping[str, pd.DataFrame],
    balances: Mapping[str, float],
    outdir: Path,
) -> None:
    """Figure 2 : calibration hors pli par classe de risque (1xM) et par durée d'exposition."""
    names = list(calibrations)
    m = len(names)
    fig = plt.figure(figsize=(max(11.5, 2.5 * m), 6.6))
    gs = GridSpec(2, m, height_ratios=[1.25, 1.0], hspace=0.45, wspace=0.14, figure=fig)

    top_axes: list[plt.Axes] = []
    ymin_t, ymax_t = 0.85, 1.15
    for idx, name in enumerate(names):
        ax = fig.add_subplot(gs[0, idx], sharey=top_axes[0] if top_axes else None)
        top_axes.append(ax)
        cal = calibrations[name]
        cal = cal[cal["bin"].astype(str) != "Total"]
        e = np.maximum(cal["expected_claims"].to_numpy(dtype=float), 1e-9)
        oe = np.maximum(cal["oe_ratio"].to_numpy(dtype=float), 1e-4)
        half = 1.96 / np.sqrt(e)
        low = np.maximum(oe - half, 0.25)
        high = oe + half
        ymin_t = min(ymin_t, float(np.min(low)) * 0.94)
        ymax_t = max(ymax_t, float(np.max(high)) * 1.06)
        x = np.arange(1, len(cal) + 1)
        st = MODEL_STYLE[name]
        ax.errorbar(x, oe, yerr=[oe - low, high - oe], fmt=st["marker"], color=st["color"], ms=5, lw=1.3, capsize=2.5)
        ax.axhline(1.0, color=GREY, lw=0.9)
        max_gap = 100.0 * float(np.max(np.abs(oe - 1.0)))
        ax.set_title(f"{name}\nEq. {balances[name]:.3f} | max {max_gap:.1f} %".replace(".", ","), fontsize=9, loc="left")
        ax.set_xticks(x)
        ax.set_xlabel("Classe prédite", fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if idx > 0:
            plt.setp(ax.get_yticklabels(), visible=False)

    top_axes[0].set_ylim(max(0.3, ymin_t), min(2.5, ymax_t))
    plain_log_axis(top_axes[0])
    top_axes[0].set_ylabel("Ratio Observé / Attendu (O/E)")

    # Rangée inférieure : ratio O/E par durée d'exposition
    ax_bot = fig.add_subplot(gs[1, :])
    bands = list(exposures[names[0]]["band"])
    base_x = np.arange(len(bands), dtype=float)
    offsets = np.linspace(-0.24, 0.24, m) if m > 1 else np.array([0.0])
    ymin_b, ymax_b = 0.85, 1.15
    for off, name in zip(offsets, names):
        df = exposures[name].set_index("band").reindex(bands)
        oe = np.maximum(df["oe_ratio"].to_numpy(dtype=float), 1e-4)
        ymin_b = min(ymin_b, float(np.nanmin(oe)) * 0.92)
        ymax_b = max(ymax_b, float(np.nanmax(oe)) * 1.08)
        st = MODEL_STYLE[name]
        ax_bot.plot(base_x + off, oe, marker=st["marker"], ls="none", ms=6.5, color=st["color"], label=name)
    ax_bot.axhline(1.0, color=GREY, lw=0.9)
    ax_bot.set_xticks(base_x, bands, fontsize=9)
    ax_bot.set_ylim(max(0.3, ymin_b), min(2.5, ymax_b))
    plain_log_axis(ax_bot)
    ax_bot.set_ylabel("Ratio O/E (échelle log)")
    ax_bot.set_title("Calibration hors pli selon la durée d'exposition (test de l'offset)", loc="left", fontsize=10)
    ax_bot.grid(axis="y", color=GRID, lw=0.8)
    ax_bot.spines[["top", "right"]].set_visible(False)
    ax_bot.legend(ncol=m, frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle(f"{tag} — Calibration hors pli (OOF) : classes de risque et durée d'exposition", x=0.01, ha="left", fontsize=11.5)
    fig.savefig(outdir / f"fig_compare_{tag.lower()}_02_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _bin_continuous(values: np.ndarray, expo: np.ndarray, *, peril: str, step_md: float, n_bins_bi: int) -> tuple[np.ndarray, list[str]]:
    """Regroupe une variable continue par pas fixe (MD) ou quantiles d'exposition (BI)."""
    vals = np.asarray(values, dtype=np.float64)
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    if peril == "md":
        edges = np.arange(math.floor(lo), math.ceil(hi) + step_md, step_md)
        if edges[-1] <= hi:
            edges = np.append(edges, hi + 1e-6)
    else:
        order = np.argsort(vals)
        cum = np.cumsum(expo[order]) / max(float(np.sum(expo)), 1e-12)
        qs = np.linspace(0.0, 1.0, n_bins_bi + 1)
        edges = np.unique(np.interp(qs, cum, vals[order]))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
    codes = np.clip(np.digitize(vals, edges) - 1, 0, edges.size - 2)
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(edges.size - 1)]
    return codes, labels


def plot_fig3_local_oof(
    data: PerilData,
    oofs: Mapping[str, np.ndarray],
    outdir: Path,
) -> None:
    """Figure 3 : calibration locale hors pli (Observé vs Prédit) par exercice, âges et région."""
    y = data.claims
    expo = data.exposure
    prep = data.prepared
    years = np.asarray(data.train.column_array("admi_risk_year"), dtype=np.int64)
    yr_vals, yr_codes = np.unique(years, return_inverse=True)
    age_codes, age_labels = _bin_continuous(prep.column_array("driv_m_age"), expo, peril=data.peril, step_md=5.0, n_bins_bi=8)
    veh_codes, veh_labels = _bin_continuous(prep.column_array("veh_age"), expo, peril=data.peril, step_md=3.0, n_bins_bi=6)
    reg_arr = _belgian_region(data.train.column_array("geo_postcode_2digits"))
    reg_order = ["Bruxelles", "Flandre", "Wallonie"]
    reg_codes = np.array([reg_order.index(str(r)) for r in reg_arr], dtype=np.int64)

    panels = [
        ("Exercice de risque", yr_codes, [str(v) for v in yr_vals]),
        ("Âge du conducteur principal (ans)", age_codes, age_labels),
        ("Âge du véhicule (ans)", veh_codes, veh_labels),
        ("Région belge", reg_codes, reg_order),
    ]

    fig = plt.figure(figsize=(12.6, 7.6))
    outer = GridSpec(2, 2, hspace=0.40, wspace=0.22, figure=fig)
    handles_map: dict[str, Any] = {}

    for idx, (title, codes, labels) in enumerate(panels):
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        ax_e = fig.add_subplot(inner[1], sharex=ax)
        k = len(labels)
        e_bin = np.bincount(codes, weights=expo, minlength=k)
        ok = e_bin > 0.0
        xs = np.arange(k)[ok]
        obs_freq = np.bincount(codes, weights=y, minlength=k)[ok] / e_bin[ok]

        h_obs = ax.plot(xs, obs_freq, color=INK, lw=2.2, marker="o", ms=4.5, label="Observé (OOF)", zorder=6)[0]
        handles_map.setdefault("Observé (OOF)", h_obs)
        for name, oof in oofs.items():
            pred_freq = np.bincount(codes, weights=oof, minlength=k)[ok] / e_bin[ok]
            st = MODEL_STYLE[name]
            h = ax.plot(xs, pred_freq, color=st["color"], ls=st["ls"], lw=st["lw"], label=name, zorder=5)[0]
            handles_map.setdefault(name, h)

        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Fréquence annuelle", fontsize=8.5)
        ax.yaxis.set_major_formatter(DECIMAL_COMMA)
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        plt.setp(ax.get_xticklabels(), visible=False)

        ax_e.bar(xs, e_bin[ok], color=EXPO_BAR, width=0.72)
        ax_e.set_ylim(0.0, float(np.max(e_bin[ok])) * 1.15)
        ax_e.set_yticks([])
        ax_e.set_ylabel("Expo.", fontsize=7.5, color=GREY)
        ax_e.set_xticks(xs, [labels[i] for i in xs], fontsize=8, rotation=25 if k > 7 else 0)
        ax_e.spines[["top", "right", "left"]].set_visible(False)

    fig.legend(list(handles_map.values()), list(handles_map.keys()), loc="upper center", ncol=len(handles_map), frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{data.tag} — Calibration locale hors pli (OOF) : Observé vs Prédit", x=0.01, ha="left", fontsize=11.5)
    fig.savefig(outdir / f"fig_compare_{data.peril}_03_local_oof.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_effects_importance(
    data: PerilData,
    fitted_models: Mapping[str, FrequencyModel],
    val_dataset: PolicyDataset,
    importance_df: pd.DataFrame,
    outdir: Path,
    *,
    seed: int = 42,
) -> None:
    """Figure 4 : PDP multi-modèles (échelle log partagée) et importance par permutation hors échantillon."""
    names = list(fitted_models)
    pdp_items = list(PDP_TERMS.items())
    fig = plt.figure(figsize=(13.2, 7.6))
    outer = GridSpec(2, 1, height_ratios=[1.25, 1.0], hspace=0.42, figure=fig)
    top_gs = outer[0].subgridspec(2, len(pdp_items), height_ratios=[3.2, 1.0], hspace=0.06, wspace=0.16)

    expo = np.asarray(val_dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    pdp_axes: list[plt.Axes] = []
    ymin, ymax = 0.85, 1.15
    handles_map: dict[str, Any] = {}

    for j, (col, (ref, xlabel)) in enumerate(pdp_items):
        ax = fig.add_subplot(top_gs[0, j], sharey=pdp_axes[0] if pdp_axes else None)
        ax_e = fig.add_subplot(top_gs[1, j], sharex=ax)
        pdp_axes.append(ax)
        vals = np.asarray(val_dataset.column_array(col), dtype=np.float64)
        grid = np.arange(math.floor(np.nanmin(vals)), math.ceil(np.nanmax(vals)) + 1.0)
        ref_val = float(grid[np.argmin(np.abs(grid - ref))])
        ref_idx = int(np.argmin(np.abs(grid - ref_val)))

        for name, model in fitted_models.items():
            curve = _agnostic_pdp(model, val_dataset, col, grid, seed=seed)
            rel = curve / max(float(curve[ref_idx]), 1e-12)
            ymin = min(ymin, float(np.min(rel)) * 0.94)
            ymax = max(ymax, float(np.max(rel)) * 1.06)
            st = MODEL_STYLE[name]
            h = ax.plot(grid, rel, color=st["color"], ls=st["ls"], lw=st["lw"], label=name)[0]
            handles_map.setdefault(name, h)

        ax.axhline(1.0, color=GREY, lw=0.8)
        ax.axvline(ref_val, color=GREY, lw=0.8, ls=":")
        ax.set_title(f"{xlabel} (réf. {ref_val:g})", loc="left", fontsize=9.5)
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        plt.setp(ax.get_xticklabels(), visible=False)
        if j > 0:
            plt.setp(ax.get_yticklabels(), visible=False)

        ok = np.isfinite(vals)
        ax_e.hist(vals[ok], bins=np.arange(grid[0] - 0.5, grid[-1] + 1.5), weights=expo[ok], color=EXPO_BAR)
        ax_e.set_yticks([])
        ax_e.set_xlabel(xlabel, fontsize=8.5)
        ax_e.spines[["top", "right", "left"]].set_visible(False)

    pdp_axes[0].set_ylim(max(0.2, ymin), min(5.0, ymax))
    plain_log_axis(pdp_axes[0])
    pdp_axes[0].set_ylabel("Relativité PDP (échelle log)")

    # Rangée inférieure : dot plot horizontal d'importance par permutation (top 10)
    ax_imp = fig.add_subplot(outer[1])
    med_rank = importance_df.groupby("feature")["delta_deviance"].median().sort_values(ascending=False)
    top_feats = list(med_rank.head(10).index)
    y_pos = np.arange(len(top_feats))[::-1]
    offsets = np.linspace(-0.18, 0.18, len(names)) if len(names) > 1 else np.array([0.0])

    for off, name in zip(offsets, names):
        sub = importance_df[importance_df["modele"] == name].set_index("feature").reindex(top_feats)
        vals = sub["delta_deviance"].to_numpy(dtype=float) * 1e4
        st = MODEL_STYLE[name]
        ax_imp.scatter(vals, y_pos + off, color=st["color"], marker=st["marker"], s=44, label=name, zorder=4)

    ax_imp.axvline(0.0, color=INK, lw=0.9)
    ax_imp.set_yticks(y_pos, top_feats, fontsize=8.8)
    ax_imp.set_xlim(min(0.0, float(importance_df["delta_deviance"].min()) * 1e4 * 1.1), None)
    ax_imp.set_xlabel(r"Hausse de déviance de Poisson hors échantillon par permutation ($\times 10^{-4}$)")
    ax_imp.set_title("Importance par permutation hors échantillon (pli de validation 1, top 10 variables)", loc="left", fontsize=10)
    ax_imp.grid(axis="x", color=GRID, lw=0.8)
    ax_imp.spines[["top", "right"]].set_visible(False)

    fig.legend(list(handles_map.values()), list(handles_map.keys()), loc="upper center", ncol=len(handles_map), frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{data.tag} — Effets appris (PDP multi-modèles) et importance par permutation", x=0.01, ha="left", fontsize=11.5)
    fig.savefig(outdir / f"fig_compare_{data.peril}_04_effects_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_game(
    tag: str,
    game_preds: Mapping[str, np.ndarray],
    outdir: Path,
) -> None:
    """Figure 5 : distribution des fréquences prédites sur ``game`` et écarts relatifs vs GLM."""
    if not game_preds:
        return
    names = [n for n in MODEL_ORDER if n in game_preds]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # (a) Densités des fréquences annuelles prédites sur game
    upper = max(float(np.quantile(arr, 0.995)) for arr in game_preds.values())
    grid = np.linspace(0.0, upper * 1.05, 300)
    stats_lines: list[str] = ["Modèle | moy. | σ | P99"]
    for name in names:
        arr = game_preds[name]
        st = MODEL_STYLE[name]
        if float(np.std(arr)) > 1e-12:
            kde = scipy.stats.gaussian_kde(arr)
            ax1.plot(grid, kde(grid), color=st["color"], ls=st["ls"], lw=st["lw"], label=name)
        stats_lines.append(f"{name:3s} | {np.mean(arr):.4f} | {np.std(arr):.4f} | {np.quantile(arr, 0.99):.4f}".replace(".", ","))
    if "GLM" in game_preds:
        ax1.axvline(float(np.mean(game_preds["GLM"])), color=INK, lw=1.0, ls="--", label="Moyenne GLM")
    ax1.text(0.98, 0.96, "\n".join(stats_lines), transform=ax1.transAxes, ha="right", va="top", fontsize=7.6,
             family="monospace", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID))
    ax1.set_xlim(0.0, upper * 1.05)
    ax1.set_ylim(0.0, None)
    ax1.set_xlabel("Fréquence annuelle prédite (exposition = 1)")
    ax1.set_ylabel("Densité")
    ax1.set_title("(a) Distribution des prédictions sur game", loc="left", fontsize=10)
    ax1.grid(color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="center right")

    # (b) Écart relatif vs GLM
    if "GLM" in game_preds:
        glm_rate = np.maximum(game_preds["GLM"], 1e-12)
        bins = np.linspace(-35.0, 35.0, 43)
        for name in names:
            if name == "GLM":
                continue
            rel = 100.0 * (game_preds[name] / glm_rate - 1.0)
            share_gt20 = 100.0 * float(np.mean(np.abs(rel) > 20.0))
            clipped = np.clip(rel, -35.0, 35.0)
            weights = np.full(clipped.size, 100.0 / clipped.size)
            st = MODEL_STYLE[name]
            ax2.hist(clipped, bins=bins, weights=weights, histtype="step", color=st["color"], ls=st["ls"], lw=st["lw"],
                     label=f"{name} (|Δ|>20 % : {share_gt20:.1f} %)".replace(".", ","))
        ax2.axvline(0.0, color=INK, lw=1.0, ls="--")
        ax2.axvline(-20.0, color=GREY, lw=0.8, ls=":")
        ax2.axvline(20.0, color=GREY, lw=0.8, ls=":")
        ax2.set_xlim(-35.0, 35.0)
        ax2.set_ylim(0.0, None)
        ax2.set_xlabel("Variation relative par rapport au GLM (%) — bornée à ±35 %")
        ax2.set_ylabel("Part des polices (%)")
        ax2.set_title("(b) Transferts relatifs face au GLM sur game", loc="left", fontsize=10)
        ax2.grid(color=GRID, lw=0.8)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle(f"{tag} — Prédictions de fréquence annuelle sur game (exercices observés 2021–2024) et transferts", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_{tag.lower()}_05_game.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Orchestration par péril
# ---------------------------------------------------------------------------------------------


def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> pd.DataFrame:
    """Produit le tableau de synthèse et les 5 figures comparatives d'un péril."""
    start, peril = time.time(), data.peril
    root = outputs_root(outdir)
    cache_dir = resolve_oof_cache_dir(outdir)
    models = _load_models(peril, root, args.seed, args.gbm_backend)
    names = list(models)
    print(f"[{data.tag}] Modèles comparés : {', '.join(names)}", flush=True)

    y = data.claims
    n_valid = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    null_oof, null_fids = _null_oof_predictions(data.train, data.folds)
    null_total_dev = float(fold_deviance_totals(y, null_oof, null_fids).sum())

    cvs: dict[str, CrossValidationReport] = {}
    oofs: dict[str, np.ndarray] = {}
    fold_totals: dict[str, np.ndarray] = {}
    calibrations: dict[str, pd.DataFrame] = {}
    exposures: dict[str, pd.DataFrame] = {}
    balances: dict[str, float] = {}
    n_bins = 10 if peril == "md" else 5

    for name, (model, cache_kwargs) in models.items():
        cv, oof, _ = cross_validate(model, data, cache_dir, cache_key(name, peril), **cache_kwargs)
        cvs[name] = cv
        oofs[name] = oof
        fold_totals[name] = np.asarray(cv.fold_scores, dtype=np.float64) * n_valid
        calibrations[name] = oof_calibration_table(data.train, oof, n_bins=n_bins)
        exposures[name] = oof_exposure_table(data.train, oof)
        balances[name] = float(y.sum() / oof.sum())

    best_name = min(names, key=lambda n: float(fold_totals[n].sum()))
    game_preds = _load_game_predictions(peril, root, names)
    glm_game = np.maximum(game_preds["GLM"], 1e-12) if "GLM" in game_preds else None

    rows: list[dict[str, Any]] = []
    fold_deltas_vs_glm: dict[str, np.ndarray] = {}
    for name in names:
        vs_glm = paired_fold_comparison(fold_totals[name], fold_totals["GLM"])
        vs_best = paired_fold_comparison(fold_totals[name], fold_totals[best_name])
        fold_deltas_vs_glm[name] = fold_totals[name] - fold_totals["GLM"]
        cal = calibrations[name]
        gaps = cal.loc[cal["bin"].astype(str) != "Total", "oe_ratio"].to_numpy(dtype=float) - 1.0
        oof_total = float(fold_totals[name].sum())
        row: dict[str, Any] = {
            "peril": peril,
            "modele": name,
            "dev_cv": cvs[name].mean_score,
            "dev_cv_sd": cvs[name].std_score,
            "oof_total_deviance": oof_total,
            "oof_gain_pct": 100.0 * (1.0 - oof_total / null_total_dev),
            "ecart_vs_glm": vs_glm.delta,
            "et_vs_glm": vs_glm.std_error,
            "plis_gagnes_vs_glm": vs_glm.folds_won,
            "verdict_vs_glm": vs_glm.verdict,
            "meilleur_cv": best_name,
            "ecart_vs_meilleur": vs_best.delta,
            "et_vs_meilleur": vs_best.std_error,
            "dans_1_et_meilleur": bool(vs_best.delta <= vs_best.tolerance),
            "equilibre_oof": balances[name],
            "ecart_calibration_max": float(np.max(np.abs(gaps))),
        }
        if name in game_preds:
            g = game_preds[name]
            row |= {"game_mean": float(np.mean(g)), "game_std": float(np.std(g)), "game_p99": float(np.quantile(g, 0.99))}
            if glm_game is not None:
                row["game_pct_gt_20pct_vs_glm"] = 100.0 * float(np.mean(np.abs(g / glm_game - 1.0) > 0.20))
        if args.with_oot:
            oot = out_of_time_validation(models[name][0], data.train, _transformers())
            row |= {f"oot_{k}": v for k, v in oot.items()}
        rows.append(row)

    summary = pd.DataFrame(rows)
    save_table(outdir, f"comparison_{peril}_summary", summary, show=True)

    # Figures 1, 2, 3 et 5 (sans réentraînement)
    plot_fig1_predictive(data.tag, summary, fold_deltas_vs_glm, outdir)
    plot_fig2_calibration(data.tag, calibrations, exposures, balances, outdir)
    plot_fig3_local_oof(data, oofs, outdir)
    plot_fig5_game(data.tag, game_preds, outdir)

    # Figure 4 : ajustement unique sur le pli 1 (train -> validation) pour PDP et permutation hors échantillon
    if not args.fast:
        print(f"[{data.tag}] Calcul PDP multi-modèles et importance par permutation (pli 1 hors échantillon)...", flush=True)
        train_f0, valid_f0, _ = data.folds[0]
        fitted_f0 = {name: model.fit(train_f0) for name, (model, _) in models.items()}
        # Union des variables explicatives effectivement mobilisées par les modèles (pour comparer à périmètre complet)
        perm_features = list(dict.fromkeys((*ML_FEATURES, *models["GLM"][0].spec.variables)))
        imp_df = _agnostic_permutation_importance(fitted_f0, valid_f0, perm_features, n_repeats=args.perm_repeats, seed=args.seed)
        save_table(outdir, f"comparison_{peril}_permutation_importance", imp_df)
        plot_fig4_effects_importance(data, fitted_f0, valid_f0, imp_df, outdir, seed=args.seed)

    print(f"[{data.tag}] comparaison terminée en {time.time() - start:.1f} s.", flush=True)
    return summary


def main() -> None:
    """Lance la comparaison uniformisée sur les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="chemin du fichier CSV d'entrée")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_comparaison", help="dossier des figures et tableaux comparatifs")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gbm-backend", choices=("sklearn", "lightgbm"), default="sklearn")
    parser.add_argument("--perm-repeats", type=int, default=3, help="répétitions de la permutation par variable")
    parser.add_argument("--fast", action="store_true", help="génère les figures 1, 2, 3 et 5 depuis le cache sans réajuster les modèles")
    parser.add_argument("--with-oot", action="store_true", help="ajoute la validation hors temps (out-of-time) pour tous les modèles")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_perils(args.input, args.perils)
    frames = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "comparison_all_perils", pd.concat(frames, ignore_index=True), show=True)
    print(f"[TERMINÉ] sorties comparatives dans {outdir}")


if __name__ == "__main__":
    main()