"""Comparaison uniformisée des modèles de fréquence (GLM, GAM, GLM+GBM, RF, GBM, NN) par péril.

Relit les sorties des scripts individuels (`glm_<péril>_spec.json`, `summary_*.csv`, cache OOF et
`game_predictions_*.csv`), puis produit par péril les tableaux de synthèse, les importances par
permutation et les cinq figures comparatives (`--fast` omet le réajustement sur le pli 1 ;
la validation hors temps OOT est activée par défaut et désactivable via `--no-with-oot` / `--skip-oot`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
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
from actuarial_pricing.modeling.frequency.boosted_glm import BoostedGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency._tree_features import mean_poisson_deviance  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import _region as _glm_region  # noqa: E402
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    CrossValidationReport,
    fixed_1se_tolerance,
    fold_deviance_totals,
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

MODEL_ORDER: tuple[str, ...] = ("GLM", "GAM", "GLM+GBM", "RF", "GBM", "NN")
MODEL_DIRS: dict[str, str] = {
    "GLM": "frequence_glm",
    "GAM": "frequence_gam",
    "GLM+GBM": "frequence_boosted_glm",
    "RF": "frequence_rf",
    "GBM": "frequence_gbm",
    "NN": "frequence_nn",
}
MODEL_STYLE: dict[str, dict[str, Any]] = {
    "GLM": {"color": "#1b365d", "ls": "-", "marker": "s", "lw": 1.8},
    "GAM": {"color": "#56b4e9", "ls": "--", "marker": "^", "lw": 1.8},
    "GLM+GBM": {"color": "#e69f00", "ls": "--", "marker": "o", "lw": 1.8},
    "RF": {"color": "#009e73", "ls": "-.", "marker": "D", "lw": 1.6},
    "GBM": {"color": "#d55e00", "ls": ":", "marker": "v", "lw": 2.0},
    "NN": {"color": "#cc79a7", "ls": "-", "marker": "P", "lw": 1.5},
}
# Nom de fichier (game_predictions_<tag>_<péril>.csv) et clé du cache hors pli quand ils diffèrent du nom affiché.
FILE_TAGS: dict[str, str] = {"GLM+GBM": "boosted_glm"}
CACHE_NAMES: dict[str, str] = {"GLM+GBM": "BoostedGLM"}
INK, GREY, GRID, EXPO_BAR = "#191919", "#7a7a7a", "#e6e6e6", "#d9d9d9"

# Hyperparamètres repris des scripts individuels pour garantir la correspondance des clés du cache OOF.
_GBM_DEFAULTS: dict[str, Any] = dict(learning_rate=0.01, subsample=0.5, colsample_bytree=0.75, geo_granularity="province_region",
                                     n_jobs=max(1, os.cpu_count() or 1))
# Le nombre de fils d'exécution ne change pas le modèle : il reste hors de la clé du cache.
_GBM_IGNORED = frozenset({"n_jobs"})
_NN_COMMON = dict(
    activation="tanh",
    numeric_scaling="standard",
    learning_rate=0.003,
    batch_size=1024,
    patience=20,
    geo_granularity="region",
    min_category_exposure=1000.0,
)
_RF_IGNORED = frozenset({"compute_oob", "n_jobs"})

def _belgian_region(postcode_2digits: np.ndarray) -> np.ndarray:
    """Déduit la région belge (Bruxelles, Flandre, Wallonie) des deux premiers chiffres du code postal."""
    return _glm_region(np.asarray(postcode_2digits, dtype=np.int64)).astype(object)

def _null_oof_predictions(ds: PolicyDataset, folds: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Calcule les prédictions hors pli du modèle homogène (fréquence moyenne de chaque pli d'apprentissage)."""
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    e = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
    mu, fids = np.empty_like(y), np.empty(y.size, dtype=np.int64)
    for k, (train_fold, _, val_idx) in enumerate(folds):
        rate = float(np.sum(train_fold.column_array("claim_number")) / np.sum(train_fold.column_array("admi_risk_exposure")))
        mu[val_idx] = rate * e[val_idx]
        fids[val_idx] = k
    return mu, fids

def _read_summary_row(root: Path, subdir: str, filename: str, peril: str) -> pd.Series | None:
    """Relit la ligne d'un péril dans un fichier `summary_*.csv` s'il existe."""
    path = root / subdir / filename
    if not path.exists():
        return None
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    col = "peril" if "peril" in df.columns else None
    if col is None:
        return None
    sub = df[df[col].astype(str).str.lower() == peril.lower()]
    return None if sub.empty else sub.iloc[0]

def _summary_value(row: pd.Series, column: str, cast: Any, default: Any) -> Any:
    """Extrait et convertit une colonne d'une ligne de synthèse, ou retourne `default` si elle manque."""
    if column in row.index and pd.notna(row[column]) and str(row[column]).strip() != "":
        return cast(row[column])
    return default

def _gbm_from_summary(row: pd.Series, seed: int, backend: str | None) -> GBMFrequencyModel:
    """Reconstruit le modèle GBM retenu par `run_frequency_gbm.py` à partir de sa ligne de synthèse."""
    monotone = _summary_value(row, "monotone_constraints", lambda v: json.loads(str(v)), {})
    engine = backend or _summary_value(row, "backend", str, "lightgbm")
    extra: dict[str, Any] = {}
    if "max_cat_to_onehot" in row.index and pd.notna(row["max_cat_to_onehot"]):
        extra["max_cat_to_onehot"] = int(float(row["max_cat_to_onehot"]))
    if "cat_smooth" in row.index and pd.notna(row["cat_smooth"]):
        extra["cat_smooth"] = float(row["cat_smooth"])
    if "cat_l2" in row.index and pd.notna(row["cat_l2"]):
        extra["cat_l2"] = float(row["cat_l2"])
    eff_seed = _summary_value(row, "seed", lambda v: int(float(v)), seed)
    return GBMFrequencyModel(
        PHASE,
        ML_FEATURES,
        n_estimators=_summary_value(row, "n_trees", lambda v: int(float(v)), 1000),
        learning_rate=_summary_value(row, "learning_rate", float, _GBM_DEFAULTS["learning_rate"]),
        interaction_depth=int(row["interaction_depth"]),
        min_child_samples=int(row["min_leaf"]),
        subsample=_summary_value(row, "subsample", float, _GBM_DEFAULTS["subsample"]),
        colsample_bytree=_summary_value(row, "colsample_bytree", float, _GBM_DEFAULTS["colsample_bytree"]),
        min_sum_hessian_in_leaf=_summary_value(row, "min_sum_hessian_in_leaf", float, 5.0),
        reg_lambda=_summary_value(row, "reg_lambda", float, 10.0),
        validation_fraction=None,
        monotone_constraints=monotone or None,
        geo_granularity=_summary_value(row, "geo_granularity", str, _GBM_DEFAULTS["geo_granularity"]),
        min_category_exposure=_summary_value(row, "min_category_exposure", float, 1000.0),
        random_state=eff_seed,
        n_jobs=_GBM_DEFAULTS["n_jobs"],
        include_risk_year=True,
        backend=engine,  # type: ignore[arg-type]
        **extra,
    )

def _as_bool(value: Any) -> bool:
    """Convertit une valeur lue dans un fichier de synthèse en booléen."""
    return str(value).strip().lower() in ("true", "1", "1.0", "vrai")

def _boosted_glm_from_summary(glm: Any, row: pd.Series, seed: int, backend: str | None) -> BoostedGLMFrequencyModel:
    """Reconstruit le GLM boosté retenu par `run_frequency_boosted_glm.py` à partir de sa ligne de synthèse."""
    extra: dict[str, Any] = {}
    if "max_cat_to_onehot" in row.index and pd.notna(row["max_cat_to_onehot"]):
        extra["max_cat_to_onehot"] = int(float(row["max_cat_to_onehot"]))
    if "cat_smooth" in row.index and pd.notna(row["cat_smooth"]):
        extra["cat_smooth"] = float(row["cat_smooth"])
    if "cat_l2" in row.index and pd.notna(row["cat_l2"]):
        extra["cat_l2"] = float(row["cat_l2"])
    eff_seed = _summary_value(row, "seed", lambda v: int(float(v)), seed)
    return BoostedGLMFrequencyModel(
        glm,
        ML_FEATURES,
        n_estimators=_summary_value(row, "n_trees", lambda v: int(float(v)), 0),
        learning_rate=_summary_value(row, "learning_rate", float, _GBM_DEFAULTS["learning_rate"]),
        interaction_depth=int(row["interaction_depth"]),
        min_child_samples=int(row["min_leaf"]),
        subsample=_summary_value(row, "subsample", float, 0.5),
        colsample_bytree=_summary_value(row, "colsample_bytree", float, 0.75),
        min_sum_hessian_in_leaf=_summary_value(row, "min_sum_hessian_in_leaf", float, 5.0),
        reg_lambda=_summary_value(row, "reg_lambda", float, 10.0),
        geo_granularity=_summary_value(row, "geo_granularity", str, "province_region"),
        min_category_exposure=_summary_value(row, "min_category_exposure", float, 1000.0),
        random_state=eff_seed,
        n_jobs=_GBM_DEFAULTS["n_jobs"],
        include_risk_year=True,
        backend=backend or _summary_value(row, "backend", str, "lightgbm"),
        **extra,
    )

def _load_models(peril: str, root: Path, seed: int, gbm_backend: str | None) -> dict[str, tuple[FrequencyModel, dict[str, Any]]]:
    """Reconstruit les modèles non ajustés et leurs options de cache pour un péril dans `MODEL_ORDER`."""
    models: dict[str, tuple[FrequencyModel, dict[str, Any]]] = {}
    glm = selected_glm(peril, root)
    models["GLM"] = (glm, {})

    gam_row = _read_summary_row(root, MODEL_DIRS["GAM"], "summary_gam.csv", peril)
    if gam_row is not None:
        models["GAM"] = (PoissonGAMFrequencyModel.from_glm(
            glm,
            criterion=_summary_value(gam_row, "criterion", str, "ubre"),
            gamma=_summary_value(gam_row, "gamma", float, 1.5),
            n_basis=_summary_value(gam_row, "n_basis", lambda v: int(float(v)), 12),
            knots=_summary_value(gam_row, "knots", str, "uniform"),
            interaction_smooths=_summary_value(gam_row, "interaction_smooths", _as_bool, False),
        ), {})

    bglm_row = _read_summary_row(root, MODEL_DIRS["GLM+GBM"], "summary_boosted_glm.csv", peril)
    if bglm_row is not None:
        models["GLM+GBM"] = (_boosted_glm_from_summary(glm, bglm_row, seed, gbm_backend), {"ignore_hyperparams": _GBM_IGNORED})

    rf_row = _read_summary_row(root, MODEL_DIRS["RF"], "summary_rf.csv", peril)
    if rf_row is not None:
        # Adapte l'exposition minimale par feuille à la taille réduite des plis de validation croisée.
        scale = _summary_value(rf_row, "cv_leaf_scale", float, 1.0)
        rf = PoissonRandomForestFrequencyModel(
            PHASE,
            ML_FEATURES,
            n_estimators=int(rf_row["n_trees"]),
            max_features=int(rf_row["mtry"]),
            min_samples_leaf=_summary_value(rf_row, "nodesize_cv", lambda v: int(float(v)), int(rf_row["nodesize"])),
            min_leaf_exposure=scale * _summary_value(rf_row, "min_leaf_exposure", float, 50.0),
            leaf_prior_gamma=_summary_value(rf_row, "leaf_prior_gamma", float, 1.0),
            geo_granularity=_summary_value(rf_row, "geo_granularity", str, "province_region"),
            min_category_exposure=scale * _summary_value(rf_row, "min_category_exposure", float, 1000.0),
            cat_smooth=_summary_value(rf_row, "cat_smooth", float, 50.0),
            compute_oob=False,
            random_state=seed,
            include_risk_year=True,
        )
        models["RF"] = (rf, {"ignore_hyperparams": _RF_IGNORED})

    gbm_row = _read_summary_row(root, MODEL_DIRS["GBM"], "summary_gbm.csv", peril)
    if gbm_row is not None:
        models["GBM"] = (_gbm_from_summary(gbm_row, seed, gbm_backend), {"ignore_hyperparams": _GBM_IGNORED})

    nn_row = _read_summary_row(root, MODEL_DIRS["NN"], "summary_nn.csv", peril)
    if nn_row is not None:
        layers = tuple(int(h) for h in str(nn_row["layers"]).split("-"))
        l2 = float(nn_row["l2"])
        raw_ep = str(nn_row["epochs"]).strip().lower()
        epochs = 0 if raw_ep in ("arrêt", "arret", "0", "0.0") else int(float(raw_ep))
        n_nets = int(nn_row["n_networks"]) if "n_networks" in nn_row.index else 5
        nn_common = dict(_NN_COMMON)
        if "geo_granularity" in nn_row.index and pd.notna(nn_row["geo_granularity"]):
            nn_common["geo_granularity"] = str(nn_row["geo_granularity"])
        if "numeric_scaling" in nn_row.index and pd.notna(nn_row["numeric_scaling"]):
            nn_common["numeric_scaling"] = str(nn_row["numeric_scaling"])
        if "learning_rate" in nn_row.index and pd.notna(nn_row["learning_rate"]):
            nn_common["learning_rate"] = float(nn_row["learning_rate"])
        if "batch_size" in nn_row.index and pd.notna(nn_row["batch_size"]):
            nn_common["batch_size"] = int(nn_row["batch_size"])
        if "min_category_exposure" in nn_row.index and pd.notna(nn_row["min_category_exposure"]):
            nn_common["min_category_exposure"] = float(nn_row["min_category_exposure"])
        if "activation" in nn_row.index and pd.notna(nn_row["activation"]):
            nn_common["activation"] = str(nn_row["activation"])
        if "optimizer" in nn_row.index and pd.notna(nn_row["optimizer"]):
            nn_common["optimizer"] = str(nn_row["optimizer"])
        if "output_init" in nn_row.index and pd.notna(nn_row["output_init"]):
            nn_common["output_init"] = str(nn_row["output_init"])
        eff_seed = _summary_value(nn_row, "seed", lambda v: int(float(v)), seed)
        stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
        nn = PoissonNeuralNetworkFrequencyModel(
            PHASE,
            ML_FEATURES,
            hidden_layers=layers,
            l2_penalty=l2,
            n_networks=n_nets,
            random_state=eff_seed,
            include_risk_year=True,
            **stop,
            **nn_common,
        )
        models["NN"] = (nn, {})

    return {name: models[name] for name in MODEL_ORDER if name in models}

def _load_game_predictions(peril: str, root: Path, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Charge les fréquences annuelles prédites sur `game`, alignées par identifiant de police."""
    out: dict[str, np.ndarray] = {}
    ref_ids: np.ndarray | None = None
    col = f"frequency_{peril}"
    for name in names:
        path = root / MODEL_DIRS[name] / f"game_predictions_{FILE_TAGS.get(name, name.lower())}_{peril}.csv"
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

def _model_uses_feature(model: FrequencyModel, feat: str) -> bool:
    """Indique si le modèle (ou sa composante de base) dépend de la variable `feat`."""
    if feat in getattr(model, "features", ()) or (feat == "admi_risk_year" and getattr(model, "include_risk_year", False)):
        return True
    base = getattr(model, "base_model", None)
    if base is not None and _model_uses_feature(base, feat):
        return True
    if isinstance(model, BoostedGLMFrequencyModel) and _model_uses_feature(model.glm, feat):
        return True
    return False


def _agnostic_pdp(
    model: FrequencyModel,
    dataset: PolicyDataset,
    feature: str,
    grid: np.ndarray,
    *,
    max_rows: int = 20000,
    seed: int = 0,
) -> np.ndarray:
    """Calcule la dépendance partielle de la fréquence annuelle via l'interface commune des modèles."""
    if hasattr(model, "partial_dependence"):
        backend = getattr(model, "_backend", None)
        if isinstance(backend, Mapping) and feature in backend.get("columns", ()):
            pdp = model.partial_dependence(dataset, feature, grid=grid.tolist(), max_rows=max_rows, random_state=seed)
            return pdp["annual_frequency"].to_numpy(dtype=np.float64)
    sub = dataset
    if dataset.size() > max_rows:
        idx = np.sort(np.random.default_rng(seed).choice(dataset.size(), size=max_rows, replace=False))
        sub = dataset.subset_by_indices(idx)
    n = sub.size()
    dtype = np.asarray(sub.column_array(feature)).dtype
    out = np.empty(grid.size, dtype=np.float64)
    for k, val in enumerate(grid):
        proxy = sub._with_col_overrides({feature: np.full(n, val, dtype=dtype)})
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
    """Mesure la hausse moyenne de déviance de Poisson hors échantillon par permutation de chaque variable."""
    y = np.asarray(val_dataset.column_array("claim_number"), dtype=np.float64)
    n = y.size
    rng = np.random.default_rng(seed)
    base_dev = {name: mean_poisson_deviance(y, model.predict(val_dataset)) for name, model in fitted_models.items()}
    rows: list[dict[str, Any]] = []
    for feat in features:
        col_vals = np.asarray(val_dataset.column_array(feat))
        uses = {name: _model_uses_feature(model, feat) for name, model in fitted_models.items()}
        deltas: dict[str, list[float]] = {name: [] for name in fitted_models}
        for _ in range(n_repeats):
            perm = col_vals[rng.permutation(n)]
            proxy = val_dataset._with_col_overrides({feat: perm})
            for name, model in fitted_models.items():
                if not uses[name]:
                    deltas[name].append(0.0)
                    continue
                dev_p = mean_poisson_deviance(y, model.predict(proxy))
                deltas[name].append(dev_p - base_dev[name])
        for name, vals in deltas.items():
            rows.append({"feature": feat, "modele": name, "delta_deviance": float(np.mean(vals)), "delta_sd": float(np.std(vals))})
    return pd.DataFrame(rows)

def plot_fig1_predictive(
    tag: str,
    summary: pd.DataFrame,
    fold_deltas: Mapping[str, np.ndarray],
    outdir: Path,
) -> None:
    """Trace le gain relatif par rapport au modèle nul et l'écart apparié au GLM.

    Args:
        tag: Libellé du péril en majuscules.
        summary: Tableau de synthèse des métriques hors pli par modèle.
        fold_deltas: Écarts de déviance par pli face au GLM, indexés par nom de modèle.
        outdir: Dossier de sortie de la figure.
    """
    names = list(summary["modele"])
    challengers = [n for n in names if n != "GLM"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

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
    ax1.set_xlabel("Gain relatif de déviance hors pli face au modèle nul (%)")
    ax1.xaxis.set_major_formatter(DECIMAL_COMMA)
    ax1.set_title("(a) Gain relatif face au modèle nul", loc="left", fontsize=10)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.axvline(0.0, color=INK, lw=1.0, ls="--", label="GLM (référence)")
    if challengers:
        yc = np.arange(len(challengers))[::-1]
        sub = summary.set_index("modele")
        xmin, xmax = 0.0, 0.0
        for yi, name in zip(yc, challengers):
            row = sub.loc[name]
            d = float(row["ecart_vs_glm"])
            se = float(row["et_vs_glm"])
            c = MODEL_STYLE[name]["color"]
            # Met chaque écart de pli à l'échelle totale (K * delta_k) pour le comparer à la somme.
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
    ax2.set_xlabel(r"$\Delta D$ hors pli, apparié au GLM (négatif = meilleur ; barre épaisse $\pm 1\,\mathrm{ET}$, fine $\pm 1{,}96\,\mathrm{ET}$)")
    ax2.set_title("(b) Comparaison appariée pli par pli face au GLM", loc="left", fontsize=10)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"{tag} — Arbitrage prédictif hors pli (5-CV)", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_{tag.lower()}_01_predictive.png", dpi=150)
    plt.close(fig)

def plot_fig2_calibration(
    tag: str,
    exposures: Mapping[str, pd.DataFrame],
    balances: Mapping[str, float],
    outdir: Path,
) -> None:
    """Trace le rapport observé sur attendu hors pli selon la durée d'exposition par modèle.

    Args:
        tag: Libellé du péril en majuscules.
        exposures: Tableaux d'équilibre hors pli par tranche d'exposition, par modèle.
        balances: Équilibre global hors pli (observé sur prédit) de chaque modèle.
        outdir: Dossier de sortie de la figure.
    """
    names = list(exposures)
    m = len(names)
    fig, ax = plt.subplots(figsize=(max(9.5, 1.6 * m + 6.0), 4.2))
    bands = list(exposures[names[0]]["band"])
    base_x = np.arange(len(bands), dtype=float)
    offsets = np.linspace(-0.26, 0.26, m) if m > 1 else np.array([0.0])
    ymin, ymax = 0.85, 1.15
    for off, name in zip(offsets, names):
        df = exposures[name].set_index("band").reindex(bands)
        oe = np.maximum(df["oe_ratio"].to_numpy(dtype=float), 1e-4)
        ymin = min(ymin, float(np.nanmin(oe)) * 0.92)
        ymax = max(ymax, float(np.nanmax(oe)) * 1.18)
        st = MODEL_STYLE[name]
        ax.plot(base_x + off, oe, marker=st["marker"], ls="none", ms=6.5, color=st["color"],
                label=f"{name} (équilibre {balances[name]:.3f})".replace(".", ","))
    ax.axhline(1.0, color=GREY, lw=0.9)
    ax.set_xticks(base_x, bands, fontsize=9)
    ax.set_ylim(max(0.3, ymin), min(3.6, ymax))
    plain_log_axis(ax)
    ax.set_ylabel("Ratio O/E (échelle log)")
    ax.set_xlabel("Durée d'exposition")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=min(m, 3), frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(f"{tag} — Observé / attendu hors pli selon la durée d'exposition", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_{tag.lower()}_02_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def _bin_continuous(values: np.ndarray, expo: np.ndarray, *, peril: str, step_md: float, n_bins_bi: int) -> tuple[np.ndarray, list[str]]:
    """Regroupe une variable continue par pas fixe (MD) ou par quantiles d'exposition (BI)."""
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
    labels = []
    for i in range(edges.size - 1):
        inside = vals[codes == i]
        low, high = (float(inside.min()), float(inside.max())) if inside.size else (edges[i], edges[i + 1])
        labels.append(f"{low:.0f}" if round(low) == round(high) else f"{low:.0f}–{high:.0f}")
    return codes, labels

def draw_local_calibration(
    ax: plt.Axes,
    xs: np.ndarray,
    observed: np.ndarray,
    predicted: Mapping[str, np.ndarray],
    *,
    nominal: bool = False,
    detached: int = 0,
    ci: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Trace la fréquence observée et les prédictions par classe.

    Les courbes ne relient que des classes ordonnées : les modalités nominales et les `detached`
    premières classes (valeurs manquantes) restent des points isolés.

    Args:
        ax: Axe de tracé.
        xs: Positions des classes.
        observed: Fréquence observée par classe.
        predicted: Fréquence prédite par classe et par modèle.
        nominal: Vrai si les classes n'ont pas d'ordre.
        detached: Nombre de classes initiales à ne pas relier.
        ci: Bornes basse et haute de l'intervalle de confiance de la fréquence observée.

    Returns:
        Poignées de légende par série.
    """
    start = xs.size if nominal else detached
    line, points = slice(start, None), slice(0, start)
    n_side = max(len(predicted), 1)
    if ci is not None:
        lower, upper = ci
        ax.fill_between(xs[line], lower[line], upper[line], color=INK, alpha=0.10, lw=0)
        ax.errorbar(xs[points], observed[points], yerr=[(observed - lower)[points], (upper - observed)[points]],
                    fmt="none", ecolor=INK, alpha=0.45, lw=1.2, capsize=2.5, zorder=4)
    ax.plot(xs[line], observed[line], color=INK, lw=2.2, marker="o", ms=4.2, zorder=6)
    ax.plot(xs[points], observed[points], color=INK, ls="none", marker="o", ms=5.0, zorder=6)
    label = "Observé" if ci is None else "Observé (IC 95 %)"
    handles: dict[str, Any] = {label: Line2D([], [], color=INK, lw=2.2, marker="o", ms=4.2)}
    for rank, (name, freq) in enumerate(predicted.items()):
        st = MODEL_STYLE[name]
        side = rank - n_side // 2
        shift = 0.10 * (side if side < 0 else side + 1)
        ax.plot(xs[line], freq[line], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=5)
        ax.plot(xs[points] + shift, freq[points], color=st["color"], ls="none", marker=st["marker"], ms=4.6, zorder=5)
        handles[name] = Line2D([], [], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=4.2)
    return handles

def plot_fig3_local_oof(
    data: PerilData,
    oofs: Mapping[str, np.ndarray],
    outdir: Path,
) -> None:
    """Trace la calibration locale hors pli par exercice, âges et région belge.

    Args:
        data: Données préparées du péril.
        oofs: Prédictions hors pli du nombre de sinistres par modèle.
        outdir: Dossier de sortie de la figure.
    """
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

        predicted = {name: np.bincount(codes, weights=oof, minlength=k)[ok] / e_bin[ok] for name, oof in oofs.items()}
        handles_map.update(draw_local_calibration(ax, xs, obs_freq, predicted, nominal=title == "Région belge"))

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
        ax_e.set_xticks(xs, [labels[i] for i in xs], fontsize=7.6, rotation=32 if k > 7 else 0, ha="right" if k > 7 else "center")
        ax_e.spines[["top", "right", "left"]].set_visible(False)

    fig.legend(list(handles_map.values()), list(handles_map.keys()), loc="upper center", ncol=len(handles_map), frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{data.tag} — Calibration locale hors pli : fréquences observées et prédites", x=0.5, ha="center", fontsize=11.5)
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
    """Trace les dépendances partielles multi-modèles et l'importance par permutation hors échantillon.

    Args:
        data: Données préparées du péril.
        fitted_models: Modèles ajustés sur le pli d'entraînement.
        val_dataset: Échantillon de validation utilisé pour les courbes et les permutations.
        importance_df: Tableau des hausses de déviance par variable et par modèle.
        outdir: Dossier de sortie de la figure.
        seed: Graine aléatoire pour le sous-échantillonnage des dépendances partielles.
    """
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
    ax_imp.xaxis.set_major_formatter(DECIMAL_COMMA)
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
    """Trace la distribution des fréquences annuelles prédites sur `game` par modèle.

    Args:
        tag: Libellé du péril en majuscules.
        game_preds: Vecteurs de fréquences annuelles prédites sur `game`, indexés par modèle.
        outdir: Dossier de sortie de la figure.
    """
    if not game_preds:
        return
    names = [n for n in MODEL_ORDER if n in game_preds]
    fig, ax1 = plt.subplots(figsize=(8.4, 4.5))
    upper = max(float(np.quantile(arr, 0.995)) for arr in game_preds.values())
    grid = np.linspace(0.0, upper * 1.05, 300)
    width = max(len(n) for n in names)
    stats_lines: list[str] = [f"{'Modèle':<{width}} | moy. | σ | P99"]
    for name in names:
        arr = game_preds[name]
        st = MODEL_STYLE[name]
        if float(np.std(arr)) > 1e-12:
            kde = scipy.stats.gaussian_kde(arr)
            ax1.plot(grid, kde(grid), color=st["color"], ls=st["ls"], lw=st["lw"], label=name)
        stats_lines.append(f"{name:<{width}} | {np.mean(arr):.4f} | {np.std(arr):.4f} | {np.quantile(arr, 0.99):.4f}".replace(".", ","))
    if "GLM" in game_preds:
        ax1.axvline(float(np.mean(game_preds["GLM"])), color=INK, lw=1.0, ls="--", label="Moyenne GLM")
    ax1.text(0.98, 0.96, "\n".join(stats_lines), transform=ax1.transAxes, ha="right", va="top", fontsize=7.6,
             family="monospace", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID))
    ax1.set_xlim(0.0, upper * 1.05)
    ax1.set_ylim(0.0, None)
    ax1.set_xlabel("Fréquence annuelle prédite (exposition = 1)")
    ax1.set_ylabel("Densité")
    ax1.grid(color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="center right")
    ax1.set_title(f"{tag} — Fréquences annuelles prédites sur game (exercices observés 2021–2024)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_{tag.lower()}_05_game.png", dpi=150)
    plt.close(fig)

def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> pd.DataFrame:
    """Calcule la synthèse comparative et génère les figures d'un péril.

    Args:
        data: Données et plis préparés du péril.
        args: Arguments issus de la ligne de commande.
        outdir: Dossier de sortie des tableaux et graphiques.

    Returns:
        Tableau récapitulatif des performances comparées des modèles pour ce péril.
    """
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
    exposures: dict[str, pd.DataFrame] = {}
    balances: dict[str, float] = {}

    for name, (model, cache_kwargs) in models.items():
        cv, oof, _ = cross_validate(model, data, cache_dir, cache_key(CACHE_NAMES.get(name, name), peril), **cache_kwargs)
        cvs[name] = cv
        oofs[name] = oof
        fold_totals[name] = np.asarray(cv.fold_scores, dtype=np.float64) * n_valid
        exposures[name] = oof_exposure_table(data.train, oof)
        balances[name] = float(y.sum() / oof.sum())

    best_name = min(names, key=lambda n: float(fold_totals[n].sum()))
    game_preds = _load_game_predictions(peril, root, names)

    vs_best_map = {
        name: paired_fold_comparison(fold_totals[name], fold_totals[best_name], min_tolerance=0.0)
        for name in names
    }
    tol_best = fixed_1se_tolerance(
        [c.delta for c in vs_best_map.values()],
        [c.std_error for c in vs_best_map.values()],
        n_std_errors=1.0,
    )

    rows: list[dict[str, Any]] = []
    fold_deltas_vs_glm: dict[str, np.ndarray] = {}
    for name in names:
        vs_glm = paired_fold_comparison(fold_totals[name], fold_totals["GLM"], min_tolerance=0.0)
        vs_best = vs_best_map[name]
        fold_deltas_vs_glm[name] = fold_totals[name] - fold_totals["GLM"]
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
            "se_1se_ref_meilleur": tol_best,
            "dans_1_et_meilleur": bool(vs_best.delta <= tol_best),
            "equilibre_oof": balances[name],
        }
        if name in game_preds:
            g = game_preds[name]
            row |= {"game_mean": float(np.mean(g)), "game_std": float(np.std(g)), "game_p99": float(np.quantile(g, 0.99))}
        if args.with_oot:
            print(f"[{data.tag}] Validation hors temps (OOT) : {name}...", flush=True)
            oot_model = models[name][0]
            if name == "RF":
                years = np.asarray(data.train.column_array("admi_risk_year"), dtype=np.int64)
                oot_scale = float(np.sum(years < int(years.max()))) / float(max(years.size, 1))
                rf_row = _read_summary_row(root, MODEL_DIRS["RF"], "summary_rf.csv", peril)
                if rf_row is not None:
                    oot_model = PoissonRandomForestFrequencyModel(
                        PHASE,
                        ML_FEATURES,
                        n_estimators=int(rf_row["n_trees"]),
                        max_features=int(rf_row["mtry"]),
                        min_samples_leaf=max(1, int(round(oot_scale * int(rf_row["nodesize"])))),
                        min_leaf_exposure=oot_scale * _summary_value(rf_row, "min_leaf_exposure", float, 50.0),
                        leaf_prior_gamma=_summary_value(rf_row, "leaf_prior_gamma", float, 1.0),
                        geo_granularity=_summary_value(rf_row, "geo_granularity", str, "province_region"),
                        min_category_exposure=oot_scale * _summary_value(rf_row, "min_category_exposure", float, 1000.0),
                        cat_smooth=_summary_value(rf_row, "cat_smooth", float, 50.0),
                        compute_oob=False,
                        random_state=args.seed,
                        include_risk_year=True,
                    )
            oot = out_of_time_validation(oot_model, data.train, _transformers())
            row |= {f"oot_{k}": v for k, v in oot.items()}
        rows.append(row)

    summary = pd.DataFrame(rows)
    save_table(outdir, f"comparison_{peril}_summary", summary, show=True)

    plot_fig1_predictive(data.tag, summary, fold_deltas_vs_glm, outdir)
    plot_fig2_calibration(data.tag, exposures, balances, outdir)
    plot_fig3_local_oof(data, oofs, outdir)
    plot_fig5_game(data.tag, game_preds, outdir)

    # Réajuste une fois sur le premier pli pour évaluer PDP et permutation hors échantillon.
    if not args.fast:
        print(f"[{data.tag}] Calcul PDP multi-modèles et importance par permutation (pli 1 hors échantillon)...", flush=True)
        train_f0, valid_f0, _ = data.folds[0]
        fitted_f0 = {name: model.fit(train_f0) for name, (model, _) in models.items()}
        # Union des variables mobilisées par tous les modèles afin de comparer sur un périmètre commun.
        perm_features = list(dict.fromkeys((*ML_FEATURES, *models["GLM"][0].spec.variables)))
        imp_df = _agnostic_permutation_importance(fitted_f0, valid_f0, perm_features, n_repeats=args.perm_repeats, seed=args.seed)
        save_table(outdir, f"comparison_{peril}_permutation_importance", imp_df)
        plot_fig4_effects_importance(data, fitted_f0, valid_f0, imp_df, outdir, seed=args.seed)

    print(f"[{data.tag}] comparaison terminée en {time.time() - start:.1f} s.", flush=True)
    return summary

def main(argv: list[str] | None = None, *, peril_data: dict[str, PerilData] | None = None) -> None:
    """Exécute la comparaison uniformisée des modèles de fréquence sur les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="chemin du fichier CSV d'entrée")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_comparaison", help="dossier des figures et tableaux comparatifs")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gbm-backend", choices=("sklearn", "lightgbm"), default=None,
                        help="moteur du GBM (défaut : celui de summary_gbm.csv)")
    parser.add_argument("--perm-repeats", type=int, default=3, help="répétitions de la permutation par variable")
    parser.add_argument("--fast", action="store_true", help="génère les figures 1, 2, 3 et 5 depuis le cache sans réajuster les modèles")
    parser.add_argument(
        "--with-oot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="active la validation hors temps (out-of-time) pour tous les modèles (activée par défaut)",
    )
    parser.add_argument("--skip-oot", dest="with_oot", action="store_false", help="désactive la validation hors temps (alias de --no-with-oot)")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {p: peril_data[p] for p in args.perils} if peril_data is not None else load_perils(args.input, args.perils)
    frames = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "comparison_all_perils", pd.concat(frames, ignore_index=True), show=True)
    print(f"[TERMINÉ] sorties comparatives dans {outdir}")

if __name__ == "__main__":
    main()