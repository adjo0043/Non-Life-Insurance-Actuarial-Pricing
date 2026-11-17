"""Compare les modèles de fréquence par leurs mesures de lift, sur l'apprentissage et hors pli.

Usage :
    python scripts/frequency/run_frequency_lift.py -i Data/sample_auto_ulb.csv -o outputs/frequence_lift [--boot 200] [--reuse]

Sorties : predictions_frequence.csv, mesures_lift.csv, ecarts_vs_glm.csv, mesures_hors_pli_7_modeles.csv et figures.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.lift import bootstrap_lift, lift_curves, lift_summary, ordered_gini, ordered_lorenz  # noqa: E402
from actuarial_pricing.modeling.oof_cache import cached_out_of_fold, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import _poisson_deviance, prepare_cv_folds  # noqa: E402
from run_frequency_gbm import _gbm  # noqa: E402
from run_frequency_nn import _nn  # noqa: E402
from run_frequency_rf import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, PHASE, _rf, _transformers  # noqa: E402

# Couleurs fixes par modèle (palette catégorielle validée), marqueurs en second codage.
STYLE = {
    "GLM": ("#2a78d6", "o"),
    "GAM": ("#eb6834", "s"),
    "Forêt": ("#1baf7a", "^"),
    "GBM": ("#eda100", "D"),
    "Réseau": ("#e87ba4", "v"),
}
# Modèles ajoutés à la comparaison hors pli : nom affiché, colonne du fichier de run_frequency_cann.py, couleur, marqueur.
EXTRA_MODELS = {"GAM 2": ("hors_pli__GAM_2", "#4a3aa8", "P"), "CANN": ("hors_pli__CANN", "#8a5a2b", "X")}
SAMPLES = {"apprentissage": "Apprentissage", "hors_pli": "Hors pli (5 plis)"}
INK, MUTED = "#0b0b0b", "#52514e"


def _best_forest(path: str = "outputs/frequence_rf/grille_rf_oob.csv", outputs_root: Optional[Path] = None) -> tuple[int, int]:
    """Couple (mtry, taille minimale des feuilles) retenu par run_frequency_rf.py ; (3, 100) à défaut."""
    target = path
    if outputs_root is not None and not os.path.exists(target):
        sibling = outputs_root / "frequence_rf" / "grille_rf_oob.csv"
        if sibling.exists():
            target = str(sibling)
    elif outputs_root is not None:
        sibling = outputs_root / "frequence_rf" / "grille_rf_oob.csv"
        if sibling.exists():
            target = str(sibling)
    if not os.path.exists(target):
        return 3, 100
    grid = pd.read_csv(target, sep=";", encoding="utf-8")
    best = grid.loc[grid["dev_oob"].idxmin()]
    return int(best["mtry"]), int(best["nodesize"])


def _best_gbm(path: str = "outputs/frequence_gbm/grille_gbm_cv.csv", outputs_root: Optional[Path] = None) -> tuple[int, int]:
    """Couple (profondeur, taille minimale des feuilles) retenu par run_frequency_gbm.py ; (4, 500) à défaut."""
    target = path
    if outputs_root is not None:
        sibling = outputs_root / "frequence_gbm" / "grille_gbm_cv.csv"
        if sibling.exists():
            target = str(sibling)
    if not os.path.exists(target):
        return 4, 500
    grid = pd.read_csv(target, sep=";", encoding="utf-8")
    best = grid.loc[grid["dev_cv"].idxmin()]
    return int(best["interaction_depth"]), int(best["min_leaf"])


def _models(seed: int, outputs_root: Optional[Path] = None) -> dict:
    """Construit les cinq modèles retenus en validation croisée."""
    common = dict(features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS, kept_category_levels=M_FINAL_KEPT_LEVELS)
    return {
        "GLM": PoissonGLMFrequencyModel(PHASE, include_quadratic_age=True, **common),
        "GAM": PoissonGAMFrequencyModel(PHASE, **common),
        "Forêt": _rf(*_best_forest(outputs_root=outputs_root), 500, seed, oob=False),
        "GBM": _gbm(*_best_gbm(outputs_root=outputs_root), seed),
        "Réseau": _nn((20, 10), 1e-4, 40, seed),
    }


def _predict_all(train: PolicyDataset, seed: int, outdir: str = "outputs/frequence_lift") -> pd.DataFrame:
    """Calcule les prédictions sur l'apprentissage et hors pli de chaque modèle."""
    prepared = train
    for tr in _transformers():
        prepared = tr.fit(prepared).transform_dataset(prepared)
    ids = [r.policy_id for r in train]
    assert ids == [r.policy_id for r in prepared], "le prétraitement doit garder l'ordre des polices"
    out = pd.DataFrame({"id": ids, "claims": train.column_array("claim_number"), "exposure": train.column_array("admi_risk_exposure"),
                        "year": train.column_array("admi_risk_year").astype(int)})
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(outdir)
    outputs_root = Path(outdir).resolve().parent
    cache_keys = {
        "GLM": ("M_final", frozenset()),
        "GAM": ("GAM_final", frozenset()),
        "Forêt": ("RF", frozenset({"compute_oob"})),
        "GBM": ("GBM", frozenset()),
        "Réseau": ("NN", frozenset()),
    }
    for name, model in _models(seed, outputs_root=outputs_root).items():
        start = time.time()
        out[f"apprentissage__{name}"] = model.fit(prepared).predict(prepared)
        m_key, ig = cache_keys[name]
        preds, folds = cached_out_of_fold(
            model,
            train,
            cache_dir=cache_dir,
            model_key=m_key,
            n_splits=5,
            transformers=_transformers(),
            random_state=42,
            prepared_folds=prepared_folds,
            ignore_hyperparams=ig,
        )
        out[f"hors_pli__{name}"] = preds
        out["fold"] = folds
        print(f"{name:7s} prédit en {time.time() - start:.0f} s", flush=True)
    return out


def _columns(preds: pd.DataFrame, sample: str) -> dict[str, np.ndarray]:
    """Renvoie les prédictions d'un échantillon, indexées par modèle."""
    return {name: preds[f"{sample}__{name}"].to_numpy() for name in STYLE}


def _summaries(preds: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mesures ponctuelles, intervalles bootstrap et écarts appariés au GLM."""
    y, e = preds["claims"].to_numpy(), preds["exposure"].to_numpy()
    rows, diffs, boots = [], [], []
    for sample in SAMPLES:
        cols = _columns(preds, sample)
        boot = bootstrap_lift(y, cols, e, n_boot=n_boot, base="GLM", random_state=seed)
        boot["sample"] = sample
        boots.append(boot)
        for name, mu in cols.items():
            point = lift_summary(y, mu, e)
            if name != "GLM":
                point["ordered_gini"] = ordered_gini(y, cols["GLM"], mu)
            b = boot[boot["model"] == name]
            row = {"echantillon": sample, "modele": name, **point}
            for key in ("deviance", "icc", "abc", "gini", "ordered_gini"):
                if key in b and b[key].notna().any():
                    row[f"{key}_bas"], row[f"{key}_haut"] = b[key].quantile([0.025, 0.975]).to_numpy()
            rows.append(row)
        glm = boot[boot["model"] == "GLM"].set_index("replicate")
        for name in STYLE:
            if name == "GLM":
                continue
            b = boot[boot["model"] == name].set_index("replicate")
            row = {"echantillon": sample, "modele": name}
            point, ref = lift_summary(y, cols[name], e), lift_summary(y, cols["GLM"], e)
            # Pour ABC, le meilleur tarif est le plus proche de 0 : on compare les valeurs absolues.
            for key, f in (("deviance", lambda v: v), ("icc", lambda v: v), ("abc", abs)):
                d = f(b[key]) - f(glm[key])
                row[f"delta_{key}"] = float(f(point[key]) - f(ref[key]))
                row[f"delta_{key}_bas"], row[f"delta_{key}_haut"] = d.quantile([0.025, 0.975]).to_numpy()
                row[f"part_tirages_meilleur_{key}"] = float((d < 0).mean())
            row["gini_ordonne_vs_glm"] = ordered_gini(y, cols["GLM"], cols[name])
            row["gini_ordonne_glm_vs_modele"] = ordered_gini(y, cols[name], cols["GLM"])
            diffs.append(row)
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.concat(boots, ignore_index=True)


def _style_axes(ax: plt.Axes) -> None:
    """Grille discrète et axes sobres."""
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _plot_errors(summary: pd.DataFrame, path: str) -> None:
    """Déviance sur l'apprentissage face à la déviance hors pli, avec intervalles bootstrap."""
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    s = summary.set_index(["echantillon", "modele"])
    for name, (color, marker) in STYLE.items():
        a, h = s.loc[("apprentissage", name)], s.loc[("hors_pli", name)]
        ax.errorbar(a["deviance"], h["deviance"], xerr=[[a["deviance"] - a["deviance_bas"]], [a["deviance_haut"] - a["deviance"]]],
                    yerr=[[h["deviance"] - h["deviance_bas"]], [h["deviance_haut"] - h["deviance"]]], fmt=marker, color=color, ms=7,
                    mec="white", mew=1.2, elinewidth=1.2, capsize=0, label=name)
    lo = min(summary["deviance_bas"].min(), 0.16)
    hi = summary["deviance_haut"].max()
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Déviance moyenne sur l'apprentissage", fontsize=9)
    ax.set_ylabel("Déviance moyenne hors pli", fontsize=9)
    _style_axes(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_curves(preds: pd.DataFrame, path: str) -> None:
    """Courbes CC et LC du GLM, puis écart CC - LC de chaque modèle sur l'apprentissage et hors pli."""
    y, e = preds["claims"].to_numpy(), preds["exposure"].to_numpy()
    grid = np.linspace(0.0, 1.0, 401)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    plt.subplots_adjust(wspace=0.26)
    glm = lift_curves(y, preds["hors_pli__GLM"].to_numpy(), e).on_grid(grid)
    ax = axes[0]
    ax.plot(grid, grid, color=MUTED, lw=0.8, ls=":", label="Tarif constant")
    ax.plot(grid, glm["lc"], color=STYLE["GLM"][0], lw=2, label="Lorenz LC (primes)")
    ax.plot(grid, glm["cc"], color="#e34948", lw=2, ls="--", label="Concentration CC (sinistres)")
    ax.fill_between(grid, glm["lc"], glm["cc"], color="#e34948", alpha=0.12)
    ax.set_title("GLM, hors pli : CC et LC", fontsize=10, fontweight="bold")
    ax.set_xlabel("Part de l'exposition (polices classées par fréquence prédite)", fontsize=9)
    ax.set_ylabel("Part cumulée", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for ax, sample in zip(axes[1:], SAMPLES):
        for name, (color, _) in STYLE.items():
            c = lift_curves(y, preds[f"{sample}__{name}"].to_numpy(), e).on_grid(grid)
            ax.plot(grid, c["cc"] - c["lc"], color=color, lw=2, label=name)
        ax.axhline(0.0, color=MUTED, lw=0.8)
        ax.set_title(f"{SAMPLES[sample]} : CC - LC", fontsize=10, fontweight="bold")
        ax.set_xlabel("Part de l'exposition", fontsize=9)
    axes[1].set_ylabel("Part des sinistres - part des primes", fontsize=9)
    axes[2].set_title(f"{SAMPLES['hors_pli']} : CC - LC (échelle agrandie)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8, frameon=False, loc="lower left")
    for ax in axes:
        _style_axes(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_icc_abc(summary: pd.DataFrame, path: str) -> None:
    """ICC et ABC de chaque modèle avec intervalles bootstrap, apprentissage et hors pli."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    plt.subplots_adjust(wspace=0.3)
    s = summary.set_index(["echantillon", "modele"])
    for ax, key, title in zip(axes, ("icc", "abc"), ("ICC (plus petit = mieux)", "ABC = ICC - ILC (plus proche de 0 = mieux)")):
        for k, (name, (color, marker)) in enumerate(STYLE.items()):
            for shift, sample, face in ((-0.15, "apprentissage", "white"), (0.15, "hors_pli", color)):
                r = s.loc[(sample, name)]
                ax.errorbar(k + shift, r[key], yerr=[[r[key] - r[f"{key}_bas"]], [r[f"{key}_haut"] - r[key]]], fmt=marker, color=color,
                            mfc=face, ms=7, elinewidth=1.4, capsize=0)
        ax.set_xticks(range(len(STYLE)), list(STYLE), fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        if key == "abc":
            ax.axhline(0.0, color=MUTED, lw=0.8)
        _style_axes(ax)
    axes[0].plot([], [], "o", color=MUTED, mfc="white", label="Apprentissage")
    axes[0].plot([], [], "o", color=MUTED, label="Hors pli")
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_alpha(preds: pd.DataFrame, path: str) -> None:
    """ICC et ABC intégrés de 0 à alpha, hors pli."""
    y, e = preds["claims"].to_numpy(), preds["exposure"].to_numpy()
    grid = np.linspace(0.0, 1.0, 401)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    plt.subplots_adjust(wspace=0.3)
    for name, (color, _) in STYLE.items():
        c = lift_curves(y, preds[f"hors_pli__{name}"].to_numpy(), e).on_grid(grid)
        axes[0].plot(grid, c["icc"] - grid**2 / 2, color=color, lw=2, label=name)
        axes[1].plot(grid, c["abc"], color=color, lw=2, label=name)
    axes[0].set_ylabel("ICC(alpha) - alpha²/2", fontsize=9)
    axes[1].set_ylabel("ABC(alpha)", fontsize=9)
    axes[0].set_title("Hors pli : ICC(alpha) sans la constante alpha²/2", fontsize=10, fontweight="bold")
    axes[1].set_title("Hors pli : ABC(alpha)", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.axhline(0.0, color=MUTED, lw=0.8)
        ax.set_xlabel("alpha (part de l'exposition)", fontsize=9)
        _style_axes(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_ordered(preds: pd.DataFrame, path: str) -> None:
    """Courbes de Lorenz ordonnées hors pli des quatre autres modèles face au GLM."""
    y = preds["claims"].to_numpy()
    base = preds["hors_pli__GLM"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    plt.subplots_adjust(wspace=0.3)
    axes[0].plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    for name, (color, _) in STYLE.items():
        if name == "GLM":
            continue
        c = ordered_lorenz(y, base, preds[f"hors_pli__{name}"].to_numpy())
        x, v = c["premium_share"].to_numpy(), c["loss_share"].to_numpy()
        g = ordered_gini(y, base, preds[f"hors_pli__{name}"].to_numpy())
        axes[0].plot(x, v, color=color, lw=2, label=f"{name} (Gini ordonné {g:.3f})")
        axes[1].plot(x, v - x, color=color, lw=2, label=name)
    axes[0].set_xlabel("Part des primes du GLM", fontsize=9)
    axes[0].set_ylabel("Part des sinistres", fontsize=9)
    axes[0].set_title("Lorenz ordonnée face au GLM (hors pli)", fontsize=10, fontweight="bold")
    axes[1].axhline(0.0, color=MUTED, lw=0.8)
    axes[1].set_xlabel("Part des primes du GLM", fontsize=9)
    axes[1].set_ylabel("Part des sinistres - part des primes", fontsize=9)
    axes[1].set_title("Écart à la diagonale (sous 0 : polices trop chères selon le GLM)", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    for ax in axes:
        _style_axes(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _gain_curve(y: np.ndarray, mu: np.ndarray, e: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Part des sinistres captée par la part d'exposition de plus forte fréquence prédite."""
    order = np.argsort(-mu / e, kind="mergesort")
    x = np.concatenate([[0.0], np.cumsum(e[order]) / e.sum()])
    g = np.concatenate([[0.0], np.cumsum(y[order]) / y.sum()])
    return np.interp(grid, x, g)


def _seven_models(preds: pd.DataFrame, cann_path: str, n_boot: int, seed: int, outdir: str) -> None:
    """Compare hors pli les cinq modèles, le GAM 2 et le modèle combiné.

    Args:
        preds: Prédictions des cinq modèles, avec le numéro de pli.
        cann_path: Fichier des prédictions hors pli du GAM 2 et du modèle combiné.
        n_boot: Nombre de tirages bootstrap.
        seed: Graine du bootstrap.
        outdir: Dossier de sortie.
    """
    extra = pd.read_csv(cann_path, sep=";", encoding="utf-8").set_index("id").loc[preds["id"]]
    y, e, fold = preds["claims"].to_numpy(), preds["exposure"].to_numpy(), preds["fold"].to_numpy()
    cols = {name: preds[f"hors_pli__{name}"].to_numpy() for name in STYLE}
    cols.update({name: extra[col].to_numpy() for name, (col, _, _) in EXTRA_MODELS.items()})
    style = {**STYLE, **{name: (color, marker) for name, (_, color, marker) in EXTRA_MODELS.items()}}
    # Modèle homogène hors pli : la fréquence de chaque pli est estimée sur les quatre autres.
    homogeneous = np.empty_like(e)
    for k in np.unique(fold):
        homogeneous[fold == k] = e[fold == k] * y[fold != k].sum() / e[fold != k].sum()
    d0 = _poisson_deviance(y, homogeneous)
    boot = bootstrap_lift(y, cols, e, n_boot=n_boot, base="GLM", random_state=seed).pivot(index="replicate", columns="model", values="deviance")
    grid = np.linspace(0.0, 1.0, 401)
    rows = []
    for name, mu in cols.items():
        point = lift_summary(y, mu, e)
        folds = [_poisson_deviance(y[fold == k], mu[fold == k]) for k in np.unique(fold)]
        gain = _gain_curve(y, mu, e, np.array([0.1, 0.2]))
        diff = boot[name] - boot["GLM"]
        rows.append({"modele": name, "deviance_cv": float(np.mean(folds)), "d2": 1.0 - point["deviance"] / d0, "icc": point["icc"], "abc": point["abc"], "gini": point["gini"],
                     "gain_10": gain[0], "gain_20": gain[1], "ecart_deviance_vs_glm": point["deviance"] - lift_summary(y, cols["GLM"], e)["deviance"],
                     "ecart_bas": float(diff.quantile(0.025)), "ecart_haut": float(diff.quantile(0.975))})
    table = pd.DataFrame(rows).sort_values("deviance_cv").reset_index(drop=True)
    table.to_csv(os.path.join(outdir, "mesures_hors_pli_7_modeles.csv"), sep=";", index=False, encoding="utf-8")
    print(f"\nComparaison hors pli à sept modèles (déviance du modèle homogène : {d0:.6f}) :")
    print(table.round(6).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    plt.subplots_adjust(wspace=0.3)
    ax = axes[0]
    for k, r in table.iterrows():
        color, marker = style[r["modele"]]
        ax.errorbar(1e4 * r["ecart_deviance_vs_glm"], k, xerr=[[1e4 * (r["ecart_deviance_vs_glm"] - r["ecart_bas"])], [1e4 * (r["ecart_haut"] - r["ecart_deviance_vs_glm"])]],
                    fmt=marker, color=color, ms=7, mec="white", mew=1.0, elinewidth=1.4, capsize=0)
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(table)), [f"{m}  (D² = {100 * d:.2f} %)" for m, d in zip(table["modele"], table["d2"])], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Écart de déviance hors pli au GLM (x 10^-4), intervalle bootstrap apparié à 95 %", fontsize=9)
    ax = axes[1]
    for name, mu in cols.items():
        ax.plot(grid, _gain_curve(y, mu, e, grid) - grid, color=style[name][0], lw=1.8, label=name)
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.set_xlabel("Part de l'exposition, polices de plus forte fréquence prédite d'abord", fontsize=9)
    ax.set_ylabel("Part des sinistres captée - part de l'exposition", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    for ax in axes:
        _style_axes(ax)
    fig.savefig(os.path.join(outdir, "fig_lift_7_modeles.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Calcule les prédictions, les mesures de lift et les figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_lift")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boot", type=int, default=200, help="nombre de tirages bootstrap")
    parser.add_argument("--reuse", action="store_true", help="relit predictions_frequence.csv au lieu de réajuster")
    parser.add_argument("--cann-predictions", default="outputs/frequence_cann/predictions_hors_pli_cann_gam2.csv")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    pred_path = os.path.join(args.outdir, "predictions_frequence.csv")
    if args.reuse and os.path.exists(pred_path):
        preds = pd.read_csv(pred_path, sep=";", encoding="utf-8")
    else:
        train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
        preds = _predict_all(train, args.seed, args.outdir)
        preds.to_csv(pred_path, sep=";", index=False, encoding="utf-8")
    y = preds["claims"].to_numpy()
    for name in STYLE:
        folds = [_poisson_deviance(y[preds["fold"] == k], preds.loc[preds["fold"] == k, f"hors_pli__{name}"].to_numpy()) for k in range(5)]
        print(f"{name:7s} déviance par pli = {np.round(folds, 6).tolist()}  moyenne = {np.mean(folds):.6f}", flush=True)
    summary, diffs, boot = _summaries(preds, args.boot, args.seed)
    summary.to_csv(os.path.join(args.outdir, "mesures_lift.csv"), sep=";", index=False, encoding="utf-8")
    diffs.to_csv(os.path.join(args.outdir, "ecarts_vs_glm.csv"), sep=";", index=False, encoding="utf-8")
    boot.to_csv(os.path.join(args.outdir, "tirages_bootstrap.csv"), sep=";", index=False, encoding="utf-8")
    cols = ["echantillon", "modele", "deviance", "icc", "ilc", "abc", "gini", "ordered_gini", "observed_over_expected"]
    print(summary[cols].round(5).to_string(index=False))
    print(diffs.round(5).to_string(index=False))
    _plot_errors(summary, os.path.join(args.outdir, "fig_lift_erreurs.png"))
    _plot_curves(preds, os.path.join(args.outdir, "fig_lift_courbes.png"))
    _plot_icc_abc(summary, os.path.join(args.outdir, "fig_lift_icc_abc.png"))
    _plot_alpha(preds, os.path.join(args.outdir, "fig_lift_alpha.png"))
    _plot_ordered(preds, os.path.join(args.outdir, "fig_lift_lorenz_ordonnee.png"))
    cann_predictions = args.cann_predictions
    if cann_predictions == "outputs/frequence_cann/predictions_hors_pli_cann_gam2.csv" and not os.path.exists(cann_predictions):
        sibling_cann = Path(args.outdir).resolve().parent / "frequence_cann" / "predictions_hors_pli_cann_gam2.csv"
        if sibling_cann.exists():
            cann_predictions = str(sibling_cann)
    if os.path.exists(cann_predictions):
        _seven_models(preds, cann_predictions, args.boot, args.seed, args.outdir)
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
