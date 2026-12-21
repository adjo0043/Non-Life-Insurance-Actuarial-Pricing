"""Comparaison uniformisée des modèles de sévérité (Baseline, GLM Gamma, GLM LogNormal, GAM et Composite GPD en MD).

Lit les spécifications retenues dans `severite_glm` et `severite_gam`, évalue tous les candidats sur les
mêmes 5 plis stratifiés, sélectionne le modèle le plus parcimonieux selon la règle 1-ET et génère les
tableaux récapitulatifs, le choix JSON et les figures de diagnostic.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.base import NUMERIC_FEATURES, SeverityModel  # noqa: E402
from actuarial_pricing.modeling.severity import (  # noqa: E402
    BaselineMeanSeverityModel,
    CompositeSplicedSeverityModel,
    GAMSeverityModel,
    GammaGLMSeverityModel,
)
from actuarial_pricing.modeling.validation import paired_fold_comparison  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    DECIMAL_COMMA,
    GREY,
    GRID,
    ORANGE,
    PERILS,
    PHASE,
    PerilSeverityData,
    assess_severity,
    cross_validate_severity,
    load_severity_perils,
    null_severity_oof,
    outputs_root,
    save_table,
    selected_severity_glm,
    write_game_severity_predictions,
)

MODEL_COLORS: dict[str, str] = {
    "Baseline": "#8c8c8c",
    "Baseline_Annuel": "#56b4e9",
    "GLM": "#1b365d",
    "GLM_LogNormal": "#cc79a7",
    "GAM": "#009e73",
    "Composite_GPD": "#d55e00",
}
DISPLAY_NAMES: dict[str, str] = {
    "Baseline": "Constante",
    "Baseline_Annuel": "Exercice seul",
    "GLM": "GLM Gamma",
    "GLM_LogNormal": "GLM log-normal",
    "GAM": "GAM",
    "Composite_GPD": "Composite GPD",
}
# Prédictions constantes par pli ou par exercice : leurs tranches reflètent les plis, pas la calibration
PIECEWISE_CONSTANT: frozenset[str] = frozenset({"Baseline", "Baseline_Annuel"})
COMPLEXITY_RANK: dict[str, int] = {
    "Baseline": 0,
    "Baseline_Annuel": 1,
    "GLM": 2,
    "GLM_LogNormal": 2,
    "GAM": 3,
    "Composite_GPD": 4,
}

def _composite_size(model: CompositeSplicedSeverityModel) -> float:
    """Compte les coefficients du modèle composite : couche attritionnelle, propension, forme et échelle GPD."""
    attritional, propensity, _ = model.components
    inner = attritional._fitted_inner
    return float(inner._fit_result.beta.size + propensity._beta.size + 2)

def _read_gam_config(root: Path, peril: str) -> tuple[str, float, float]:
    """Lit la configuration GAM retenue (`smoothing_method`, `gamma_gcv`, `smoothing_lambda`)."""
    path = root / "severite_gam" / "summary_sev_gam.csv"
    if path.exists():
        df = pd.read_csv(path, sep=";", encoding="utf-8")
        sub = df[df["peril"].astype(str).str.lower() == peril.lower()]
        if not sub.empty:
            row = sub.iloc[0]
            method = str(row["smoothing_method"]) if "smoothing_method" in sub.columns and pd.notna(row["smoothing_method"]) else "gcv"
            gamma_gcv = float(row["gamma_gcv"]) if "gamma_gcv" in sub.columns and pd.notna(row["gamma_gcv"]) else 1.5
            lam = float(row["smoothing_lambda"]) if "smoothing_lambda" in sub.columns and pd.notna(row["smoothing_lambda"]) else 10.0
            return method, gamma_gcv, lam
    return "gcv", 1.5, 10.0

def build_candidate_models(data: PerilSeverityData, root: Path) -> dict[str, SeverityModel]:
    """Construit le dictionnaire des modèles de sévérité candidats pour un péril.

    Args:
        data: Données du péril à modéliser.
        root: Dossier racine des sorties contenant les spécifications GLM et GAM.

    Returns:
        Dictionnaire associant chaque nom de candidat à son instance `SeverityModel`.
    """
    peril = data.peril
    glm = selected_severity_glm(peril, root)
    hp = dict(glm.hyperparameters)
    alpha = float(hp.get("alpha", 0.0))
    geo_gran = str(hp.get("geo_granularity", "region"))
    min_clm = float(hp.get("min_level_claims", 15.0 if peril == "md" else 10.0))
    forms = dict(hp.get("continuous_forms", {}))

    extra_smooth = () if any(f in NUMERIC_FEATURES for f in glm.features) else ("driv_m_age",)
    sm_method, gamma_gcv, lam = _read_gam_config(root, peril)

    models: dict[str, SeverityModel] = {
        "Baseline": BaselineMeanSeverityModel(PHASE),
        "Baseline_Annuel": GammaGLMSeverityModel(
            PHASE, ("admi_risk_year",), alpha=alpha, include_risk_year=True
        ),
        "GLM": glm,
        "GLM_LogNormal": GammaGLMSeverityModel(
            PHASE,
            glm.features,
            alpha=alpha,
            distribution_family="lognormal",
            geo_granularity=geo_gran,  # type: ignore[arg-type]
            min_level_claims=min_clm,
            continuous_forms=forms,
            include_risk_year=glm.include_risk_year,
        ),
        "GAM": GAMSeverityModel.from_glm(
            glm,
            n_splines=7 if peril == "md" else 5,
            spline_order=3,
            gamma_gcv=gamma_gcv,
            smoothing_method=sm_method,  # type: ignore[arg-type]
            smoothing_lambda=lam,
            extra_smooth_features=extra_smooth,
        ),
    }
    if peril == "md":
        models["Composite_GPD"] = CompositeSplicedSeverityModel(glm, threshold_quantile=0.95)
    return models

def plot_predictive_comparison(tag: str, summary: pd.DataFrame, outdir: Path) -> None:
    """Trace et sauvegarde la comparaison prédictive hors pli des modèles de sévérité.

    Args:
        tag: Étiquette du péril en majuscules (`MD` ou `BI`).
        summary: Tableau récapitulatif des performances hors pli par modèle.
        outdir: Dossier de sortie de la figure PNG.
    """
    names = list(summary["modele"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))
    y_pos = np.arange(len(names))[::-1]
    gains = summary["oof_gain_pct"].to_numpy(dtype=float)
    cols = [MODEL_COLORS.get(n, BLUE) for n in names]
    ax1.barh(y_pos, gains, color=cols, height=0.58)
    ax1.axvline(0.0, color="#222222", lw=0.8)
    ax1.set_yticks(y_pos, [DISPLAY_NAMES.get(n, n) for n in names])
    ax1.xaxis.set_major_formatter(DECIMAL_COMMA)
    ax1.set_xlabel("Gain relatif de déviance Gamma hors pli face au modèle constant (%)")
    ax1.set_title("(a) Gain prédictif hors pli", loc="left", fontsize=10)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    challengers = summary[summary["modele"] != "GLM"]
    yc = np.arange(len(challengers))[::-1]
    ax2.axvline(0.0, color="#222222", lw=1.0, ls="--")
    for yi, (_, r) in zip(yc, challengers.iterrows()):
        d, se = float(r["ecart_vs_glm"]), float(r["et_vs_glm"])
        c = MODEL_COLORS.get(str(r["modele"]), ORANGE)
        ax2.plot([d - 1.96 * se, d + 1.96 * se], [yi, yi], color=c, lw=1.2)
        ax2.plot([d - se, d + se], [yi, yi], color=c, lw=3.5)
        ax2.scatter([d], [yi], color=c, s=50, zorder=4)
    ax2.set_yticks(yc, [DISPLAY_NAMES.get(n, n) for n in challengers["modele"]])
    ax2.set_xlabel("Écart de déviance Gamma totale face au GLM (négatif = meilleur)")
    ax2.set_title("(b) Comparaison appariée pli par pli face au GLM", loc="left", fontsize=10)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"{tag} — Comparaison hors pli (5-CV) des modèles de sévérité", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_sev_{tag.lower()}_01_predictive.png", dpi=150)
    plt.close(fig)

def plot_calibration_comparison(tag: str, calibrations: dict[str, pd.DataFrame], outdir: Path) -> None:
    """Trace et sauvegarde les courbes de calibration hors pli (ratios O/E) par modèle.

    Args:
        tag: Étiquette du péril en majuscules (`MD` ou `BI`).
        calibrations: Tables de calibration par modèle.
        outdir: Dossier de sortie de la figure PNG.
    """
    names = [n for n in calibrations if n not in PIECEWISE_CONSTANT]
    fig, axes = plt.subplots(1, len(names), figsize=(2.9 * len(names), 3.6), sharey=True, squeeze=False)
    for idx, name in enumerate(names):
        ax = axes[0, idx]
        sub = calibrations[name]
        sub = sub[sub["bin"].astype(str) != "Total"]
        x = np.arange(1, len(sub) + 1)
        ax.plot(x, sub["oe_ratio"], "o-", color=MODEL_COLORS.get(name, BLUE), lw=1.5, ms=4.5)
        ax.axhline(1.0, color=GREY, lw=0.9, ls="--")
        ax.set_xticks(x)
        ax.set_title(DISPLAY_NAMES.get(name, name), fontsize=9.5, loc="left")
        ax.set_xlabel("Tranche prédite", fontsize=8)
        if idx == 0:
            ax.set_ylabel("Ratio O/E hors pli")
        ax.yaxis.set_major_formatter(DECIMAL_COMMA)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{tag} — Calibration hors pli (ratio Observé / Attendu) des modèles de sévérité", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_compare_sev_{tag.lower()}_02_calibration.png", dpi=150)
    plt.close(fig)

def run_peril(data: PerilSeverityData, args: argparse.Namespace, outdir: Path) -> pd.DataFrame:
    """Évalue tous les candidats d'un péril, applique la règle 1-ET et exporte les résultats.

    Args:
        data: Données et plis de validation du péril.
        args: Arguments de la ligne de commande.
        outdir: Dossier de sortie des tableaux, choix JSON et figures.

    Returns:
        Tableau récapitulatif des métriques hors pli pour le péril.
    """
    start = time.time()
    peril, tag = data.peril, data.tag
    root = outputs_root(outdir)
    models = build_candidate_models(data, root)
    _, _, null_totals = null_severity_oof(data)
    null_sum = float(null_totals.sum())

    evals: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}
    fitted_by_model: dict[str, SeverityModel] = {}
    edf_by_model: dict[str, float] = {}
    for name, m in models.items():
        cv, oof, _, totals = cross_validate_severity(m, data)
        evals[name] = (cv, oof, totals)
        fit_m = m.fit(data.prepared)
        fitted_by_model[name] = fit_m
        if name == "Baseline":
            edf_by_model[name] = 1.0
        elif name == "Composite_GPD":
            edf_by_model[name] = _composite_size(fit_m)
        else:
            diag = fit_m.diagnostics_summary() if hasattr(fit_m, "diagnostics_summary") else {}
            edf_by_model[name] = float(diag.get("edf_total", diag.get("n_params", 1.0)))

    glm_totals = evals["GLM"][2]
    best_name = min(evals, key=lambda n: float(evals[n][2].sum()))
    best_totals = evals[best_name][2]

    rows: list[dict[str, Any]] = []
    calibrations: dict[str, pd.DataFrame] = {}
    eligible_1se: list[str] = []

    for name, (cv, oof, totals) in evals.items():
        row, cal = assess_severity(name, cv, oof, totals, data, glm_totals, null_total_dev=null_sum)
        vs_best = paired_fold_comparison(totals, best_totals, min_tolerance=0.5, n_std_errors=1.0)
        within = bool(vs_best.delta <= vs_best.tolerance)
        row["edf"] = float(edf_by_model[name])
        row["meilleur_cv"] = best_name
        row["dans_1_et_meilleur"] = within
        if within:
            eligible_1se.append(name)
        rows.append(row)
        calibrations[name] = cal

    # Règle 1-ET : retient le modèle le plus parcimonieux (en degrés de liberté effectifs puis
    # complexité structurelle) à moins de 1 ET du meilleur, en écartant tout candidat qui dégrade
    # la constante hors pli dès qu'un candidat éligible fait au moins aussi bien.
    non_trivial = [n for n in eligible_1se if n != "Baseline" or peril == "bi"] or eligible_1se
    not_worse_than_null = [n for n in non_trivial if float(evals[n][2].sum()) <= null_sum + 1e-9]
    pool_1se = not_worse_than_null or non_trivial
    chosen_1se = min(
        pool_1se,
        key=lambda n: (round(edf_by_model[n], 1), COMPLEXITY_RANK.get(n, 99), float(evals[n][2].sum())),
    )
    for r in rows:
        r["retenu_1se"] = r["modele"] == chosen_1se

    if "Composite_GPD" in fitted_by_model:
        write_game_severity_predictions(fitted_by_model["Composite_GPD"], data, outdir, "composite_gpd")

    choice_payload = {
        "peril": peril,
        "best_cv_model": best_name,
        "chosen_1se_model": chosen_1se,
        "eligible_1se": eligible_1se,
    }
    (outdir / f"best_severity_{peril}_choice.json").write_text(
        json.dumps(choice_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary_df = pd.DataFrame(rows)
    save_table(outdir, f"comparison_sev_{peril}_summary", summary_df, show=True)
    if not args.no_plots:
        plot_predictive_comparison(tag, summary_df, outdir)
        plot_calibration_comparison(tag, calibrations, outdir)
    print(f"[{tag}] Comparaison sévérité terminée en {time.time() - start:.1f} s -> retenu 1-ET : {chosen_1se}.", flush=True)
    return summary_df

def main() -> None:
    """Exécute la comparaison des modèles de sévérité sur les périls demandés et exporte la synthèse."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/severite_comparaison")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    perils_data = load_severity_perils(args.input, args.perils)
    frames = [run_peril(perils_data[p], args, outdir) for p in args.perils]
    save_table(outdir, "comparison_sev_all_perils", pd.concat(frames, ignore_index=True), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
