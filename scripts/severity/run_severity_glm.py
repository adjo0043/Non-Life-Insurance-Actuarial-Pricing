"""Sélectionne par phases et évalue les GLM de sévérité matérielle (MD) et corporelle (BI).

Sur les 5 plis communs de validation croisée, exécute la sélection pas-à-pas en trois phases selon
la règle d'un écart-type sur la déviance Gamma pondérée, puis compare les lois Gamma et
Log-Normale, la modélisation en coût direct face au ratio `S / veh_value`, ainsi que la sensibilité
à un plancher de 10 € sur les micro-sinistres.
"""

from __future__ import annotations

import argparse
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

from actuarial_pricing.modeling.base import NUMERIC_FEATURES  # noqa: E402
from actuarial_pricing.modeling.severity.glm import GammaGLMSeverityModel, load_severity_glm  # noqa: E402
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
    phase_severity_candidates,
    save_table,
    write_game_severity_predictions,
)

# Régularisation douce par péril (plus forte en BI avec n = 229 sinistres)
DEFAULT_ALPHA: dict[str, float] = {"md": 1e-4, "bi": 5e-3}
MIN_CLAIMS_LEVEL: dict[str, float] = {"md": 15.0, "bi": 10.0}

def _build_glm(
    peril: str,
    features: tuple[str, ...],
    forms: dict[str, str],
    geo_gran: str = "region",
    *,
    distribution: str = "gamma",
    model_value_ratio: bool = False,
    min_severity_floor: float = 0.0,
    alpha: float | None = None,
) -> GammaGLMSeverityModel:
    """Construit un GLM de sévérité paramétré pour un péril donné."""
    # Conserve une variable factice si la sélection est vide (modèle exercice seul).
    eff_feats = features if features else ("veh_type",)
    return GammaGLMSeverityModel(
        PHASE,
        eff_feats,
        alpha=DEFAULT_ALPHA[peril] if alpha is None else alpha,
        distribution_family=distribution,  # type: ignore[arg-type]
        geo_granularity=geo_gran,  # type: ignore[arg-type]
        min_level_claims=MIN_CLAIMS_LEVEL[peril],
        continuous_forms=forms,
        include_risk_year=True,
        model_value_ratio=model_value_ratio,
        min_severity_floor=min_severity_floor,
    )

def select_phased_severity_glm(data: PerilSeverityData) -> tuple[GammaGLMSeverityModel, pd.DataFrame]:
    """Sélectionne un GLM de sévérité en trois phases selon la règle d'un écart-type.

    Args:
        data: Données préparées et plis de validation croisée du péril.

    Returns:
        Couple formé du modèle GLM retenu et du tableau retraçant le chemin de sélection.
    """
    peril = data.peril
    base_model = GammaGLMSeverityModel(
        PHASE,
        ("flg_driv_m_age",),
        alpha=DEFAULT_ALPHA[peril],
        min_level_claims=1e9,
        include_risk_year=True,
    )
    # Un facteur avec un seuil très élevé filtre toutes ses modalités hors référence (modèle exercice seul).
    base_model = GammaGLMSeverityModel(
        PHASE,
        ("veh_type",),
        alpha=DEFAULT_ALPHA[peril],
        min_level_claims=1e9,
        include_risk_year=True,
    )
    cur_cv, _, _, cur_totals = cross_validate_severity(base_model, data)
    selected_feats: list[str] = []
    selected_forms: dict[str, str] = {}
    selected_geo = "region"

    path_rows: list[dict[str, Any]] = [
        {
            "step": 0,
            "phase": "base",
            "action": "base",
            "change": "admi_risk_year:factor",
            "n_features": 0,
            "dev_gamma_cv": cur_cv.mean_score,
            "oof_total_deviance": float(cur_totals.sum()),
            "delta_vs_prev": float("nan"),
            "se_vs_prev": float("nan"),
        }
    ]
    step = 1
    phase_labels = {
        phase_k: lbl
        for phase_k, lbl in zip(
            phase_severity_candidates().keys(), ("phase I", "phase II", "phase III")
        )
    }

    for phase_enum, candidates in phase_severity_candidates().items():
        phase_name = phase_labels[phase_enum]
        while True:
            best_cand: tuple[str, str, str, GammaGLMSeverityModel, Any, np.ndarray] | None = None
            for var in candidates:
                if var in selected_feats:
                    continue
                if var == "driv_y_age" and "driv_y_add_flg" not in selected_feats:
                    continue
                trial_feats = tuple([*selected_feats, var])
                if var == "geo_postcode_2digits":
                    gran_opts = ("region", "province") if peril == "md" else ("region",)
                    for gran in gran_opts:
                        cand_m = _build_glm(peril, trial_feats, selected_forms, gran)
                        cv_c, _, _, tot_c = cross_validate_severity(cand_m, data)
                        pair = paired_fold_comparison(tot_c, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
                        if pair.delta < -pair.tolerance:
                            if best_cand is None or float(tot_c.sum()) < float(best_cand[5].sum()):
                                best_cand = (var, gran, f"+ {var}:{gran}", cand_m, cv_c, tot_c)
                elif var in NUMERIC_FEATURES:
                    for form in ("lin", "log", "quad"):
                        forms_try = {**selected_forms, var: form}
                        cand_m = _build_glm(peril, trial_feats, forms_try, selected_geo)
                        cv_c, _, _, tot_c = cross_validate_severity(cand_m, data)
                        pair = paired_fold_comparison(tot_c, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
                        if pair.delta < -pair.tolerance:
                            if best_cand is None or float(tot_c.sum()) < float(best_cand[5].sum()):
                                best_cand = (var, form, f"+ {var}:{form}", cand_m, cv_c, tot_c)
                else:
                    cand_m = _build_glm(peril, trial_feats, selected_forms, selected_geo)
                    cv_c, _, _, tot_c = cross_validate_severity(cand_m, data)
                    pair = paired_fold_comparison(tot_c, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
                    if pair.delta < -pair.tolerance:
                        if best_cand is None or float(tot_c.sum()) < float(best_cand[5].sum()):
                            best_cand = (var, "factor", f"+ {var}:factor", cand_m, cv_c, tot_c)

            if best_cand is None:
                break
            var_add, form_or_gran, label_chg, win_model, win_cv, win_totals = best_cand
            pair_prev = paired_fold_comparison(win_totals, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
            selected_feats.append(var_add)
            if var_add == "geo_postcode_2digits":
                selected_geo = form_or_gran
            elif var_add in NUMERIC_FEATURES:
                selected_forms[var_add] = form_or_gran
            cur_cv, cur_totals = win_cv, win_totals
            path_rows.append(
                {
                    "step": step,
                    "phase": phase_name,
                    "action": "ajout",
                    "change": label_chg,
                    "n_features": len(selected_feats),
                    "dev_gamma_cv": cur_cv.mean_score,
                    "oof_total_deviance": float(cur_totals.sum()),
                    "delta_vs_prev": pair_prev.delta,
                    "se_vs_prev": pair_prev.std_error,
                }
            )
            print(
                f"  [{data.tag} | {phase_name}] {label_chg} (déviance CV={cur_cv.mean_score:.5f}, "
                f"écart={pair_prev.delta:+.2f}, ET={pair_prev.std_error:.2f})",
                flush=True,
            )
            step += 1

    final_model = (
        _build_glm(peril, tuple(selected_feats), selected_forms, selected_geo)
        if selected_feats
        else base_model
    )
    return final_model, pd.DataFrame(path_rows)

def _run_benchmarks(
    base_glm: GammaGLMSeverityModel,
    base_totals: np.ndarray,
    data: PerilSeverityData,
    outdir: Path,
) -> None:
    """Exécute les trois comparaisons méthodologiques : Gamma vs Log-Normale, coût vs ratio et plancher à 10 €."""
    peril = data.peril
    feats = base_glm.features
    hp = dict(base_glm.hyperparameters)
    forms = dict(hp.get("continuous_forms", {}))
    geo = str(hp.get("geo_granularity", "region"))
    min_clm = float(hp.get("min_level_claims", MIN_CLAIMS_LEVEL[peril]))
    alpha = float(hp.get("alpha", DEFAULT_ALPHA[peril]))

    dist_rows = []
    for dist in ("gamma", "lognormal"):
        m = GammaGLMSeverityModel(
            PHASE, feats, alpha=alpha, distribution_family=dist,  # type: ignore[arg-type]
            geo_granularity=geo, min_level_claims=min_clm, continuous_forms=forms,  # type: ignore[arg-type]
        )
        cv, oof, _, tot = cross_validate_severity(m, data)
        row, _ = assess_severity(f"GLM_{dist}", cv, oof, tot, data, base_totals)
        dist_rows.append(row)
    save_table(outdir, f"sev_glm_{peril}_distributions", pd.DataFrame(dist_rows), show=True)

    ratio_rows = []
    for use_ratio in (False, True):
        feats_r = tuple(dict.fromkeys([*feats, "veh_value"])) if not use_ratio else tuple(f for f in feats if f != "veh_value") or ("veh_type",)
        m = GammaGLMSeverityModel(
            PHASE, feats_r, alpha=alpha, geo_granularity=geo,  # type: ignore[arg-type]
            min_level_claims=min_clm, continuous_forms={k: v for k, v in forms.items() if k in feats_r},
            model_value_ratio=use_ratio,
        )
        cv, oof, _, tot = cross_validate_severity(m, data)
        lbl = "Ratio (S / veh_value)" if use_ratio else "Coût direct S (€)"
        row, _ = assess_severity(lbl, cv, oof, tot, data, base_totals)
        ratio_rows.append(row)
    save_table(outdir, f"sev_glm_{peril}_value_ratio", pd.DataFrame(ratio_rows), show=True)

    # L'évaluation reste faite sur la cible de validation brute malgré le plancher d'entraînement.
    floor_rows = []
    for flr in (0.0, 10.0):
        m = GammaGLMSeverityModel(
            PHASE, feats, alpha=alpha, geo_granularity=geo,  # type: ignore[arg-type]
            min_level_claims=min_clm, continuous_forms=forms, min_severity_floor=flr,
        )
        cv, oof, _, tot = cross_validate_severity(m, data)
        row, _ = assess_severity(f"floor={flr:g}€", cv, oof, tot, data, base_totals)
        floor_rows.append(row)
    save_table(outdir, f"sev_glm_{peril}_floor_sensitivity", pd.DataFrame(floor_rows), show=True)

def plot_calibration(tag: str, cal: pd.DataFrame, outdir: Path) -> None:
    """Trace la calibration hors pli par tranche de sévérité prédite.

    Args:
        tag: Libellé du péril affiché dans le titre et le nom de fichier.
        cal: Tableau de calibration hors pli par tranche.
        outdir: Dossier de sortie où enregistrer la figure.
    """
    sub = cal[cal["bin"].astype(str) != "Total"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    x = np.arange(1, len(sub) + 1)
    ax1.plot(x, sub["observed_severity"], "o-", color=BLUE, lw=1.8, label="Observé (OOF)")
    ax1.plot(x, sub["expected_severity"], "s--", color=ORANGE, lw=1.6, label="Prédit GLM (OOF)")
    ax1.set_xticks(x)
    ax1.set_xlabel("Tranche de sévérité prédite hors pli")
    ax1.set_ylabel("Coût moyen par sinistre (€)")
    ax1.set_title("(a) Observé vs Prédit par classe", loc="left", fontsize=10)
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.bar(x, sub["oe_ratio"], color=BLUE, width=0.6)
    ax2.axhline(1.0, color=GREY, lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xlabel("Tranche de sévérité prédite hors pli")
    ax2.set_ylabel("Ratio Observé / Attendu (O/E)")
    ax2.yaxis.set_major_formatter(DECIMAL_COMMA)
    ax2.set_title("(b) Ratio O/E hors pli", loc="left", fontsize=10)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{tag} — Diagnostics hors pli du GLM Gamma de sévérité", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_sev_glm_{tag.lower()}_calibration.png", dpi=150)
    plt.close(fig)

def run_peril(data: PerilSeverityData, args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    """Sélectionne ou recharge le GLM de sévérité, l'évalue et exporte ses diagnostics pour un péril.

    Args:
        data: Données préparées du péril à modéliser.
        args: Arguments CLI du script.
        outdir: Dossier de sortie des spécifications, tableaux et figures.

    Returns:
        Dictionnaire des métriques hors pli et diagnostics du modèle ajusté.
    """
    start = time.time()
    peril, tag = data.peril, data.tag
    spec_path = outdir / f"sev_glm_{peril}_spec.json"

    if args.reuse_selection and spec_path.exists():
        model = load_severity_glm(spec_path)
        print(f"[{tag}] Spécification GLM sévérité relue dans {spec_path}", flush=True)
    else:
        model, path_df = select_phased_severity_glm(data)
        save_table(outdir, f"sev_glm_{peril}_selection_path", path_df, show=True)

    _, _, null_totals = null_severity_oof(data)
    cv, oof, _, totals = cross_validate_severity(model, data)
    row, cal = assess_severity(f"GLM_{peril}", cv, oof, totals, data, totals, null_total_dev=float(null_totals.sum()))

    fitted = model.fit(data.prepared)
    diag = fitted.diagnostics_summary()
    row |= {
        "n_params": diag["n_params"],
        "dispersion": diag["dispersion"],
        "pseudo_aic": diag["pseudo_aic"],
        "pseudo_bic": diag["pseudo_bic"],
        "features": ",".join(model.features),
    }

    save_table(outdir, f"sev_glm_{peril}_coefficients", fitted.coefficient_table(), show=True)
    save_table(outdir, f"sev_glm_{peril}_calibration_oof", cal, show=True)
    model.to_json(spec_path, cv_mean_deviance=float(cv.mean_score), n_params=int(diag["n_params"]))
    write_game_severity_predictions(fitted, data, outdir, "glm")
    _run_benchmarks(model, totals, data, outdir)
    if not args.no_plots:
        plot_calibration(tag, cal, outdir)
    print(f"[{tag}] GLM sévérité terminé en {time.time() - start:.1f} s.", flush=True)
    return row

def main() -> None:
    """Analyse les arguments CLI et exécute la modélisation GLM de sévérité sur les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/severite_glm")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--reuse-selection", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    perils_data = load_severity_perils(args.input, args.perils)
    summaries = [run_peril(perils_data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_sev_glm", pd.DataFrame(summaries), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
