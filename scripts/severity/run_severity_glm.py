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
from actuarial_pricing.modeling.severity._design import severity_log_likelihood  # noqa: E402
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

# Aucune pénalité : les modèles retenus comptent au plus cinq coefficients
DEFAULT_ALPHA: dict[str, float] = {"md": 0.0, "bi": 0.0}
MIN_CLAIMS_LEVEL: dict[str, float] = {"md": 15.0, "bi": 10.0}
INCLUDE_RISK_YEAR_BY_PERIL: dict[str, bool] = {"md": True, "bi": False}
# 2022 et 2023 ne diffèrent pas significativement de 2024 : modalités fusionnées avec la référence
POOLED_YEARS: dict[str, tuple[int, ...]] = {"md": (2022, 2023), "bi": ()}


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
    include_risk_year: bool | None = None,
) -> GammaGLMSeverityModel:
    """Construit un GLM de sévérité paramétré pour un péril donné."""
    eff_feats = features if features else ("admi_risk_year",)
    return GammaGLMSeverityModel(
        PHASE,
        eff_feats,
        alpha=DEFAULT_ALPHA[peril] if alpha is None else alpha,
        distribution_family=distribution,  # type: ignore[arg-type]
        geo_granularity=geo_gran,  # type: ignore[arg-type]
        min_level_claims=MIN_CLAIMS_LEVEL[peril],
        continuous_forms=forms,
        include_risk_year=INCLUDE_RISK_YEAR_BY_PERIL[peril] if include_risk_year is None else include_risk_year,
        model_value_ratio=model_value_ratio,
        min_severity_floor=min_severity_floor,
        pooled_years=POOLED_YEARS[peril],
    )


def select_phased_severity_glm(data: PerilSeverityData) -> tuple[GammaGLMSeverityModel, pd.DataFrame]:
    """Sélectionne un GLM de sévérité en trois phases selon la règle d'un écart-type."""
    peril = data.peril
    inc_yr = INCLUDE_RISK_YEAR_BY_PERIL[peril]
    base_model = GammaGLMSeverityModel(
        PHASE,
        ("admi_risk_year",),
        alpha=DEFAULT_ALPHA[peril],
        include_risk_year=inc_yr,
        pooled_years=POOLED_YEARS[peril],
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
            "change": "admi_risk_year:factor" if inc_yr else "constante",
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
            best_cand: tuple[str, str, str, Any, np.ndarray] | None = None
            for var in candidates:
                if var in selected_feats or (var == "driv_y_age" and "driv_y_add_flg" not in selected_feats):
                    continue
                trial_feats = tuple([*selected_feats, var])
                if var == "geo_postcode_2digits":
                    options = [(g, f"+ {var}:{g}", _build_glm(peril, trial_feats, selected_forms, g)) for g in (("region", "province") if peril == "md" else ("region",))]
                elif var in NUMERIC_FEATURES:
                    options = [(f, f"+ {var}:{f}", _build_glm(peril, trial_feats, {**selected_forms, var: f}, selected_geo)) for f in ("lin", "log", "quad")]
                else:
                    options = [("factor", f"+ {var}:factor", _build_glm(peril, trial_feats, selected_forms, selected_geo))]
                for form_or_gran, label_chg, cand_m in options:
                    cv_c, _, _, tot_c = cross_validate_severity(cand_m, data)
                    pair = paired_fold_comparison(tot_c, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
                    if pair.delta < -pair.tolerance and (best_cand is None or float(tot_c.sum()) < float(best_cand[4].sum())):
                        best_cand = (var, form_or_gran, label_chg, cv_c, tot_c)

            if best_cand is None:
                break
            var_add, form_or_gran, label_chg, win_cv, win_totals = best_cand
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
                f"  [{phase_name}] ajout : {label_chg} (déviance CV={cur_cv.mean_score:.5f}, "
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
) -> dict[str, dict[str, Any]]:
    """Exécute les trois comparaisons méthodologiques : Gamma vs Log-Normale, coût vs ratio et plancher à 10 €."""
    peril = data.peril
    feats = base_glm.features
    hp = dict(base_glm.hyperparameters)
    forms = dict(hp.get("continuous_forms", {}))
    geo = str(hp.get("geo_granularity", "region"))
    min_clm = float(hp.get("min_level_claims", MIN_CLAIMS_LEVEL[peril]))
    alpha = float(hp.get("alpha", DEFAULT_ALPHA[peril]))
    pooled = tuple(hp.get("pooled_years", ()))

    dist_rows = []
    for dist in ("gamma", "lognormal"):
        m = GammaGLMSeverityModel(
            PHASE, feats, alpha=alpha, distribution_family=dist,  # type: ignore[arg-type]
            geo_granularity=geo, min_level_claims=min_clm, continuous_forms=forms,  # type: ignore[arg-type]
            include_risk_year=base_glm.include_risk_year,
            pooled_years=pooled,
        )
        cv, oof, _, tot = cross_validate_severity(m, data)
        oof_ll = 0.0
        for train_fold, val_fold, _ in data.folds:
            fitted_k = m.fit(train_fold)
            val_pos = val_fold.filter_positive_claims()
            y_va = np.asarray(val_pos.column_array("claim_amount"), dtype=np.float64) / np.asarray(
                val_pos.column_array("claim_number"), dtype=np.float64
            )
            w_va = np.asarray(val_pos.column_array("claim_number"), dtype=np.float64)
            p_va = fitted_k.predict(val_pos)
            disp_k = float(fitted_k.diagnostics_summary()["dispersion"])
            if dist == "lognormal":
                assert fitted_k._design is not None and fitted_k._fit_result is not None
                eff_y = fitted_k._effective_risk_years(val_pos, fitting=False)
                x_va = fitted_k._design.build_parametric(val_pos, effective_years=eff_y)
                off_va = np.nan_to_num(fitted_k._total_log_offset(val_pos), nan=0.0, posinf=0.0, neginf=0.0)
                oof_ll += severity_log_likelihood(
                    y_va, p_va, w_va, disp_k, distribution="lognormal", log_location=x_va @ fitted_k._fit_result.beta + off_va
                )
            else:
                oof_ll += severity_log_likelihood(y_va, p_va, w_va, disp_k, distribution="gamma")
        row, _ = assess_severity(f"GLM_{dist}", cv, oof, tot, data, base_totals)
        row["oof_loglik"] = oof_ll
        dist_rows.append(row)
    save_table(outdir, f"sev_glm_{peril}_distributions", pd.DataFrame(dist_rows))

    ratio_rows = []
    for use_ratio in (False, True):
        feats_r = tuple(dict.fromkeys([*feats, "veh_value"])) if not use_ratio else tuple(f for f in feats if f != "veh_value") or ("admi_risk_year",)
        m = GammaGLMSeverityModel(
            PHASE, feats_r, alpha=alpha, geo_granularity=geo,  # type: ignore[arg-type]
            min_level_claims=min_clm, continuous_forms={k: v for k, v in forms.items() if k in feats_r},
            include_risk_year=base_glm.include_risk_year,
            pooled_years=pooled,
            model_value_ratio=use_ratio,
        )
        cv, oof, _, tot = cross_validate_severity(m, data)
        lbl = "Ratio (S / veh_value)" if use_ratio else "Coût direct S (€)"
        row, _ = assess_severity(lbl, cv, oof, tot, data, base_totals)
        ratio_rows.append(row)
    save_table(outdir, f"sev_glm_{peril}_value_ratio", pd.DataFrame(ratio_rows))

    # L'évaluation reste faite sur la cible de validation brute malgré le plancher d'entraînement.
    floor_rows = []
    for flr in (0.0, 10.0):
        m = GammaGLMSeverityModel(
            PHASE, feats, alpha=alpha, geo_granularity=geo,  # type: ignore[arg-type]
            min_level_claims=min_clm, continuous_forms=forms,
            include_risk_year=base_glm.include_risk_year,
            pooled_years=pooled,
            min_severity_floor=flr,
        )
        cv, oof, _, tot = cross_validate_severity(m, data)
        row, _ = assess_severity(f"floor={flr:g}€", cv, oof, tot, data, base_totals)
        floor_rows.append(row)
    save_table(outdir, f"sev_glm_{peril}_floor_sensitivity", pd.DataFrame(floor_rows))
    return {"lognormal": dist_rows[1], "ratio": ratio_rows[1], "floor10": floor_rows[1]}


def plot_calibration(tag: str, cal: pd.DataFrame, outdir: Path) -> None:
    """Trace la calibration hors pli par tranche de sévérité prédite."""
    sub = cal[cal["bin"].astype(str) != "Total"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    x = np.arange(1, len(sub) + 1)
    ax1.plot(x, sub["observed_severity"], "o-", color=BLUE, lw=1.8, label="Observé")
    ax1.plot(x, sub["expected_severity"], "s--", color=ORANGE, lw=1.6, label="Prédit hors pli (GLM)")
    ax1.set_xticks(x)
    ax1.set_xlabel("Tranche de sévérité prédite hors pli")
    ax1.set_ylabel("Coût moyen par sinistre (€)")
    ax1.set_title("(a) Observé et prédit par classe", loc="left", fontsize=10)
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
    """Sélectionne ou recharge le GLM de sévérité, l'évalue et exporte ses diagnostics pour un péril."""
    start = time.time()
    peril, tag = data.peril, data.tag
    spec_path = outdir / f"sev_glm_{peril}_spec.json"
    n_decisions: int | None = None

    if args.reuse_selection and spec_path.exists():
        model = load_severity_glm(spec_path)
    else:
        print(f"[{tag}] Sélection par phases...", flush=True)
        model, path_df = select_phased_severity_glm(data)
        n_decisions = len(path_df) - 1
        save_table(outdir, f"sev_glm_{peril}_selection_path", path_df)

    _, _, null_totals = null_severity_oof(data)
    cv, oof, _, totals = cross_validate_severity(model, data)
    row, cal = assess_severity(f"GLM_{peril}", cv, oof, totals, data, totals, null_total_dev=float(null_totals.sum()))

    fitted = model.fit(data.prepared)
    diag = fitted.diagnostics_summary()
    row |= {
        "n_params": diag["n_params"],
        "dispersion": diag["dispersion"],
        "log_likelihood": diag["log_likelihood"],
        "aic": diag["aic"],
        "bic": diag["bic"],
        "pseudo_aic": diag["pseudo_aic"],
        "pseudo_bic": diag["pseudo_bic"],
        "features": ",".join(model.features),
    }

    save_table(outdir, f"sev_glm_{peril}_coefficients", fitted.coefficient_table())
    save_table(outdir, f"sev_glm_{peril}_calibration_oof", cal)
    model.to_json(spec_path, cv_mean_deviance=float(cv.mean_score), n_params=int(diag["n_params"]))
    write_game_severity_predictions(fitted, data, outdir, "glm")
    bench = _run_benchmarks(model, totals, data, outdir)
    if not args.no_plots:
        plot_calibration(tag, cal, outdir)

    forms = dict(model.hyperparameters.get("continuous_forms", {}))
    geo = str(model.hyperparameters.get("geo_granularity", "region"))
    display_feats = (
        *(("admi_risk_year",) if model.include_risk_year else ()),
        *(v for v in model.features if v != "admi_risk_year"),
    )
    terms_desc = (
        " + ".join(
            f"{f}:{geo if f == 'geo_postcode_2digits' else forms.get(f, 'factor')}"
            for f in display_feats
        )
        if display_feats
        else "constante"
    )
    origin = f"{n_decisions} décision{'s' if n_decisions != 1 else ''}" if n_decisions is not None else "spec relue"
    print(f"[{tag}] GLM sévérité retenu (k={int(row['n_params'])}, {origin}, {time.time() - start:.1f} s) : {terms_desc}", flush=True)
    print(
        f"  CV 5 plis : déviance={row['dev_gamma_cv']:.5f} ± {row['dev_gamma_sd']:.5f} | "
        f"gain OOF={row['oof_gain_pct']:+.2f}% | équilibre={row['equilibre_oof']:.4f} | "
        f"phi={row['dispersion']:.2f} | RMSE={row['rmse_oof']:.0f} € | MAE={row['mae_oof']:.0f} €",
        flush=True,
    )
    ln, rat, flr = bench["lognormal"], bench["ratio"], bench["floor10"]
    print(
        f"  Benchmarks : Log-Normale={ln['verdict_vs_glm']} ({ln['ecart_vs_glm']:+.2f}, ET {ln['et_vs_glm']:.2f}) | "
        f"Ratio S/veh_value={rat['verdict_vs_glm']} ({rat['ecart_vs_glm']:+.2f}) | "
        f"Plancher 10 €={flr['verdict_vs_glm']} ({flr['ecart_vs_glm']:+.4f})",
        flush=True,
    )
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
    summary_df = pd.DataFrame(summaries)
    save_table(outdir, "summary_sev_glm", summary_df)
    cols = [c for c in ("peril", "n_params", "features", "dev_gamma_cv", "oof_gain_pct", "equilibre_oof", "dispersion", "rmse_oof", "mae_oof") if c in summary_df.columns]
    print(f"\n### Synthèse GLM sévérité\n{summary_df[cols].to_string(index=False, float_format=lambda v: f'{v:.5g}')}", flush=True)
    print(f"[TERMINÉ] sorties détaillées enregistrées dans {outdir}", flush=True)


if __name__ == "__main__":
    main()