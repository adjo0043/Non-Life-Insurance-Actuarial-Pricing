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
import scipy.stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.base import NUMERIC_FEATURES  # noqa: E402
from actuarial_pricing.modeling.severity._design import severity_log_likelihood, weighted_gamma_deviance  # noqa: E402
from actuarial_pricing.modeling.severity.baseline import BaselineMeanSeverityModel  # noqa: E402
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
    include_risk_year: bool = True,
    distribution: str = "gamma",
    model_value_ratio: bool = False,
    min_severity_floor: float = 0.0,
    alpha: float | None = None,
) -> GammaGLMSeverityModel:
    """Construit un GLM de sévérité paramétré pour un péril donné."""
    eff_feats = features if features else (("admi_risk_year",) if include_risk_year else ("flg_driv_y_age",))
    return GammaGLMSeverityModel(
        PHASE,
        eff_feats,
        alpha=DEFAULT_ALPHA[peril] if alpha is None else alpha,
        distribution_family=distribution,  # type: ignore[arg-type]
        geo_granularity=geo_gran,  # type: ignore[arg-type]
        min_level_claims=MIN_CLAIMS_LEVEL[peril],
        continuous_forms=forms,
        include_risk_year=include_risk_year,
        model_value_ratio=model_value_ratio,
        min_severity_floor=min_severity_floor,
    )

def _quasi_aicc_delta(
    dev_prev: float,
    k_prev: int,
    dev_cand: float,
    k_cand: int,
    phi_ref: float,
    n_obs: int,
) -> float:
    """Calcule la variation de Quasi-AICc à dispersion de référence fixée (slides 83 et 89–90)."""
    pen_prev = 2.0 * k_prev + 2.0 * k_prev * (k_prev + 1.0) / max(float(n_obs) - float(k_prev) - 1.0, 1.0)
    pen_cand = 2.0 * k_cand + 2.0 * k_cand * (k_cand + 1.0) / max(float(n_obs) - float(k_cand) - 1.0, 1.0)
    return (dev_cand - dev_prev) / max(phi_ref, 1e-8) + (pen_cand - pen_prev)

def _fit_train_stats(model: Any, data: PerilSeverityData) -> tuple[float, int, float]:
    """Ajuste `model` sur tout l'échantillon préparé et renvoie `(déviance_totale, n_params, dispersion_pearson)`."""
    fitted = model.fit(data.prepared)
    if hasattr(fitted, "diagnostics_summary"):
        diag = fitted.diagnostics_summary()
        return float(diag["deviance"]), int(diag["n_params"]), float(diag["dispersion"])
    preds = fitted.predict(data.prepared_claiming)
    y = data.observed_severity
    w = data.claim_weights
    w_sum = float(np.sum(w))
    dev_tot = float(w_sum * weighted_gamma_deviance(y, preds, w))
    df_resid = max(float(data.claiming.size()) - 1.0, 1.0)
    phi = max(float(np.sum(w * ((y - preds) / preds) ** 2) / df_resid), 1e-8)
    return dev_tot, 1, phi

def select_phased_severity_glm(data: PerilSeverityData) -> tuple[GammaGLMSeverityModel, pd.DataFrame]:
    """Sélectionne un GLM de sévérité en trois phases (test annuel + Quasi-AICc à phi fixe + 5-CV + retrait arrière).

    Args:
        data: Données préparées et plis de validation croisée du péril.

    Returns:
        Couple formé du modèle GLM retenu et du tableau retraçant le chemin de sélection.
    """
    peril = data.peril
    n_obs = data.claiming.size()

    const_model = BaselineMeanSeverityModel(PHASE)
    const_cv, _, _, const_totals = cross_validate_severity(const_model, data)
    const_dev, const_k, const_phi = _fit_train_stats(const_model, data)

    year_model = GammaGLMSeverityModel(
        PHASE,
        ("admi_risk_year",),
        alpha=DEFAULT_ALPHA[peril],
        include_risk_year=True,
    )
    year_cv, _, _, year_totals = cross_validate_severity(year_model, data)
    year_dev, year_k, year_phi = _fit_train_stats(year_model, data)

    lrt_year = max((const_dev - year_dev) / max(year_phi, 1e-8), 0.0)
    p_lrt_year = float(scipy.stats.chi2.sf(lrt_year, df=max(year_k - const_k, 1)))
    include_risk_year = bool(p_lrt_year < 0.05 and float(year_totals.sum()) < float(const_totals.sum()))

    if include_risk_year:
        cur_cv, cur_totals = year_cv, year_totals
        cur_dev, cur_k, cur_phi = year_dev, year_k, year_phi
        base_change = f"admi_risk_year:factor (p_LRT={p_lrt_year:.4g})"
    else:
        cur_cv, cur_totals = const_cv, const_totals
        cur_dev, cur_k, cur_phi = const_dev, const_k, const_phi
        base_change = f"constante (admi_risk_year non retenu, p_LRT={p_lrt_year:.4g})"

    selected_feats: list[str] = []
    selected_forms: dict[str, str] = {}
    selected_geo = "region"

    path_rows: list[dict[str, Any]] = [
        {
            "step": 0,
            "phase": "base",
            "action": "base",
            "change": base_change,
            "n_features": 0,
            "n_params": cur_k,
            "dev_gamma_cv": cur_cv.mean_score,
            "oof_total_deviance": float(cur_totals.sum()),
            "delta_vs_prev": float("nan"),
            "se_vs_prev": float("nan"),
            "folds_won_vs_prev": 0,
            "delta_qaicc": float("nan"),
        }
    ]
    print(
        f"  [{data.tag} | base] {base_change} (déviance CV={cur_cv.mean_score:.5f}, tot={cur_totals.sum():.2f})",
        flush=True,
    )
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
            best_cand: tuple[str, str, str, Any, np.ndarray, float, int, float, float] | None = None
            for var in candidates:
                if var in selected_feats:
                    continue
                if var == "driv_y_age" and "driv_y_add_flg" not in selected_feats:
                    continue
                trial_feats = tuple([*selected_feats, var])
                if var == "geo_postcode_2digits":
                    opts = [(g, selected_forms, g, f"+ {var}:{g}") for g in (("region", "province") if peril == "md" else ("region",))]
                elif var in NUMERIC_FEATURES:
                    opts = [(fm, {**selected_forms, var: fm}, selected_geo, f"+ {var}:{fm}") for fm in ("lin", "log", "quad")]
                else:
                    opts = [("factor", selected_forms, selected_geo, f"+ {var}:factor")]

                for fm_or_gran, f_try, g_try, lbl_chg in opts:
                    cand_m = _build_glm(peril, trial_feats, f_try, g_try, include_risk_year=include_risk_year)
                    cv_c, _, _, tot_c = cross_validate_severity(cand_m, data)
                    pair = paired_fold_comparison(tot_c, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
                    if not (pair.delta < -0.5 and pair.folds_won >= 3):
                        continue
                    c_dev, c_k, c_phi = _fit_train_stats(cand_m, data)
                    if c_k <= cur_k:
                        continue
                    d_qaicc = _quasi_aicc_delta(cur_dev, cur_k, c_dev, c_k, c_phi, n_obs)
                    if d_qaicc < 0.0:
                        if best_cand is None or float(tot_c.sum()) < float(best_cand[4].sum()):
                            best_cand = (var, fm_or_gran, lbl_chg, cv_c, tot_c, c_dev, c_k, c_phi, d_qaicc)

            if best_cand is None:
                break
            var_add, form_or_gran, label_chg, win_cv, win_totals, win_dev, win_k, win_phi, win_dqaicc = best_cand
            pair_prev = paired_fold_comparison(win_totals, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
            selected_feats.append(var_add)
            if var_add == "geo_postcode_2digits":
                selected_geo = form_or_gran
            elif var_add in NUMERIC_FEATURES:
                selected_forms[var_add] = form_or_gran
            cur_cv, cur_totals = win_cv, win_totals
            cur_dev, cur_k, cur_phi = win_dev, win_k, win_phi
            path_rows.append(
                {
                    "step": step,
                    "phase": phase_name,
                    "action": "ajout",
                    "change": label_chg,
                    "n_features": len(selected_feats),
                    "n_params": cur_k,
                    "dev_gamma_cv": cur_cv.mean_score,
                    "oof_total_deviance": float(cur_totals.sum()),
                    "delta_vs_prev": pair_prev.delta,
                    "se_vs_prev": pair_prev.std_error,
                    "folds_won_vs_prev": pair_prev.folds_won,
                    "delta_qaicc": win_dqaicc,
                }
            )
            print(
                f"  [{data.tag} | {phase_name}] {label_chg} (k={cur_k}, déviance CV={cur_cv.mean_score:.5f}, "
                f"écart={pair_prev.delta:+.2f}, ET={pair_prev.std_error:.2f}, plis={pair_prev.folds_won}/5, dQAICc={win_dqaicc:+.2f})",
                flush=True,
            )
            step += 1

        # Retrait rétrograde en fin de phase (slides 85–86)
        while len(selected_feats) > 1:
            best_drop: tuple[float, str, Any, np.ndarray, float, int, float, float] | None = None
            for v_rem in list(selected_feats):
                if v_rem == "driv_y_add_flg" and "driv_y_age" in selected_feats:
                    continue
                rem_feats = tuple(f for f in selected_feats if f != v_rem)
                rem_forms = {k: v for k, v in selected_forms.items() if k != v_rem}
                rem_geo = "region" if v_rem == "geo_postcode_2digits" else selected_geo
                rem_m = _build_glm(peril, rem_feats, rem_forms, rem_geo, include_risk_year=include_risk_year)
                cv_r, _, _, tot_r = cross_validate_severity(rem_m, data)
                r_dev, r_k, r_phi = _fit_train_stats(rem_m, data)
                d_qaicc_keep = _quasi_aicc_delta(r_dev, r_k, cur_dev, cur_k, cur_phi, n_obs)
                improves_cv = float(tot_r.sum()) < float(cur_totals.sum()) - 0.1
                redundant_qaicc = d_qaicc_keep >= 0.0 and float(tot_r.sum()) <= float(cur_totals.sum())
                if improves_cv or redundant_qaicc:
                    if best_drop is None or float(tot_r.sum()) < best_drop[0]:
                        best_drop = (float(tot_r.sum()), v_rem, cv_r, tot_r, r_dev, r_k, r_phi, -d_qaicc_keep)
            if best_drop is None:
                break
            _, v_drop, drop_cv, drop_totals, drop_dev, drop_k, drop_phi, drop_dqaicc = best_drop
            pair_prev = paired_fold_comparison(drop_totals, cur_totals, min_tolerance=0.5, n_std_errors=1.0)
            selected_feats.remove(v_drop)
            selected_forms.pop(v_drop, None)
            if v_drop == "geo_postcode_2digits":
                selected_geo = "region"
            cur_cv, cur_totals = drop_cv, drop_totals
            cur_dev, cur_k, cur_phi = drop_dev, drop_k, drop_phi
            path_rows.append(
                {
                    "step": step,
                    "phase": phase_name,
                    "action": "retrait",
                    "change": f"- {v_drop}",
                    "n_features": len(selected_feats),
                    "n_params": cur_k,
                    "dev_gamma_cv": cur_cv.mean_score,
                    "oof_total_deviance": float(cur_totals.sum()),
                    "delta_vs_prev": pair_prev.delta,
                    "se_vs_prev": pair_prev.std_error,
                    "folds_won_vs_prev": pair_prev.folds_won,
                    "delta_qaicc": drop_dqaicc,
                }
            )
            print(
                f"  [{data.tag} | {phase_name}] - {v_drop} (retrait : k={cur_k}, déviance CV={cur_cv.mean_score:.5f}, écart={pair_prev.delta:+.2f})",
                flush=True,
            )
            step += 1

    if selected_feats:
        final_model = _build_glm(
            peril, tuple(selected_feats), selected_forms, selected_geo, include_risk_year=include_risk_year
        )
    elif include_risk_year:
        final_model = year_model
    else:
        cand_v = _build_glm(peril, ("veh_value",), {"veh_value": "lin"}, include_risk_year=False)
        _, _, _, tot_v = cross_validate_severity(cand_v, data)
        if float(tot_v.sum()) < float(const_totals.sum()):
            final_model = cand_v
        else:
            final_model = _build_glm(peril, ("flg_driv_y_age",), {}, include_risk_year=False)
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
    inc_yr = base_glm.include_risk_year
    for dist in ("gamma", "lognormal"):
        m = GammaGLMSeverityModel(
            PHASE, feats, alpha=alpha, distribution_family=dist,  # type: ignore[arg-type]
            geo_granularity=geo, min_level_claims=min_clm, continuous_forms=forms,  # type: ignore[arg-type]
            include_risk_year=inc_yr,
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
    save_table(outdir, f"sev_glm_{peril}_distributions", pd.DataFrame(dist_rows), show=True)

    ratio_rows = []
    fallback_feat = ("admi_risk_year",) if inc_yr else ("flg_driv_y_age",)
    for use_ratio in (False, True):
        feats_r = tuple(dict.fromkeys([*feats, "veh_value"])) if not use_ratio else tuple(f for f in feats if f != "veh_value") or fallback_feat
        m = GammaGLMSeverityModel(
            PHASE, feats_r, alpha=alpha, geo_granularity=geo,  # type: ignore[arg-type]
            min_level_claims=min_clm, continuous_forms={k: v for k, v in forms.items() if k in feats_r},
            include_risk_year=inc_yr,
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
            min_level_claims=min_clm, continuous_forms=forms, include_risk_year=inc_yr, min_severity_floor=flr,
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
        "include_risk_year": model.include_risk_year,
        "train_gamma_deviance": float(diag["deviance"] / max(diag["total_claims"], 1e-12)),
        "dispersion": diag["dispersion"],
        "log_likelihood": diag["log_likelihood"],
        "aic": diag["aic"],
        "aicc": diag["aicc"],
        "bic": diag["bic"],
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
