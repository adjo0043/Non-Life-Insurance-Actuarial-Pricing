"""Assemblage tarifaire final MD + BI, validation hors pli (Gini, Lift, périls séparés vs fusionnés) et export game.

Conserve par défaut les deux périls ``MD`` et ``BI`` selon la formule de la Slide 25 :
    pi(X_i) = E[N_{i,MD} | X_i] * E[S_{i,MD} | X_i] + E[N_{i,BI} | X_i] * E[S_{i,BI} | X_i],
où l'exposition ``admi_risk_exposure`` est intégrée en offset dans la fréquence.

Usage :
    python scripts/pricing/run_game_tariff.py -i Data/sample_auto_ulb.csv -o outputs/tarif_game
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
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "severity"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.base import FrequencyModel, NUMERIC_FEATURES, SeverityModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel, load_glm  # noqa: E402
from actuarial_pricing.modeling.severity import (  # noqa: E402
    CompositeSplicedSeverityModel,
    GAMSeverityModel,
    GammaGLMSeverityModel,
    load_severity_glm,
)
from actuarial_pricing.modeling.validation import prepare_cv_folds  # noqa: E402
from actuarial_pricing.pricing import MultiPerilTariffEngine, TechnicalTariffEngine  # noqa: E402
from _common import _transformers, apply_transformers, outputs_root, save_table  # noqa: E402

PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
N_SPLITS = 5
CV_SEED = 42
BLUE, ORANGE, GREEN, GREY, GRID = "#1b365d", "#d55e00", "#009e73", "#8c8c8c", "#e6e6e6"


def _default_freq_spec(peril: str) -> GLMSpec:
    """Spécification GLM parcimonieuse de secours si ``glm_<péril>_spec.json`` n'a pas encore été généré."""
    if peril == "bi":
        return GLMSpec(
            (
                GLMTerm("admi_risk_year", "factor"),
                GLMTerm("driv_m_age", "quad"),
                GLMTerm("veh_use", "factor"),
                GLMTerm("geo_postcode_2digits", "region"),
            )
        )
    return GLMSpec(
        (
            GLMTerm("admi_risk_year", "factor"),
            GLMTerm("driv_m_age", "ns4"),
            GLMTerm("driv_y_add_flg", "factor"),
            GLMTerm("veh_age", "ns3"),
            GLMTerm("veh_power", "log"),
            GLMTerm("veh_fuel", "factor"),
            GLMTerm("veh_use", "factor"),
            GLMTerm("cont_seniority", "log"),
            GLMTerm("flg_missing_ycf", "factor"),
            GLMTerm("geo_postcode_2digits", "province"),
        )
    )


def _resolve_frequency_model(peril: str, root: Path, family: str) -> FrequencyModel:
    spec_path = root / "frequence_glm" / f"glm_{peril}_spec.json"
    glm = load_glm(spec_path) if spec_path.exists() else PoissonGLMFrequencyModel(_default_freq_spec(peril), name=f"GLM_{peril}")
    if family == "gam":
        return PoissonGAMFrequencyModel.from_glm(glm)
    return glm


def _resolve_severity_model(peril: str, root: Path, family: str) -> tuple[SeverityModel, str]:
    spec_path = root / "severite_glm" / f"sev_glm_{peril}_spec.json"
    if spec_path.exists():
        glm = load_severity_glm(spec_path)
    else:
        feats = ("driv_m_age", "veh_age", "veh_power", "veh_value", "veh_type", "geo_postcode_2digits") if peril == "md" else ("driv_m_age", "geo_postcode_2digits")
        glm = GammaGLMSeverityModel(PHASE, feats, alpha=1e-4 if peril == "md" else 5e-3, geo_granularity="region")

    chosen = family
    if family == "auto":
        choice_path = root / "severite_comparaison" / f"best_severity_{peril}_choice.json"
        if choice_path.exists():
            chosen = str(json.loads(choice_path.read_text(encoding="utf-8")).get("chosen_1se_model", "GLM")).lower()
        else:
            chosen = "glm"

    if chosen in ("gam", "gam_md", "gam_bi"):
        core_num = ("driv_m_age", "veh_value") if peril == "md" else ("driv_m_age",)
        gam_feats = tuple(f for f in dict.fromkeys([*glm.features, *core_num]) if f != "veh_years_claim_free")
        smooth_terms = tuple(f for f in gam_feats if f in NUMERIC_FEATURES)
        return (
            GAMSeverityModel(
                PHASE,
                gam_feats,
                spline_terms=smooth_terms,
                n_splines=7 if peril == "md" else 5,
                smoothing_lambda=10.0 if peril == "md" else 50.0,
                geo_granularity=glm.geo_granularity,  # type: ignore[arg-type]
            ),
            "GAM",
        )
    if chosen in ("composite_gpd", "composite") and peril == "md":
        return CompositeSplicedSeverityModel(glm, threshold_quantile=0.95), "Composite_GPD"
    if chosen == "glm_lognormal":
        hp = dict(glm.hyperparameters)
        hp["distribution_family"] = "lognormal"
        return GammaGLMSeverityModel(PHASE, glm.features, **hp), "GLM_LogNormal"
    return glm, "GLM"


def _oof_pure_premium(
    freq_model: FrequencyModel,
    sev_model: SeverityModel,
    folds: tuple,
    n_total: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule hors pli (sans fuite) le nombre attendu de sinistres, la sévérité et la prime pure."""
    oof_freq = np.empty(n_total, dtype=np.float64)
    oof_sev = np.empty(n_total, dtype=np.float64)
    for train_fold, val_fold, val_idx in folds:
        f_fit = freq_model.fit(train_fold)
        s_fit = sev_model.fit(train_fold)
        oof_freq[val_idx] = f_fit.predict(val_fold)
        oof_sev[val_idx] = s_fit.predict(val_fold)
    return oof_freq, oof_sev, oof_freq * oof_sev


def normalized_gini(observed_loss: np.ndarray, predicted_loss: np.ndarray, exposure: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Calcule l'indice de Gini normalisé et la courbe de Lorenz ordonnée selon le taux annuel prédit."""
    loss = np.asarray(observed_loss, dtype=np.float64)
    pred = np.asarray(predicted_loss, dtype=np.float64)
    expo = np.maximum(np.asarray(exposure, dtype=np.float64), 1e-12)
    rate = pred / expo

    def _raw_gini(score: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        order = np.argsort(score, kind="mergesort")
        cum_e = np.concatenate([[0.0], np.cumsum(expo[order]) / float(np.sum(expo))])
        tot_l = max(float(np.sum(loss)), 1e-12)
        cum_l = np.concatenate([[0.0], np.cumsum(loss[order]) / tot_l])
        area = float(np.trapezoid(cum_l, cum_e)) if hasattr(np, "trapezoid") else float(np.trapz(cum_l, cum_e))
        return 1.0 - 2.0 * area, cum_e, cum_l

    g_model, cx, cy = _raw_gini(rate)
    g_oracle, _, _ = _raw_gini(loss / expo)
    norm_g = g_model / max(g_oracle, 1e-12)
    return float(norm_g), cx, cy


def pure_premium_lift_table(
    observed_loss: np.ndarray,
    predicted_loss: np.ndarray,
    exposure: np.ndarray,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Construit la table de lift en déciles d'exposition selon le taux annuel prédit."""
    loss = np.asarray(observed_loss, dtype=np.float64)
    pred = np.asarray(predicted_loss, dtype=np.float64)
    expo = np.maximum(np.asarray(exposure, dtype=np.float64), 1e-12)
    rate = pred / expo

    order = np.argsort(rate, kind="mergesort")
    cum_e = np.cumsum(expo[order]) / float(np.sum(expo))
    bins_sorted = np.clip(np.floor(cum_e * n_bins).astype(np.int64), 0, n_bins - 1)
    bins = np.empty_like(bins_sorted)
    bins[order] = bins_sorted

    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        m = bins == b
        if not bool(np.any(m)):
            continue
        e_sum = float(np.sum(expo[m]))
        obs_sum = float(np.sum(loss[m]))
        prd_sum = float(np.sum(pred[m]))
        rows.append(
            {
                "decile": b + 1,
                "n_polices": int(np.sum(m)),
                "exposition": e_sum,
                "charge_observee": obs_sum,
                "charge_predite": prd_sum,
                "prime_pure_obs_annuelle": obs_sum / e_sum,
                "prime_pure_pred_annuelle": prd_sum / e_sum,
                "oe_ratio": obs_sum / max(prd_sum, 1e-12),
            }
        )
    return pd.DataFrame(rows)


def _pooled_perils_dataset(ds: PolicyDataset) -> PolicyDataset:
    """Construit une vue où les sinistres MD et BI sont fusionnés en une seule cible (benchmark PDF Q2)."""
    n_tot = np.asarray(ds.column_array("claim_number_md"), dtype=np.float64) + np.asarray(
        ds.column_array("claim_number_bi"), dtype=np.float64
    )
    c_tot = np.asarray(ds.column_array("claim_amount_md"), dtype=np.float64) + np.asarray(
        ds.column_array("claim_amount_bi"), dtype=np.float64
    )
    out = ds._with_col_overrides({"claim_number": n_tot, "claim_amount": c_tot})
    out._positive_claim_indices = None
    return out


def plot_lorenz_and_lift(
    cx_sep: np.ndarray,
    cy_sep: np.ndarray,
    gini_sep: float,
    cx_pool: np.ndarray,
    cy_pool: np.ndarray,
    gini_pool: float,
    lift_df: pd.DataFrame,
    outdir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    ax1.plot([0, 1], [0, 1], "--", color=GREY, lw=1.0, label="Tarif uniforme")
    ax1.plot(cx_sep, cy_sep, color=BLUE, lw=2.0, label=f"MD + BI séparés (Gini norm. = {gini_sep:.3f})")
    ax1.plot(cx_pool, cy_pool, color=ORANGE, ls=":", lw=1.8, label=f"Périls fusionnés (Gini norm. = {gini_pool:.3f})")
    ax1.set_xlabel("Part cumulée de l'exposition (triée par prime pure prédite croissante)")
    ax1.set_ylabel("Part cumulée de la charge totale observée (MD + BI)")
    ax1.set_title("(a) Courbe de Lorenz ordonnée hors pli", loc="left", fontsize=10)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax1.grid(color=GRID, lw=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    x = lift_df["decile"].to_numpy()
    ax2.plot(x, lift_df["prime_pure_obs_annuelle"], "o-", color=BLUE, lw=1.9, label="Observé (OOF)")
    ax2.plot(x, lift_df["prime_pure_pred_annuelle"], "s--", color=ORANGE, lw=1.7, label="Prédit MD + BI (OOF)")
    ax2.set_xticks(x)
    ax2.set_xlabel("Décile d'exposition (risque prédit croissant)")
    ax2.set_ylabel("Prime pure annuelle moyenne (€ / AP)")
    ax2.set_title("(b) Courbe de lift par décile (MD + BI)", loc="left", fontsize=10)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax2.grid(color=GRID, lw=0.8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Validation économique hors pli (5-CV) du tarif technique complet (MD + BI)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "fig_tariff_lorenz_and_lift.png", dpi=150)
    plt.close(fig)


def _fit_single_peril_engine(
    freq_model: FrequencyModel,
    sev_model: SeverityModel,
    prepared_ds: PolicyDataset,
    calibration_factor: float,
) -> TechnicalTariffEngine:
    f_fit = freq_model.fit(prepared_ds)
    s_fit = sev_model.fit(prepared_ds)
    if isinstance(s_fit, CompositeSplicedSeverityModel):
        attr_m, prop_m, exc_m = s_fit.components
        return TechnicalTariffEngine(
            freq_model=f_fit,
            sev_model=attr_m,
            propensity_model=prop_m,
            excess_sev_model=exc_m,
            calibration_factor=calibration_factor * s_fit.total_balance_factor,
        )
    return TechnicalTariffEngine(
        freq_model=f_fit,
        sev_model=s_fit,
        calibration_factor=calibration_factor,
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/tarif_game")
    parser.add_argument("--freq-family", choices=("glm", "gam"), default="glm", help="Famille de fréquence assemblée")
    parser.add_argument("--sev-family", choices=("auto", "glm", "gam", "composite_gpd", "glm_lognormal"), default="auto")
    parser.add_argument(
        "--scope",
        choices=("total", "md"),
        default="total",
        help="Périmètre de la colonne technical_premium exportée (défaut : total = MD + BI)",
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    root = outputs_root(outdir)

    csv_path = Path(args.input)
    if not csv_path.exists() and not csv_path.is_absolute():
        cand = PROJECT_ROOT / csv_path
        if cand.exists():
            csv_path = cand

    train_raw, game_raw = PolicyDataset.from_csv_file(csv_path).split_by_purpose()
    n_train = train_raw.size()
    expo_train = np.asarray(train_raw.column_array("admi_risk_exposure"), dtype=np.float64)
    loss_md_obs = np.asarray(train_raw.column_array("claim_amount_md"), dtype=np.float64)
    loss_bi_obs = np.asarray(train_raw.column_array("claim_amount_bi"), dtype=np.float64)
    loss_tot_obs = loss_md_obs + loss_bi_obs

    # 1. Évaluation hors pli et calibration d'équilibre par péril (MD et BI séparés)
    peril_oof: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    engines_fitted: dict[str, TechnicalTariffEngine] = {}
    game_prepared_md: PolicyDataset | None = None

    for peril, obs_loss in (("md", loss_md_obs), ("bi", loss_bi_obs)):
        ds_p = train_raw.for_peril(peril)
        folds_p = prepare_cv_folds(ds_p, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
        prep_tr, prep_ga = apply_transformers(_transformers(), ds_p, game_raw.for_peril(peril))
        if peril == "md":
            game_prepared_md = prep_ga

        f_mod = _resolve_frequency_model(peril, root, args.freq_family)
        s_mod, s_label = _resolve_severity_model(peril, root, args.sev_family)
        print(f"[{peril.upper()}] Assemblage : Fréquence={type(f_mod).__name__}, Sévérité={s_label}", flush=True)

        oof_f, oof_s, oof_pp = _oof_pure_premium(f_mod, s_mod, folds_p, n_train)
        cal_factor = float(np.sum(obs_loss) / max(float(np.sum(oof_pp)), 1e-12))
        oof_pp_cal = cal_factor * oof_pp
        peril_oof[peril] = (oof_f, oof_s, oof_pp_cal, cal_factor)
        engines_fitted[peril] = _fit_single_peril_engine(f_mod, s_mod, prep_tr, cal_factor)

    assert game_prepared_md is not None
    oof_tot_sep = peril_oof["md"][2] + peril_oof["bi"][2]
    gini_sep, cx_sep, cy_sep = normalized_gini(loss_tot_obs, oof_tot_sep, expo_train)
    gini_md, _, _ = normalized_gini(loss_md_obs, peril_oof["md"][2], expo_train)
    gini_bi, _, _ = normalized_gini(loss_bi_obs, peril_oof["bi"][2], expo_train)

    # 2. Benchmark PDF Q2 : modèle unique sur périls fusionnés dès l'entrée (N_MD+N_BI, C_MD+C_BI)
    ds_pool = _pooled_perils_dataset(train_raw)
    folds_pool = prepare_cv_folds(ds_pool, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
    f_pool = _resolve_frequency_model("md", root, "glm")
    s_pool, _ = _resolve_severity_model("md", root, "glm")
    _, _, oof_pp_pool = _oof_pure_premium(f_pool, s_pool, folds_pool, n_train)
    oof_pp_pool *= float(np.sum(loss_tot_obs) / max(float(np.sum(oof_pp_pool)), 1e-12))
    gini_pool, cx_pool, cy_pool = normalized_gini(loss_tot_obs, oof_pp_pool, expo_train)

    split_vs_pool = pd.DataFrame(
        [
            {
                "approche": "Deux moteurs séparés (MD + BI) [retenu]",
                "charge_totale_obs_eur": float(np.sum(loss_tot_obs)),
                "charge_totale_pred_oof_eur": float(np.sum(oof_tot_sep)),
                "calibration_md": peril_oof["md"][3],
                "calibration_bi": peril_oof["bi"][3],
                "gini_normalise_total": gini_sep,
                "gini_normalise_md": gini_md,
                "gini_normalise_bi": gini_bi,
                "rmse_contrat_eur": float(np.sqrt(np.mean((loss_tot_obs - oof_tot_sep) ** 2))),
            },
            {
                "approche": "Périls rassemblés en amont (MD+BI fusionnés)",
                "charge_totale_obs_eur": float(np.sum(loss_tot_obs)),
                "charge_totale_pred_oof_eur": float(np.sum(oof_pp_pool)),
                "calibration_md": float("nan"),
                "calibration_bi": float("nan"),
                "gini_normalise_total": gini_pool,
                "gini_normalise_md": float("nan"),
                "gini_normalise_bi": float("nan"),
                "rmse_contrat_eur": float(np.sqrt(np.mean((loss_tot_obs - oof_pp_pool) ** 2))),
            },
        ]
    )
    save_table(outdir, "tariff_peril_split_vs_pooled", split_vs_pool, show=True)

    lift_tot = pure_premium_lift_table(loss_tot_obs, oof_tot_sep, expo_train, n_bins=10)
    lift_md = pure_premium_lift_table(loss_md_obs, peril_oof["md"][2], expo_train, n_bins=10)
    lift_bi = pure_premium_lift_table(loss_bi_obs, peril_oof["bi"][2], expo_train, n_bins=10)
    save_table(outdir, "tariff_oof_lift_total", lift_tot, show=True)
    save_table(outdir, "tariff_oof_lift_md", lift_md)
    save_table(outdir, "tariff_oof_lift_bi", lift_bi)

    if not args.no_plots:
        plot_lorenz_and_lift(cx_sep, cy_sep, gini_sep, cx_pool, cy_pool, gini_pool, lift_tot, outdir)

    # 3. Assemblage final MultiPerilTariffEngine (MD + BI conservés) et export sur les 42 573 polices de game
    multi_engine = MultiPerilTariffEngine(
        md_engine=engines_fitted["md"],
        bi_engine=engines_fitted["bi"],
    )
    period_comp = multi_engine.predict_technical_premium_components(game_prepared_md)
    annual_obs_comp = multi_engine.predict_annual_technical_premium_components(game_prepared_md)
    annual_2024_comp = multi_engine.predict_annual_technical_premium_components(game_prepared_md, risk_year=2024)

    exp_claims_md = engines_fitted["md"].predict_frequency(game_prepared_md)
    exp_sev_md = engines_fitted["md"].predict_severity(game_prepared_md)
    exp_claims_bi = engines_fitted["bi"].predict_frequency(game_prepared_md)
    exp_sev_bi = engines_fitted["bi"].predict_severity(game_prepared_md)

    ids_game = game_prepared_md.column_array("id")
    yr_game = game_prepared_md.column_array("admi_risk_year")
    expo_game = game_prepared_md.column_array("admi_risk_exposure")

    complet_df = pd.DataFrame(
        {
            "id": ids_game,
            "admi_risk_year": yr_game,
            "admi_risk_exposure": expo_game,
            "expected_claims_md": exp_claims_md,
            "expected_severity_md": exp_sev_md,
            "technical_premium_md": period_comp["md"],
            "expected_claims_bi": exp_claims_bi,
            "expected_severity_bi": exp_sev_bi,
            "technical_premium_bi": period_comp["bi"],
            "technical_premium_total": period_comp["total"],
            "annual_premium_md": annual_obs_comp["md"],
            "annual_premium_bi": annual_obs_comp["bi"],
            "annual_premium_total": annual_obs_comp["total"],
            "annual_premium_total_ref2024": annual_2024_comp["total"],
        }
    )
    complet_df.to_csv(outdir / "game_tariff_complet.csv", sep=";", index=False, encoding="utf-8")

    chosen_prem = period_comp["total"] if args.scope == "total" else period_comp["md"]
    submission_df = pd.DataFrame(
        {
            "id": ids_game,
            "expected_claims_md": exp_claims_md,
            "expected_claims_bi": exp_claims_bi,
            "expected_severity_md": exp_sev_md,
            "expected_severity_bi": exp_sev_bi,
            "technical_premium_md": period_comp["md"],
            "technical_premium_bi": period_comp["bi"],
            "technical_premium": chosen_prem,
        }
    )
    submission_df.to_csv(outdir / "game_submission_md_bi.csv", sep=";", index=False, encoding="utf-8")

    print(
        f"\n[TARIF GAME] {len(submission_df):,} polices prédites (périmètre actif={args.scope!r} : MD + BI par défaut) | "
        f"prime moyenne période MD={period_comp['md'].mean():.2f} €, BI={period_comp['bi'].mean():.2f} €, "
        f"Totale={period_comp['total'].mean():.2f} € (annuelle 2024={annual_2024_comp['total'].mean():.2f} €) "
        f"en {time.time() - t0:.1f} s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
