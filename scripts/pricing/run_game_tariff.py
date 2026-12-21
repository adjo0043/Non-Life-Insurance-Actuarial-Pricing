"""Assemblage tarifaire final MD + BI, validation hors pli (équilibre, périls séparés vs fusionnés) et export game.

Additionne par défaut les primes pures des deux périls (`MD` et `BI`), l'exposition
`admi_risk_exposure` étant intégrée en offset dans la fréquence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "severity"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.base import FrequencyModel, NUMERIC_FEATURES, SeverityModel, cumulative_phase_features  # noqa: E402
from actuarial_pricing.modeling.frequency.boosted_glm import BoostedGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel, load_glm  # noqa: E402
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.severity import (  # noqa: E402
    BaselineMeanSeverityModel,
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

DEFAULT_FREQ_BY_PERIL: dict[str, str] = {"md": "gam", "bi": "glm"}
DEFAULT_SEV_BY_PERIL: dict[str, str] = {"md": "glm", "bi": "baseline"}
FREQ_CHOICES: tuple[str, ...] = ("auto", "glm", "gam", "boosted_glm", "gbm", "rf", "nn")
SEV_CHOICES: tuple[str, ...] = ("auto", "glm", "gam", "composite_gpd", "glm_lognormal", "baseline", "baseline_annuel")

def _resolve_peril_family(
    peril: str,
    peril_override: str | None,
    global_override: str | None,
    defaults: Mapping[str, str],
) -> str:
    """Résout la famille retenue selon la priorité : surcharge péril > surcharge globale > défaut."""
    chosen = peril_override if peril_override is not None else global_override
    return (chosen if chosen is not None else defaults[peril.lower()]).lower()

def _frequency_label(model: FrequencyModel) -> str:
    """Retourne le libellé court correspondant à la classe du modèle de fréquence."""
    if isinstance(model, PoissonGAMFrequencyModel):
        return "GAM"
    if isinstance(model, BoostedGLMFrequencyModel):
        return "GLM+GBM"
    if isinstance(model, GBMFrequencyModel):
        return "GBM"
    if isinstance(model, PoissonRandomForestFrequencyModel):
        return "RF"
    if isinstance(model, PoissonNeuralNetworkFrequencyModel):
        return "NN"
    if isinstance(model, PoissonGLMFrequencyModel):
        return "GLM"
    return type(model).__name__

def _frequency_cache_name(model: FrequencyModel) -> str:
    """Retourne le nom de clé utilisé dans `.cache_oof/` pour `model`."""
    label = _frequency_label(model)
    return "BoostedGLM" if label == "GLM+GBM" else label

def _default_freq_spec(peril: str) -> GLMSpec:
    """Retourne une spécification GLM de secours si `glm_<peril>_spec.json` n'existe pas encore."""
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

_FREQ_ML_FEATURES: tuple[str, ...] = tuple(
    f
    for f in cumulative_phase_features(PHASE)
    + ("flg_driv_m_age", "flg_driv_y_age", "flg_veh_age", "flg_missing_ycf")
    if f != "veh_years_claim_free"
)

def _read_csv_peril_row(path: Path, peril: str) -> pd.Series | None:
    """Lit la ligne correspondant à `peril` dans un tableau CSV de synthèse s'il existe."""
    if not path.exists():
        return None
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    if "peril" not in df.columns:
        return None
    sub = df[df["peril"].astype(str).str.lower() == peril.lower()]
    return None if sub.empty else sub.iloc[0]

def _row_val(row: pd.Series | None, col: str, cast: Any, default: Any) -> Any:
    """Extrait une valeur typée depuis une ligne de synthèse ou renvoie `default`."""
    if row is not None and col in row.index and pd.notna(row[col]) and str(row[col]).strip() != "":
        return cast(row[col])
    return default

def _as_bool(value: Any) -> bool:
    """Convertit une chaîne issue d'un CSV de synthèse en booléen."""
    return str(value).strip().lower() in ("true", "1", "1.0", "vrai")

def _resolve_frequency_model(peril: str, root: Path, family: str) -> FrequencyModel:
    """Charge le modèle de fréquence retenu pour `peril` selon la famille demandée."""
    spec_path = root / "frequence_glm" / f"glm_{peril}_spec.json"
    glm = load_glm(spec_path) if spec_path.exists() else PoissonGLMFrequencyModel(_default_freq_spec(peril), name=f"GLM_{peril}")

    chosen = family.lower()
    if chosen == "auto":
        cmp_path = root / "frequence_comparaison" / f"comparison_{peril}_summary.csv"
        if cmp_path.exists():
            cmp_df = pd.read_csv(cmp_path, sep=";", encoding="utf-8")
            if not cmp_df.empty and "meilleur_cv" in cmp_df.columns:
                best_lbl = str(cmp_df.iloc[0]["meilleur_cv"]).strip().upper()
                chosen = {
                    "GLM": "glm",
                    "GAM": "gam",
                    "GLM+GBM": "boosted_glm",
                    "RF": "rf",
                    "GBM": "gbm",
                    "NN": "nn",
                }.get(best_lbl, "glm")
            else:
                chosen = "glm"
        else:
            chosen = "glm"

    if chosen == "gam":
        row = _read_csv_peril_row(root / "frequence_gam" / "summary_gam.csv", peril)
        return PoissonGAMFrequencyModel.from_glm(
            glm,
            criterion=_row_val(row, "criterion", str, "ubre"),
            gamma=_row_val(row, "gamma", float, 1.5),
            n_basis=_row_val(row, "n_basis", lambda v: int(float(v)), 12),
            knots=_row_val(row, "knots", str, "uniform"),
            interaction_smooths=_row_val(row, "interaction_smooths", _as_bool, False),
        )
    if chosen == "boosted_glm":
        row = _read_csv_peril_row(root / "frequence_boosted_glm" / "summary_boosted_glm.csv", peril)
        if row is None:
            return glm
        extra = {"max_cat_to_onehot": int(float(row["max_cat_to_onehot"]))} if "max_cat_to_onehot" in row.index and pd.notna(row["max_cat_to_onehot"]) else {}
        return BoostedGLMFrequencyModel(
            glm,
            _FREQ_ML_FEATURES,
            n_estimators=_row_val(row, "n_trees", lambda v: int(float(v)), 0),
            learning_rate=_row_val(row, "learning_rate", float, 0.01),
            interaction_depth=_row_val(row, "interaction_depth", lambda v: int(float(v)), 2),
            min_child_samples=_row_val(row, "min_leaf", lambda v: int(float(v)), 1000),
            subsample=_row_val(row, "subsample", float, 0.5),
            colsample_bytree=_row_val(row, "colsample_bytree", float, 0.75),
            min_sum_hessian_in_leaf=_row_val(row, "min_sum_hessian_in_leaf", float, 5.0),
            reg_lambda=_row_val(row, "reg_lambda", float, 10.0),
            geo_granularity=_row_val(row, "geo_granularity", str, "province_region"),
            min_category_exposure=_row_val(row, "min_category_exposure", float, 1000.0),
            random_state=CV_SEED,
            include_risk_year=True,
            backend=_row_val(row, "backend", str, "lightgbm"),
            **extra,
        )
    if chosen == "gbm":
        row = _read_csv_peril_row(root / "frequence_gbm" / "summary_gbm.csv", peril)
        if row is None:
            return glm
        monotone = _row_val(row, "monotone_constraints", lambda v: json.loads(str(v)), {})
        extra = {"max_cat_to_onehot": int(float(row["max_cat_to_onehot"]))} if "max_cat_to_onehot" in row.index and pd.notna(row["max_cat_to_onehot"]) else {}
        return GBMFrequencyModel(
            PHASE,
            _FREQ_ML_FEATURES,
            n_estimators=_row_val(row, "n_trees", lambda v: int(float(v)), 1000),
            learning_rate=_row_val(row, "learning_rate", float, 0.01),
            interaction_depth=_row_val(row, "interaction_depth", lambda v: int(float(v)), 2),
            min_child_samples=_row_val(row, "min_leaf", lambda v: int(float(v)), 1000),
            subsample=_row_val(row, "subsample", float, 0.5),
            colsample_bytree=_row_val(row, "colsample_bytree", float, 0.75),
            min_sum_hessian_in_leaf=_row_val(row, "min_sum_hessian_in_leaf", float, 5.0),
            reg_lambda=_row_val(row, "reg_lambda", float, 10.0),
            validation_fraction=None,
            monotone_constraints=monotone or None,
            geo_granularity=_row_val(row, "geo_granularity", str, "province_region"),
            min_category_exposure=_row_val(row, "min_category_exposure", float, 1000.0),
            random_state=CV_SEED,
            include_risk_year=True,
            backend=_row_val(row, "backend", str, "lightgbm"),  # type: ignore[arg-type]
            **extra,
        )
    if chosen == "rf":
        row = _read_csv_peril_row(root / "frequence_rf" / "summary_rf.csv", peril)
        if row is None:
            return glm
        return PoissonRandomForestFrequencyModel(
            PHASE,
            _FREQ_ML_FEATURES,
            n_estimators=_row_val(row, "n_trees", lambda v: int(float(v)), 500),
            max_features=_row_val(row, "mtry", lambda v: int(float(v)), 4),
            min_samples_leaf=_row_val(row, "nodesize", lambda v: int(float(v)), 1000),
            min_leaf_exposure=_row_val(row, "min_leaf_exposure", float, 50.0),
            leaf_prior_gamma=_row_val(row, "leaf_prior_gamma", float, 1.0),
            geo_granularity=_row_val(row, "geo_granularity", str, "province_region"),
            min_category_exposure=_row_val(row, "min_category_exposure", float, 1000.0),
            cat_smooth=_row_val(row, "cat_smooth", float, 50.0),
            compute_oob=False,
            random_state=CV_SEED,
            include_risk_year=True,
        )
    if chosen == "nn":
        row = _read_csv_peril_row(root / "frequence_nn" / "summary_nn.csv", peril)
        if row is None:
            return glm
        layers = tuple(int(h) for h in str(row["layers"]).split("-"))
        raw_ep = str(row["epochs"]).strip().lower()
        epochs = 0 if raw_ep in ("arrêt", "arret", "0", "0.0") else int(float(raw_ep))
        stop = dict(max_epochs=300, validation_fraction=0.15) if epochs == 0 else dict(max_epochs=epochs, validation_fraction=None)
        return PoissonNeuralNetworkFrequencyModel(
            PHASE,
            _FREQ_ML_FEATURES,
            hidden_layers=layers,
            l2_penalty=_row_val(row, "l2", float, 1e-4),
            n_networks=_row_val(row, "n_networks", lambda v: int(float(v)), 5),
            activation="tanh",
            numeric_scaling=_row_val(row, "numeric_scaling", str, "standard"),
            learning_rate=_row_val(row, "learning_rate", float, 0.003),
            batch_size=_row_val(row, "batch_size", lambda v: int(float(v)), 1024),
            patience=20,
            geo_granularity=_row_val(row, "geo_granularity", str, "region"),
            min_category_exposure=_row_val(row, "min_category_exposure", float, 1000.0),
            random_state=CV_SEED,
            include_risk_year=True,
            **stop,
        )
    return glm

def _resolve_severity_model(peril: str, root: Path, family: str) -> tuple[SeverityModel, str]:
    """Charge ou instancie le modèle de sévérité demandé pour `peril` et son libellé."""
    spec_path = root / "severite_glm" / f"sev_glm_{peril}_spec.json"
    if spec_path.exists():
        glm = load_severity_glm(spec_path)
    else:
        feats = ("driv_m_age", "flg_missing_ycf") if peril == "md" else ("veh_value",)
        glm = GammaGLMSeverityModel(
            PHASE,
            feats,
            alpha=1e-4 if peril == "md" else 5e-3,
            geo_granularity="region",
            include_risk_year=peril == "md",
        )

    chosen = family
    if family == "auto":
        choice_path = root / "severite_comparaison" / f"best_severity_{peril}_choice.json"
        if choice_path.exists():
            chosen = str(json.loads(choice_path.read_text(encoding="utf-8")).get("chosen_1se_model", "GLM")).lower()
        else:
            chosen = "glm"

    if chosen in ("gam", "gam_md", "gam_bi"):
        row = _read_csv_peril_row(root / "severite_gam" / "summary_sev_gam.csv", peril)
        sm_method = _row_val(row, "smoothing_method", str, "gcv")
        gamma_gcv = _row_val(row, "gamma_gcv", float, 1.5)
        lam = _row_val(row, "smoothing_lambda", float, 10.0)
        extra_smooth = () if any(f in NUMERIC_FEATURES for f in glm.features) else ("driv_m_age",)
        return (
            GAMSeverityModel.from_glm(
                glm,
                n_splines=7 if peril == "md" else 5,
                spline_order=3,
                gamma_gcv=gamma_gcv,
                smoothing_method=sm_method,  # type: ignore[arg-type]
                smoothing_lambda=lam,
                extra_smooth_features=extra_smooth,
            ),
            "GAM",
        )
    # Reprend les réglages de compare_severity_models.build_candidate_models pour la cohérence.
    if chosen == "baseline":
        return BaselineMeanSeverityModel(PHASE), "Baseline"
    if chosen == "baseline_annuel":
        alpha = float(dict(glm.hyperparameters).get("alpha", 1e-4 if peril == "md" else 5e-3))
        return GammaGLMSeverityModel(PHASE, ("admi_risk_year",), alpha=alpha, include_risk_year=True), "Baseline_Annuel"
    if chosen in ("composite_gpd", "composite") and peril == "md":
        return CompositeSplicedSeverityModel(glm, threshold_quantile=0.95), "Composite_GPD"
    if chosen == "glm_lognormal":
        hp = dict(glm.hyperparameters)
        hp["distribution_family"] = "lognormal"
        return GammaGLMSeverityModel(PHASE, glm.features, include_risk_year=glm.include_risk_year, **hp), "GLM_LogNormal"
    if chosen != "glm":
        raise ValueError(f"modèle de sévérité inconnu pour le péril {peril!r} : {chosen!r}")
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

def _pooled_perils_dataset(ds: PolicyDataset) -> PolicyDataset:
    """Construit une vue où les sinistres MD et BI sont fusionnés en une cible unique."""
    n_tot = np.asarray(ds.column_array("claim_number_md"), dtype=np.float64) + np.asarray(
        ds.column_array("claim_number_bi"), dtype=np.float64
    )
    c_tot = np.asarray(ds.column_array("claim_amount_md"), dtype=np.float64) + np.asarray(
        ds.column_array("claim_amount_bi"), dtype=np.float64
    )
    out = ds._with_col_overrides({"claim_number": n_tot, "claim_amount": c_tot})
    out._positive_claim_indices = None
    return out

def _fit_single_peril_engine(
    freq_model: FrequencyModel,
    sev_model: SeverityModel,
    prepared_ds: PolicyDataset,
    calibration_factor: float,
) -> TechnicalTariffEngine:
    """Ajuste les modèles fréquence et sévérité d'un péril puis assemble le moteur tarifaire calibré."""
    f_fit = freq_model.fit(prepared_ds)
    s_fit = sev_model.fit(prepared_ds)
    return TechnicalTariffEngine(
        freq_model=f_fit,
        sev_model=s_fit,
        calibration_factor=calibration_factor,
    )

def _freq_sev_independence_diagnostic(
    peril: str,
    ds: PolicyDataset,
    oof_freq: np.ndarray,
    oof_sev: np.ndarray,
) -> dict[str, float | int | str]:
    """Évalue hors pli l'indépendance conditionnelle entre fréquence prédite et résidu de sévérité."""
    counts = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    amounts = np.asarray(ds.column_array("claim_amount"), dtype=np.float64)
    expo = np.maximum(np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64), 1e-12)
    hit = counts >= 1.0
    n_clm = int(np.sum(hit))
    lam_hat = np.maximum(oof_freq[hit] / expo[hit], 1e-12)
    obs_sev = amounts[hit] / counts[hit]
    exp_sev = np.maximum(oof_sev[hit], 1e-12)
    x = np.log(lam_hat)
    y = np.log(np.maximum(obs_sev / exp_sev, 1e-12))

    x_c = x - float(np.mean(x))
    sxx = float(np.sum(x_c * x_c))
    if n_clm > 2 and sxx > 1e-12:
        slope = float(np.sum(x_c * (y - float(np.mean(y)))) / sxx)
        resid = (y - float(np.mean(y))) - slope * x_c
        se_slope = float(np.sqrt(max(float(np.sum(resid * resid)) / float(n_clm - 2), 0.0) / sxx))
        t_stat = slope / se_slope if se_slope > 0.0 else 0.0
        p_val = float(2.0 * scipy.stats.t.sf(abs(t_stat), df=n_clm - 2))
    else:
        slope, t_stat, p_val = float("nan"), float("nan"), float("nan")

    sp = scipy.stats.spearmanr(x, y) if n_clm > 2 else None
    sp_rho = float(sp.statistic) if sp is not None and np.isfinite(sp.statistic) else float("nan")
    sp_p = float(sp.pvalue) if sp is not None and np.isfinite(sp.pvalue) else float("nan")

    n_q = min(5, n_clm)
    if n_q >= 2 and float(np.ptp(lam_hat)) > 1e-12:
        bins = np.asarray(pd.qcut(lam_hat, q=n_q, labels=False, duplicates="drop"), dtype=np.int64)
        oes = [
            float(np.sum(counts[hit][bins == b] * obs_sev[bins == b]) / max(float(np.sum(counts[hit][bins == b] * exp_sev[bins == b])), 1e-12))
            for b in sorted(set(bins.tolist()))
        ]
        oe_min, oe_max = min(oes), max(oes)
    else:
        oe_tot = float(np.sum(counts[hit] * obs_sev) / max(float(np.sum(counts[hit] * exp_sev)), 1e-12))
        oe_min, oe_max = oe_tot, oe_tot

    return {
        "peril": peril,
        "n_sinistres": n_clm,
        "pente_log_lambda": slope,
        "t_stat": t_stat,
        "p_value": p_val,
        "spearman_rho": sp_rho,
        "spearman_p": sp_p,
        "oe_quintile_freq_min": oe_min,
        "oe_quintile_freq_max": oe_max,
    }

def main() -> None:
    """Valide hors pli le tarif MD + BI, le compare aux périls fusionnés et exporte les prédictions `game`."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/tarif_game")
    parser.add_argument(
        "--freq-family",
        choices=FREQ_CHOICES,
        default=None,
        help="Famille de fréquence appliquée aux deux périls (surcharge les défauts par péril : MD=gam, BI=glm)",
    )
    parser.add_argument("--freq-md", choices=FREQ_CHOICES, default=None, help="Famille de fréquence pour MD (défaut : gam)")
    parser.add_argument("--freq-bi", choices=FREQ_CHOICES, default=None, help="Famille de fréquence pour BI (défaut : glm)")
    parser.add_argument(
        "--sev-family",
        choices=SEV_CHOICES,
        default=None,
        help="Famille de sévérité appliquée aux deux périls (surcharge les défauts par péril : MD=glm, BI=baseline)",
    )
    parser.add_argument("--sev-md", choices=SEV_CHOICES, default=None, help="Famille de sévérité pour MD (défaut : glm)")
    parser.add_argument("--sev-bi", choices=SEV_CHOICES, default=None, help="Famille de sévérité pour BI (défaut : baseline)")
    parser.add_argument(
        "--scope",
        choices=("total", "md"),
        default="total",
        help="Périmètre de la colonne technical_premium exportée (défaut : total = MD + BI)",
    )
    parser.add_argument("--no-plots", action="store_true", help="sans effet (conservé pour compatibilité : le script ne trace plus de figure)")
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
    loss_md_obs = np.asarray(train_raw.column_array("claim_amount_md"), dtype=np.float64)
    loss_bi_obs = np.asarray(train_raw.column_array("claim_amount_bi"), dtype=np.float64)
    loss_tot_obs = loss_md_obs + loss_bi_obs

    freq_families = {
        p: _resolve_peril_family(p, getattr(args, f"freq_{p}"), args.freq_family, DEFAULT_FREQ_BY_PERIL)
        for p in ("md", "bi")
    }
    sev_families = {
        p: _resolve_peril_family(p, getattr(args, f"sev_{p}"), args.sev_family, DEFAULT_SEV_BY_PERIL)
        for p in ("md", "bi")
    }

    # Évaluation hors pli et calibration d'équilibre par péril (MD et BI séparés).
    peril_oof: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    engines_fitted: dict[str, TechnicalTariffEngine] = {}
    full_cal_factors: dict[str, float] = {}
    full_balance: dict[str, float] = {}
    full_raw_sums: dict[str, float] = {}
    full_train_pp: dict[str, np.ndarray] = {}
    peril_meta: dict[str, dict[str, Any]] = {}
    indep_rows: list[dict[str, float | int | str]] = []
    game_prepared_md: PolicyDataset | None = None

    for peril, obs_loss in (("md", loss_md_obs), ("bi", loss_bi_obs)):
        ds_p = train_raw.for_peril(peril)
        folds_p = prepare_cv_folds(ds_p, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
        prep_tr, prep_ga = apply_transformers(_transformers(), ds_p, game_raw.for_peril(peril))
        if peril == "md":
            game_prepared_md = prep_ga

        f_fam = freq_families[peril]
        s_fam = sev_families[peril]
        f_mod = _resolve_frequency_model(peril, root, f_fam)
        s_mod, s_label = _resolve_severity_model(peril, root, s_fam)
        f_label = _frequency_label(f_mod)
        print(
            f"[{peril.upper()}] Assemblage : Fréquence={f_label} ({type(f_mod).__name__}), "
            f"Sévérité={s_label} ({type(s_mod).__name__})",
            flush=True,
        )

        oof_f, oof_s, oof_pp = _oof_pure_premium(f_mod, s_mod, folds_p, n_train)
        indep_rows.append(_freq_sev_independence_diagnostic(peril, ds_p, oof_f, oof_s))
        oof_raw_sum = float(np.sum(oof_pp))
        oof_cal_factor = float(np.sum(obs_loss) / max(oof_raw_sum, 1e-12))
        oof_pp_cal = oof_cal_factor * oof_pp
        peril_oof[peril] = (oof_f, oof_s, oof_pp_cal, oof_cal_factor)

        # Calibration exacte du moteur ajusté sur 100 % de train (distincte du facteur OOF de validation)
        uncal_engine = _fit_single_peril_engine(f_mod, s_mod, prep_tr, 1.0)
        raw_full_pp = uncal_engine.predict_technical_premium(prep_tr)
        full_raw_sum = float(np.sum(raw_full_pp))
        full_cal_factor = float(np.sum(obs_loss) / max(full_raw_sum, 1e-12))
        full_raw_sums[peril] = full_raw_sum
        full_cal_factors[peril] = full_cal_factor
        engines_fitted[peril] = uncal_engine.with_recalibrated_factor(full_cal_factor)
        full_pp = engines_fitted[peril].predict_technical_premium(prep_tr)
        full_train_pp[peril] = full_pp
        full_balance[peril] = float(np.sum(obs_loss) / max(float(np.sum(full_pp)), 1e-12))

        peril_meta[peril] = {
            "freq_family": f_fam,
            "freq_model": f_label,
            "freq_class": type(f_mod).__name__,
            "sev_family": s_fam,
            "sev_model": s_label,
            "sev_class": type(s_mod).__name__,
            "obs_loss_eur": float(np.sum(obs_loss)),
            "oof_pred_raw_eur": oof_raw_sum,
            "oof_calibration_factor": oof_cal_factor,
            "full_calibration_factor": full_cal_factor,
            "equilibre_full": full_balance[peril],
            "train_mean_period_eur": float(np.mean(full_pp)),
        }

    save_table(outdir, "tariff_freq_sev_independence", pd.DataFrame(indep_rows), show=True)

    assert game_prepared_md is not None
    oof_tot_sep = peril_oof["md"][2] + peril_oof["bi"][2]

    # Comparaison avec un modèle unique ajusté sur les périls MD et BI fusionnés.
    ds_pool = _pooled_perils_dataset(train_raw)
    folds_pool = prepare_cv_folds(ds_pool, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
    f_pool = _resolve_frequency_model("md", root, freq_families["md"])
    s_pool, _ = _resolve_severity_model("md", root, sev_families["md"])
    _, _, oof_pp_pool = _oof_pure_premium(f_pool, s_pool, folds_pool, n_train)
    oof_pp_pool *= float(np.sum(loss_tot_obs) / max(float(np.sum(oof_pp_pool)), 1e-12))

    split_vs_pool = pd.DataFrame(
        [
            {
                "approche": "Deux moteurs séparés (MD + BI) [retenu]",
                "charge_totale_obs_eur": float(np.sum(loss_tot_obs)),
                "charge_totale_pred_oof_eur": float(np.sum(oof_tot_sep)),
                "calibration_md": peril_oof["md"][3],
                "calibration_bi": peril_oof["bi"][3],
                "calibration_full_md": full_cal_factors["md"],
                "calibration_full_bi": full_cal_factors["bi"],
                "equilibre_full_md": full_balance["md"],
                "equilibre_full_bi": full_balance["bi"],
                "rmse_contrat_eur": float(np.sqrt(np.mean((loss_tot_obs - oof_tot_sep) ** 2))),
            },
            {
                "approche": "Périls rassemblés en amont (MD+BI fusionnés)",
                "charge_totale_obs_eur": float(np.sum(loss_tot_obs)),
                "charge_totale_pred_oof_eur": float(np.sum(oof_pp_pool)),
                "calibration_md": float("nan"),
                "calibration_bi": float("nan"),
                "calibration_full_md": float("nan"),
                "calibration_full_bi": float("nan"),
                "equilibre_full_md": float("nan"),
                "equilibre_full_bi": float("nan"),
                "rmse_contrat_eur": float(np.sqrt(np.mean((loss_tot_obs - oof_pp_pool) ** 2))),
            },
        ]
    )
    save_table(outdir, "tariff_peril_split_vs_pooled", split_vs_pool, show=True)

    # Assemblage final multi-péril et export des prédictions sur le portefeuille game.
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

    exp_claims_by_peril = {"md": exp_claims_md, "bi": exp_claims_bi}
    exp_sev_by_peril = {"md": exp_sev_md, "bi": exp_sev_bi}
    summary_rows: list[dict[str, Any]] = []
    for peril in ("md", "bi"):
        prem_g = period_comp[peril]
        row_info = {
            "peril": peril,
            "freq_family": peril_meta[peril]["freq_family"],
            "freq_model": peril_meta[peril]["freq_model"],
            "sev_family": peril_meta[peril]["sev_family"],
            "sev_model": peril_meta[peril]["sev_model"],
            "obs_loss_eur": peril_meta[peril]["obs_loss_eur"],
            "oof_pred_raw_eur": peril_meta[peril]["oof_pred_raw_eur"],
            "oof_calibration_factor": peril_meta[peril]["oof_calibration_factor"],
            "full_calibration_factor": peril_meta[peril]["full_calibration_factor"],
            "equilibre_full": peril_meta[peril]["equilibre_full"],
            "train_mean_period_eur": peril_meta[peril]["train_mean_period_eur"],
            "game_mean_period_eur": float(np.mean(prem_g)),
            "game_std_period_eur": float(np.std(prem_g)),
            "game_p50_period_eur": float(np.quantile(prem_g, 0.50)),
            "game_p95_period_eur": float(np.quantile(prem_g, 0.95)),
            "game_p99_period_eur": float(np.quantile(prem_g, 0.99)),
            "game_mean_annual_eur": float(np.mean(annual_obs_comp[peril])),
            "game_mean_annual_ref2024_eur": float(np.mean(annual_2024_comp[peril])),
            "game_mean_expected_claims": float(np.mean(exp_claims_by_peril[peril])),
            "game_mean_expected_severity_eur": float(np.mean(exp_sev_by_peril[peril])),
        }
        summary_rows.append(row_info)
        peril_meta[peril].update(
            {
                "game_mean_period_eur": row_info["game_mean_period_eur"],
                "game_std_period_eur": row_info["game_std_period_eur"],
                "game_p50_period_eur": row_info["game_p50_period_eur"],
                "game_p95_period_eur": row_info["game_p95_period_eur"],
                "game_p99_period_eur": row_info["game_p99_period_eur"],
                "game_mean_annual_eur": row_info["game_mean_annual_eur"],
                "game_mean_annual_ref2024_eur": row_info["game_mean_annual_ref2024_eur"],
                "game_mean_expected_claims": row_info["game_mean_expected_claims"],
                "game_mean_expected_severity_eur": row_info["game_mean_expected_severity_eur"],
            }
        )

    tot_loss_sum = float(np.sum(loss_tot_obs))
    oof_raw_tot = peril_meta["md"]["oof_pred_raw_eur"] + peril_meta["bi"]["oof_pred_raw_eur"]
    full_raw_tot = full_raw_sums["md"] + full_raw_sums["bi"]
    full_train_tot = full_train_pp["md"] + full_train_pp["bi"]
    prem_tot_g = period_comp["total"]
    total_info = {
        "peril": "total",
        "freq_family": f"md:{freq_families['md']}|bi:{freq_families['bi']}",
        "freq_model": f"{peril_meta['md']['freq_model']}+{peril_meta['bi']['freq_model']}",
        "sev_family": f"md:{sev_families['md']}|bi:{sev_families['bi']}",
        "sev_model": f"{peril_meta['md']['sev_model']}+{peril_meta['bi']['sev_model']}",
        "obs_loss_eur": tot_loss_sum,
        "oof_pred_raw_eur": oof_raw_tot,
        "oof_calibration_factor": float(tot_loss_sum / max(oof_raw_tot, 1e-12)),
        "full_calibration_factor": float(tot_loss_sum / max(full_raw_tot, 1e-12)),
        "equilibre_full": float(tot_loss_sum / max(float(np.sum(full_train_tot)), 1e-12)),
        "train_mean_period_eur": float(np.mean(full_train_tot)),
        "game_mean_period_eur": float(np.mean(prem_tot_g)),
        "game_std_period_eur": float(np.std(prem_tot_g)),
        "game_p50_period_eur": float(np.quantile(prem_tot_g, 0.50)),
        "game_p95_period_eur": float(np.quantile(prem_tot_g, 0.95)),
        "game_p99_period_eur": float(np.quantile(prem_tot_g, 0.99)),
        "game_mean_annual_eur": float(np.mean(annual_obs_comp["total"])),
        "game_mean_annual_ref2024_eur": float(np.mean(annual_2024_comp["total"])),
        "game_mean_expected_claims": float(np.mean(exp_claims_md + exp_claims_bi)),
        "game_mean_expected_severity_eur": float("nan"),
    }
    summary_rows.append(total_info)
    save_table(outdir, "tariff_summary", pd.DataFrame(summary_rows), show=True)

    spec_payload = {
        "scope": args.scope,
        "n_train": int(n_train),
        "n_game": int(len(submission_df)),
        "n_splits": N_SPLITS,
        "cv_seed": CV_SEED,
        "perils": peril_meta,
        "total": {k: v for k, v in total_info.items() if k != "peril" and (not isinstance(v, float) or np.isfinite(v))},
    }
    (outdir / "tariff_spec.json").write_text(json.dumps(spec_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[TARIF GAME] {len(submission_df):,} polices prédites (périmètre actif={args.scope!r} : MD + BI par défaut) | "
        f"prime moyenne période MD={period_comp['md'].mean():.2f} €, BI={period_comp['bi'].mean():.2f} €, "
        f"Totale={period_comp['total'].mean():.2f} € (annuelle 2024={annual_2024_comp['total'].mean():.2f} €) "
        f"en {time.time() - t0:.1f} s.",
        flush=True,
    )

if __name__ == "__main__":
    main()
