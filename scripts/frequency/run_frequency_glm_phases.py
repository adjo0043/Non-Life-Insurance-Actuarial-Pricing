"""Recalcule les spécifications GLM de fréquence par phases, leurs tests emboîtés et les diagnostics de M_final.

Usage :
    python scripts/frequency/run_frequency_glm_phases.py -i Data/sample_auto_ulb.csv -o outputs/frequence_glm

Sorties : phases_glm.csv, tests_emboites_phases_glm.csv, surdispersion_glm.csv, exposition_offset_vs_libre.csv, vif_glm.csv et figures.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.analytics.extremes import cameron_trivedi_test  # noqa: E402
from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.base import LOG_EXPOSURE_TERM  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import cached_cross_validate, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import cross_validate_model, prepare_cv_folds  # noqa: E402
from run_frequency_rf import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, _transformers  # noqa: E402

CANDIDATE_INTERACTIONS = (
    ("driv_m_age", "flg_driv_m_age"),
    ("driv_m_age", "veh_power"),
    ("driv_m_age", "veh_age"),
    ("veh_type", "veh_use"),
    ("driv_m_age", "admi_risk_year"),
)
SHORT_EXPOSURE = 0.02
VIF_FEATURES = ("driv_m_age", "veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority")
DRIVER_AGE_EDGES = (18, 25, 35, 50, 65, 81)
VEHICLE_AGE_BANDS = ((0, 4, "Véhicule de 0 à 3 ans"), (4, 10, "Véhicule de 4 à 9 ans"), (10, 26, "Véhicule de 10 ans et plus"))
BLUE, ORANGE, GREEN, MUTED = "#0072B2", "#D55E00", "#009E73", "#7F7F7F"


def _models() -> dict[str, PoissonGLMFrequencyModel]:
    """Les sept spécifications du tableau des phases, dans l'ordre."""
    p1, p2, p3 = ModelingPhase.PHASE_1_DRIVER_VEHICLE, ModelingPhase.PHASE_2_CONTRACT_HISTORY, ModelingPhase.PHASE_3_GEOGRAPHIC
    return {
        "M1": PoissonGLMFrequencyModel(p1, include_risk_year=False),
        "M1_quad": PoissonGLMFrequencyModel(p1, include_risk_year=False, include_quadratic_age=True),
        "M2": PoissonGLMFrequencyModel(p2, include_risk_year=True, include_quadratic_age=True),
        "M3": PoissonGLMFrequencyModel(p3, include_risk_year=True, include_quadratic_age=True),
        "M3_inter": PoissonGLMFrequencyModel(p3, include_risk_year=True, include_quadratic_age=True, interaction_terms=CANDIDATE_INTERACTIONS),
        "M_vars": PoissonGLMFrequencyModel(p3, features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS,
                                           include_quadratic_age=True),
        "M_final": PoissonGLMFrequencyModel(p3, features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS,
                                            kept_category_levels=M_FINAL_KEPT_LEVELS, include_quadratic_age=True),
    }


def _final_model(**options) -> PoissonGLMFrequencyModel:
    """Construit le modèle final, avec des options supplémentaires éventuelles."""
    return PoissonGLMFrequencyModel(ModelingPhase.PHASE_3_GEOGRAPHIC, features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS,
                                    kept_category_levels=M_FINAL_KEPT_LEVELS, include_quadratic_age=True, **options)


def _dispersion_row(name: str, prepared: PolicyDataset, mu: np.ndarray, n_params: int) -> dict:
    """Mesures de dispersion d'un modèle : Pearson sur toutes les polices et hors polices très courtes, déviance, test auxiliaire."""
    y = prepared.column_array("claim_number")
    e = prepared.column_array("admi_risk_exposure")
    pearson = (y - mu) ** 2 / mu
    long = e >= SHORT_EXPOSURE
    pos = y > 0
    deviance = 2.0 * (np.sum(y[pos] * np.log(y[pos] / mu[pos])) - np.sum(y - mu))
    ct = cameron_trivedi_test(prepared, mu_hat=mu, form="linear")
    return {"modele": name, "p": n_params, "phi_pearson": pearson.sum() / (y.size - n_params),
            "phi_pearson_hors_courtes": pearson[long].sum() / (long.sum() - n_params), "n_polices_courtes": int((~long).sum()),
            "part_pearson_courtes": pearson[~long].sum() / pearson.sum(), "deviance_sur_ddl": deviance / (y.size - n_params),
            "ct_alpha": ct.alpha_hat, "ct_t": ct.t_statistic, "ct_p_unilaterale": ct.p_value_one_sided, "reponse_binaire": ct.binary_response}


def overdispersion_table(prepared: PolicyDataset, final: PoissonGLMFrequencyModel) -> pd.DataFrame:
    """Compare la dispersion du modèle homogène et du modèle final.

    Args:
        prepared: Polices de train après prétraitement.
        final: Modèle final ajusté.

    Returns:
        Une ligne par modèle.
    """
    y = prepared.column_array("claim_number")
    e = prepared.column_array("admi_risk_exposure")
    rows = [_dispersion_row("homogene", prepared, e * y.sum() / e.sum(), 1),
            _dispersion_row("M_final", prepared, final.predict(prepared), final.diagnostics_summary()["n_params"])]
    # Même mesure après réajustement des deux modèles sur les seules polices d'exposition suffisante.
    long_part = prepared.subset_by_indices(np.flatnonzero(e >= SHORT_EXPOSURE))
    y_long, e_long = y[e >= SHORT_EXPOSURE], e[e >= SHORT_EXPOSURE]
    mu_long = e_long * y_long.sum() / e_long.sum()
    rows[0]["phi_pearson_reajuste_hors_courtes"] = float(np.sum((y_long - mu_long) ** 2 / mu_long) / (y_long.size - 1))
    rows[1]["phi_pearson_reajuste_hors_courtes"] = _final_model().fit(long_part).diagnostics_summary()["phi_pearson"]
    return pd.DataFrame(rows)


def exposure_offset_vs_free(
    train: PolicyDataset,
    prepared: PolicyDataset,
    cv_offset: float,
    *,
    prepared_folds=None,
) -> pd.DataFrame:
    """Ajuste le modèle final avec un coefficient libre sur le log de l'exposition et le compare à l'offset.

    Args:
        train: Polices de train brutes, pour la validation croisée.
        prepared: Polices de train après prétraitement.
        cv_offset: Déviance de validation croisée du modèle final avec offset.
        prepared_folds: Plis pré-découpés et transformés optionnels.

    Returns:
        Coefficient, intervalle à 95 % et écart de déviance de validation croisée.
    """
    free = _final_model(exposure_treatment="free")
    row = free.fit(prepared).relativity_table(use_quasipoisson=True).set_index("term").loc[LOG_EXPOSURE_TERM]
    cv = cross_validate_model(free, train, n_splits=5, transformers=_transformers(), prepared_folds=prepared_folds)
    return pd.DataFrame([{"coef_log_exposition": row["coef"], "ic_bas": np.log(row["ci_95_low"]), "ic_haut": np.log(row["ci_95_high"]),
                          "erreur_standard_qp": row["std_err_qp"], "dev_cv_libre": cv.mean_score, "dev_cv_offset": cv_offset, "ecart_cv": cv.mean_score - cv_offset}])


def vif_table(prepared: PolicyDataset) -> pd.DataFrame:
    """Facteurs d'inflation de la variance des variables numériques complètes des phases 1 et 2."""
    cols = np.column_stack([prepared.column_array(c).astype(float) for c in VIF_FEATURES])
    cols = np.where(np.isfinite(cols), cols, np.nanmedian(cols, axis=0))
    vif = np.diag(np.linalg.inv(np.corrcoef(cols, rowvar=False)))
    return pd.DataFrame({"variable": VIF_FEATURES, "vif": vif, "r2_sur_les_autres": 1.0 - 1.0 / vif})


def plot_forest(final: PoissonGLMFrequencyModel, path: str) -> None:
    """Trace les relativités du modèle final avec leurs intervalles à 95 %, une ligne par terme."""
    table = final.relativity_table(use_quasipoisson=True)
    table = table[~table["term"].str.lower().isin(("intercept", "const"))].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(table) + 1.2))
    solid = table["p_value_qp"] < 0.05
    for mask, color, label in ((solid, BLUE, "p < 0,05"), (~solid, MUTED, "p >= 0,05")):
        sub = table[mask]
        ax.errorbar(sub["relativity"], sub.index, xerr=[sub["relativity"] - sub["ci_95_low"], sub["ci_95_high"] - sub["relativity"]],
                    fmt="o", color=color, ecolor=color, capsize=2.5, ms=4.5, lw=1.2, label=label)
    ax.axvline(1.0, color="#222222", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(table.index)
    ax.set_yticklabels(table["term"], fontsize=8)
    ax.set_xlabel("Relativité et intervalle à 95 % (échelle log)", fontsize=9)
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_interaction(final: PoissonGLMFrequencyModel, prepared: PolicyDataset, path: str) -> None:
    """Trace la fréquence observée et prédite par classe d'âge du conducteur, pour trois classes d'âge du véhicule."""
    y = prepared.column_array("claim_number")
    e = prepared.column_array("admi_risk_exposure")
    mu = final.predict(prepared)
    age = prepared.column_array("driv_m_age")
    veh = prepared.column_array("veh_age")
    x = np.arange(len(DRIVER_AGE_EDGES) - 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for (lo, hi, label), color in zip(VEHICLE_AGE_BANDS, (BLUE, GREEN, ORANGE)):
        cells = [(age >= a) & (age < b) & (veh >= lo) & (veh < hi) for a, b in zip(DRIVER_AGE_EDGES[:-1], DRIVER_AGE_EDGES[1:])]
        observed = np.array([y[m].sum() / e[m].sum() for m in cells])
        error = np.array([1.96 * np.sqrt(y[m].sum()) / e[m].sum() for m in cells])
        predicted = np.array([mu[m].sum() / e[m].sum() for m in cells])
        ax.errorbar(x, 100 * observed, yerr=100 * error, fmt="o", color=color, capsize=2.5, ms=5, label=f"{label} : observé")
        ax.plot(x, 100 * predicted, "--", color=color, lw=1.6, label=f"{label} : modèle final")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a} à {b - 1} ans" for a, b in zip(DRIVER_AGE_EDGES[:-1], DRIVER_AGE_EDGES[1:])], fontsize=8.5)
    ax.set_xlabel("Âge du conducteur principal", fontsize=9)
    ax.set_ylabel("Fréquence annuelle (%)", fontsize=9)
    ax.grid(color="#e4e3df", lw=0.6)
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Ajuste les modèles, calcule leur validation croisée, les tests emboîtés et les contrôles du modèle final."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_glm")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared = train.copy()
    for tr in _transformers():
        prepared = tr.fit(prepared).transform_dataset(prepared)
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)

    fitted, rows = {}, []
    for name, model in _models().items():
        fitted[name] = model.fit(prepared)
        s = fitted[name].diagnostics_summary()
        model_key = "M_final" if name == "M_final" else f"GLM_{name}"
        cv = cached_cross_validate(
            model,
            train.copy(),
            cache_dir=cache_dir,
            model_key=model_key,
            n_splits=5,
            transformers=_transformers(),
            random_state=42,
            prepared_folds=prepared_folds,
        )
        gc.collect()
        rows.append({"modele": name, "p": s["n_params"], "deviance": s["deviance"], "aic": s["aic"], "bic": s["bic"],
                     "phi_pearson": s["phi_pearson"], "dev_cv": cv.mean_score, **{f"pli_{k + 1}": v for k, v in enumerate(cv.fold_scores)}})
        print(f"{name:9s} p={s['n_params']:3d} déviance={s['deviance']:.2f} AIC={s['aic']:.2f} BIC={s['bic']:.2f} phi={s['phi_pearson']:.4f} 5-CV={cv.mean_score:.6f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "phases_glm.csv"), sep=";", index=False, encoding="utf-8")

    pairs = [
        ("M1", "M1_quad"),
        ("M1_quad", "M2"),
        ("M2", "M3"),
        ("M3", "M3_inter"),
        ("M_vars", "M3_inter"),
        ("M_final", "M_vars"),
        ("M_final", "M3_inter"),
    ]
    tests = [{"comparaison": f"{a} -> {b}", **fitted[a].compare_nested(fitted[b])} for a, b in pairs]
    m3 = _models()["M3"]
    for pair in CANDIDATE_INTERACTIONS:
        bigger = PoissonGLMFrequencyModel(m3.phase, include_risk_year=True, include_quadratic_age=True, interaction_terms=(pair,)).fit(prepared)
        tests.append({"comparaison": f"M3 + {pair[0]} x {pair[1]}", **fitted["M3"].compare_nested(bigger)})
        del bigger
        gc.collect()
    table = pd.DataFrame(tests)
    table.to_csv(os.path.join(args.outdir, "tests_emboites_phases_glm.csv"), sep=";", index=False, encoding="utf-8")
    print(table.to_string(index=False))

    final = fitted["M_final"]
    dispersion = overdispersion_table(prepared, final)
    dispersion.to_csv(os.path.join(args.outdir, "surdispersion_glm.csv"), sep=";", index=False, encoding="utf-8")
    print("\nSurdispersion :")
    print(dispersion.round(4).to_string(index=False))
    cv_m_final = next(r["dev_cv"] for r in rows if r["modele"] == "M_final")
    exposure = exposure_offset_vs_free(train, prepared, cv_m_final, prepared_folds=prepared_folds)
    exposure.to_csv(os.path.join(args.outdir, "exposition_offset_vs_libre.csv"), sep=";", index=False, encoding="utf-8")
    print("\nExposition en offset contre coefficient libre :")
    print(exposure.round(6).to_string(index=False))
    vif = vif_table(prepared)
    vif.to_csv(os.path.join(args.outdir, "vif_glm.csv"), sep=";", index=False, encoding="utf-8")
    print("\nFacteurs d'inflation de la variance :")
    print(vif.round(3).to_string(index=False))
    plot_forest(final, os.path.join(args.outdir, "fig_glm_forest_plot.png"))
    plot_interaction(final, prepared, os.path.join(args.outdir, "fig_glm_interaction.png"))
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
