"""Compare le GLM de fréquence M_final à sa version GAM et trace les effets lissés.

Usage :
    python scripts/frequency/Run_frequency_gam.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gam

Sorties : comparaison_gam.csv et fig_gam_frequence_effets.png.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import cached_cross_validate, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import prepare_cv_folds  # noqa: E402
from actuarial_pricing.preprocessing.transformers import (  # noqa: E402
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    QuantileClipper,
    UpperBoundCapper,
)

# Spécification de M_final (identique à run_frequency_glm_diagnostics.py).
M_FINAL_FEATURES: tuple[str, ...] = (
    "driv_m_age", "driv_y_add_flg", "driv_y_age", "veh_age", "veh_fuel", "veh_use",
    "cont_seniority", "veh_years_claim_free", "flg_missing_ycf", "geo_postcode_2digits",
)
M_FINAL_KEPT_LEVELS: dict[str, tuple[str, ...]] = {
    "geo_postcode_2digits": ("10", "11", "12", "20", "21", "41", "44", "60", "62"),
    "veh_fuel": ("petrol",),
    "veh_use": ("professional",),
}
INTERACTIONS = (("driv_m_age", "veh_age"),)
REFERENCES = {"s(driv_m_age)": 49.0, "s(veh_age)": 6.0, "s(cont_seniority)": 3.0}
N_CLASSES = 12
LABELS = {
    "s(driv_m_age)": "Âge du conducteur principal (ans)",
    "s(veh_age)": "Âge du véhicule (ans)",
    "s(cont_seniority)": "Ancienneté du contrat (ans)",
}


def _transformers() -> list:
    """Renvoie la chaîne de prétraitement réajustée dans chaque pli."""
    return [DriverAgeCapper(18, 80), QuantileClipper(), UpperBoundCapper({"veh_age": 25}), CategoryHarmonizer(min_exposure=100.0), MissingValueImputer()]


def _models() -> dict[str, PoissonGLMFrequencyModel]:
    """Construit le GLM final et sa version GAM."""
    phase = ModelingPhase.PHASE_3_GEOGRAPHIC
    common = dict(features=M_FINAL_FEATURES, include_risk_year=True, interaction_terms=INTERACTIONS,
                  kept_category_levels=M_FINAL_KEPT_LEVELS)
    return {
        "M_final (GLM)": PoissonGLMFrequencyModel(phase, include_quadratic_age=True, **common),
        "GAM_final": PoissonGAMFrequencyModel(phase, **common),
    }


def _empirical_relativities(gam: PoissonGAMFrequencyModel, data: PolicyDataset, term: str, ref: float) -> pd.DataFrame:
    """Sinistres observés sur sinistres attendus sans l'effet du terme, par classe d'exposition comparable."""
    x = data.column_array(term[2:-1]).astype(float)
    y = data.column_array("claim_number")
    expo = data.column_array("admi_risk_exposure")
    levels = np.unique(x)
    effect = gam.smooth_effect(term, grid=levels, reference=ref)["relativity"].to_numpy()
    expected = gam.predict(data) / effect[np.searchsorted(levels, x)]
    order = np.argsort(x, kind="mergesort")
    share = np.cumsum(expo[order]) / expo.sum()
    cuts = np.unique([x[order][np.searchsorted(share, q)] for q in np.linspace(0, 1, N_CLASSES + 1)[1:-1]])
    groups = np.searchsorted(cuts, x, side="right")
    rows = []
    for g in np.unique(groups):
        m = groups == g
        rows.append({"x": np.average(x[m], weights=expo[m]), "relativity": y[m].sum() / expected[m].sum(), "half_width": 1.96 * np.sqrt(y[m].sum()) / expected[m].sum()})
    return pd.DataFrame(rows)


def _plot(gam: PoissonGAMFrequencyModel, glm: PoissonGLMFrequencyModel, data: PolicyDataset, path: str) -> None:
    """Trace les effets lissés du GAM face aux effets du GLM."""
    coef = glm.coefficients
    expo = data.column_array("admi_risk_exposure")
    summary = gam.smooth_summary().set_index("term")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    plt.subplots_adjust(wspace=0.28)
    for ax, term in zip(axes, REFERENCES):
        ref, col = REFERENCES[term], term[2:-1]
        eff = gam.smooth_effect(term, reference=ref)
        ax2 = ax.twinx()
        vals = data.column_array(col)
        ax2.hist(vals, bins=np.arange(vals.min() - 0.5, vals.max() + 1.5), weights=expo, color="#56B4E9", alpha=0.25)
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.fill_between(eff.x, eff.relativity_lower, eff.relativity_upper, color="#0072B2", alpha=0.18,
                        label="IC 95 % (Quasi-Poisson)")
        ax.plot(eff.x, eff.relativity, color="#0072B2", lw=2, label="GAM : linéaire + spline")
        grid = eff.x.to_numpy()
        eta = coef[col] * (grid - ref)
        if col == "driv_m_age":
            eta = eta + coef.get("driv_m_age_sq_centered", 0.0) * (((grid - 49) / 10) ** 2 - ((ref - 49) / 10) ** 2)
        ax.plot(grid, np.exp(eta), "--", color="#D55E00", lw=1.6, label="GLM M_final")
        emp = _empirical_relativities(gam, data, term, ref)
        ax.errorbar(emp["x"], emp["relativity"], yerr=emp["half_width"], fmt="o", color="#222222", ecolor="#7F7F7F", ms=3.5, capsize=2, lw=0.9,
                    label="Observé / attendu sans cet effet (+/- 1,96 écart-type)")
        ax.axhline(1.0, color="#222222", lw=0.8)
        ax.axvline(ref, color="#7F7F7F", lw=0.8, ls=":")
        ax.set_xlabel(LABELS[term])
        ax.set_ylabel(f"Relativité (réf. {ref:g} ans)")
        ax.set_title(f"{term}  -  edf non linéaire = {summary.loc[term, 'edf_nonlinear']:.2f}", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Ajuste les deux modèles, les compare en validation croisée et trace la figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gam")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    prepared = train
    for tr in _transformers():
        prepared = tr.fit(prepared).transform_dataset(prepared)
    prepared_folds = prepare_cv_folds(train, n_splits=5, transformers=_transformers(), random_state=42)
    cache_dir = resolve_oof_cache_dir(args.outdir)
    cache_keys = {"M_final (GLM)": "M_final", "GAM_final": "GAM_final"}
    rows, fitted = [], {}
    for name, model in _models().items():
        start = time.time()
        fm = model.fit(prepared)
        fitted[name] = fm
        cv = cached_cross_validate(
            model,
            train,
            cache_dir=cache_dir,
            model_key=cache_keys[name],
            n_splits=5,
            transformers=_transformers(),
            random_state=42,
            prepared_folds=prepared_folds,
        )
        be = fm._backend
        rows.append({
            "modele": name, "ddl": float(be.get("edf_total", be["n_params"])), "deviance": be["deviance"],
            "aic": be["aic"], "bic": be["bic"], "phi_pearson": be["phi_pearson"], "dev_cv": cv.mean_score,
            "dev_cv_sd": cv.std_score, "balance": be["balance_factor"], "temps_s": time.time() - start,
        })
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    print(fitted["GAM_final"].smooth_summary().round(3).to_string(index=False))
    table.to_csv(os.path.join(args.outdir, "comparaison_glm_gam.csv"), sep=";", index=False, encoding="utf-8")
    _plot(fitted["GAM_final"], fitted["M_final (GLM)"], prepared, os.path.join(args.outdir, "fig_gam_frequence_effets.png"))
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()