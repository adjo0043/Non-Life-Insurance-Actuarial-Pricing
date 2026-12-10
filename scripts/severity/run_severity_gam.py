"""Calibre et évalue le GAM Gamma de sévérité pour les périls matériel (MD) et corporel (BI).

Reprend les variables retenues par le GLM de sévérité, complétées au besoin par `driv_m_age` et
`veh_value` pour tester d'éventuelles non-linéarités. La pénalité de lissage `smoothing_lambda` est
calibrée en validation croisée 5 plis selon la règle de parcimonie 1-ET vers plus de lissage, puis
le GAM retenu est comparé au GLM Gamma.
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
from actuarial_pricing.modeling.severity.gam import GAMSeverityModel  # noqa: E402
from actuarial_pricing.modeling.validation import paired_fold_comparison  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    GREY,
    GRID,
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

GAMMA_GCV_GRID: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
N_SPLINES_BY_PERIL: dict[str, int] = {"md": 7, "bi": 5}

def _extra_smooth_features(glm_features: tuple[str, ...]) -> tuple[str, ...]:
    """Ajoute `driv_m_age` uniquement si le GLM retenu ne contient aucune variable numérique."""
    if any(f in NUMERIC_FEATURES for f in glm_features):
        return ()
    return ("driv_m_age",)

def plot_gam_effects(fitted: GAMSeverityModel, data: PerilSeverityData, outdir: Path) -> None:
    """Trace les courbes de relativité lissées du GAM sur les variables continues actives.

    Args:
        fitted: Modèle GAM de sévérité ajusté.
        data: Données préparées du péril considéré.
        outdir: Dossier de sortie où enregistrer la figure.
    """
    diag = fitted.diagnostics_summary()
    smooth_vars: tuple[str, ...] = diag["smooth_variables"]
    if not smooth_vars:
        return
    fig, axes = plt.subplots(1, len(smooth_vars), figsize=(4.6 * len(smooth_vars), 3.8), squeeze=False)
    for j, var in enumerate(smooth_vars):
        ax = axes[0, j]
        eff = fitted.smooth_effect(data.prepared, var)
        ax.plot(eff["x"], eff["relativity"], color=BLUE, lw=2.0, label="GAM Gamma")
        ax.axhline(1.0, color=GREY, lw=0.8, ls="--")
        ax.set_title(f"{var}", loc="left", fontsize=10)
        ax.set_xlabel(var)
        if j == 0:
            ax.set_ylabel("Relativité de sévérité (réf. médiane)")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{data.tag} — Effets continus lissés du GAM de sévérité", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_sev_gam_{data.peril}_effects.png", dpi=150)
    plt.close(fig)

def run_peril(data: PerilSeverityData, args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    """Calibre, évalue et exporte le GAM de sévérité pour un péril donné.

    Args:
        data: Données préparées du péril à modéliser.
        args: Arguments CLI du script.
        outdir: Dossier de sortie des tableaux, prédictions et figures.

    Returns:
        Dictionnaire des métriques de validation croisée et diagnostics du modèle retenu.
    """
    start = time.time()
    peril, tag = data.peril, data.tag
    glm = selected_severity_glm(peril, outputs_root(outdir))
    _, _, _, glm_totals = cross_validate_severity(glm, data)
    _, _, null_totals = null_severity_oof(data)

    extra_smooth = _extra_smooth_features(glm.features)

    grid_evals: list[tuple[float, GAMSeverityModel, Any, np.ndarray, np.ndarray]] = []
    grid_rows: list[dict[str, Any]] = []
    for gamma_gcv in GAMMA_GCV_GRID:
        gam_cand = GAMSeverityModel.from_glm(
            glm,
            n_splines=N_SPLINES_BY_PERIL[peril],
            spline_order=3,
            gamma_gcv=gamma_gcv,
            smoothing_method="gcv",
            extra_smooth_features=extra_smooth,
        )
        cv_c, oof_c, _, tot_c = cross_validate_severity(gam_cand, data)
        grid_evals.append((gamma_gcv, gam_cand, cv_c, oof_c, tot_c))
        grid_rows.append(
            {
                "gamma_gcv": gamma_gcv,
                "dev_gamma_cv": cv_c.mean_score,
                "dev_gamma_sd": cv_c.std_score,
                "oof_total_deviance": float(tot_c.sum()),
            }
        )

    # Règle 1-ET vers un gamma_gcv plus grand (plus lisse et parcimonieux)
    finite_evals = [(idx, e) for idx, e in enumerate(grid_evals) if bool(np.all(np.isfinite(e[4])))]
    best_idx = min(finite_evals, key=lambda item: float(item[1][4].sum()))[0]
    best_totals = grid_evals[best_idx][4]
    best_sum = float(best_totals.sum())
    eligible = []
    for idx, (gm, m_c, cv_c, oof_c, tot_c) in enumerate(grid_evals):
        is_finite = bool(np.all(np.isfinite(tot_c)))
        if is_finite:
            pair_b = paired_fold_comparison(tot_c, best_totals, min_tolerance=0.5, n_std_errors=1.0)
            within = bool(pair_b.delta <= pair_b.tolerance and float(tot_c.sum()) <= 1.25 * best_sum)
        else:
            within = False
        grid_rows[idx]["within_1se"] = within
        if within:
            eligible.append((gm, m_c, cv_c, oof_c, tot_c, idx))
    chosen_gamma, chosen_gam, chosen_cv, chosen_oof, chosen_totals, chosen_idx = max(eligible, key=lambda t: t[0])
    for idx in range(len(grid_rows)):
        grid_rows[idx]["chosen_1se"] = idx == chosen_idx

    save_table(outdir, f"sev_gam_{peril}_grid", pd.DataFrame(grid_rows), show=True)

    fitted = chosen_gam.fit(data.prepared)
    diag = fitted.diagnostics_summary()
    lams = diag.get("smoothing_lambdas", ())
    eff_lam = float(np.mean(lams)) if lams else float(chosen_gam.hyperparameters["smoothing_lambda"])
    row, cal = assess_severity(
        f"GAM_{peril}",
        chosen_cv,
        chosen_oof,
        chosen_totals,
        data,
        glm_totals,
        null_total_dev=float(null_totals.sum()),
    )
    row |= {
        "smoothing_method": diag["smoothing_method"],
        "gamma_gcv": chosen_gamma,
        "smoothing_lambda": eff_lam,
        "train_gamma_deviance": float(diag["deviance"] / max(diag["total_claims"], 1e-12)),
        "edf_total": diag["edf_total"],
        "dispersion": diag["dispersion"],
        "converged": diag["converged"],
    }

    save_table(outdir, f"sev_gam_{peril}_calibration_oof", cal, show=True)
    write_game_severity_predictions(fitted, data, outdir, "gam")
    if not args.no_plots:
        plot_gam_effects(fitted, data, outdir)
    print(f"[{tag}] GAM sévérité terminé en {time.time() - start:.1f} s (gamma_gcv={chosen_gamma:g}, edf={diag['edf_total']:.2f}).", flush=True)
    return row

def main() -> None:
    """Analyse les arguments CLI et exécute l'ajustement du GAM de sévérité sur les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/severite_gam")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    perils_data = load_severity_perils(args.input, args.perils)
    summaries = [run_peril(perils_data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_sev_gam", pd.DataFrame(summaries), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
