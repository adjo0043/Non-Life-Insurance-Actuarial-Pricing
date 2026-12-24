"""Calibre et évalue le GAM Gamma de sévérité pour les périls matériel (MD) et corporel (BI).

Reprend les variables retenues par le GLM de sévérité, complétées au besoin par `driv_m_age` et
`veh_value` pour tester d'éventuelles non-linéarités. Chaque courbe est une régression polynomiale
locale ; la fenêtre de lissage minimise la déviance de validation croisée à 5 plis, puis le GAM retenu
est comparé au GLM Gamma.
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
from _common import (  # noqa: E402
    BLUE,
    GREY,
    GRID,
    PERILS,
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

# Part des sinistres dans la fenêtre : 1 lisse le plus
SPAN_GRID: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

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
        eff = fitted.smooth_effect(var)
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

    candidates: list[tuple[GAMSeverityModel, Any, np.ndarray, np.ndarray]] = []
    grid_rows: list[dict[str, Any]] = []
    for span in SPAN_GRID:
        candidate = GAMSeverityModel.from_glm(glm, span=span, extra_smooth_features=extra_smooth)
        cv, oof, _, totals = cross_validate_severity(candidate, data)
        candidates.append((candidate, cv, oof, totals))
        grid_rows.append(
            {
                "span": span,
                "dev_gamma_cv": cv.mean_score,
                "dev_gamma_sd": cv.std_score,
                "oof_total_deviance": float(totals.sum()),
            }
        )
    best = min(range(len(candidates)), key=lambda i: grid_rows[i]["oof_total_deviance"])
    for idx, grid_row in enumerate(grid_rows):
        grid_row["retenu"] = idx == best
    save_table(outdir, f"sev_gam_{peril}_grid", pd.DataFrame(grid_rows), show=True)

    chosen_gam, chosen_cv, chosen_oof, chosen_totals = candidates[best]
    fitted = chosen_gam.fit(data.prepared)
    diag = fitted.diagnostics_summary()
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
        "span": diag["span"],
        "train_gamma_deviance": float(diag["deviance"] / max(diag["total_claims"], 1e-12)),
        "edf_total": diag["edf_total"],
        "dispersion": diag["dispersion"],
        "converged": diag["converged"],
    }

    save_table(outdir, f"sev_gam_{peril}_calibration_oof", cal, show=True)
    write_game_severity_predictions(fitted, data, outdir, "gam")
    if not args.no_plots:
        plot_gam_effects(fitted, data, outdir)
    print(f"[{tag}] GAM sévérité terminé en {time.time() - start:.1f} s (fenêtre={diag['span']:.0%}, edf={diag['edf_total']:.2f}).", flush=True)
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
