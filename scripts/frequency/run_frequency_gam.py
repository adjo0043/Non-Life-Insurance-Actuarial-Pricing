"""GAM de fréquence dérivé du GLM sélectionné, pour les périls matériel (MD) et corporel (BI).

Usage :
    python scripts/frequency/run_frequency_gam.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gam [--perils md bi]

Le GAM reprend la spécification ``glm_<péril>_spec.json`` écrite par run_frequency_glm.py (facteurs,
géographie, fusions de modalités, interactions) et remplace chaque forme continue par une pente plus une
spline pénalisée dont le lissage est choisi par GCV. L'écart apparié au GLM mesure donc l'apport du seul
lissage.

Sorties par péril : gam_<péril>_smooths.csv, gam_<péril>_coefficients.csv, gam_<péril>_effects.csv,
gam_<péril>_calibration_oof.csv, game_predictions_gam_<péril>.csv, fig_gam_<péril>_effects.png ;
summary_gam.csv pour l'ensemble des périls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from _common import (  # noqa: E402
    BLUE,
    GREY,
    GRID,
    ORANGE,
    PERILS,
    PerilData,
    assess,
    cache_key,
    cross_validate,
    glm_benchmark,
    load_perils,
    plain_log_axis,
    save_table,
    write_game_predictions,
)


def effects(gam: PoissonGAMFrequencyModel, glm: PoissonGLMFrequencyModel) -> pd.DataFrame:
    """Effet de chaque variable lissée dans le GAM et dans le GLM, à la même référence (médiane)."""
    frames = []
    for v in gam.smooth_summary()["variable"]:
        eff = gam.smooth_effect(v)
        glm_eff = glm.continuous_effect(v, eff["x"].to_numpy())
        frames.append(eff.assign(variable=v, glm_relativity=glm_eff["relativity"].to_numpy(), glm_form=glm.spec.term(v).form))
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["x", "relativity", "ci_low", "ci_high", "variable", "glm_relativity", "glm_form"])
    )


def plot_effects(data: PerilData, table: pd.DataFrame, outdir: Path) -> None:
    """Splines du GAM (IC quasi-Poisson à 95 %) face aux formes du GLM, exposition en dessous."""
    variables = list(dict.fromkeys(table["variable"]))
    if not variables:
        return
    expo = np.asarray(data.prepared.column_array("admi_risk_exposure"), dtype=np.float64)
    fig, axes = plt.subplots(2, len(variables), figsize=(4.2 * len(variables), 4.6), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    for j, var in enumerate(variables):
        eff = table[table["variable"] == var]
        ax, axh = axes[0, j], axes[1, j]
        ax.fill_between(eff["x"], eff["ci_low"], eff["ci_high"], color=BLUE, alpha=0.18, lw=0)
        ax.plot(eff["x"], eff["relativity"], color=BLUE, lw=2, label="GAM")
        ax.plot(eff["x"], eff["glm_relativity"], color=ORANGE, lw=1.6, ls="--", label="GLM sélectionné")
        ax.axhline(1.0, color=GREY, lw=0.8)
        plain_log_axis(ax)
        ax.set_title(f"{var} (GLM : {eff['glm_form'].iloc[0]})", fontsize=10, loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        x = np.asarray(data.prepared.column_array(var), dtype=np.float64)
        ok = np.isfinite(x)
        axh.hist(x[ok], bins=40, weights=expo[ok], color=GREY)
        axh.set_yticks([])
        axh.spines[["top", "right", "left"]].set_visible(False)
    axes[0, 0].set_ylabel("Relativité (échelle log)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{data.tag} : effets lissés du GAM face au GLM (IC quasi-Poisson à 95 %, exposition en dessous)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_gam_{data.peril}_effects.png", dpi=150)
    plt.close(fig)


def run_peril(data: PerilData, outdir: Path) -> dict:
    """Validation croisée, ajustement, diagnostics et prédictions game du GAM d'un péril."""
    start, peril = time.time(), data.peril
    glm, glm_cv = glm_benchmark(data, outdir)
    gam = PoissonGAMFrequencyModel.from_glm(glm)
    print(f"[{data.tag}] GAM : {glm.spec.describe()} ; variables lissées : {', '.join(gam.smooth_variables) or 'aucune'}", flush=True)
    cv, oof, _ = cross_validate(gam, data, resolve_oof_cache_dir(outdir), cache_key("GAM", peril))
    fitted = gam.fit(data.prepared)
    row, calibration = assess(gam.name, cv, oof, data, glm_cv)
    stats = fitted.diagnostics_summary()
    row |= {k: stats[k] for k in ("edf_total", "deviance", "aic", "bic", "phi_pearson", "converged")}
    save_table(outdir, f"gam_{peril}_smooths", fitted.smooth_summary(), show=True)
    save_table(outdir, f"gam_{peril}_coefficients", fitted.coefficient_table())
    table = effects(fitted, glm)
    save_table(outdir, f"gam_{peril}_effects", table)
    save_table(outdir, f"gam_{peril}_calibration_oof", calibration, show=True)
    write_game_predictions(fitted, data, outdir, "gam")
    plot_effects(data, table, outdir)
    print(f"[{data.tag}] terminé en {time.time() - start:.0f} s.", flush=True)
    return row


def main() -> None:
    """Exécute le GAM pour les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gam")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_perils(args.input, args.perils)
    rows = [run_peril(data[p], outdir) for p in args.perils]
    save_table(outdir, "summary_gam", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")


if __name__ == "__main__":
    main()
