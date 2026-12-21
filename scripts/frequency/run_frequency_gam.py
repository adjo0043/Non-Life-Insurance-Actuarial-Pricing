"""Ajuste un GAM de fréquence dérivé du GLM sélectionné pour les périls matériel (MD) et corporel (BI).

Pour chaque péril, la spécification retenue par `run_frequency_glm.py` est reprise en remplaçant
chaque terme continu par une composante linéaire et une P-spline pénalisée calibrée par critère
UBRE. Un terme d'interaction lissé par produit tensoriel n'est ajouté que s'il améliore la
déviance 5-CV de plus d'une erreur-type appariée. Produit les tables `gam_<péril>_*.csv`, les
prédictions `game_predictions_gam_<péril>.csv`, `fig_gam_<péril>_effects.png` et `summary_gam.csv`.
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
from actuarial_pricing.modeling.validation import paired_fold_comparison  # noqa: E402
from _plot_labels import VARIABLE_LABELS  # noqa: E402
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
    exposure_hist_bins,
    glm_benchmark,
    load_perils,
    plain_log_axis,
    save_table,
    write_game_predictions,
)

def effects(gam: PoissonGAMFrequencyModel, glm: PoissonGLMFrequencyModel) -> pd.DataFrame:
    """Compare les effets marginaux des variables lissées du GAM à ceux du GLM à référence médiane.

    Args:
        gam: Modèle GAM de fréquence ajusté.
        glm: Modèle GLM de référence ajusté.

    Returns:
        DataFrame regroupant les grilles de valeurs, relativités et intervalles de confiance par variable.
    """
    frames = []
    summary = gam.smooth_summary()
    for v in summary.loc[summary["kind"] == "s", "variable"]:
        eff = gam.smooth_effect(v)
        glm_eff = glm.continuous_effect(v, eff["x"].to_numpy())
        frames.append(eff.assign(variable=v, glm_relativity=glm_eff["relativity"].to_numpy(), glm_form=glm.spec.term(v).form))
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["x", "relativity", "ci_low", "ci_high", "variable", "glm_relativity", "glm_form"])
    )

def plot_effects(data: PerilData, table: pd.DataFrame, outdir: Path) -> None:
    """Trace les effets lissés du GAM face aux formes du GLM avec la distribution d'exposition.

    Args:
        data: Données du péril utilisées pour l'histogramme d'exposition.
        table: Table des effets marginaux produite par `effects`.
        outdir: Répertoire où enregistrer la figure PNG.
    """
    variables = list(dict.fromkeys(table["variable"]))
    if not variables:
        return
    expo = np.asarray(data.prepared.column_array("admi_risk_exposure"), dtype=np.float64)
    ncols = min(3, len(variables))
    nrows = -(-len(variables) // ncols)
    fig = plt.figure(figsize=(4.1 * ncols, 3.7 * nrows + 0.5))
    outer = fig.add_gridspec(nrows, ncols, hspace=0.34, wspace=0.24, top=0.90, bottom=0.05, left=0.07, right=0.985)
    for j, var in enumerate(variables):
        eff = table[table["variable"] == var]
        inner = outer[j // ncols, j % ncols].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        axh = fig.add_subplot(inner[1], sharex=ax)
        ax.tick_params(labelbottom=False)
        ax.fill_between(eff["x"], eff["ci_low"], eff["ci_high"], color=BLUE, alpha=0.18, lw=0)
        ax.plot(eff["x"], eff["relativity"], color=BLUE, lw=2, label="GAM")
        ax.plot(eff["x"], eff["glm_relativity"], color=ORANGE, lw=1.6, ls="--", label="GLM sélectionné")
        ax.axhline(1.0, color=GREY, lw=0.8)
        plain_log_axis(ax)
        ax.set_title(VARIABLE_LABELS.get(var, var), fontsize=10, loc="left")
        if j == 0:
            ax.legend(fontsize=8.5, frameon=False)
        if j % ncols == 0:
            ax.set_ylabel("Relativité (échelle log)")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        x = np.asarray(data.prepared.column_array(var), dtype=np.float64)
        ok = np.isfinite(x)
        axh.hist(x[ok], bins=exposure_hist_bins(x[ok]), weights=expo[ok], color=GREY)
        axh.set_yticks([])
        axh.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(outdir / f"fig_gam_{data.peril}_effects.png", dpi=150)
    plt.close(fig)

def has_interaction_smooth(gam: PoissonGAMFrequencyModel) -> bool:
    """Indique si la spécification du GAM comporte une interaction entre deux variables lissées.

    Args:
        gam: Modèle GAM de fréquence.

    Returns:
        `True` si au moins une interaction relie deux variables lissées, `False` sinon.
    """
    smooth = set(gam.smooth_variables)
    return any(a in smooth and b in smooth for a, b in gam.spec.interactions)

def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> dict:
    """Exécute la validation croisée, l'ajustement et les sorties du GAM pour un péril.

    Args:
        data: Données d'apprentissage, de jeu et plis de validation du péril.
        args: Arguments de ligne de commande.
        outdir: Répertoire de sortie des tables, figures et prédictions.

    Returns:
        Dictionnaire de synthèse des métriques et diagnostics du GAM retenu.
    """
    start, peril = time.time(), data.peril
    cache_dir = resolve_oof_cache_dir(outdir)
    glm, glm_cv = glm_benchmark(data, outdir)
    gam = PoissonGAMFrequencyModel.from_glm(glm, gamma=args.gamma)
    print(f"[{data.tag}] GAM : {glm.spec.describe()} ; variables lissées : {', '.join(gam.smooth_variables) or 'aucune'}", flush=True)
    cv, oof, _ = cross_validate(gam, data, cache_dir, cache_key("GAM", peril))
    n_valid = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    ti_row: dict = {"ti_ecart_vs_additif": float("nan"), "ti_et_vs_additif": float("nan"), "ti_plis_gagnes": float("nan")}
    if not args.no_interaction_smooths and has_interaction_smooth(gam):
        gam_ti = PoissonGAMFrequencyModel.from_glm(glm, gamma=args.gamma, interaction_smooths=True)
        cv_ti, oof_ti, _ = cross_validate(gam_ti, data, cache_dir, cache_key("GAM", peril))
        pair = paired_fold_comparison(np.asarray(cv_ti.fold_scores) * n_valid, np.asarray(cv.fold_scores) * n_valid,
                                      min_tolerance=0.0, n_std_errors=1.0)
        ti_row = {"ti_ecart_vs_additif": pair.delta, "ti_et_vs_additif": pair.std_error, "ti_plis_gagnes": pair.folds_won}
        # Le lissage d'interaction ajoute des paramètres : il doit améliorer le GAM additif de plus d'une erreur-type.
        keep = pair.delta < -pair.tolerance
        print(f"[{data.tag}] ti(x_a, x_b) : écart apparié {pair.delta:+.2f} (ET {pair.std_error:.2f}, {pair.folds_won}/5 plis) -> "
              f"{'retenu' if keep else 'écarté'}", flush=True)
        if keep:
            gam, cv, oof = gam_ti, cv_ti, oof_ti
    fitted = gam.fit(data.prepared)
    row = assess(gam.name, cv, oof, data, glm_cv)
    stats = fitted.diagnostics_summary()
    row |= {k: stats[k] for k in ("edf_total", "deviance", "aic", "bic", "phi_pearson", "converged")}
    hp = gam.hyperparameters
    row |= {"criterion": hp["criterion"], "gamma": hp["gamma"], "n_basis": hp["n_basis"], "knots": hp["knots"],
            "interaction_smooths": bool(hp["interaction_smooths"]), **ti_row}
    save_table(outdir, f"gam_{peril}_smooths", fitted.smooth_summary(), show=True)
    save_table(outdir, f"gam_{peril}_coefficients", fitted.coefficient_table())
    table = effects(fitted, glm)
    save_table(outdir, f"gam_{peril}_effects", table)
    write_game_predictions(fitted, data, outdir, "gam")
    plot_effects(data, table, outdir)
    print(f"[{data.tag}] terminé en {time.time() - start:.0f} s.", flush=True)
    return row

def main(argv: list[str] | None = None, *, peril_data: dict[str, PerilData] | None = None) -> None:
    """Lance l'ajustement du GAM de fréquence pour les périls demandés en ligne de commande."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gam")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--gamma", type=float, default=1.5, help="facteur de parcimonie du critère UBRE (>= 1)")
    parser.add_argument("--no-interaction-smooths", action="store_true", help="n'essaie pas les lissages ti(x_a, x_b)")
    args = parser.parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {p: peril_data[p] for p in args.perils} if peril_data is not None else load_perils(args.input, args.perils)
    rows = [run_peril(data[p], args, outdir) for p in args.perils]
    save_table(outdir, "summary_gam", pd.DataFrame(rows), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
