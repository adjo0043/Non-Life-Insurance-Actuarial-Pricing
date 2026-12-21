"""Sélection par phases et diagnostics des GLM de fréquence matérielle (MD) et corporelle (BI).

Pour chaque péril, sélectionne pas à pas la spécification du GLM sur les plis communs (ajout par
phases, retraits, formes fonctionnelles, fusions de modalités et interactions selon la règle d'un
écart-type), exporte `glm_<péril>_spec.json`, les tableaux de diagnostics, les prédictions sur `game`
et les figures, puis met en cache les prédictions hors pli du modèle retenu.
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

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import (  # noqa: E402
    GLMSpec,
    GLMTerm,
    PhasedGLMSelection,
    PoissonGLMFrequencyModel,
    SelectionConfig,
    annual_stability,
    load_glm,
)
from actuarial_pricing.modeling.oof_cache import cached_cross_validate_with_oof, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    fold_deviance_totals,
    oof_exposure_table,
    out_of_time_validation,
    paired_fold_comparison,
)
from _plot_labels import VARIABLE_LABELS  # noqa: E402
from _common import (  # noqa: E402
    PERILS,
    PerilData,
    _transformers,
    cache_key,
    exposure_hist_bins,
    load_perils,
    plain_log_axis,
    save_table,
    write_game_predictions,
)

BLUE, GREY, INK, GRID = "#2a78d6", "#8c8c8c", "#191919", "#e6e6e6"


def _null_oof_deviance(ds: PolicyDataset, folds: tuple) -> float:
    """Calcule la déviance hors pli totale du modèle homogène ajusté sur chaque pli d'apprentissage."""
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    e = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
    mu, fid = np.empty_like(y), np.empty(y.size, dtype=np.int64)
    for k, (train_fold, _, val_idx) in enumerate(folds):
        rate = float(np.sum(train_fold.column_array("claim_number")) / np.sum(train_fold.column_array("admi_risk_exposure")))
        mu[val_idx] = rate * e[val_idx]
        fid[val_idx] = k
    return float(fold_deviance_totals(y, mu, fid).sum())


def _continuous_effects(model: PoissonGLMFrequencyModel) -> pd.DataFrame:
    """Extrait les courbes de relativités de chaque variable continue sur son domaine d'apprentissage."""
    frames = []
    for term in model.spec.terms:
        try:
            eff = model.continuous_effect(term.variable)
        except KeyError:
            continue
        frames.append(eff.assign(variable=term.variable, form=term.form))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["variable", "form", "x", "relativity", "ci_low", "ci_high"])


def plot_selection(tag: str, path: pd.DataFrame, outdir: Path) -> None:
    """Trace la déviance hors pli moyenne le long des décisions retenues par la sélection."""
    fig, ax = plt.subplots(figsize=(9.0, 0.45 * len(path) + 1.6))
    y = np.arange(len(path))[::-1]
    ax.plot(path["cv_mean_deviance"], y, color=BLUE, lw=2, marker="o", ms=6)
    for yi, (label, dev) in zip(y, zip(path["change"], path["cv_mean_deviance"])):
        ax.annotate(label, (dev, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [f"{a} {s}" for a, s in zip(path["phase"], path["step"])], fontsize=8)
    ax.set_xlabel("Déviance de Poisson moyenne hors pli (5 plis)")
    ax.set_title(f"{tag} : décisions retenues par la sélection", loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    lo, hi = path["cv_mean_deviance"].min(), path["cv_mean_deviance"].max()
    ax.set_xlim(lo - 0.05 * (hi - lo + 1e-9), hi + 0.6 * (hi - lo + 1e-9))
    fig.tight_layout()
    fig.savefig(outdir / f"fig_glm_{tag.lower()}_selection.png", dpi=150)
    plt.close(fig)


_FORM_LABELS: dict[str, str] = {
    "lin": "linéaire", "log": "logarithme", "quad": "quadratique",
    "ns3": "spline naturelle, 2 ddl", "ns4": "spline naturelle, 3 ddl", "ns5": "spline naturelle, 4 ddl",
}


def plot_effects(tag: str, effects: pd.DataFrame, prepared: PolicyDataset, outdir: Path) -> None:
    """Trace les relativités des variables continues avec intervalle de confiance et histogramme d'exposition."""
    variables = list(dict.fromkeys(effects["variable"]))
    if not variables:
        return
    expo = np.asarray(prepared.column_array("admi_risk_exposure"), dtype=np.float64)
    ncols = min(3, len(variables))
    nrows = -(-len(variables) // ncols)
    fig = plt.figure(figsize=(4.1 * ncols, 3.7 * nrows + 0.5))
    outer = fig.add_gridspec(nrows, ncols, hspace=0.34, wspace=0.24, top=0.90, bottom=0.05, left=0.07, right=0.985)
    for j, var in enumerate(variables):
        eff = effects[effects["variable"] == var]
        inner = outer[j // ncols, j % ncols].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        axh = fig.add_subplot(inner[1], sharex=ax)
        ax.tick_params(labelbottom=False)
        ax.fill_between(eff["x"], eff["ci_low"], eff["ci_high"], color=BLUE, alpha=0.18, lw=0)
        ax.plot(eff["x"], eff["relativity"], color=BLUE, lw=2)
        ax.axhline(1.0, color=GREY, lw=0.8)
        plain_log_axis(ax)
        form = str(eff["form"].iloc[0])
        ax.set_title(f"{VARIABLE_LABELS.get(var, var)}\n{_FORM_LABELS.get(form, form)}", fontsize=10, loc="left")
        if j % ncols == 0:
            ax.set_ylabel("Relativité (échelle log)")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        x = np.asarray(prepared.column_array(var), dtype=np.float64)
        ok = np.isfinite(x)
        axh.hist(x[ok], bins=exposure_hist_bins(x[ok]), weights=expo[ok], color=GREY)
        axh.set_yticks([])
        axh.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(outdir / f"fig_glm_{tag.lower()}_effects.png", dpi=150)
    plt.close(fig)


def plot_calibration(tag: str, exposure: pd.DataFrame, outdir: Path) -> None:
    """Trace le rapport observé sur attendu hors pli par tranche de durée d'exposition."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(np.arange(len(exposure)), exposure["oe_ratio"], color=BLUE, width=0.6)
    ax.axhline(1.0, color=GREY, lw=0.8)
    ax.set_xticks(np.arange(len(exposure)), exposure["band"], fontsize=8)
    plain_log_axis(ax)
    ax.set_ylabel("Observé / attendu")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{tag} : observé / attendu hors pli par durée d'exposition (GLM retenu)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_glm_{tag.lower()}_calibration.png", dpi=150)
    plt.close(fig)


def _ablation_claim_free(
    selected_spec: GLMSpec,
    folds: tuple,
    prepared: PolicyDataset,
    ds: PolicyDataset,
    config: SelectionConfig,
    *,
    skip_oot: bool = False,
) -> pd.DataFrame:
    """Compare les variantes autour de `veh_years_claim_free` (absence, indicatrice de manquant et pente linéaire)."""
    evaluator = PhasedGLMSelection(folds, prepared, config=config)
    n_valid = np.asarray([len(idx) for _, _, idx in folds], dtype=np.float64)
    spec_sans = selected_spec.without("flg_missing_ycf")
    spec_missing = spec_sans.with_term(GLMTerm("flg_missing_ycf", "factor"))
    spec_ycf_lin = spec_missing.with_term(GLMTerm("veh_years_claim_free", "lin"))

    variants: list[tuple[str, GLMSpec]] = [
        ("sans_ycf (variable exclue)", spec_sans),
        ("avec_modalite_missing (flg_missing_ycf)", spec_missing),
        ("avec_missing_et_ycf_lin (redondant veh_age)", spec_ycf_lin),
    ]
    if selected_spec not in {s for _, s in variants}:
        variants.append(("spec_retenue (avec interaction)", selected_spec))

    ev_sans = evaluator.evaluate(spec_sans)
    assert ev_sans is not None
    rows: list[dict] = []
    for label, cand_spec in variants:
        ev = ev_sans if cand_spec == spec_sans else evaluator.evaluate(cand_spec, warm=ev_sans)
        if ev is None:
            continue
        pair = paired_fold_comparison(ev.fold_deviance, ev_sans.fold_deviance, min_tolerance=0.0, n_std_errors=config.n_std_errors)
        row: dict = {
            "variante": label,
            "retenue": bool(cand_spec == selected_spec),
            "k": int(ev.n_params),
            "cv_mean_deviance": float(np.mean(ev.fold_deviance / n_valid)),
            "cv_total_deviance": float(ev.total),
            "ecart_vs_sans_ycf": float(pair.delta),
            "et_vs_sans_ycf": float(pair.std_error),
            "plis_gagnes_vs_sans_ycf": int(pair.folds_won),
            "verdict_vs_sans_ycf": "référence" if cand_spec == spec_sans else pair.verdict,
        }
        if not skip_oot:
            oot = out_of_time_validation(config.model(cand_spec, name="GLM_ablation"), ds, _transformers())
            row["oot_deviance"] = float(oot["deviance"])
            row["oot_oe_ratio"] = float(oot["oe_ratio"])
        rows.append(row)
    return pd.DataFrame(rows)


def run_peril(data: PerilData, args: argparse.Namespace, outdir: Path) -> dict:
    """Exécute la sélection, la validation croisée, les diagnostics et les exports GLM d'un péril."""
    start, tag, peril = time.time(), data.tag, data.peril
    ds, folds, prepared = data.train, data.folds, data.prepared
    config = SelectionConfig()
    spec_path = outdir / f"glm_{peril}_spec.json"
    n_decisions: int | None = None
    if args.reuse_selection and spec_path.exists():
        model = load_glm(spec_path)
    else:
        print(f"[{tag}] Sélection par phases...", flush=True)
        result = PhasedGLMSelection(
            folds, prepared, config=config,
            log=lambda m: print(m, flush=True) if m.startswith("  [") else None,
        ).run()
        n_decisions = len(result.path) - 1
        save_table(outdir, f"selection_{peril}_trace", result.trace)
        save_table(outdir, f"selection_{peril}_path", result.path)
        model = config.model(result.spec, name=f"GLM_{peril}")
        if not args.no_plots:
            plot_selection(tag, result.path, outdir)

    report, oof, fids = cached_cross_validate_with_oof(
        model, ds, cache_dir=resolve_oof_cache_dir(outdir), model_key=cache_key("GLM", peril),
        n_splits=5, transformers=_transformers(), random_state=42, prepared_folds=folds,
    )
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    oof_dev, null_dev = float(fold_deviance_totals(y, oof, fids).sum()), _null_oof_deviance(ds, folds)
    fitted = model.fit(prepared)
    save_table(outdir, f"glm_{peril}_coefficients", fitted.coefficient_table())
    save_table(outdir, f"glm_{peril}_term_tests", fitted.term_tests())
    save_table(outdir, f"glm_{peril}_levels", fitted.level_relativities())
    effects = _continuous_effects(fitted)
    save_table(outdir, f"glm_{peril}_effects", effects)
    annual, stability = annual_stability(fitted, prepared)
    save_table(outdir, f"glm_{peril}_annual_coefficients", annual)
    exposure = oof_exposure_table(ds, oof)
    save_table(outdir, f"glm_{peril}_exposure_oof", exposure)
    ablation_ycf = _ablation_claim_free(model.spec, folds, prepared, ds, config, skip_oot=args.skip_oot)
    save_table(outdir, f"glm_{peril}_ycf_ablation", ablation_ycf)
    stats = fitted.diagnostics_summary()
    summary = {
        "peril": peril, "model": model.name, "specification": fitted.spec.describe(), "k": stats["n_params"],
        "deviance": stats["deviance"], "aic": stats["aic"], "aicc": stats["aicc"], "bic": stats["bic"],
        "phi_pearson": stats["phi_pearson"], "cv_mean_deviance": report.mean_score, "cv_sd": report.std_score,
        "oof_deviance": oof_dev, "oof_null_deviance": null_dev, "oof_gain_pct": 100.0 * (1.0 - oof_dev / null_dev),
        "oof_balance": float(y.sum() / oof.sum()),
        "annual_stat": stability["scaled_statistic"], "annual_df": stability["df"], "annual_p": stability["p_value"],
    }
    if not args.skip_oot:
        oot = out_of_time_validation(config.model(model.spec, name=model.name), ds, _transformers())
        summary |= {f"oot_{k}": v for k, v in oot.items()}
    fitted.to_json(spec_path, k=int(stats["n_params"]), cv_mean_deviance=float(report.mean_score))
    write_game_predictions(fitted, data, outdir, "glm")
    if not args.no_plots:
        plot_effects(tag, effects, prepared, outdir)
        plot_calibration(tag, exposure, outdir)

    origin = f"{n_decisions} décisions" if n_decisions is not None else "spec relue"
    print(f"[{tag}] GLM retenu (k={summary['k']}, {origin}, {time.time() - start:.0f} s) : {summary['specification']}", flush=True)
    print(
        f"  CV 5 plis : déviance={summary['cv_mean_deviance']:.5f} ± {summary['cv_sd']:.5f} | "
        f"gain OOF={summary['oof_gain_pct']:+.2f}% | équilibre={summary['oof_balance']:.4f} | phi={summary['phi_pearson']:.2f}",
        flush=True,
    )
    oot_msg = (
        f" | OOT {int(summary['oot_test_year'])} : déviance={summary['oot_mean_deviance']:.5f} "
        f"({summary['oot_gain_pct']:+.2f}%, O/E={summary['oot_oe_ratio']:.3f})"
        if not args.skip_oot else ""
    )
    print(
        f"  Stabilité annuelle : stat={summary['annual_stat']:.2f} (ddl={int(summary['annual_df'])}, p={summary['annual_p']:.3f}){oot_msg}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None, *, peril_data: dict[str, PerilData] | None = None) -> None:
    """Exécute la sélection et les diagnostics GLM pour les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_glm")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--reuse-selection", action="store_true", help="relit glm_<péril>_spec.json au lieu de relancer la sélection")
    parser.add_argument("--skip-oot", action="store_true", help="saute la validation dans le temps")
    parser.add_argument("--no-plots", action="store_true", help="ne trace pas les figures")
    args = parser.parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {p: peril_data[p] for p in args.perils} if peril_data is not None else load_perils(args.input, args.perils)
    summaries = [run_peril(data[peril], args, outdir) for peril in args.perils]
    summary_df = pd.DataFrame(summaries)
    save_table(outdir, "summary_glm", summary_df)
    cols = [c for c in ("peril", "k", "cv_mean_deviance", "oof_gain_pct", "oof_balance", "phi_pearson", "annual_p", "oot_mean_deviance", "oot_oe_ratio") if c in summary_df.columns]
    print(f"\n### Synthèse GLM\n{summary_df[cols].to_string(index=False, float_format=lambda v: f'{v:.5g}')}", flush=True)
    print(f"[TERMINÉ] sorties détaillées enregistrées dans {outdir}", flush=True)


if __name__ == "__main__":
    main()