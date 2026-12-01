"""Sélection par phases et diagnostics des GLM de fréquence matérielle (MD) et corporelle (BI).

Usage :
    python scripts/frequency/run_frequency_glm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_glm
    python scripts/frequency/run_frequency_glm.py --perils bi --reuse-selection

Pour chaque péril, la sélection part de l'exercice seul, ajoute une variable à la fois dans l'ordre
des phases (I conducteur et véhicule, II contrat et historique, III géographie), puis vérifie les
retraits, les formes, les fusions de modalités et les interactions, avec la règle d'un écart-type
sur les plis communs à toutes les familles.

Sorties par péril : trajectoire et trace de la sélection, spécification retenue
``glm_<péril>_spec.json`` (lue par les autres scripts), coefficients, tests par terme, relativités,
calibration et exposition hors pli, stabilité annuelle, validation dans le temps, prédictions game
et figures. Les prédictions hors pli du GLM retenu sont écrites dans le cache commun.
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
    oof_calibration_table,
    oof_exposure_table,
    out_of_time_validation,
    paired_fold_comparison,
)
from _common import (  # noqa: E402
    DECIMAL_COMMA,
    PERILS,
    PerilData,
    _transformers,
    cache_key,
    load_perils,
    plain_log_axis,
    save_table,
    write_game_predictions,
)

BLUE, GREY, INK, GRID = "#2a78d6", "#8c8c8c", "#191919", "#e6e6e6"


def _null_oof_deviance(ds: PolicyDataset, folds: tuple) -> float:
    """Déviance hors pli du modèle homogène (fréquence du pli d'apprentissage)."""
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    e = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
    mu, fid = np.empty_like(y), np.empty(y.size, dtype=np.int64)
    for k, (train_fold, _, val_idx) in enumerate(folds):
        rate = float(np.sum(train_fold.column_array("claim_number")) / np.sum(train_fold.column_array("admi_risk_exposure")))
        mu[val_idx] = rate * e[val_idx]
        fid[val_idx] = k
    return float(fold_deviance_totals(y, mu, fid).sum())


def _continuous_effects(model: PoissonGLMFrequencyModel) -> pd.DataFrame:
    """Relativités de chaque variable continue sur son domaine d'apprentissage."""
    frames = []
    for term in model.spec.terms:
        try:
            eff = model.continuous_effect(term.variable)
        except KeyError:
            continue
        frames.append(eff.assign(variable=term.variable, form=term.form))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["variable", "form", "x", "relativity", "ci_low", "ci_high"])


def plot_selection(tag: str, path: pd.DataFrame, outdir: Path) -> None:
    """Déviance hors pli moyenne le long des décisions retenues."""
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


def plot_effects(tag: str, effects: pd.DataFrame, prepared: PolicyDataset, outdir: Path) -> None:
    """Relativités des variables continues avec intervalle quasi-Poisson et exposition."""
    variables = list(dict.fromkeys(effects["variable"]))
    if not variables:
        return
    expo = np.asarray(prepared.column_array("admi_risk_exposure"), dtype=np.float64)
    fig, axes = plt.subplots(2, len(variables), figsize=(4.2 * len(variables), 4.6), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    for j, var in enumerate(variables):
        eff = effects[effects["variable"] == var]
        ax, axh = axes[0, j], axes[1, j]
        ax.fill_between(eff["x"], eff["ci_low"], eff["ci_high"], color=BLUE, alpha=0.18, lw=0)
        ax.plot(eff["x"], eff["relativity"], color=BLUE, lw=2)
        ax.axhline(1.0, color=GREY, lw=0.8)
        plain_log_axis(ax)
        ax.set_title(f"{var} ({eff['form'].iloc[0]})", fontsize=10, loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        x = np.asarray(prepared.column_array(var), dtype=np.float64)
        ok = np.isfinite(x)
        axh.hist(x[ok], bins=40, weights=expo[ok], color=GREY)
        axh.set_yticks([])
        axh.spines[["top", "right", "left"]].set_visible(False)
    axes[0, 0].set_ylabel("Relativité (échelle log)")
    fig.suptitle(f"{tag} : effets des variables continues (IC quasi-Poisson à 95 %, exposition en dessous)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"fig_glm_{tag.lower()}_effects.png", dpi=150)
    plt.close(fig)


def plot_calibration(tag: str, calibration: pd.DataFrame, exposure: pd.DataFrame, outdir: Path) -> None:
    """Rapport observé sur attendu hors pli par classe de fréquence prédite et par durée d'exposition."""
    cal = calibration[calibration["bin"].astype(str) != "Total"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    e = cal["expected_claims"].to_numpy(dtype=float)
    oe = cal["oe_ratio"].to_numpy(dtype=float)
    half = 1.96 * np.sqrt(e) / e
    x = np.arange(1, len(cal) + 1)
    ax1.errorbar(x, oe, yerr=half, fmt="o", color=BLUE, ms=6, lw=1.5, capsize=3)
    ax1.axhline(1.0, color=GREY, lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xlabel("Classe de fréquence prédite hors pli")
    ax1.set_ylabel("Observé / attendu")
    ax1.yaxis.set_major_formatter(DECIMAL_COMMA)
    ax1.set_title("(a) Calibration hors pli", loc="left", fontsize=10)
    ax2.bar(np.arange(len(exposure)), exposure["oe_ratio"], color=BLUE, width=0.6)
    ax2.axhline(1.0, color=GREY, lw=0.8)
    ax2.set_xticks(np.arange(len(exposure)), exposure["band"], fontsize=8)
    plain_log_axis(ax2)
    ax2.set_title("(b) Observé / attendu par durée d'exposition", loc="left", fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{tag} : diagnostics hors pli du GLM retenu", x=0.01, ha="left", fontsize=11)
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
    """Compare le GLM sans veh_years_claim_free, avec modalité Missing (flg_missing_ycf) et avec pente ycf."""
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
        ev = evaluator.evaluate(cand_spec)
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
    """Sélection, validation croisée, diagnostics, validation dans le temps et prédictions game d'un péril."""
    start, tag, peril = time.time(), data.tag, data.peril
    ds, folds, prepared = data.train, data.folds, data.prepared
    config = SelectionConfig()
    spec_path = outdir / f"glm_{peril}_spec.json"
    if args.reuse_selection and spec_path.exists():
        model = load_glm(spec_path)
        print(f"[{tag}] Spécification relue dans {spec_path} : {model.spec.describe()}", flush=True)
    else:
        result = PhasedGLMSelection(folds, prepared, config=config, log=lambda m: print(m, flush=True)).run()
        save_table(outdir, f"selection_{peril}_trace", result.trace)
        save_table(outdir, f"selection_{peril}_path", result.path, show=True)
        model = config.model(result.spec, name=f"GLM_{peril}")
        if not args.no_plots:
            plot_selection(tag, result.path, outdir)
    print(f"[{tag}] GLM retenu : {model.spec.describe()}", flush=True)

    report, oof, fids = cached_cross_validate_with_oof(
        model, ds, cache_dir=resolve_oof_cache_dir(outdir), model_key=cache_key("GLM", peril),
        n_splits=5, transformers=_transformers(), random_state=42, prepared_folds=folds,
    )
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    oof_dev, null_dev = float(fold_deviance_totals(y, oof, fids).sum()), _null_oof_deviance(ds, folds)
    fitted = model.fit(prepared)
    save_table(outdir, f"glm_{peril}_coefficients", fitted.coefficient_table(), show=True)
    save_table(outdir, f"glm_{peril}_term_tests", fitted.term_tests(), show=True)
    save_table(outdir, f"glm_{peril}_levels", fitted.level_relativities())
    effects = _continuous_effects(fitted)
    save_table(outdir, f"glm_{peril}_effects", effects)
    annual, stability = annual_stability(fitted, prepared)
    save_table(outdir, f"glm_{peril}_annual_coefficients", annual)
    calibration = oof_calibration_table(ds, oof, n_bins=10 if peril == "md" else 5)
    exposure = oof_exposure_table(ds, oof)
    save_table(outdir, f"glm_{peril}_calibration_oof", calibration, show=True)
    save_table(outdir, f"glm_{peril}_exposure_oof", exposure)
    ablation_ycf = _ablation_claim_free(model.spec, folds, prepared, ds, config, skip_oot=args.skip_oot)
    save_table(outdir, f"glm_{peril}_ycf_ablation", ablation_ycf, show=True)
    stats = fitted.diagnostics_summary()
    summary = {
        "peril": peril, "model": model.name, "specification": model.spec.describe(), "k": stats["n_params"],
        "deviance": stats["deviance"], "aic": stats["aic"], "aicc": stats["aicc"], "bic": stats["bic"],
        "phi_pearson": stats["phi_pearson"], "cv_mean_deviance": report.mean_score, "cv_sd": report.std_score,
        "oof_deviance": oof_dev, "oof_null_deviance": null_dev, "oof_gain_pct": 100.0 * (1.0 - oof_dev / null_dev),
        "oof_balance": float(y.sum() / oof.sum()),
        "max_abs_calibration_gap": float(np.max(np.abs(calibration.loc[calibration["bin"].astype(str) != "Total", "oe_ratio"] - 1.0))),
        "annual_stat": stability["scaled_statistic"], "annual_df": stability["df"], "annual_p": stability["p_value"],
    }
    if not args.skip_oot:
        oot = out_of_time_validation(config.model(model.spec, name=model.name), ds, _transformers())
        summary |= {f"oot_{k}": v for k, v in oot.items()}
    model.to_json(spec_path, k=int(stats["n_params"]), cv_mean_deviance=float(report.mean_score))
    write_game_predictions(fitted, data, outdir, "glm")
    if not args.no_plots:
        plot_effects(tag, effects, prepared, outdir)
        plot_calibration(tag, calibration, exposure, outdir)
    print(f"[{tag}] terminé en {time.time() - start:.0f} s.", flush=True)
    return summary


def main() -> None:
    """Exécute la sélection et les diagnostics pour les périls demandés."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_glm")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--reuse-selection", action="store_true", help="relit glm_<péril>_spec.json au lieu de relancer la sélection")
    parser.add_argument("--skip-oot", action="store_true", help="saute la validation dans le temps")
    parser.add_argument("--no-plots", action="store_true", help="ne trace pas les figures")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_perils(args.input, args.perils)
    summaries = [run_peril(data[peril], args, outdir) for peril in args.perils]
    save_table(outdir, "summary_glm", pd.DataFrame(summaries), show=True)
    print(f"[TERMINÉ] sorties dans {outdir}")


if __name__ == "__main__":
    main()
