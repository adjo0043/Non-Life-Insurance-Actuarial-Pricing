"""Valide les modèles de fréquence dans le temps : ajustement sur 2021-2023, test sur 2024.

Usage :
    python scripts/frequency/run_frequency_temporal.py -i Data/sample_auto_ulb.csv -o outputs/frequence_temporelle

Sorties : validation_temporelle.csv, ecarts_temporels_vs_glm.csv, relativites_gam2_par_exercice.csv et figures.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.lift import bootstrap_lift, lift_summary, ordered_gini, poisson_deviance_terms  # noqa: E402
from run_frequency_cann import GAM_FINAL, _cann  # noqa: E402
from run_frequency_gam2_checks import GAM_2_FINAL  # noqa: E402
from run_frequency_gbm import _gbm  # noqa: E402
from run_frequency_nn import _nn  # noqa: E402
from run_frequency_rf import _rf, _transformers  # noqa: E402

TEST_YEAR = 2024
COLORS = {"GLM": "#0b0b0b", "GAM_final": "#2a78d6", "GAM_2": "#1baf7a", "CANN": "#eb6834", "Forêt": "#4a3aa8", "GBM": "#e0a100", "Réseau": "#d6336c"}
YEAR_COLORS = {2021: "#0072B2", 2022: "#56B4E9", 2023: "#009E73", 2024: "#D55E00"}
SMOOTH_REFERENCES = {"s(driv_m_age)": (49.0, "Âge du conducteur principal (ans)"), "s(veh_age)": (6.0, "Âge du véhicule (ans)"), "s(cont_seniority)": (3.0, "Ancienneté du contrat (ans)")}
CATEGORY_TERMS = {"veh_fuel[T.petrol]": "Essence", "veh_use[T.professional]": "Usage\nprofessionnel", "veh_type[T.van]": "Camionnette",
                  "driv_y_add_flg[T.1]": "Second\nconducteur", "flg_missing_ycf": "Années sans\nsinistre\nmanquantes"}
OOF_NAMES = {"GLM": "GLM", "GAM_final": "GAM", "Forêt": "Forêt", "GBM": "GBM", "Réseau": "Réseau"}


def _best(path: str, keys: tuple[str, ...], score: str) -> pd.Series:
    """Ligne de plus faible déviance dans une grille écrite par un autre script."""
    grid = pd.read_csv(path, sep=";", encoding="utf-8")
    best = grid.loc[grid[score].idxmin()]
    print(f"{os.path.basename(path)} : {', '.join(f'{k}={best[k]}' for k in keys)}", flush=True)
    return best


def _models(seed: int, outputs: str) -> dict:
    """Modèles comparés, chacun avec sa chaîne de prétraitement."""
    rf = _best(os.path.join(outputs, "frequence_rf", "grille_rf_oob.csv"), ("mtry", "nodesize"), "dev_oob")
    gbm = _best(os.path.join(outputs, "frequence_gbm", "grille_gbm_cv.csv"), ("interaction_depth", "min_leaf"), "dev_cv")
    nn = _best(os.path.join(outputs, "frequence_nn", "grille_nn_cv.csv"), ("architecture", "l2", "epoques"), "dev_cv")
    cann = _best(os.path.join(outputs, "frequence_cann", "grille_cann_cv.csv"), ("architecture", "epoques"), "dev_cv")
    layers = lambda s: tuple(int(h) for h in str(s).split("-"))  # noqa: E731
    return {
        "GLM": (GAM_FINAL.glm(), _transformers()),
        "GAM_final": (GAM_FINAL.gam(), _transformers()),
        "GAM_2": (GAM_2_FINAL.spec.gam(), GAM_2_FINAL.transformers()),
        "CANN": (_cann(layers(cann["architecture"]), int(cann["epoques"]), seed), _transformers()),
        "Forêt": (_rf(int(rf["mtry"]), int(rf["nodesize"]), 500, seed, oob=False), _transformers()),
        "GBM": (_gbm(int(gbm["interaction_depth"]), int(gbm["min_leaf"]), seed), _transformers()),
        "Réseau": (_nn(layers(nn["architecture"]), float(nn["l2"]), int(nn["epoques"]), seed), _transformers()),
    }


def _apply(transformers: list, fit_part: PolicyDataset, test_part: PolicyDataset) -> tuple[PolicyDataset, PolicyDataset]:
    """Ajuste la chaîne sur fit_part et l'applique aux deux échantillons."""
    for tr in transformers:
        fitted = tr.fit(fit_part)
        fit_part, test_part = fitted.transform_dataset(fit_part), fitted.transform_dataset(test_part)
    return fit_part, test_part


def _plot(table: pd.DataFrame, path: str) -> None:
    """Déviance sur 2024 (hors du temps et hors pli) et Gini sur 2024, par modèle."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = table["modele"].tolist()
    y = np.arange(len(names))
    ax = axes[0]
    ax.barh(y + 0.2, table["deviance_recalee"], height=0.38, color=[COLORS[n] for n in names], label="Ajusté sur 2021-2023, niveau recalé")
    if "deviance_hors_pli_2024" in table:
        ax.barh(y - 0.2, table["deviance_hors_pli_2024"], height=0.38, color="#c9c8c3", label="Hors pli (2024 vu dans les autres plis)")
    values = table[[c for c in ("deviance_recalee", "deviance_hors_pli_2024") if c in table]].to_numpy()
    ax.set_xlim(np.nanmin(values) - 0.0005, np.nanmax(values) + 0.0003)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#52514e"), plt.Rectangle((0, 0), 1, 1, color="#c9c8c3")],
              labels=["Ajusté sur 2021-2023, niveau recalé", "Hors pli (2024 vu dans les autres plis)"], fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlabel("Déviance de Poisson moyenne sur 2024", fontsize=9)
    ax = axes[1]
    ax.barh(y, table["gini"], color=[COLORS[n] for n in names])
    ax.set_xlim(table["gini"].min() - 0.01, table["gini"].max() + 0.005)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlabel("Indice de Gini sur 2024", fontsize=9)
    for a in axes:
        a.grid(color="#e4e3df", lw=0.6, axis="x")
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.invert_yaxis()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_cleveland(table: pd.DataFrame, path: str) -> None:
    """Un point par modèle et par mesure : déviance sur 2024 brute, recalée et hors pli."""
    table = table.sort_values("deviance").reset_index(drop=True)
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.hlines(y, table[["deviance", "deviance_recalee"]].min(axis=1), table[["deviance", "deviance_recalee"]].max(axis=1), color="#c9c8c3", lw=1.2)
    ax.plot(table["deviance"], y, "o", color="#0b0b0b", ms=6.5, label="Ajusté sur 2021-2023")
    ax.plot(table["deviance_recalee"], y, "o", color="#2a78d6", ms=6.5, label="Ajusté sur 2021-2023, niveau recalé")
    if "deviance_hors_pli_2024" in table:
        ax.plot(table["deviance_hors_pli_2024"], y, "D", color="#eb6834", ms=5.5, mfc="white", label="Hors pli (2024 vu dans les autres plis)")
    ax.set_yticks(y, table["modele"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Déviance de Poisson moyenne sur 2024", fontsize=9)
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def gam2_by_year(train: PolicyDataset, outdir: str) -> pd.DataFrame:
    """Ajuste le GAM 2 sur chaque exercice et trace ses effets, exercice par exercice.

    Args:
        train: Polices de train brutes.
        outdir: Dossier de sortie.

    Returns:
        Relativités des modalités par exercice, avec leurs intervalles à 95 %.
    """
    years = train.column_array("admi_risk_year").astype(int)
    fitted = {"2021-2024": GAM_2_FINAL.spec.gam().fit(GAM_2_FINAL.prepare(train))}
    for year in sorted(set(years.tolist())):
        fitted[str(year)] = GAM_2_FINAL.spec.gam().fit(GAM_2_FINAL.prepare(train.subset_by_indices(np.flatnonzero(years == year))))
    rows = []
    for label, gam in fitted.items():
        table = gam.relativity_table(use_quasipoisson=True).set_index("term")
        for term in CATEGORY_TERMS:
            if term in table.index:
                rows.append({"exercice": label, "terme": term, "relativite": table.loc[term, "relativity"], "ic_bas": table.loc[term, "ci_95_low"], "ic_haut": table.loc[term, "ci_95_high"]})
    relativities = pd.DataFrame(rows)
    relativities.to_csv(os.path.join(outdir, "relativites_gam2_par_exercice.csv"), sep=";", index=False, encoding="utf-8")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    plt.subplots_adjust(wspace=0.3)
    for ax, (term, (ref, xlabel)) in zip(axes, SMOOTH_REFERENCES.items()):
        for label, gam in fitted.items():
            eff = gam.smooth_effect(term, reference=ref)
            if label == "2021-2024":
                ax.fill_between(eff.x, eff.relativity_lower, eff.relativity_upper, color="#c9c8c3", alpha=0.5)
                ax.plot(eff.x, eff.relativity, color="#0b0b0b", lw=2.2, label="2021-2024, IC 95 %")
            else:
                ax.plot(eff.x, eff.relativity, color=YEAR_COLORS[int(label)], lw=1.5, label=label)
        ax.axhline(1.0, color="#52514e", lw=0.8)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(f"Relativité (réf. {ref:g} ans)", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, loc="upper center")
    ax = axes[3]
    terms = list(CATEGORY_TERMS)
    for k, label in enumerate(fitted):
        sub = relativities[relativities["exercice"] == label].set_index("terme").reindex(terms)
        color = "#0b0b0b" if label == "2021-2024" else YEAR_COLORS[int(label)]
        ax.errorbar(sub["relativite"], np.arange(len(terms)) + 0.14 * (k - 2), xerr=[sub["relativite"] - sub["ic_bas"], sub["ic_haut"] - sub["relativite"]],
                    fmt="o", color=color, ms=4.5, lw=1.1, capsize=0)
    ax.axvline(1.0, color="#52514e", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(np.arange(len(terms)), [CATEGORY_TERMS[t] for t in terms], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Relativité et intervalle à 95 % (échelle log)", fontsize=9)
    for a in axes:
        a.grid(color="#e4e3df", lw=0.6)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.savefig(os.path.join(outdir, "fig_gam2_par_exercice.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return relativities


def main() -> None:
    """Ajuste chaque modèle sur 2021-2023 et le mesure sur 2024."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_temporelle")
    parser.add_argument("--outputs", default="outputs", help="dossier des sorties des autres scripts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--reuse", action="store_true", help="relit validation_temporelle.csv au lieu de réajuster les sept modèles")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    table_path = os.path.join(args.outdir, "validation_temporelle.csv")
    if args.reuse and os.path.exists(table_path):
        _plot_cleveland(pd.read_csv(table_path, sep=";", encoding="utf-8"), os.path.join(args.outdir, "fig_cleveland_temporel.png"))
        print(gam2_by_year(train, args.outdir).round(3).to_string(index=False))
        print(f"[TERMINÉ] sorties dans {args.outdir}")
        return
    years = train.column_array("admi_risk_year").astype(int)
    fit_raw = train.subset_by_indices(np.flatnonzero(years < TEST_YEAR))
    test_raw = train.subset_by_indices(np.flatnonzero(years == TEST_YEAR))
    y, e = test_raw.column_array("claim_number"), test_raw.column_array("admi_risk_exposure")
    print(f"Apprentissage : {fit_raw.size()} polices (2021-2023) ; test : {test_raw.size()} polices ({TEST_YEAR})", flush=True)

    preds: dict[str, np.ndarray] = {}
    for name, (model, transformers) in _models(args.seed, args.outputs).items():
        start = time.time()
        fit_part, test_part = _apply(transformers, fit_raw, test_raw)
        preds[name] = np.asarray(model.fit(fit_part).predict(test_part), dtype=float)
        print(f"{name:9s} ajusté et appliqué en {time.time() - start:.0f} s", flush=True)

    oof_path = os.path.join(args.outputs, "frequence_lift", "predictions_frequence.csv")
    oof = pd.read_csv(oof_path, sep=";", encoding="utf-8").set_index("id") if os.path.exists(oof_path) else None
    test_ids = [r.policy_id for r in test_raw]
    rows = []
    for name, mu in preds.items():
        ratio = float(y.sum() / mu.sum())
        row = {"modele": name, **lift_summary(y, mu, e), "deviance_recalee": float(np.mean(poisson_deviance_terms(y, mu * ratio)))}
        if name != "GLM":
            row["gini_ordonne_vs_glm"] = ordered_gini(y, preds["GLM"], mu)
        if oof is not None and name in OOF_NAMES:
            row["deviance_hors_pli_2024"] = float(np.mean(poisson_deviance_terms(y, oof.loc[test_ids, f"hors_pli__{OOF_NAMES[name]}"].to_numpy())))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(table_path, sep=";", index=False, encoding="utf-8")
    print(table.round(6).to_string(index=False), flush=True)

    boot = bootstrap_lift(y, preds, e, n_boot=args.n_boot, base="GLM", random_state=args.seed)
    wide = boot.pivot(index="replicate", columns="model", values=["deviance", "gini"])
    gaps = []
    for name in preds:
        if name == "GLM":
            continue
        for measure in ("deviance", "gini"):
            diff = wide[(measure, name)] - wide[(measure, "GLM")]
            gaps.append({"modele": name, "mesure": measure, "ecart_vs_glm": float(table.set_index("modele").loc[name, measure] - table.set_index("modele").loc["GLM", measure]),
                         "ic_bas": float(diff.quantile(0.025)), "ic_haut": float(diff.quantile(0.975))})
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(os.path.join(args.outdir, "ecarts_temporels_vs_glm.csv"), sep=";", index=False, encoding="utf-8")
    print(gaps.round(6).to_string(index=False), flush=True)
    _plot(table, os.path.join(args.outdir, "fig_validation_temporelle.png"))
    _plot_cleveland(table, os.path.join(args.outdir, "fig_cleveland_temporel.png"))
    print(gam2_by_year(train, args.outdir).round(3).to_string(index=False))
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
