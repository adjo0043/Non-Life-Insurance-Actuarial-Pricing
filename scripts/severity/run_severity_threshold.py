"""Vérifie le seuil d'excédent des coûts unitaires indexés par une loi de Pareto généralisée.

Usage :
    python scripts/severity/run_severity_threshold.py -i Data/sample_auto_ulb.csv -o outputs/severite_seuil

Sorties : stabilite_gpd.csv, fig_stabilite_gpd.png, fig_evt_panneau.png et fig_gpd_qqplot.png.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import genpareto  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from actuarial_pricing.analytics.exposure import severity_inflation_index  # noqa: E402
from actuarial_pricing.analytics.extremes import compute_hill_estimator, compute_mean_excess  # noqa: E402
from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402

MIN_EXCESSES = 30
REFERENCE_YEAR = 2024
MARKED = {"P95": 0.95}
SENSITIVITY_THRESHOLD = 4374.34
Z95 = 1.959963984540054
INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"


def indexed_severities(train: PolicyDataset) -> np.ndarray:
    """Coûts unitaires des polices sinistrées, ramenés au niveau de l'exercice de référence."""
    counts = train.column_array("claim_number")
    amounts = train.column_array("claim_amount")
    years = train.column_array("admi_risk_year").astype(int)
    hit = counts >= 1
    n, c, y = counts[hit], amounts[hit], years[hit]
    level = {int(t): c[y == t].sum() / n[y == t].sum() for t in np.unique(y)}
    factor = np.array([level[REFERENCE_YEAR] / level[int(t)] for t in y])
    return c / n * factor


def fit_above(severities: np.ndarray, u: float) -> dict:
    """Ajuste la loi de Pareto généralisée sur les excédents au-delà de u."""
    excess = severities[severities > u] - u
    k = excess.size
    xi, _, sigma = genpareto.fit(excess, floc=0.0)
    var_xi = (1.0 + xi) ** 2 / k
    var_sigma = 2.0 * sigma**2 * (1.0 + xi) / k
    cov = -sigma * (1.0 + xi) / k
    modified = sigma - xi * u
    se_modified = np.sqrt(max(var_sigma + u**2 * var_xi - 2.0 * u * cov, 0.0))
    return {"seuil": u, "k": k, "xi": xi, "xi_bas": xi - Z95 * np.sqrt(var_xi), "xi_haut": xi + Z95 * np.sqrt(var_xi),
            "sigma": sigma, "sigma_modifiee": modified, "sigma_mod_bas": modified - Z95 * se_modified, "sigma_mod_haut": modified + Z95 * se_modified}


def _style(ax: plt.Axes) -> None:
    """Grille discrète et axes sobres."""
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def _mark_thresholds(ax: plt.Axes, p95: float) -> None:
    """Trace le seuil retenu et le seuil de sensibilité sur un panneau."""
    ax.axvline(p95, color=ORANGE, lw=1.2, label=f"P95 = {p95:,.0f} €".replace(",", " "))
    ax.axvline(SENSITIVITY_THRESHOLD, color=MUTED, lw=1.0, ls=":", label=f"{SENSITIVITY_THRESHOLD:,.0f} € (sensibilité)".replace(",", " "))
    ax.set_xscale("log")
    ax.set_xlabel("Seuil u, coûts indexés au niveau de 2024 (€, échelle log)", fontsize=9)
    _style(ax)


def plot_evt_panel(train: PolicyDataset, table: pd.DataFrame, p95: float, path: str) -> None:
    """Trace l'excès moyen, l'estimateur de Hill et les deux graphiques de stabilité sur le même axe des seuils.

    Args:
        train: Polices de train.
        table: Ajustements de la loi de Pareto généralisée par seuil.
        p95: Seuil retenu.
        path: Fichier de sortie.
    """
    index = dict(severity_inflation_index(train, base_year=REFERENCE_YEAR))
    grid = table["seuil"].to_numpy()
    excess = compute_mean_excess(train, [float(u) for u in grid], min_exceedances=MIN_EXCESSES, inflation_index=index)
    n_above = int(np.sum(indexed_severities(train) > grid.min()))
    hill = compute_hill_estimator(train, min_k=MIN_EXCESSES, max_k=n_above, inflation_index=index)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    plt.subplots_adjust(hspace=0.32, wspace=0.24)
    ax = axes[0, 0]
    ax.fill_between(excess["thresholds"], excess["ci_lower"], excess["ci_upper"], color=BLUE, alpha=0.18, label="IC 95 %")
    ax.plot(excess["thresholds"], excess["mean_excess"], color=BLUE, lw=2, marker="o", ms=2.5, label="Excès moyen empirique")
    ax.set_ylabel("Excès moyen au-delà de u (€)", fontsize=9)
    ax.set_title("(a) Fonction d'excès moyen", fontsize=10, loc="left")
    ax = axes[0, 1]
    ax.plot(hill["thresholds"], hill["hill_estimates"], color=BLUE, lw=1.6, label=f"Hill, k de {MIN_EXCESSES} à {n_above}")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set_ylabel("Indice de queue xi (Hill)", fontsize=9)
    ax.set_title("(b) Estimateur de Hill", fontsize=10, loc="left")
    for ax, col, lo, hi, label, title in ((axes[1, 0], "xi", "xi_bas", "xi_haut", "Indice de queue xi (maximum de vraisemblance)", "(c) Stabilité de xi"),
                                          (axes[1, 1], "sigma_modifiee", "sigma_mod_bas", "sigma_mod_haut", "Échelle modifiée sigma - xi * u (€)", "(d) Stabilité de l'échelle modifiée")):
        ax.fill_between(table["seuil"], table[lo], table[hi], color=BLUE, alpha=0.18, label="IC 95 % asymptotique")
        ax.plot(table["seuil"], table[col], color=BLUE, lw=2, marker="o", ms=2.5, label="Maximum de vraisemblance")
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
    axes[1, 0].axhline(0.5, color=MUTED, lw=0.8, ls="--")
    for ax in axes.ravel():
        _mark_thresholds(ax, p95)
        ax.set_xlim(grid.min() * 0.95, grid.max() * 1.05)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right" if ax is axes[0, 1] else "upper left")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gpd_qq(severities: np.ndarray, u: float, path: str) -> None:
    """Compare les quantiles des excédents au-delà de u à ceux de la loi de Pareto généralisée ajustée.

    Args:
        severities: Coûts unitaires indexés.
        u: Seuil.
        path: Fichier de sortie.
    """
    excess = np.sort(severities[severities > u] - u)
    k = excess.size
    xi, _, sigma = genpareto.fit(excess, floc=0.0)
    theory = genpareto.ppf((np.arange(1, k + 1) - 0.5) / k, xi, scale=sigma)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(theory, excess, "o", color=BLUE, ms=3.5, alpha=0.8, label=f"{k} excédents au-delà de {u:,.0f} €".replace(",", " "))
    lims = [min(theory.min(), excess.min()), max(theory.max(), excess.max())]
    ax.plot(lims, lims, color=ORANGE, lw=1.2, label="Accord parfait")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Quantiles de la loi ajustée (xi = {xi:.2f} ; sigma = " + f"{sigma:,.0f} €)".replace(",", " "), fontsize=9)
    ax.set_ylabel("Excédents observés (€)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"QQ-plot à u = {u:.2f} : xi = {xi:.3f}, sigma = {sigma:.1f}, plus grand excédent observé {excess[-1]:.0f} € contre {theory[-1]:.0f} € sous la loi ajustée")


def main() -> None:
    """Ajuste la loi sur une grille de seuils et trace les graphiques de diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/severite_seuil")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    sev = np.sort(indexed_severities(train))
    top = sev[-MIN_EXCESSES - 1]
    grid = np.unique(np.concatenate([np.quantile(sev, np.linspace(0.60, 0.99, 60)), [SENSITIVITY_THRESHOLD], [np.quantile(sev, q) for q in MARKED.values()]]))
    table = pd.DataFrame([fit_above(sev, u) for u in grid if u < top])
    table.to_csv(os.path.join(args.outdir, "stabilite_gpd.csv"), sep=";", index=False, encoding="utf-8")
    p95 = float(np.quantile(sev, MARKED["P95"]))
    for u in (SENSITIVITY_THRESHOLD, p95):
        r = table.iloc[(table["seuil"] - u).abs().argmin()]
        print(f"u = {r.seuil:9.2f}  k = {int(r.k):4d}  xi = {r.xi:.3f} [{r.xi_bas:.3f} ; {r.xi_haut:.3f}]  sigma - xi * u = {r.sigma_modifiee:9.1f} [{r.sigma_mod_bas:9.1f} ; {r.sigma_mod_haut:9.1f}]")
    above = table[table["seuil"] >= p95]
    print(f"Au-delà de P95 : xi entre {above['xi'].min():.3f} et {above['xi'].max():.3f} ; part des seuils dont l'intervalle contient xi(P95) : "
          f"{np.mean((above['xi_bas'] <= above['xi'].iloc[0]) & (above['xi_haut'] >= above['xi'].iloc[0])):.0%}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (col, lo, hi, label) in zip(axes, (("xi", "xi_bas", "xi_haut", "Indice de queue xi estimé"),
                                                 ("sigma_modifiee", "sigma_mod_bas", "sigma_mod_haut", "Échelle modifiée sigma - xi * u (€)"))):
        ax.fill_between(table["seuil"], table[lo], table[hi], color=BLUE, alpha=0.18, label="IC 95 % asymptotique")
        ax.plot(table["seuil"], table[col], color=BLUE, lw=2, marker="o", ms=2.5, label="Maximum de vraisemblance")
        ax.axvline(p95, color=ORANGE, lw=1.2, label=f"P95 = {p95:,.0f} €".replace(",", " "))
        ax.axvline(SENSITIVITY_THRESHOLD, color=MUTED, lw=1.0, ls=":", label=f"{SENSITIVITY_THRESHOLD:,.0f} € (sensibilité)".replace(",", " "))
        ax.set_xscale("log")
        ax.set_xlabel("Seuil u, coûts indexés au niveau de 2024 (€, échelle log)", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        _style(ax)
    axes[0].axhline(0.5, color=MUTED, lw=0.8, ls="--")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(os.path.join(args.outdir, "fig_stabilite_gpd.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_evt_panel(train, table, p95, os.path.join(args.outdir, "fig_evt_panneau.png"))
    plot_gpd_qq(sev, p95, os.path.join(args.outdir, "fig_gpd_qqplot.png"))
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
