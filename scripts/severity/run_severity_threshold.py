"""Vérifie le seuil d'excédent des coûts unitaires indexés par une loi de Pareto généralisée (EVT).

Centralise l'ensemble des diagnostics de valeurs extrêmes TPL_MD :
- Fonction d'excès moyen empirique (IC gaussien masqué lorsque l'indice de Hill >= 0,5) ;
- Estimateur de Hill ;
- Stabilité des paramètres GPD (indice de queue xi et échelle modifiée sigma - xi * u) ;
- QQ-plot GPD au seuil retenu.

Usage :
    python scripts/severity/run_severity_threshold.py -i Data/sample_auto_ulb.csv -o outputs/severite_seuil

Sorties : stabilite_gpd.csv, fig_evt_panneau.png et fig_gpd_qqplot.png.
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

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from actuarial_pricing.analytics.exposure import severity_inflation_index  # noqa: E402
from actuarial_pricing.analytics.extremes import compute_hill_estimator, compute_mean_excess  # noqa: E402
from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402

MIN_EXCESSES: int = 30
REFERENCE_YEAR: int = 2024
INFLATION_CAP_QUANTILE: float = 0.95
Z95: float = 1.959963984540054
INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"


def indexed_severities(train: PolicyDataset, inflation_index: dict[int, float]) -> np.ndarray:
    """Coûts unitaires des polices sinistrées, ramenés au niveau de l'exercice de référence."""
    counts = train.column_array("claim_number")
    amounts = train.column_array("claim_amount")
    years = train.column_array("admi_risk_year").astype(int)
    hit = counts >= 1
    n, c, y = counts[hit], amounts[hit], years[hit]
    factor = np.array([inflation_index[int(t)] for t in y], dtype=np.float64)
    return (c / n) * factor


def fit_above(severities: np.ndarray, u: float) -> dict[str, float | int]:
    """Ajuste la loi de Pareto généralisée sur les excédents au-delà de u."""
    excess = severities[severities > u] - u
    k = int(excess.size)
    xi, _, sigma = genpareto.fit(excess, floc=0.0)
    var_xi = (1.0 + xi) ** 2 / k
    var_sigma = 2.0 * sigma**2 * (1.0 + xi) / k
    cov = -sigma * (1.0 + xi) / k
    modified = sigma - xi * u
    se_modified = float(np.sqrt(max(var_sigma + u**2 * var_xi - 2.0 * u * cov, 0.0)))
    return {
        "seuil": float(u),
        "k": k,
        "xi": float(xi),
        "xi_bas": float(xi - Z95 * np.sqrt(var_xi)),
        "xi_haut": float(xi + Z95 * np.sqrt(var_xi)),
        "sigma": float(sigma),
        "sigma_modifiee": float(modified),
        "sigma_mod_bas": float(modified - Z95 * se_modified),
        "sigma_mod_haut": float(modified + Z95 * se_modified),
    }


def _style(ax: plt.Axes) -> None:
    """Grille discrète et axes sobres."""
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def _mark_thresholds(
    ax: plt.Axes,
    primary_u: float,
    primary_label: str,
    sensitivity_u: float | None,
) -> None:
    """Trace le seuil retenu et l'éventuel seuil de sensibilité sur un panneau."""
    ax.axvline(primary_u, color=ORANGE, lw=1.2, label=f"{primary_label} = {primary_u:,.0f} €".replace(",", " "))
    if sensitivity_u is not None:
        ax.axvline(
            sensitivity_u, color=MUTED, lw=1.0, ls=":",
            label=f"{sensitivity_u:,.0f} € (sensibilité)".replace(",", " "),
        )
    ax.set_xscale("log")
    ax.set_xlabel(f"Seuil u, coûts indexés au niveau de {REFERENCE_YEAR} (€, échelle log)", fontsize=9)
    _style(ax)


def plot_evt_panel(
    train: PolicyDataset,
    table: pd.DataFrame,
    inflation_index: dict[int, float],
    primary_u: float,
    primary_label: str,
    sensitivity_u: float | None,
    path: str,
) -> None:
    """Trace l'excès moyen, l'estimateur de Hill et la stabilité GPD sur le même axe des seuils."""
    grid = table["seuil"].to_numpy()
    excess = compute_mean_excess(train, [float(u) for u in grid], min_exceedances=MIN_EXCESSES, inflation_index=inflation_index)
    n_above = int(np.sum(indexed_severities(train, inflation_index) > grid.min()))
    hill = compute_hill_estimator(train, min_k=MIN_EXCESSES, max_k=n_above, inflation_index=inflation_index)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
    plt.subplots_adjust(hspace=0.34, wspace=0.24)

    ax = axes[0, 0]
    reliable = excess["ci_reliable"]
    ax.fill_between(
        excess["thresholds"], excess["ci_lower"], excess["ci_upper"],
        where=reliable, color=BLUE, alpha=0.18, label="IC 95 % (Hill < 0,5)",
    )
    ax.plot(excess["thresholds"], excess["mean_excess"], color=BLUE, lw=2, marker="o", ms=2.5, label="Excès moyen empirique")
    ax.set_ylabel("Excès moyen au-delà de u (€)", fontsize=9)
    ax.set_title("(a) Fonction d'excès moyen", fontsize=10, loc="left")

    ax = axes[0, 1]
    ax.plot(hill["thresholds"], hill["hill_estimates"], color=BLUE, lw=1.6, label=f"Hill, k de {MIN_EXCESSES} à {n_above}")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--", label="Seuil variance infinie (xi = 0,5)")
    ax.set_ylabel("Indice de queue xi (Hill)", fontsize=9)
    ax.set_title("(b) Estimateur de Hill", fontsize=10, loc="left")

    for ax, col, lo, hi, label, title in (
        (axes[1, 0], "xi", "xi_bas", "xi_haut", "Indice de queue xi (maximum de vraisemblance)", "(c) Stabilité de xi (GPD)"),
        (axes[1, 1], "sigma_modifiee", "sigma_mod_bas", "sigma_mod_haut", "Échelle modifiée sigma - xi * u (€)", "(d) Stabilité de l'échelle modifiée (GPD)"),
    ):
        ax.fill_between(table["seuil"], table[lo], table[hi], color=BLUE, alpha=0.18, label="IC 95 % asymptotique")
        ax.plot(table["seuil"], table[col], color=BLUE, lw=2, marker="o", ms=2.5, label="Maximum de vraisemblance")
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")

    axes[1, 0].axhline(0.5, color=MUTED, lw=0.8, ls="--")
    for ax in axes.ravel():
        _mark_thresholds(ax, primary_u, primary_label, sensitivity_u)
        ax.set_xlim(grid.min() * 0.95, grid.max() * 1.05)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right" if ax is axes[0, 1] else "upper left")

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gpd_qq(severities: np.ndarray, u: float, path: str) -> None:
    """Compare les quantiles des excédents au-delà de u à ceux de la loi de Pareto généralisée ajustée."""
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
    print(
        f"QQ-plot à u = {u:.2f} : xi = {xi:.3f}, sigma = {sigma:.1f}, "
        f"plus grand excédent observé {excess[-1]:.0f} € contre {theory[-1]:.0f} € sous la loi ajustée"
    )


def main() -> None:
    """Ajuste la GPD sur une grille de seuils et génère stabilite_gpd.csv, fig_evt_panneau.png et fig_gpd_qqplot.png."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="Chemin vers le CSV")
    parser.add_argument("--outdir", "-o", default="outputs/severite_seuil", help="Dossier de sortie")
    parser.add_argument(
        "--threshold-quantile",
        type=float,
        default=0.95,
        help="Quantile retenu comme seuil principal d'excédent (défaut : 0.95).",
    )
    parser.add_argument(
        "--sensitivity-threshold",
        type=float,
        default=None,
        help="Seuil alternatif optionnel en € (indexé 2024) pour test de sensibilité.",
    )
    args = parser.parse_args()

    if not (0.5 < args.threshold_quantile < 1.0):
        raise ValueError(f"--threshold-quantile doit être dans (0.5, 1), reçu {args.threshold_quantile!r}.")
    if args.sensitivity_threshold is not None and args.sensitivity_threshold <= 0.0:
        raise ValueError(f"--sensitivity-threshold doit être > 0, reçu {args.sensitivity_threshold!r}.")

    input_path = Path(args.input)
    if not input_path.exists() and not input_path.is_absolute():
        candidate = _PROJECT_ROOT / input_path
        if candidate.exists():
            input_path = candidate

    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(str(input_path)).split_by_purpose()
    inflation_index = dict(
        severity_inflation_index(train, base_year=REFERENCE_YEAR, cap_quantile=INFLATION_CAP_QUANTILE)
    )
    sev = np.sort(indexed_severities(train, inflation_index))
    if sev.size <= MIN_EXCESSES + 1:
        raise ValueError(f"Nombre insuffisant de sinistres ({sev.size}) pour un seuil à {MIN_EXCESSES} excédents.")
    top = float(sev[-MIN_EXCESSES - 1])

    primary_u = float(np.quantile(sev, args.threshold_quantile))
    primary_label = f"P{int(round(args.threshold_quantile * 100))}"
    extra_pts = [primary_u] + ([float(args.sensitivity_threshold)] if args.sensitivity_threshold is not None else [])
    grid = np.unique(np.concatenate([np.quantile(sev, np.linspace(0.60, 0.99, 60)), extra_pts]))

    table = pd.DataFrame([fit_above(sev, float(u)) for u in grid if float(u) < top])
    if table.empty:
        raise ValueError("Aucun seuil de la grille ne laisse assez d'excédents pour ajuster la GPD.")
    table.to_csv(os.path.join(args.outdir, "stabilite_gpd.csv"), sep=";", index=False, encoding="utf-8")

    for u in extra_pts:
        r = table.iloc[(table["seuil"] - u).abs().argmin()]
        print(
            f"u = {r.seuil:9.2f}  k = {int(r.k):4d}  xi = {r.xi:.3f} [{r.xi_bas:.3f} ; {r.xi_haut:.3f}]  "
            f"sigma - xi * u = {r.sigma_modifiee:9.1f} [{r.sigma_mod_bas:9.1f} ; {r.sigma_mod_haut:9.1f}]"
        )

    above = table[table["seuil"] >= primary_u]
    if not above.empty:
        in_ci = np.mean((above["xi_bas"] <= above["xi"].iloc[0]) & (above["xi_haut"] >= above["xi"].iloc[0]))
        print(
            f"Au-delà de {primary_label} : xi entre {above['xi'].min():.3f} et {above['xi'].max():.3f} ; "
            f"part des seuils dont l'IC contient xi({primary_label}) : {in_ci:.0%}"
        )

    plot_evt_panel(
        train,
        table,
        inflation_index,
        primary_u,
        primary_label,
        args.sensitivity_threshold,
        os.path.join(args.outdir, "fig_evt_panneau.png"),
    )
    plot_gpd_qq(sev, primary_u, os.path.join(args.outdir, "fig_gpd_qqplot.png"))
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()