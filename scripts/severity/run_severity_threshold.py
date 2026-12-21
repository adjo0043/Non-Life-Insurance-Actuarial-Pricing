"""Analyse les seuils d'excédent et la queue des coûts unitaires par péril (MD en GPD, BI en diagnostic de plafond).

Centralise les diagnostics de queue des coûts unitaires :
- Péril matériel (MD) : fonction d'excès moyen empirique, estimateur de Hill, stabilité GPD
  (paramètre de forme ξ et échelle modifiée σ - ξ·u) et QQ-plot GPD au seuil retenu.
- Péril corporel (BI) : diagnostic descriptif de queue et d'accumulation au plafond montrant
  pourquoi l'effectif d'excédents et l'écrêtement amont excluent un ajustement GPD séparé.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import gamma as gamma_dist, genpareto, lognorm as lognorm_dist  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from actuarial_pricing.analytics.exposure import severity_inflation_index  # noqa: E402
from actuarial_pricing.analytics.extremes import compute_hill_estimator, compute_mean_excess  # noqa: E402
from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402

PERILS: tuple[str, ...] = ("md", "bi")
MIN_EXCESSES: int = 30
REFERENCE_YEAR: int = 2024
INFLATION_CAP_QUANTILE: float = 0.95
Z95: float = 1.959963984540054
INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"

def indexed_severities(train: PolicyDataset, inflation_index: dict[int, float]) -> np.ndarray:
    """Calcule les coûts unitaires des polices sinistrées indexés à l'exercice de référence.

    Args:
        train: Jeu de données d'entraînement du péril.
        inflation_index: Facteur d'indexation associé à chaque exercice de risque.

    Returns:
        Vecteur des coûts unitaires indexés pour les polices avec au moins un sinistre.
    """
    counts = train.column_array("claim_number")
    amounts = train.column_array("claim_amount")
    years = train.column_array("admi_risk_year").astype(int)
    hit = counts >= 1
    n, c, y = counts[hit], amounts[hit], years[hit]
    factor = np.array([inflation_index[int(t)] for t in y], dtype=np.float64)
    return (c / n) * factor

def raw_severities(train: PolicyDataset) -> np.ndarray:
    """Calcule les coûts unitaires nominaux (non indexés) des polices sinistrées.

    Args:
        train: Jeu de données d'entraînement du péril.

    Returns:
        Vecteur des coûts unitaires nominaux pour les polices avec au moins un sinistre.
    """
    counts = train.column_array("claim_number")
    amounts = train.column_array("claim_amount")
    hit = counts >= 1
    return amounts[hit] / counts[hit]

def fit_above(severities: np.ndarray, u: float) -> dict[str, float | int]:
    """Ajuste une loi de Pareto généralisée (GPD) sur les excédents au-delà d'un seuil.

    Args:
        severities: Vecteur des coûts unitaires.
        u: Seuil d'excédent retenu.

    Returns:
        Dictionnaire contenant le seuil, le nombre d'excédents et les estimations de forme et
        d'échelle (brute et modifiée) avec leurs intervalles de confiance à 95 %.
    """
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
    """Applique une grille discrète et des axes épurés à une figure."""
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(which="both", colors=MUTED, labelsize=8)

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
            sensitivity_u,
            color=MUTED,
            lw=1.0,
            ls=":",
            label=f"{sensitivity_u:,.0f} € (sensibilité)".replace(",", " "),
        )
    ax.set_xscale("log")
    ax.set_xlabel(f"Seuil u, coûts indexés au niveau de {REFERENCE_YEAR} (€, échelle log)", fontsize=9)
    _style(ax)

def _french_axes(fig: plt.Figure) -> None:
    """Écrit les graduations linéaires avec une virgule décimale et une espace des milliers."""
    linear = FuncFormatter(lambda v, _pos: f"{v:,.10g}".replace(",", " ").replace(".", ","))
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear":
                axis.set_major_formatter(linear)

def plot_evt_panel(
    train: PolicyDataset,
    table: pd.DataFrame,
    inflation_index: dict[int, float],
    primary_u: float,
    primary_label: str,
    sensitivity_u: float | None,
    path: str,
) -> None:
    """Trace l'excès moyen, l'estimateur de Hill et la stabilité GPD sur le même axe des seuils.

    Args:
        train: Jeu de données d'entraînement du péril.
        table: Tableau des estimations GPD sur la grille de seuils.
        inflation_index: Facteur d'indexation par exercice de risque.
        primary_u: Seuil principal retenu.
        primary_label: Libellé du seuil principal (tel que `P95`).
        sensitivity_u: Seuil alternatif optionnel pour analyse de sensibilité.
        path: Chemin du fichier image de sortie.
    """
    grid = table["seuil"].to_numpy()
    excess = compute_mean_excess(train, [float(u) for u in grid], min_exceedances=MIN_EXCESSES, inflation_index=inflation_index)
    n_above = int(np.sum(indexed_severities(train, inflation_index) > grid.min()))
    hill = compute_hill_estimator(train, min_k=MIN_EXCESSES, max_k=n_above, inflation_index=inflation_index)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
    plt.subplots_adjust(hspace=0.34, wspace=0.24)

    ax = axes[0, 0]
    reliable = excess["ci_reliable"]
    ax.fill_between(
        excess["thresholds"],
        excess["ci_lower"],
        excess["ci_upper"],
        where=reliable,
        color=BLUE,
        alpha=0.18,
        label="IC 95 % (Hill < 0,5)",
    )
    ax.plot(excess["thresholds"], excess["mean_excess"], color=BLUE, lw=2, marker="o", ms=2.5, label="Excès moyen empirique")
    ax.set_ylabel("Excès moyen au-delà de u (€)", fontsize=9)
    ax.set_title("(a) Fonction d'excès moyen", fontsize=10, loc="left")

    ax = axes[0, 1]
    ax.plot(hill["thresholds"], hill["hill_estimates"], color=BLUE, lw=1.6, label=f"Hill, k de {MIN_EXCESSES} à {n_above}")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--", label="Seuil de variance infinie (ξ = 0,5)")
    ax.set_ylabel("Indice de queue ξ (Hill)", fontsize=9)
    ax.set_title("(b) Estimateur de Hill", fontsize=10, loc="left")

    for ax, col, lo, hi, label, title in (
        (axes[1, 0], "xi", "xi_bas", "xi_haut", "Indice de queue ξ", "(c) Stabilité de ξ (GPD)"),
        (axes[1, 1], "sigma_modifiee", "sigma_mod_bas", "sigma_mod_haut", "Échelle modifiée σ − ξu (€)", "(d) Stabilité de l'échelle modifiée (GPD)"),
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
    _french_axes(fig)

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_gpd_qq(severities: np.ndarray, u: float, path: str) -> None:
    """Compare les quantiles empiriques des excédents à ceux de la loi GPD ajustée.

    Args:
        severities: Vecteur des coûts unitaires indexés.
        u: Seuil d'excédent utilisé pour l'ajustement GPD.
        path: Chemin du fichier image de sortie.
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
    ax.set_xlabel(f"Quantiles de la loi ajustée (ξ = {xi:.2f}".replace(".", ",") + f" ; σ = {sigma:,.0f} €)".replace(",", " "), fontsize=9)
    ax.set_ylabel("Excédents observés (€)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(
        f"[MD] QQ-plot à u = {u:.2f} : xi = {xi:.3f}, sigma = {sigma:.1f}, "
        f"plus grand excédent observé {excess[-1]:.0f} € contre {theory[-1]:.0f} € sous la loi ajustée"
    )

def _right_censored_bi_means(values: np.ndarray, cap: float) -> tuple[float, float]:
    """Estime la moyenne non censurée par maximum de vraisemblance Gamma et Log-Normale au plafond `cap`."""
    y = np.asarray(values, dtype=np.float64)
    cens = np.abs(y - cap) <= 1e-6
    y_unc = y[~cens]
    n_cen = int(np.sum(cens))
    obs_mean = float(np.mean(y))
    if n_cen == 0 or y_unc.size < 2:
        return obs_mean, obs_mean

    def _gamma_nll(params: np.ndarray) -> float:
        k = math.exp(float(np.clip(params[0], -5.0, 5.0)))
        mu = math.exp(float(np.clip(params[1], -5.0, 20.0)))
        scale = mu / k
        ll_unc = float(np.sum(gamma_dist.logpdf(y_unc, a=k, scale=scale)))
        ll_cen = float(n_cen * gamma_dist.logsf(cap, a=k, scale=scale))
        val = -(ll_unc + ll_cen)
        return val if math.isfinite(val) else 1e18

    res_g = minimize(
        _gamma_nll,
        x0=np.array([0.0, math.log(max(obs_mean, 1.0))], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0), (math.log(max(obs_mean * 0.1, 1.0)), math.log(max(obs_mean * 50.0, 10.0)))],
    )
    mean_gamma = math.exp(float(res_g.x[1])) if res_g.success and math.isfinite(float(res_g.x[1])) else float("nan")

    log_y = np.log(np.maximum(y, 1e-6))
    mu0 = float(np.mean(log_y))
    sig0 = max(float(np.std(log_y, ddof=1)), 0.1)

    def _ln_nll(params: np.ndarray) -> float:
        mu_l = float(params[0])
        sig_l = math.exp(float(np.clip(params[1], -5.0, 3.0)))
        ll_unc = float(np.sum(lognorm_dist.logpdf(y_unc, s=sig_l, scale=math.exp(mu_l))))
        ll_cen = float(n_cen * lognorm_dist.logsf(cap, s=sig_l, scale=math.exp(mu_l)))
        val = -(ll_unc + ll_cen)
        return val if math.isfinite(val) else 1e18

    res_ln = minimize(
        _ln_nll,
        x0=np.array([mu0, math.log(sig0)], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(mu0 - 5.0, mu0 + 5.0), (-4.0, 2.0)],
    )
    if res_ln.success and bool(np.all(np.isfinite(res_ln.x))):
        mu_l_hat = float(res_ln.x[0])
        sig_l_hat = math.exp(float(res_ln.x[1]))
        mean_ln = math.exp(mu_l_hat + 0.5 * sig_l_hat * sig_l_hat)
    else:
        mean_ln = float("nan")
    return mean_gamma, mean_ln

def run_bi_tail_diagnostic(train_bi: PolicyDataset, outdir: Path, threshold_quantile: float) -> pd.DataFrame:
    """Produit le diagnostic descriptif de queue et d'écrêtement pour le péril corporel BI.

    Args:
        train_bi: Jeu de données d'entraînement du péril corporel BI.
        outdir: Dossier de sortie du tableau et de la figure.
        threshold_quantile: Quantile de référence pour compter les excédents en queue.

    Returns:
        Tableau récapitulatif des indicateurs de queue et d'écrêtement du péril BI.
    """
    nom = np.sort(raw_severities(train_bi))
    n = int(nom.size)
    max_val = float(nom.max())
    n_at_max = int(np.sum(np.abs(nom - max_val) <= 1e-6))
    n_micro = int(np.sum(nom < 10.0))
    q_u = float(np.quantile(nom, threshold_quantile))
    n_above_q = int(np.sum(nom > q_u))
    obs_mean = float(np.mean(nom))
    mean_unc_gamma, mean_unc_ln = _right_censored_bi_means(nom, max_val)
    loading_gamma_pct = (
        round(100.0 * (mean_unc_gamma / max(obs_mean, 1e-12) - 1.0), 2)
        if math.isfinite(mean_unc_gamma)
        else float("nan")
    )

    diag_df = pd.DataFrame(
        [
            {
                "peril": "bi",
                "n_sinistres": n,
                "n_micro_lt_10eur": n_micro,
                "mediane_eur": float(np.median(nom)),
                "moyenne_eur": obs_mean,
                "moyenne_non_censuree_gamma_eur": mean_unc_gamma,
                "moyenne_non_censuree_lognormal_eur": mean_unc_ln,
                "chargement_plafond_gamma_pct": loading_gamma_pct,
                "p90_eur": float(np.quantile(nom, 0.90)),
                "p95_eur": float(np.quantile(nom, 0.95)),
                "max_cut_eur": max_val,
                "n_au_plafond_max": n_at_max,
                "part_charge_au_plafond_pct": round(100.0 * float(nom[np.abs(nom - max_val) <= 1e-6].sum() / nom.sum()), 2),
                "n_excedents_au_dela_p95": n_above_q,
                "gpd_recommandee": False,
                "motif": f"Effectif d'excédents insuffisant ({n_above_q} < {MIN_EXCESSES}) et écrêtement amont (_cut_) à {max_val:,.0f} €",
            }
        ]
    )
    diag_df.to_csv(outdir / "diagnostic_queue_bi.csv", sep=";", index=False, encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    probs = np.arange(1, n + 1) / float(n + 1)
    ax1.plot(nom, 1.0 - probs, "o-", color=BLUE, ms=3.0, lw=1.2, label=f"Survie empirique BI (n = {n})")
    ax1.axvline(max_val, color=ORANGE, lw=1.2, ls="--", label=f"Plafond _cut_ = {max_val:,.0f} € ({n_at_max} sinistres)".replace(",", " "))
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Coût unitaire BI nominal (€, échelle log)", fontsize=9)
    ax1.set_ylabel("1 - F(x) (échelle log)", fontsize=9)
    ax1.set_title("(a) Fonction de survie empirique et plafond _cut_", fontsize=10, loc="left")
    ax1.legend(fontsize=8, frameon=False)
    _style(ax1)

    qs = np.linspace(0.50, 0.95, 25)
    us = np.unique(np.quantile(nom, qs))
    me = [float(np.mean(nom[nom > u] - u)) for u in us if np.sum(nom > u) >= 5]
    us_ok = [float(u) for u in us if np.sum(nom > u) >= 5]
    ax2.plot(us_ok, me, "o-", color=BLUE, ms=3.5, lw=1.5, label="Excès moyen empirique (décroissant vers le plafond)")
    ax2.axvline(q_u, color=ORANGE, lw=1.1, ls=":", label=f"P{int(round(threshold_quantile * 100))} = {q_u:,.0f} € ({n_above_q} excès)".replace(",", " "))
    ax2.set_xlabel("Seuil nominal u (€)", fontsize=9)
    ax2.set_ylabel("Excès moyen E[S - u | S > u] (€)", fontsize=9)
    ax2.set_title("(b) Excès moyen BI borné par l'écrêtement amont", fontsize=10, loc="left")
    ax2.legend(fontsize=8, frameon=False)
    _style(ax2)

    fig.suptitle("TPL_BI — Diagnostic de queue et d'écrêtement (pas de couche GPD séparée)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "fig_bi_censoring_tail.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(
        f"[BI] Diagnostic enregistré : n={n} sinistres, {n_at_max} au plafond {max_val:,.0f} €, "
        f"{n_above_q} excédents > P{int(round(threshold_quantile * 100))} (< {MIN_EXCESSES} -> pas de couche GPD)."
    )
    return diag_df

def run_md_evt(train_md: PolicyDataset, outdir: Path, threshold_quantile: float, sensitivity_threshold: float | None) -> pd.DataFrame:
    """Exécute le diagnostic EVT complet et ajuste la GPD sur une grille de seuils pour le péril MD.

    Args:
        train_md: Jeu de données d'entraînement du péril matériel MD.
        outdir: Dossier de sortie des tableaux et figures.
        threshold_quantile: Quantile définissant le seuil principal d'excédent.
        sensitivity_threshold: Seuil alternatif optionnel en euros indexés.

    Returns:
        Tableau des estimations GPD et intervalles de confiance sur la grille de seuils.

    Raises:
        ValueError: Si le nombre de sinistres ou d'excédents est insuffisant pour ajuster la GPD.
    """
    inflation_index = dict(
        severity_inflation_index(train_md, base_year=REFERENCE_YEAR, cap_quantile=INFLATION_CAP_QUANTILE)
    )
    sev = np.sort(indexed_severities(train_md, inflation_index))
    if sev.size <= MIN_EXCESSES + 1:
        raise ValueError(f"Nombre insuffisant de sinistres ({sev.size}) pour un seuil à {MIN_EXCESSES} excédents.")
    top = float(sev[-MIN_EXCESSES - 1])

    primary_u = float(np.quantile(sev, threshold_quantile))
    primary_label = f"P{int(round(threshold_quantile * 100))}"
    extra_pts = [primary_u] + ([float(sensitivity_threshold)] if sensitivity_threshold is not None else [])
    grid = np.unique(np.concatenate([np.quantile(sev, np.linspace(0.60, 0.99, 60)), extra_pts]))

    table = pd.DataFrame([fit_above(sev, float(u)) for u in grid if float(u) < top])
    if table.empty:
        raise ValueError("Aucun seuil de la grille ne laisse assez d'excédents pour ajuster la GPD.")

    csv_md = outdir / "stabilite_gpd_md.csv"
    table.to_csv(csv_md, sep=";", index=False, encoding="utf-8")
    shutil.copyfile(csv_md, outdir / "stabilite_gpd.csv")

    for u in extra_pts:
        r = table.iloc[(table["seuil"] - u).abs().argmin()]
        print(
            f"[MD] u = {r.seuil:9.2f}  k = {int(r.k):4d}  xi = {r.xi:.3f} [{r.xi_bas:.3f} ; {r.xi_haut:.3f}]  "
            f"sigma - xi * u = {r.sigma_modifiee:9.1f} [{r.sigma_mod_bas:9.1f} ; {r.sigma_mod_haut:9.1f}]"
        )

    panel_md = outdir / "fig_evt_panneau_md.png"
    qq_md = outdir / "fig_gpd_qqplot_md.png"
    plot_evt_panel(train_md, table, inflation_index, primary_u, primary_label, sensitivity_threshold, str(panel_md))
    plot_gpd_qq(sev, primary_u, str(qq_md))
    shutil.copyfile(panel_md, outdir / "fig_evt_panneau.png")
    shutil.copyfile(qq_md, outdir / "fig_gpd_qqplot.png")
    return table

def main() -> None:
    """Analyse les arguments CLI et exécute les diagnostics de seuil et de queue par péril.

    Raises:
        ValueError: Si `--threshold-quantile` ou `--sensitivity-threshold` est hors bornes.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="Chemin vers le CSV")
    parser.add_argument("--outdir", "-o", default="outputs/severite_seuil", help="Dossier de sortie")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS), help="Périls analysés")
    parser.add_argument("--threshold-quantile", type=float, default=0.95, help="Quantile du seuil principal (défaut : 0.95)")
    parser.add_argument("--sensitivity-threshold", type=float, default=None, help="Seuil alternatif optionnel en € (indexé 2024)")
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

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(str(input_path)).split_by_purpose()

    if "md" in args.perils:
        run_md_evt(train.for_peril("md"), outdir, args.threshold_quantile, args.sensitivity_threshold)
    if "bi" in args.perils:
        run_bi_tail_diagnostic(train.for_peril("bi"), outdir, args.threshold_quantile)
    print(f"[TERMINÉ] sorties dans {outdir}")

if __name__ == "__main__":
    main()
