"""Figures 5 à 8b de l'analyse exploratoire : distribution de sévérité, géographie, offset et one-way."""

from __future__ import annotations

import os

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from actuarial_pricing import PolicyDataset
from actuarial_pricing.analytics import GroupedClaimsTable, one_way_claims_table

from _eda_style import (
    OKABE_ITO,
    RARE_LEVEL_MIN_EXPOSURE,
    REFERENCE_YEAR,
    save_figure,
)


def plot_fig5_severity_distribution(
    train_ds: PolicyDataset,
    out_dir: str,
    inflation_index: dict[int, float] | None,
) -> None:
    """Distribution de la sévérité unitaire et fonction de survie empirique (poids de la queue).

    L'analyse EVT détaillée (Mean Excess, Hill, stabilité GPD et QQ-plot) est centralisée
    dans ``scripts/severity/run_severity_threshold.py``.
    """
    claims_ds = train_ds.filter_positive_claims()
    if claims_ds.size() == 0:
        print("[ATTENTION] Aucun sinistre positif : figure 5 non produite.")
        return

    counts = claims_ds.column_array("claim_number").astype(np.float64)
    amounts = claims_ds.column_array("claim_amount").astype(np.float64)
    sev_raw = amounts / counts
    years = claims_ds.column_array("admi_risk_year").astype(np.int64)
    factors = np.array([inflation_index[int(y)] for y in years], dtype=np.float64) if inflation_index else np.ones_like(sev_raw)

    pos = np.isfinite(sev_raw) & (sev_raw > 0.0)
    if not bool(np.any(pos)):
        print("[ATTENTION] Aucune sévérité strictement positive : figure 5 non produite.")
        return

    s_unsorted = sev_raw[pos] * factors[pos]
    charge_idx = amounts[pos] * factors[pos]
    s_idx = np.sort(s_unsorted)
    tag = f"indexée {REFERENCE_YEAR}" if inflation_index else "nominale"

    n_micro = int((s_idx < 50.0).sum())
    med = float(np.median(s_idx))
    p95 = float(np.quantile(s_idx, 0.95))
    p99 = float(np.quantile(s_idx, 0.99))
    tot_charge = float(charge_idx.sum())
    share_top5 = float(charge_idx[s_unsorted >= p95].sum() / tot_charge * 100.0)
    share_top1 = float(charge_idx[s_unsorted >= p99].sum() / tot_charge * 100.0)
    print(
        f"[INFO] Sévérité unitaire ({tag}) : médiane = {med:,.0f} € | P95 = {p95:,.0f} € | P99 = {p99:,.0f} € | "
        f"max = {s_idx[-1]:,.0f} € | part de charge top 5 % = {share_top5:.1f} %, top 1 % = {share_top1:.1f} %."
    )

    fig, (ax_hist, ax_tail) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    plt.subplots_adjust(wspace=0.28)

    sns.histplot(np.log10(s_idx), bins=45, kde=True, color=OKABE_ITO["blue"], edgecolor="white", alpha=0.65, ax=ax_hist)
    ax_hist.axvline(np.log10(50.0), color=OKABE_ITO["purple"], linestyle="--", lw=1.3, label=f"< 50 € : {n_micro}")
    ax_hist.axvline(np.log10(med), color=OKABE_ITO["black"], linestyle="-.", lw=1.3, label=f"Médiane : {med:,.0f} €")
    ax_hist.axvline(np.log10(p95), color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax_hist.axvline(np.log10(p99), color=OKABE_ITO["orange"], linestyle=":", lw=1.6, label=f"P99 : {p99:,.0f} €")
    ax_hist.set_xlabel(f"log10(coût moyen par sinistre, € {tag})")
    ax_hist.set_ylabel("Nombre de polices sinistrées")
    ax_hist.set_title(f"A. Distribution de la sévérité unitaire ({tag})")
    ax_hist.legend(loc="upper left", fontsize=8.2)
    sns.despine(ax=ax_hist)

    # Panneau B : Fonction de survie empirique en log-log (visualisation directe de la queue lourde)
    n_obs = s_idx.size
    surv = (np.arange(n_obs, 0, -1, dtype=np.float64) - 0.5) / float(n_obs)
    ax_tail.plot(s_idx, surv, color=OKABE_ITO["blue"], lw=1.8, label="Survie empirique P(S > s)")
    ax_tail.axvline(p95, color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax_tail.axvline(p99, color=OKABE_ITO["orange"], linestyle=":", lw=1.6, label=f"P99 : {p99:,.0f} €")
    ax_tail.set_xscale("log")
    ax_tail.set_yscale("log")
    ax_tail.set_xlabel(f"Coût unitaire s (€ {tag}, échelle log)")
    ax_tail.set_ylabel("Probabilité de dépassement P(S > s) (échelle log)")
    ax_tail.set_title("B. Queue supérieure et concentration de la charge (log-log)")
    ax_tail.text(
        0.04, 0.08,
        f"Concentration de la charge :\n"
        f"- Top 5 % (>= P95) : {share_top5:.1f} % du coût\n"
        f"- Top 1 % (>= P99) : {share_top1:.1f} % du coût\n"
        f"- Maximum observé : {s_idx[-1]:,.0f} €",
        transform=ax_tail.transAxes, ha="left", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
    )
    ax_tail.legend(loc="upper right", fontsize=8.2)
    sns.despine(ax=ax_tail)

    save_figure(fig, os.path.join(out_dir, "fig5_eda_severite_distribution_queue.png"))


def plot_fig6_spatial_postcode2(train_ds: PolicyDataset, out_dir: str) -> None:
    """Graphique en entonnoir : fréquence par zone postale en fonction de son exposition."""
    tab = one_way_claims_table(train_ds, "geo_postcode_2digits")
    lam = float(tab.claims.sum() / tab.exposure.sum())
    fig, (ax_f, ax_s) = plt.subplots(1, 2, figsize=(15.5, 6.4))
    plt.subplots_adjust(wspace=0.28)

    e_grid = np.geomspace(max(tab.exposure.min(), 1.0), tab.exposure.max() * 1.05, 200)
    for z, ls in ((1.96, "--"), (3.0, ":")):
        band = z * np.sqrt(lam / e_grid)
        ax_f.plot(e_grid, 100 * (lam + band), ls, color=OKABE_ITO["grey"], lw=1.1, label=f"lambda +/- {z:g} sqrt(lambda/E)")
        ax_f.plot(e_grid, 100 * np.maximum(lam - band, 0.0), ls, color=OKABE_ITO["grey"], lw=1.1)
    z_scores = (tab.frequency - lam) / np.sqrt(lam / tab.exposure)
    is_outlier = np.abs(z_scores) > 1.96
    colors = np.where(is_outlier, OKABE_ITO["orange"], OKABE_ITO["blue"])
    ax_f.scatter(tab.exposure, 100 * tab.frequency, c=colors, s=36, edgecolors="#222222", linewidths=0.5, zorder=3)

    # Étiquettes des zones hors bande : à droite du point, sauf si une zone voisine (exposition à moins de 15 %
    # et fréquence à moins de 0,6 point) est déjà étiquetée à droite, auquel cas l'étiquette passe à gauche
    outlier_indices = np.flatnonzero(is_outlier)
    placed: list[tuple[float, float, bool]] = []
    for idx in outlier_indices[np.argsort(tab.exposure[outlier_indices])]:
        x_e, y_f = float(tab.exposure[idx]), float(100 * tab.frequency[idx])
        crowded = any(abs(np.log(x_e / px)) < np.log(1.15) and abs(y_f - py) < 0.6 and pr for px, py, pr in placed)
        right = not crowded
        placed.append((x_e, y_f, right))
        ax_f.annotate(
            f"Zone {tab.labels[idx]}", (x_e, y_f),
            xytext=(7 if right else -7, 3), textcoords="offset points", ha="left" if right else "right",
            fontsize=7.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
        )
    ax_f.axhline(100 * lam, color=OKABE_ITO["black"], lw=1.2, label=f"lambda = {100 * lam:.2f} %")
    if tab.exposure.min() < RARE_LEVEL_MIN_EXPOSURE:
        ax_f.axvline(
            RARE_LEVEL_MIN_EXPOSURE, color=OKABE_ITO["purple"], lw=1.0, linestyle="-.",
            label=f"Seuil de regroupement ({RARE_LEVEL_MIN_EXPOSURE:.0f} AP)",
        )
    ax_f.set_xscale("log")
    ax_f.set_xlabel("Exposition de la zone (années-police, échelle log)")
    ax_f.set_ylabel("Fréquence annualisée (%)")
    ax_f.set_title("A. Entonnoir de fréquence par zone postale à 2 chiffres\n[orange : |z| > 1,96 — toutes zones hors bande annotées]")
    ax_f.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    sns.despine(ax=ax_f)

    order = np.argsort(tab.exposure)[-15:]
    y_pos = np.arange(order.size)
    ax_s.errorbar(
        100 * tab.frequency[order], y_pos,
        xerr=[100 * (tab.frequency[order] - tab.freq_ci_low[order]), 100 * (tab.freq_ci_high[order] - tab.frequency[order])],
        fmt="o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=3,
    )
    ax_s.axvline(100 * lam, color=OKABE_ITO["black"], lw=1.0)
    ax_s.set_yticks(y_pos)
    ax_s.set_yticklabels([f"Zone {tab.labels[i]} ({tab.exposure[i]:,.0f} AP)" for i in order])
    ax_s.set_xlabel("Fréquence annualisée (%) et IC exact à 95 %")
    ax_s.set_title("B. Les 15 zones les plus exposées")
    sns.despine(ax=ax_s)

    save_figure(fig, os.path.join(out_dir, "fig6_eda_geographie_postcode2.png"))


def plot_fig7_exposure_proportionality(audit, out_dir: str) -> None:
    """Fréquence annualisée, contribution à la statistique de Pearson et sévérité par tranche d'exposition."""
    tab = audit.table
    x = np.arange(len(tab.labels))
    fig, (ax_freq, ax_x2, ax_sev) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    plt.subplots_adjust(wspace=0.28)

    ax_freq.errorbar(
        x, 100 * tab.frequency,
        yerr=[100 * (tab.frequency - tab.freq_ci_low), 100 * (tab.freq_ci_high - tab.frequency)],
        fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=3,
    )
    ax_freq.axhline(
        100 * audit.lambda_hat, color=OKABE_ITO["orange"], linestyle="--",
        label=f"Fréquence homogène {100 * audit.lambda_hat:.2f} %",
    )
    ax_freq.set_yscale("log")
    ax_freq.set_xticks(x)
    ax_freq.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax_freq.set_xlabel("Tranche d'exposition e_i (années-police)")
    ax_freq.set_ylabel("sum N / sum e (%, échelle log)")
    ax_freq.set_title(
        f"A. Fréquence annualisée par tranche (IC exact 95 %)\n"
        f"[b(log(e)) = {audit.beta_log_exposure:.3f} +/- {1.96 * audit.se_beta_log_exposure:.3f} ; offset : b = 1]"
    )
    ax_freq.legend(fontsize=8)
    sns.despine(ax=ax_freq)

    share_pol = tab.n_policies / tab.n_policies.sum()
    w = 0.38
    ax_x2.bar(x - w / 2, 100 * audit.pearson_share, width=w, color=OKABE_ITO["orange"], label="Part de X2 (modèle homogène)")
    ax_x2.bar(x + w / 2, 100 * share_pol, width=w, color=OKABE_ITO["sky"], label="Part des polices (attendu si phi = 1)")
    ax_x2.set_xticks(x)
    ax_x2.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax_x2.set_xlabel("Tranche d'exposition e_i (années-police)")
    ax_x2.set_ylabel("%")
    ax_x2.set_title(f"B. Origine de la dispersion phi_P = {audit.phi_pearson:.3f}")
    ax_x2.legend(fontsize=8)
    sns.despine(ax=ax_x2)

    # Panneau C : la sévérité varie-t-elle avec la durée d'exposition ? (montants nominaux)
    sev = tab.severity_mean
    se = np.nan_to_num(tab.severity_se, nan=0.0)
    ax_sev.errorbar(
        x, sev, yerr=[np.minimum(1.96 * se, sev), 1.96 * se],
        fmt="-o", color=OKABE_ITO["purple"], ecolor=OKABE_ITO["grey"], capsize=3,
        label="Sévérité moyenne sum C / sum N (+/- 1,96 SE)",
    )
    ax_sev.plot(x, tab.severity_median, "-s", color=OKABE_ITO["green"], label="Sévérité médiane")
    for xi, k in zip(x, tab.claims):
        ax_sev.annotate(f"n={int(k)}", (xi, 0.0), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color=OKABE_ITO["grey"])
    ax_sev.set_ylim(bottom=0.0)
    ax_sev.set_xticks(x)
    ax_sev.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax_sev.set_xlabel("Tranche d'exposition e_i (années-police)")
    ax_sev.set_ylabel("€ (nominaux)")
    ax_sev.set_title("C. Sévérité par tranche d'exposition\n[n = nombre de sinistres de la tranche]")
    ax_sev.legend(fontsize=8)
    sns.despine(ax=ax_sev)

    save_figure(fig, os.path.join(out_dir, "fig7_eda_exposition_offset.png"))


def plot_fig8_univariate_frequency(tables: list[GroupedClaimsTable], lambda_hat: float, out_dir: str) -> None:
    """Grille des fréquences univariées (IC exact 95 %) avec l'exposition en barres de fond."""
    n = len(tables)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.7 * nrow), squeeze=False)
    plt.subplots_adjust(hspace=0.95, wspace=0.42, top=0.90)
    for idx, tab in enumerate(tables):
        ax = axes[idx // ncol, idx % ncol]
        x = np.arange(len(tab.labels))
        ax2 = ax.twinx()
        ax2.bar(x, tab.exposure, color=OKABE_ITO["sky"], alpha=0.35, width=0.7)
        ax2.set_yticks([])

        freq_pct = 100.0 * tab.frequency
        lo_pct = 100.0 * tab.freq_ci_low
        hi_pct = 100.0 * tab.freq_ci_high
        if tab.variable == "veh_seats":
            y_cap = 15.0
            hi_clipped = np.minimum(hi_pct, y_cap - 0.3)
            ax.errorbar(
                x, freq_pct,
                yerr=[np.maximum(0.0, freq_pct - lo_pct), np.maximum(0.0, hi_clipped - freq_pct)],
                fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=2, markersize=4, zorder=3,
            )
            ax.set_ylim(0.0, y_cap)
            if hi_pct[0] > y_cap:
                ax.annotate(
                    f"IC sup. (1 pl.): {hi_pct[0]:.1f}%",
                    xy=(0, y_cap - 0.35), xytext=(0.7, y_cap - 2.6),
                    fontsize=6.8, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=OKABE_ITO["grey"], lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#CCCCCC"),
                )
        else:
            ax.errorbar(
                x, freq_pct,
                yerr=[np.maximum(0.0, freq_pct - lo_pct), np.maximum(0.0, hi_pct - freq_pct)],
                fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=2, markersize=4, zorder=3,
            )
        ax.axhline(100 * lambda_hat, color=OKABE_ITO["orange"], lw=1.0, linestyle="--")
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(tab.labels, rotation=55, ha="right", fontsize=6.8)
        ax.set_title(tab.variable, fontsize=9.5)
        ax.set_ylabel("Fréq. (%)", fontsize=8)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol, idx % ncol].set_visible(False)

    legend_handles = [
        Patch(facecolor=OKABE_ITO["sky"], alpha=0.35, edgecolor="none", label="Exposition (AP, barres de fond)"),
        Line2D([0], [0], color=OKABE_ITO["blue"], marker="o", lw=1.5, label="Fréquence empirique +/- IC Garwood 95 %"),
        Line2D([0], [0], color=OKABE_ITO["orange"], lw=1.2, linestyle="--", label=f"Fréquence portefeuille ({100 * lambda_hat:.2f} %)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, fontsize=9)
    save_figure(fig, os.path.join(out_dir, "fig8_eda_frequence_univariee.png"))


def plot_fig8b_severity_one_way(
    tables: list[GroupedClaimsTable],
    mean_severity: float,
    out_dir: str,
    *,
    indexed: bool = True,
) -> None:
    """Grille des sévérités univariées (+/- 1,96 erreur standard bornée à >= 0 €) incluant driv_m_age."""
    n = len(tables)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.7 * nrow), squeeze=False)
    plt.subplots_adjust(hspace=0.95, wspace=0.42, top=0.90)
    y_label = f"Sév. indexée {REFERENCE_YEAR} (€)" if indexed else "Sév. nominale (€)"
    for idx, tab in enumerate(tables):
        ax = axes[idx // ncol, idx % ncol]
        x = np.arange(len(tab.labels))
        ax2 = ax.twinx()
        ax2.bar(x, tab.exposure, color=OKABE_ITO["sky"], alpha=0.35, width=0.7)
        ax2.set_yticks([])

        mean_vals = tab.severity_mean
        se_vals = np.nan_to_num(tab.severity_se, nan=0.0)
        ci_low = np.maximum(0.0, mean_vals - 1.96 * se_vals)
        ci_high = mean_vals + 1.96 * se_vals
        yerr_low = np.maximum(0.0, mean_vals - ci_low)
        yerr_high = np.maximum(0.0, ci_high - mean_vals)

        ax.errorbar(
            x, mean_vals, yerr=[yerr_low, yerr_high],
            fmt="-o", color=OKABE_ITO["green"], ecolor=OKABE_ITO["grey"], capsize=2, markersize=4, zorder=3,
        )
        ax.axhline(mean_severity, color=OKABE_ITO["orange"], lw=1.0, linestyle="--")
        ax.set_ylim(bottom=0.0)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(tab.labels, rotation=55, ha="right", fontsize=6.8)
        ax.set_title(tab.variable, fontsize=9.5)
        ax.set_ylabel(y_label, fontsize=8)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol, idx % ncol].set_visible(False)

    legend_handles = [
        Patch(facecolor=OKABE_ITO["sky"], alpha=0.35, edgecolor="none", label="Exposition (AP, barres de fond)"),
        Line2D([0], [0], color=OKABE_ITO["green"], marker="o", lw=1.5, label="Sévérité moyenne +/- 1,96 SE (bornée à >= 0 €)"),
        Line2D([0], [0], color=OKABE_ITO["orange"], lw=1.2, linestyle="--", label=f"Sévérité moyenne portefeuille ({mean_severity:,.0f} €)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, fontsize=9)
    save_figure(fig, os.path.join(out_dir, "fig8b_eda_severite_one_way.png"))

def plot_fig10_bi_frequency(tables: list[GroupedClaimsTable], out_dir: str) -> None:
    """Fréquence RC corporelle (IC exact de Garwood à 95 %) par regroupement, avec le nombre de sinistres."""
    n = len(tables)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 4.2 * nrow), squeeze=False)
    plt.subplots_adjust(hspace=0.75, wspace=0.32, top=0.88)
    claims_tot = float(tables[0].claims.sum())
    lam = claims_tot / float(tables[0].exposure.sum())
    for idx, tab in enumerate(tables):
        ax = axes[idx // ncol, idx % ncol]
        x = np.arange(len(tab.labels))
        f = 100.0 * tab.frequency
        ax.errorbar(
            x, f, yerr=[np.maximum(0.0, f - 100.0 * tab.freq_ci_low), np.maximum(0.0, 100.0 * tab.freq_ci_high - f)],
            fmt="o", color=OKABE_ITO["orange"], ecolor=OKABE_ITO["grey"], capsize=3, markersize=5,
        )
        for xi, (fi, k) in enumerate(zip(f, tab.claims)):
            ax.annotate(f"{int(k)}", (xi, fi), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5)
        ax.axhline(100.0 * lam, color=OKABE_ITO["black"], lw=1.0, linestyle="--")
        ax.set_ylim(bottom=0.0)
        ax.set_xticks(x)
        ax.set_xticklabels(tab.labels, rotation=30, ha="right", fontsize=7.8)
        ax.set_title(tab.variable, fontsize=9.5)
        ax.set_ylabel("Fréq. BI (%)", fontsize=8)
        sns.despine(ax=ax)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol, idx % ncol].set_visible(False)
    fig.suptitle(
        f"Fréquence RC corporelle par regroupement ({int(claims_tot)} sinistres BI ; tirets : {100.0 * lam:.3f} % ; "
        "chiffre = nombre de sinistres ; IC Garwood 95 %)",
        fontsize=10.5, fontweight="bold",
    )
    save_figure(fig, os.path.join(out_dir, "fig10_eda_frequence_corporelle.png"))
