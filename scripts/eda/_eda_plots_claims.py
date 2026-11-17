"""Figures 5 à 9 de l'analyse exploratoire : sévérité, extrêmes, géographie, offset et one-way."""

from __future__ import annotations

import os

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from actuarial_pricing import (
    PolicyDataset,
    audit_claim_to_value_ratio,
    compute_hill_estimator,
    compute_mean_excess,
    select_extreme_claim_threshold,
)
from actuarial_pricing.analytics import GroupedClaimsTable, one_way_claims_table

from _eda_style import (
    MIN_EXCEEDANCES,
    OKABE_ITO,
    RARE_LEVEL_MIN_EXPOSURE,
    REFERENCE_YEAR,
    save_figure,
)


def plot_fig5_severity_and_extremes(
    train_ds: PolicyDataset,
    out_dir: str,
    inflation_index: dict[int, float] | None,
) -> None:
    """Sévérité, valeurs extrêmes (Mean Excess + Hill) et ratio S_MD / valeur véhicule assuré."""
    claims_ds = train_ds.filter_positive_claims()
    if claims_ds.size() == 0:
        print("[ATTENTION] Aucun sinistre positif : figure 5 non produite.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8))
    plt.subplots_adjust(wspace=0.30, bottom=0.22)

    sev_raw = claims_ds.column_array("claim_amount") / claims_ds.column_array("claim_number")
    years = claims_ds.column_array("admi_risk_year").astype(np.int64)
    factors = np.array([inflation_index[int(y)] for y in years]) if inflation_index else np.ones_like(sev_raw)
    s_idx = np.sort((sev_raw * factors)[sev_raw > 0.0])
    tag = f"indexée {REFERENCE_YEAR}" if inflation_index else "non indexée"

    ax = axes[0]
    sns.histplot(np.log10(s_idx), bins=45, kde=True, color=OKABE_ITO["blue"], edgecolor="white", alpha=0.65, ax=ax)
    n_micro = int((s_idx < 50.0).sum())
    p95, p99 = float(np.quantile(s_idx, 0.95)), float(np.quantile(s_idx, 0.99))
    ax.axvline(np.log10(50.0), color=OKABE_ITO["purple"], linestyle="--", lw=1.3, label=f"< 50 € : {n_micro}")
    ax.axvline(np.log10(p95), color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax.axvline(np.log10(p99), color=OKABE_ITO["orange"], linestyle=":", lw=1.6, label=f"P99 : {p99:,.0f} €")
    ax.set_xlabel(f"log10(coût moyen par sinistre, € {tag})")
    ax.set_ylabel("Nombre de polices sinistrées")
    ax.set_title(f"A. Distribution de la sévérité ({tag})")
    ax.legend(loc="upper left", fontsize=8)
    sns.despine(ax=ax)

    ax = axes[1]
    me = compute_mean_excess(train_ds, min_exceedances=MIN_EXCEEDANCES, inflation_index=inflation_index)
    evt = select_extreme_claim_threshold(train_ds, min_exceedances=MIN_EXCEEDANCES, inflation_index=inflation_index)
    u_star = evt.recommended_threshold
    k_star = evt.exceedance_counts[evt.candidate_thresholds.index(u_star)]
    u, e_u = me["thresholds"], me["mean_excess"]
    reliable = me["ci_reliable"]
    print(
        f"[INFO] Valeurs extrêmes ({tag}) : u* = {u_star:,.2f} € (k = {k_star}) | P95 = {p95:,.0f} € | "
        f"P99 = {p99:,.0f} € | IC du Mean Excess valide sur {int(reliable.sum())}/{reliable.size} seuils (Hill < 1/2)."
    )
    ax.plot(u, e_u, "-o", color=OKABE_ITO["black"], markersize=3.5, lw=1.5, label="Excès moyen e_n(u)")
    ax.fill_between(
        u, me["ci_lower"], me["ci_upper"], where=reliable, color=OKABE_ITO["sky"], alpha=0.35,
        label="IC 95 % (k >= 30, Hill < 1/2)",
    )
    ax.axvline(p95, color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax.axvline(p99, color=OKABE_ITO["orange"], linestyle=":", lw=1.5, label=f"P99 : {p99:,.0f} €")
    ax.axvline(u_star, color=OKABE_ITO["purple"], linestyle="-.", lw=1.3, label=f"u* : {u_star:,.0f} €")
    y_top = float(np.nanmax(me["ci_upper"][reliable])) if np.any(reliable) else float(np.nanmax(e_u))
    ax.set_ylim(0.0, max(y_top, float(np.nanmax(e_u))) * 1.28)
    ax.set_xlabel(f"Seuil u (€ {tag})")
    ax.set_ylabel("E[S - u | S > u] (€)")
    ax.set_title("B. Mean Excess Plot et estimateur de Hill")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.6)
    sns.despine(ax=ax)

    hill = compute_hill_estimator(train_ds, min_k=MIN_EXCEEDANCES, max_k=400, inflation_index=inflation_index)
    if len(hill["k_values"]) > 0:
        ax_in = ax.inset_axes([0.07, 0.54, 0.42, 0.37])
        ax_in.plot(hill["k_values"], hill["hill_estimates"], color=OKABE_ITO["orange"], lw=1.3)
        ax_in.axhline(0.5, color=OKABE_ITO["grey"], lw=0.8, linestyle="--")
        ax_in.set_title("Hill xi vs k (seuil 0,5)", fontsize=7.5, fontweight="bold")
        ax_in.set_xlabel("k", fontsize=7)
        ax_in.tick_params(labelsize=6.5)

    ax = axes[2]
    ra = audit_claim_to_value_ratio(train_ds, ratio_threshold=1.0)
    ratios = np.asarray(ra["ratios"])
    v_val, s_val = np.asarray(ra["veh_values"]), np.asarray(ra["severities"])
    over = ratios > 1.0
    print(
        f"[INFO] Ratio S_MD / valeur assurée (RC tiers) : {ra['n_exceeding']:,} / {ra['n_claiming_policies']:,} > 1 "
        f"({ra['pct_exceeding']:.2f} %) | médiane = {ra['median_ratio']:.4f} | max = {ra['max_ratio']:.2f}."
    )
    ax.scatter(
        v_val[~over], s_val[~over], color=OKABE_ITO["blue"], alpha=0.25, s=18, edgecolors="none",
        label=f"Ratio <= 1 ({int((~over).sum()):,})",
    )
    ax.scatter(
        v_val[over], s_val[over], color=OKABE_ITO["orange"], marker="^", alpha=0.75, s=34,
        edgecolor="#222222", linewidth=0.4, label=f"Ratio > 1 ({int(over.sum()):,})",
    )
    lo = max(100.0, float(min(v_val.min(), s_val.min())))
    hi = float(max(v_val.max(), s_val.max()))
    ax.plot([lo, hi], [lo, hi], "--", color=OKABE_ITO["black"], lw=1.3, label="Réf. S_MD = valeur assurée")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Valeur du véhicule assuré (€, échelle log)")
    ax.set_ylabel("Coût RC matériel tiers S_MD (€ nominaux, log)")
    ax.set_title("C. Ratio S_MD / Valeur véhicule assuré (RC tiers)")
    ax.legend(loc="lower right", fontsize=8)
    sns.despine(ax=ax)

    save_figure(fig, os.path.join(out_dir, "fig5_eda_severite_extremes_et_ratio.png"))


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

    custom_offsets: dict[str, tuple[int, int]] = {
        "10": (-42, 6),
        "11": (-48, 8),
        "60": (6, 8),
        "12": (6, -10),
        "40": (6, 5),
        "61": (-44, -10),
        "73": (-44, -12),
        "89": (6, -12),
    }
    outlier_indices = np.flatnonzero(is_outlier)
    for rank, idx in enumerate(outlier_indices):
        z_lbl = str(tab.labels[idx])
        dx, dy = custom_offsets.get(z_lbl, (6, 6 if rank % 2 == 0 else -10))
        ax_f.annotate(
            f"Zone {z_lbl}",
            (tab.exposure[idx], 100 * tab.frequency[idx]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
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
    """Fréquence, part de la statistique de Pearson et sévérité par tranche d'exposition."""
    tab = audit.table
    x = np.arange(len(tab.labels))
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    plt.subplots_adjust(wspace=0.32)

    ax = axes[0]
    ax.errorbar(
        x, 100 * tab.frequency,
        yerr=[100 * (tab.frequency - tab.freq_ci_low), 100 * (tab.freq_ci_high - tab.frequency)],
        fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=3,
    )
    ax.axhline(100 * audit.lambda_hat, color=OKABE_ITO["orange"], linestyle="--", label=f"Fréquence homogène {100 * audit.lambda_hat:.2f} %")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax.set_xlabel("Tranche d'exposition e_i (années-police)")
    ax.set_ylabel("sum N / sum e (%, échelle log)")
    ax.set_title(
        f"A. Fréquence annualisée par tranche (IC exact 95 %)\n"
        f"[b(log(e)) = {audit.beta_log_exposure:.3f} +/- {1.96 * audit.se_beta_log_exposure:.3f} ; offset : b = 1]"
    )
    ax.legend(fontsize=8)
    sns.despine(ax=ax)

    ax = axes[1]
    share_pol = tab.n_policies / tab.n_policies.sum()
    w = 0.38
    ax.bar(x - w / 2, 100 * audit.pearson_share, width=w, color=OKABE_ITO["orange"], label="Part de X2 (modèle homogène)")
    ax.bar(x + w / 2, 100 * share_pol, width=w, color=OKABE_ITO["sky"], label="Part des polices (attendu si phi = 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("%")
    ax.set_title(f"B. Origine de phi_P = {audit.phi_pearson:.3f}")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)

    ax = axes[2]
    ax.plot(x, tab.severity_mean, "-o", color=OKABE_ITO["purple"], label="Sévérité moyenne sum C / sum N")
    ax.plot(x, tab.severity_median, "-s", color=OKABE_ITO["green"], label="Sévérité médiane")
    ax.set_xticks(x)
    ax.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("€ (nominaux)")
    ax.set_title("C. Sévérité par tranche d'exposition")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)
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
                    xy=(0, y_cap - 0.35),
                    xytext=(0.7, y_cap - 2.6),
                    fontsize=6.8,
                    fontweight="bold",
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


plot_fig8_one_way = plot_fig8_univariate_frequency


def plot_fig8b_severity_one_way(
    tables: list[GroupedClaimsTable],
    mean_severity: float,
    out_dir: str,
    *,
    indexed: bool = True,
) -> None:
    """Grille des sévérités univariées (+/- 1,96 erreur standard tronquée à >= 0 €) avec l'exposition en barres."""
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


def plot_fig9_geo_redundancy(df_geo: pd.DataFrame, out_dir: str) -> None:
    """Trace la carte de chaleur du V de Cramér entre les variables géographiques."""
    fig, ax = plt.subplots(figsize=(8.0, 6.5))
    labels = list(df_geo.columns)
    plot_df = pd.DataFrame(df_geo.to_numpy(), index=labels, columns=labels)
    mask = np.triu(np.ones_like(plot_df, dtype=bool), k=1)
    sns.heatmap(
        plot_df,
        mask=mask,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        annot=True,
        fmt=".3f",
        square=True,
        linewidths=0.6,
        annot_kws={"size": 9, "fontweight": "bold"},
        cbar_kws={"label": "V de Cramér", "shrink": 0.82},
        ax=ax,
    )
    ax.set_title("Redondance spatiale - V de Cramér entre découpages administratifs et coordonnées (Q20)")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    save_figure(fig, os.path.join(out_dir, "fig9_eda_geographie_redondance.png"))
