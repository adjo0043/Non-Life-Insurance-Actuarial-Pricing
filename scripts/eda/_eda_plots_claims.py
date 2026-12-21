"""Génère les figures exploratoires de sinistralité : sévérité, géographie, exposition, effets univariés, valeurs manquantes et RC corporelle."""

from __future__ import annotations

from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from actuarial_pricing import PolicyDataset
from actuarial_pricing.analytics import GroupedClaimsTable, one_way_claims_table, summarize_claims_by_group
from actuarial_pricing.analytics.exposure import DEFAULT_EXPOSURE_BAND_EDGES

from _eda_style import (
    age_band_label,
    MICRO_CLAIM_EUR,
    PALETTE,
    RARE_LEVEL_MIN_EXPOSURE,
    REFERENCE_YEAR,
    euro_tick_fmt,
    save_figure,
    shorten_bin_label,
)

CONTINUOUS_ORDINAL_SET: frozenset[str] = frozenset(
    {"driv_m_age", "veh_power", "veh_value", "veh_weight", "veh_age", "cont_seniority", "veh_years_claim_free", "veh_seats"}
)
NOMINAL_VARIABLES: frozenset[str] = frozenset({"veh_fuel", "veh_use", "veh_type", "veh_make", "driv_y_add_flg"})

def _sort_table_by_exposure(tab: GroupedClaimsTable) -> GroupedClaimsTable:
    """Trie un tableau agrégé par exposition décroissante."""
    order = np.argsort(-tab.exposure)
    return GroupedClaimsTable(
        variable=tab.variable,
        labels=tuple(tab.labels[i] for i in order),
        n_policies=tab.n_policies[order],
        exposure=tab.exposure[order],
        claims=tab.claims[order],
        frequency=tab.frequency[order],
        freq_ci_low=tab.freq_ci_low[order],
        freq_ci_high=tab.freq_ci_high[order],
        severity_mean=tab.severity_mean[order],
        severity_median=tab.severity_median[order],
        severity_se=tab.severity_se[order],
    )

def plot_fig5_severity_distribution(
    train_ds: PolicyDataset,
    out_dir: str | Path,
    inflation_index: dict[int, float] | None,
) -> Path | None:
    """Trace la distribution de la sévérité unitaire et la courbe de survie en queue supérieure.

    Args:
        train_ds: Jeu d'apprentissage contenant les polices et sinistres.
        out_dir: Dossier de sortie où enregistrer la figure.
        inflation_index: Facteurs d'indexation par année de risque, ou `None` pour des montants nominaux.

    Returns:
        Chemin de l'image générée, ou `None` si aucun sinistre positif n'est disponible.
    """
    claims_ds = train_ds.filter_positive_claims()
    if claims_ds.size() == 0:
        print("[ATTENTION] Aucun sinistre positif : figure 05 non produite.")
        return None

    counts = claims_ds.column_array("claim_number").astype(np.float64)
    amounts = claims_ds.column_array("claim_amount").astype(np.float64)
    sev_raw = amounts / counts
    years = claims_ds.column_array("admi_risk_year").astype(np.int64)
    factors = np.array([inflation_index[int(y)] for y in years], dtype=np.float64) if inflation_index else np.ones_like(sev_raw)

    pos = np.isfinite(sev_raw) & (sev_raw > 0.0)
    if not bool(np.any(pos)):
        print("[ATTENTION] Aucune sévérité strictement positive : figure 05 non produite.")
        return None

    s_unsorted = sev_raw[pos] * factors[pos]
    charge_idx = amounts[pos] * factors[pos]
    s_idx = np.sort(s_unsorted)
    tag = f"indexée {REFERENCE_YEAR}" if inflation_index else "nominale"

    n_micro = int((s_idx < MICRO_CLAIM_EUR).sum())
    med = float(np.median(s_idx))
    p95 = float(np.quantile(s_idx, 0.95))
    p99 = float(np.quantile(s_idx, 0.99))
    tot_c = float(charge_idx.sum())
    sh5 = float(charge_idx[s_unsorted >= p95].sum() / tot_c * 100.0)
    sh1 = float(charge_idx[s_unsorted >= p99].sum() / tot_c * 100.0)
    print(
        f"[INFO] Sévérité unitaire ({tag}) : médiane = {med:,.0f} € | P95 = {p95:,.0f} € | P99 = {p99:,.0f} € | "
        f"max = {s_idx[-1]:,.0f} € | micro-sinistres (< {MICRO_CLAIM_EUR:.0f} €) = {n_micro} | "
        f"part de charge top 5 % = {sh5:.1f} %, top 1 % = {sh1:.1f} %."
    )

    fig, (ax_h, ax_t) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    plt.subplots_adjust(wspace=0.28)

    bins_log = np.geomspace(max(float(s_idx.min()), 0.1), float(s_idx.max()), 45)
    ax_h.hist(s_idx, bins=bins_log, color=PALETTE["blue"], edgecolor="white", alpha=0.78)
    ax_h.set_xscale("log")
    ax_h.xaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
    ax_h.axvline(MICRO_CLAIM_EUR, color=PALETTE["purple"], ls="--", lw=1.3, label=f"< {MICRO_CLAIM_EUR:.0f} € : {n_micro}")
    ax_h.axvline(med, color=PALETTE["black"], ls="-.", lw=1.4, label=f"Médiane : {med:,.0f} €")
    ax_h.axvline(p95, color=PALETTE["green"], ls="--", lw=1.4, label=f"P95 : {p95:,.0f} €")
    ax_h.axvline(p99, color=PALETTE["orange"], ls=":", lw=1.7, label=f"P99 : {p99:,.0f} €")
    ax_h.set_xlabel(f"Coût moyen par sinistre ({tag}, échelle log)")
    ax_h.set_ylabel("Nombre de polices sinistrées")
    ax_h.set_title(f"A. Distribution de la sévérité unitaire ({tag})")
    ax_h.legend(loc="upper left", fontsize=8.2)
    sns.despine(ax=ax_h)

    surv = (np.arange(s_idx.size, 0, -1, dtype=np.float64) - 0.5) / float(s_idx.size)
    ax_t.plot(s_idx, surv, color=PALETTE["blue"], lw=1.8, label="Survie empirique P(S > s)")
    ax_t.axvline(p95, color=PALETTE["green"], ls="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax_t.axvline(p99, color=PALETTE["orange"], ls=":", lw=1.6, label=f"P99 : {p99:,.0f} €")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.xaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
    ax_t.set_xlabel(f"Coût unitaire s ({tag}, échelle log)")
    ax_t.set_ylabel("Probabilité de dépassement P(S > s)")
    ax_t.set_title("B. Queue supérieure et concentration de la charge")
    ax_t.text(
        0.04, 0.08,
        f"Concentration de la charge :\n- Top 5 % (>= P95) : {sh5:.1f} %\n- Top 1 % (>= P99) : {sh1:.1f} %\n- Max : {s_idx[-1]:,.0f} €",
        transform=ax_t.transAxes, ha="left", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9FA", ec="#CCCCCC"),
    )
    ax_t.legend(loc="upper right", fontsize=8.2)
    sns.despine(ax=ax_t)

    out_p = Path(out_dir) / "fig05_eda_severite_distribution_queue.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig6_spatial_postcode2(
    train_ds: PolicyDataset,
    out_dir: str | Path,
    phi_p: float = 1.0,
) -> Path:
    """Trace l'entonnoir spatial par code postal à 2 chiffres et le top 15 des zones les plus exposées.

    Args:
        train_ds: Jeu d'apprentissage contenant les polices et codes postaux.
        out_dir: Dossier de sortie où enregistrer la figure.
        phi_p: Facteur de surdispersion Quasi-Poisson utilisé pour les bandes de confiance.

    Returns:
        Chemin de l'image générée.
    """
    tab = one_way_claims_table(train_ds, "geo_postcode_2digits")
    lam = float(tab.claims.sum() / tab.exposure.sum())
    fig, (ax_f, ax_s) = plt.subplots(1, 2, figsize=(15.8, 6.4))
    plt.subplots_adjust(wspace=0.28)

    e_grid = np.linspace(max(float(tab.exposure.min()), 1.0), float(tab.exposure.max()) * 1.05, 300)
    band_p1 = 1.96 * np.sqrt(lam / e_grid)
    band_qp = 1.96 * np.sqrt(max(phi_p, 1.0) * lam / e_grid)
    ax_f.plot(e_grid, 100 * (lam + band_p1), ":", color=PALETTE["grey"], lw=1.2, label="Poisson (φ = 1), 95 %")
    ax_f.plot(e_grid, 100 * np.maximum(lam - band_p1, 0.0), ":", color=PALETTE["grey"], lw=1.2)
    ax_f.plot(e_grid, 100 * (lam + band_qp), "--", color=PALETTE["green"], lw=1.4, label=f"Quasi-Poisson (φ = {phi_p:.2f}), 95 %")
    ax_f.plot(e_grid, 100 * np.maximum(lam - band_qp, 0.0), "--", color=PALETTE["green"], lw=1.4)

    z_qp = (tab.frequency - lam) / np.sqrt(max(phi_p, 1.0) * lam / tab.exposure)
    is_out_qp = np.abs(z_qp) > 1.96
    colors = np.where(is_out_qp, PALETTE["orange"], PALETTE["blue"])
    ax_f.scatter(tab.exposure, 100 * tab.frequency, c=colors, s=38, edgecolors="#222222", lw=0.5, zorder=3)

    e_span = max(float(tab.exposure.max() - tab.exposure.min()), 1.0)
    out_idx = np.flatnonzero(is_out_qp)
    out_sorted = out_idx[np.argsort(tab.exposure[out_idx])]
    for pos_i, idx in enumerate(out_sorted):
        x_e, y_f = float(tab.exposure[idx]), float(100 * tab.frequency[idx])
        has_right_neighbor = any(
            0.0 <= float(tab.exposure[j]) - x_e < 0.09 * e_span and abs(float(100 * tab.frequency[j]) - y_f) < 0.6
            for j in out_sorted[pos_i + 1:]
        )
        right = (not has_right_neighbor) and (x_e < float(tab.exposure.max()) * 0.90)
        ax_f.annotate(
            f"Zone {tab.labels[idx]}", (x_e, y_f),
            xytext=(7 if right else -7, 3), textcoords="offset points", ha="left" if right else "right",
            fontsize=7.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
        )

    ax_f.axhline(100 * lam, color=PALETTE["black"], lw=1.2, label=f"Moyenne : {100 * lam:.2f} %")
    ax_f.axvline(RARE_LEVEL_MIN_EXPOSURE, color=PALETTE["purple"], lw=1.0, ls="-.", label=f"Seuil regroupement ({RARE_LEVEL_MIN_EXPOSURE:.0f} AP)")
    ax_f.set_xlim(left=0.0)
    ax_f.set_xlabel("Exposition de la zone (AP)")
    ax_f.set_ylabel("Fréquence annualisée (%)")
    ax_f.set_title("A. Fréquence et enveloppes par zone\n(orange : hors enveloppe quasi-Poisson)")
    ax_f.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    sns.despine(ax=ax_f)

    top15 = np.argsort(tab.exposure)[-15:]
    order = top15[np.argsort(tab.frequency[top15])]
    y_pos = np.arange(order.size)
    ax_s.errorbar(
        100 * tab.frequency[order], y_pos,
        xerr=[100 * (tab.frequency[order] - tab.freq_ci_low[order]), 100 * (tab.freq_ci_high[order] - tab.frequency[order])],
        fmt="o", color=PALETTE["blue"], ecolor=PALETTE["grey"], capsize=3,
    )
    ax_s.axvline(100 * lam, color=PALETTE["black"], lw=1.0, ls="--")
    ax_s.set_yticks(y_pos)
    ax_s.set_yticklabels([f"Zone {tab.labels[i]} ({tab.exposure[i]:,.0f} AP)" for i in order])
    ax_s.set_xlabel("Fréquence annualisée (%) et IC Garwood 95 %")
    ax_s.set_title("B. Top 15 des zones les plus exposées (triées par fréquence)")
    sns.despine(ax=ax_s)

    out_p = Path(out_dir) / "fig06_eda_geographie_postcode2.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig7_exposure_proportionality(
    audit,
    out_dir: str | Path,
    train_ds: PolicyDataset | None = None,
    inflation_index: dict[int, float] | None = None,
) -> Path:
    """Trace les diagnostics de proportionnalité à l'exposition : fréquence, surdispersion et sévérité.

    Args:
        audit: Résultat d'audit d'exposition fournissant le tableau par tranche et les statistiques associées.
        out_dir: Dossier de sortie où enregistrer la figure.
        train_ds: Jeu d'apprentissage utilisé pour recalculer la sévérité indexée par tranche.
        inflation_index: Facteurs d'indexation par année de risque, ou `None` pour des montants nominaux.

    Returns:
        Chemin de l'image générée.
    """
    tab = audit.table
    if train_ds is not None and inflation_index is not None:
        expo_raw = train_ds.column_array("admi_risk_exposure")
        band_idx = np.clip(np.searchsorted(DEFAULT_EXPOSURE_BAND_EDGES[1:-1], expo_raw, side="right"), 0, len(tab.labels) - 1)
        lbl_arr = np.array([tab.labels[i] for i in band_idx], dtype=object)
        tab_sev = summarize_claims_by_group(train_ds, lbl_arr, variable="exposure_band", order=tab.labels, severity_index=inflation_index)
        sev_tag = f"indexés {REFERENCE_YEAR}"
    else:
        tab_sev = tab
        sev_tag = "nominaux"

    x = np.arange(len(tab.labels))
    fig, (ax_freq, ax_x2, ax_sev) = plt.subplots(1, 3, figsize=(19.6, 5.8))
    plt.subplots_adjust(wspace=0.28)

    ax_freq.errorbar(
        x, 100 * tab.frequency,
        yerr=[100 * (tab.frequency - tab.freq_ci_low), 100 * (tab.freq_ci_high - tab.frequency)],
        fmt="o", color=PALETTE["blue"], ecolor=PALETTE["grey"], capsize=3, ms=5.5,
    )
    ax_freq.axhline(100 * audit.lambda_hat, color=PALETTE["orange"], ls="--", label=f"Fréquence homogène {100 * audit.lambda_hat:.2f} %")
    ax_freq.set_yscale("log")
    ax_freq.set_xticks(x)
    ax_freq.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax_freq.set_xlabel("Tranche d'exposition (largeurs inégales)")
    ax_freq.set_ylabel("Fréquence annualisée (%, échelle log)")
    ax_freq.set_title(f"A. Fréquence par tranche\n(exposant de e : {audit.beta_log_exposure:.3f} ± {1.96 * audit.se_beta_log_exposure:.3f})")
    ax_freq.legend(fontsize=8)
    sns.despine(ax=ax_freq)

    share_pol = tab.n_policies / tab.n_policies.sum()
    w = 0.38
    ax_x2.bar(x - w / 2, 100 * audit.pearson_share, width=w, color=PALETTE["orange"], label="Part du χ² de Pearson")
    ax_x2.bar(x + w / 2, 100 * share_pol, width=w, color=PALETTE["sky"], label="Part des polices")
    ax_x2.set_xticks(x)
    ax_x2.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax_x2.set_xlabel("Tranche d'exposition e_i")
    ax_x2.set_ylabel("%")
    ax_x2.set_title(f"B. Origine de la surdispersion (φ = {audit.phi_pearson:.3f})")
    ax_x2.legend(fontsize=8)
    sns.despine(ax=ax_x2)

    sev = tab_sev.severity_mean
    se = np.nan_to_num(tab_sev.severity_se, nan=0.0)
    ax_sev.errorbar(
        x, sev, yerr=[np.minimum(1.96 * se, sev), 1.96 * se],
        fmt="o", color=PALETTE["purple"], ecolor=PALETTE["grey"], capsize=3, ms=5.5,
        label="Sévérité moyenne (±1,96 erreur-type)",
    )
    ax_sev.plot(x, tab_sev.severity_median, "s", color=PALETTE["green"], ms=5.0, label="Sévérité médiane")
    ax_sev.set_ylim(bottom=0.0)
    ax_sev.set_xticks(x)
    ax_sev.set_xticklabels([f"{lbl}\n(n={int(k)})" for lbl, k in zip(tab.labels, tab_sev.claims)], rotation=40, ha="right", fontsize=7.6)
    ax_sev.set_xlabel("Tranche d'exposition (effectif sinistres n)")
    ax_sev.set_ylabel(f"€ ({sev_tag})")
    ax_sev.set_title(f"C. Sévérité ({sev_tag}) par tranche d'exposition")
    ax_sev.legend(fontsize=8)
    sns.despine(ax=ax_sev)

    out_p = Path(out_dir) / "fig07_eda_exposition_offset.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig8_univariate_frequency(
    tables: list[GroupedClaimsTable],
    lambda_hat: float,
    out_dir: str | Path,
) -> list[Path]:
    """Trace les planches de fréquence univariée séparées entre variables continues et nominales.

    Args:
        tables: Tableaux de sinistralité agrégés par variable explicative.
        lambda_hat: Fréquence moyenne du portefeuille affichée comme référence.
        out_dir: Dossier de sortie où enregistrer les figures.

    Returns:
        Liste des chemins des images générées.
    """
    cont_tabs = [t for t in tables if t.variable in CONTINUOUS_ORDINAL_SET]
    nom_tabs = [_sort_table_by_exposure(t) if t.variable in NOMINAL_VARIABLES else t for t in tables if t.variable not in CONTINUOUS_ORDINAL_SET]

    groups = [
        ("fig08a_eda_frequence_univariee_continues.png", cont_tabs, "Fréquence univariée — Variables continues & ordinales (IC Garwood 95 %)"),
        ("fig08b_eda_frequence_univariee_nominales.png", nom_tabs, "Fréquence univariée — Variables nominales & indicatrices (IC Garwood 95 %)"),
    ]
    paths: list[Path] = []
    for fname, sub_tabs, suptitle in groups:
        ncol = 4
        nrow = max(1, int(np.ceil(len(sub_tabs) / ncol)))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 4.0 * nrow), squeeze=False)
        plt.subplots_adjust(hspace=0.62, wspace=0.28, top=0.84)

        all_hi = np.concatenate([100.0 * t.freq_ci_high for t in sub_tabs])
        y_cap = max(float(np.quantile(all_hi[np.isfinite(all_hi)], 0.92)) * 1.15, 100.0 * lambda_hat * 2.2)

        for idx, tab in enumerate(sub_tabs):
            ax = axes[idx // ncol, idx % ncol]
            x = np.arange(len(tab.labels))
            ax2 = ax.twinx()
            ax2.bar(x, tab.exposure, color=PALETTE["sky"], alpha=0.30, width=0.65)
            ax2.set_ylim(0, float(np.max(tab.exposure)) * 2.5 if len(tab.exposure) else 1.0)
            ax2.set_yticks([])

            f_pct = 100.0 * tab.frequency
            lo_pct = 100.0 * tab.freq_ci_low
            hi_pct = 100.0 * tab.freq_ci_high
            hi_clip = np.minimum(hi_pct, y_cap - 0.25)
            use_line = tab.variable in CONTINUOUS_ORDINAL_SET and tab.variable != "veh_seats"
            ax.errorbar(
                x, np.minimum(f_pct, y_cap - 0.25),
                yerr=[np.maximum(0.0, np.minimum(f_pct, y_cap - 0.25) - lo_pct), np.maximum(0.0, hi_clip - np.minimum(f_pct, y_cap - 0.25))],
                fmt="o",
                color=PALETTE["blue"], ecolor=PALETTE["grey"], capsize=2.5, ms=4.5, lw=1.4, zorder=3,
            )
            if use_line:
                joined = np.array([str(l) != "Missing" for l in tab.labels])
                ax.plot(x[joined], np.minimum(f_pct, y_cap - 0.25)[joined], "-", color=PALETTE["blue"], lw=1.4, zorder=3)
            for xi, hi_v in enumerate(hi_pct):
                if hi_v > y_cap:
                    drop = 0.06 * y_cap if xi > 0 and hi_pct[xi - 1] > y_cap else 0.0
                    ax.annotate(f"↑{hi_v:.0f}%", (xi, y_cap * 0.97 - drop), xytext=(-3 if xi else 3, 0), textcoords="offset points", ha="right" if xi else "left", va="top", bbox=dict(fc="white", ec="none", pad=0.6), zorder=7, fontsize=7.0, fontweight="bold", color=PALETTE["orange"])
            ax.axhline(100 * lambda_hat, color=PALETTE["orange"], lw=1.1, ls="--")
            ax.set_ylim(0.0, y_cap)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            ax.set_xticks(x)
            ax.set_xticklabels([shorten_bin_label(l) for l in tab.labels], rotation=42, ha="right", fontsize=8.2)
            ttl = "veh_years_claim_free (= veh_age hors NA)" if tab.variable == "veh_years_claim_free" else tab.variable
            ax.set_title(ttl, fontsize=10.2)
            if idx % ncol == 0:
                ax.set_ylabel("Fréq. (%)", fontsize=9.2)
            sns.despine(ax=ax)

        for idx in range(len(sub_tabs), nrow * ncol):
            axes[idx // ncol, idx % ncol].set_visible(False)

        handles = [
            Patch(facecolor=PALETTE["sky"], alpha=0.30, label="Exposition (AP, fond plafonné)"),
            Line2D([0], [0], color=PALETTE["blue"], marker="o", lw=1.4, label="Fréquence ± IC Garwood 95 %"),
            Line2D([0], [0], color=PALETTE["orange"], lw=1.2, ls="--", label=f"Portefeuille ({100 * lambda_hat:.2f} %)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=8.8)
        fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.99)
        p_out = Path(out_dir) / fname
        save_figure(fig, str(p_out))
        paths.append(p_out)
    return paths

def plot_fig8b_severity_one_way(
    tables: list[GroupedClaimsTable],
    mean_severity: float,
    out_dir: str | Path,
    *,
    indexed: bool = True,
) -> list[Path]:
    """Trace les planches de sévérité univariée séparées entre variables continues et nominales.

    Args:
        tables: Tableaux de sinistralité agrégés par variable explicative.
        mean_severity: Sévérité moyenne du portefeuille affichée comme référence.
        out_dir: Dossier de sortie où enregistrer les figures.
        indexed: Indique si les montants affichés sont indexés sur l'année de référence.

    Returns:
        Liste des chemins des images générées.
    """
    cont_tabs = [t for t in tables if t.variable in CONTINUOUS_ORDINAL_SET]
    nom_tabs = [_sort_table_by_exposure(t) if t.variable in NOMINAL_VARIABLES else t for t in tables if t.variable not in CONTINUOUS_ORDINAL_SET]

    tag = f"indexée {REFERENCE_YEAR}" if indexed else "nominale"
    groups = [
        ("fig09a_eda_severite_one_way_continues.png", cont_tabs, f"Sévérité univariée ({tag}) — Continues & ordinales (fond : nombre de sinistres)"),
        ("fig09b_eda_severite_one_way_nominales.png", nom_tabs, f"Sévérité univariée ({tag}) — Nominales & indicatrices (fond : nombre de sinistres)"),
    ]
    paths: list[Path] = []
    for fname, sub_tabs, suptitle in groups:
        ncol = 4
        nrow = max(1, int(np.ceil(len(sub_tabs) / ncol)))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 4.0 * nrow), squeeze=False)
        plt.subplots_adjust(hspace=0.62, wspace=0.28, top=0.84)

        all_hi = np.concatenate([t.severity_mean + 1.96 * np.nan_to_num(t.severity_se, nan=0.0) for t in sub_tabs])
        y_cap = max(float(np.quantile(all_hi[np.isfinite(all_hi)], 0.90)) * 1.15, mean_severity * 2.5)

        for idx, tab in enumerate(sub_tabs):
            ax = axes[idx // ncol, idx % ncol]
            x = np.arange(len(tab.labels))
            ax2 = ax.twinx()
            ax2.bar(x, tab.claims, color=PALETTE["sky"], alpha=0.32, width=0.65)
            ax2.set_ylim(0, float(np.max(tab.claims)) * 2.5 if len(tab.claims) and np.max(tab.claims) > 0 else 1.0)
            ax2.set_yticks([])

            means = tab.severity_mean
            se = np.nan_to_num(tab.severity_se, nan=0.0)
            lo = np.maximum(0.0, means - 1.96 * se)
            hi = means + 1.96 * se
            means_c = np.minimum(means, y_cap * 0.97)
            hi_c = np.minimum(hi, y_cap * 0.98)
            use_line = tab.variable in CONTINUOUS_ORDINAL_SET and tab.variable != "veh_seats"

            ax.errorbar(
                x, means_c,
                yerr=[np.maximum(0.0, means_c - lo), np.maximum(0.0, hi_c - means_c)],
                fmt="o",
                color=PALETTE["green"], ecolor=PALETTE["grey"], capsize=2.5, ms=4.5, lw=1.4, zorder=3,
            )
            if use_line:
                joined = np.array([str(l) != "Missing" for l in tab.labels])
                ax.plot(x[joined], means_c[joined], "-", color=PALETTE["green"], lw=1.4, zorder=3)
            ax.plot(x, np.minimum(tab.severity_median, y_cap * 0.97), "D", color=PALETTE["black"], ms=3.5, zorder=4)
            for xi, (mv, hv) in enumerate(zip(means, hi)):
                if hv > y_cap:
                    ax.annotate(f"↑{euro_tick_fmt(hv)}", (xi, y_cap * 0.97), xytext=(-3, 0), textcoords="offset points", ha="right", va="top", fontsize=6.8, fontweight="bold", color=PALETTE["orange"])

            ax.axhline(mean_severity, color=PALETTE["orange"], lw=1.1, ls="--")
            ax.set_ylim(0.0, y_cap)
            ax.yaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            ax.set_xticks(x)
            ax.set_xticklabels([shorten_bin_label(l) for l in tab.labels], rotation=42, ha="right", fontsize=8.2)
            ttl = "veh_years_claim_free (= veh_age hors NA)" if tab.variable == "veh_years_claim_free" else tab.variable
            ax.set_title(ttl, fontsize=10.2)
            if idx % ncol == 0:
                ax.set_ylabel("Sévérité", fontsize=9.2)
            sns.despine(ax=ax)

        for idx in range(len(sub_tabs), nrow * ncol):
            axes[idx // ncol, idx % ncol].set_visible(False)

        handles = [
            Patch(facecolor=PALETTE["sky"], alpha=0.32, label="Nombre de sinistres (fond)"),
            Line2D([0], [0], color=PALETTE["green"], marker="o", lw=1.4, label="Moyenne ± 1,96 erreur-type"),
            Line2D([0], [0], color=PALETTE["black"], marker="D", ls="None", ms=4.5, label="Médiane"),
            Line2D([0], [0], color=PALETTE["orange"], lw=1.2, ls="--", label=f"Moyenne ({mean_severity:,.0f} €)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, fontsize=8.6)
        fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.99)
        p_out = Path(out_dir) / fname
        save_figure(fig, str(p_out))
        paths.append(p_out)
    return paths

def plot_fig11_missing_confounding(results_dict: dict[str, object], out_dir: str | Path) -> Path:
    """Trace l'évolution temporelle et la fréquence conditionnelle des valeurs manquantes.

    Args:
        results_dict: Dictionnaire contenant les tableaux croisés par année et indicateur de valeur manquante.
        out_dir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin de l'image générée.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), sharex="col")
    plt.subplots_adjust(hspace=0.28, wspace=0.26)

    specs = [
        ("year_x_flg_missing_ycf", "flg_missing_ycf (0 = observé, 1 = NA)", {"0": PALETTE["blue"], "1": PALETTE["orange"]}),
        ("year_x_driv_y_add_flg", "driv_y_add_flg (0, 1, manquant)", {"0": PALETTE["blue"], "1": PALETTE["green"], "Missing": PALETTE["orange"]}),
    ]
    for col_idx, (key, title_grp, pal) in enumerate(specs):
        tab = results_dict[key]
        recs = pd.DataFrame(tab.to_records())  # type: ignore[union-attr]
        recs[["year", "level"]] = recs["group"].str.split(" | ", regex=False, expand=True)
        recs["year"] = recs["year"].astype(int)
        yr_tot = recs.groupby("year")["exposure"].transform("sum")
        recs["exp_share"] = 100.0 * recs["exposure"] / np.maximum(yr_tot, 1e-12)

        ax_top, ax_bot = axes[0, col_idx], axes[1, col_idx]
        years = sorted(recs["year"].unique())
        levels = list(dict.fromkeys(recs["level"].tolist()))
        x = np.arange(len(years))

        bottom = np.zeros(len(years))
        for lvl in levels:
            sub = recs[recs["level"] == lvl].set_index("year").reindex(years)
            vals = sub["exp_share"].fillna(0.0).to_numpy()
            ax_top.bar(x, vals, bottom=bottom, color=pal.get(lvl, PALETTE["grey"]), edgecolor="#222222", lw=0.6, label="manquant" if lvl == "Missing" else f"{lvl}")
            bottom += vals
        ax_top.set_ylim(0.0, 116.0)
        ax_top.set_yticks(np.arange(0, 101, 20))
        ax_top.set_ylabel("Part de l'exposition (%)")
        ax_top.set_title(f"Structure de collecte : {title_grp}")
        ax_top.legend(loc="upper right", fontsize=8.0, ncol=len(levels))
        sns.despine(ax=ax_top)

        markers = ["o", "s", "^"]
        for m_idx, lvl in enumerate(levels):
            sub = recs[recs["level"] == lvl].set_index("year").reindex(years)
            f = 100.0 * sub["frequency"].to_numpy(dtype=np.float64)
            lo = 100.0 * sub["freq_ci_low"].to_numpy(dtype=np.float64)
            hi = 100.0 * sub["freq_ci_high"].to_numpy(dtype=np.float64)
            shift = (m_idx - (len(levels) - 1) / 2.0) * 0.08
            ax_bot.errorbar(
                x + shift, f, yerr=[np.maximum(0.0, f - lo), np.maximum(0.0, hi - f)],
                fmt=f"-{markers[m_idx % len(markers)]}", color=pal.get(lvl, PALETTE["grey"]),
                capsize=3, ms=5.5, lw=1.6, label="Manquant" if lvl == "Missing" else f"Modalité {lvl}",
            )
        ax_bot.set_ylim(bottom=0.0)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([str(y) for y in years])
        ax_bot.set_xlabel("Exercice de risque (admi_risk_year)")
        ax_bot.set_ylabel("Fréquence annuelle (%)")
        ax_bot.set_title(f"Fréquence conditionnelle : {title_grp}")
        ax_bot.legend(loc="upper right", fontsize=8.0)
        sns.despine(ax=ax_bot)

    out_p = Path(out_dir) / "fig11_eda_confusion_temporelle_manquants.png"
    save_figure(fig, str(out_p))
    return out_p

def _short_region(lbl: str) -> str:
    """Raccourcit le nom officiel d'une région belge."""
    return {"Région flamande": "Flandre", "Région wallonne": "Wallonie", "Région de Bruxelles-Capitale": "Bruxelles"}.get(lbl, lbl)

def plot_fig10_bi_frequency(tables: list[GroupedClaimsTable], out_dir: str | Path) -> Path:
    """Trace la fréquence univariée en responsabilité civile corporelle par variable explicative.

    Args:
        tables: Tableaux agrégés des sinistres corporels par variable explicative.
        out_dir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin de l'image générée.
    """
    n = len(tables)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.1 * nrow), squeeze=False)
    plt.subplots_adjust(hspace=0.48, wspace=0.30, top=0.88)
    claims_tot = float(tables[0].claims.sum())
    lam = claims_tot / float(tables[0].exposure.sum())
    for idx, tab in enumerate(tables):
        t_use = _sort_table_by_exposure(tab) if tab.variable in ("geo_region_fr", "veh_fuel", "veh_use", "veh_type") else tab
        ax = axes[idx // ncol, idx % ncol]
        x = np.arange(len(t_use.labels))
        f = 100.0 * t_use.frequency
        ax.errorbar(
            x, f, yerr=[np.maximum(0.0, f - 100.0 * t_use.freq_ci_low), np.maximum(0.0, 100.0 * t_use.freq_ci_high - f)],
            fmt="o", color=PALETTE["orange"], ecolor=PALETTE["grey"], capsize=3, ms=5.0,
        )
        ax.axhline(100.0 * lam, color=PALETTE["black"], lw=1.0, ls="--")
        ax.set_ylim(bottom=0.0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{_short_region(age_band_label(lbl))}\n(n={int(k)})" for lbl, k in zip(t_use.labels, t_use.claims)], fontsize=8.4)
        ax.margins(x=0.12)
        ax.set_title(t_use.variable, fontsize=10.2)
        ax.set_ylabel("Fréq. BI (%)", fontsize=9.2)
        sns.despine(ax=ax)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol, idx % ncol].set_visible(False)
    fig.suptitle(
        f"Fréquence corporelle ({int(claims_tot)} sinistres ; moyenne = {100.0 * lam:.3f} % ; IC Garwood 95 %)",
        fontsize=11.5, fontweight="bold",
    )
    out_p = Path(out_dir) / "fig12_eda_frequence_corporelle.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig10b_bi_severity(
    tables: list[GroupedClaimsTable],
    train_ds: PolicyDataset,
    out_dir: str | Path,
) -> Path:
    """Trace la sévérité univariée en responsabilité civile corporelle (BI) par variable explicative.

    Args:
        tables: Tableaux agrégés des sinistres corporels par variable explicative.
        train_ds: Jeu d'entraînement validé (utilisé pour le diagnostic de plafond à 100 000 €).
        out_dir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin de l'image générée.
    """
    n_bi = np.asarray(train_ds.column_array("claim_number_bi"), dtype=np.float64)
    c_bi = np.asarray(train_ds.column_array("claim_amount_bi"), dtype=np.float64)
    hit = np.isfinite(n_bi) & np.isfinite(c_bi) & (n_bi >= 1.0)
    unit_bi = c_bi[hit] / n_bi[hit]
    claims_tot = int(np.sum(n_bi[hit]))
    mean_bi = float(np.sum(c_bi[hit]) / max(claims_tot, 1))
    cap_val = float(np.max(unit_bi)) if unit_bi.size else 0.0
    n_at_cap = int(np.sum(np.abs(unit_bi - cap_val) <= 1e-6)) if unit_bi.size else 0
    share_cap = float(100.0 * np.sum(c_bi[hit][np.abs(unit_bi - cap_val) <= 1e-6]) / max(float(np.sum(c_bi[hit])), 1e-12))

    n = len(tables)
    ncol = 3
    nrow = max(1, int(np.ceil(n / ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.2 * nrow), squeeze=False)
    plt.subplots_adjust(hspace=0.62, wspace=0.30, top=0.84)

    all_hi = np.concatenate([t.severity_mean + 1.96 * np.nan_to_num(t.severity_se, nan=0.0) for t in tables])
    finite_hi = all_hi[np.isfinite(all_hi)]
    y_cap = max(float(np.quantile(finite_hi, 0.92)) * 1.12 if finite_hi.size else mean_bi * 2.5, mean_bi * 2.5)

    for idx, tab in enumerate(tables):
        t_use = _sort_table_by_exposure(tab) if tab.variable in ("geo_region_fr", "veh_fuel", "veh_use", "veh_type") else tab
        ax = axes[idx // ncol, idx % ncol]
        x = np.arange(len(t_use.labels))
        ax2 = ax.twinx()
        ax2.bar(x, t_use.claims, color=PALETTE["sky"], alpha=0.32, width=0.62)
        ax2.set_ylim(0, float(np.max(t_use.claims)) * 2.6 if len(t_use.claims) and np.max(t_use.claims) > 0 else 1.0)
        ax2.set_yticks([])

        means = np.asarray(t_use.severity_mean, dtype=np.float64)
        se = np.nan_to_num(np.asarray(t_use.severity_se, dtype=np.float64), nan=0.0)
        lo = np.maximum(0.0, means - 1.96 * se)
        hi = means + 1.96 * se
        means_c = np.minimum(means, y_cap * 0.96)
        hi_c = np.minimum(hi, y_cap * 0.97)
        meds_c = np.minimum(np.asarray(t_use.severity_median, dtype=np.float64), y_cap * 0.96)

        ax.errorbar(
            x, means_c,
            yerr=[np.maximum(0.0, means_c - lo), np.maximum(0.0, hi_c - means_c)],
            fmt="o", color=PALETTE["green"], ecolor=PALETTE["grey"], capsize=3.0, ms=5.2, lw=1.5, zorder=3,
        )
        ax.plot(x, meds_c, "D", color=PALETTE["black"], ms=4.0, zorder=4)
        for xi, (mv, hv) in enumerate(zip(means, hi)):
            if hv > y_cap:
                ax.annotate(f"↑{euro_tick_fmt(hv)}", (xi, y_cap * 0.97), xytext=(-5, 0), textcoords="offset points", ha="right", va="top", fontsize=7.2, fontweight="bold", color=PALETTE["orange"])

        ax.axhline(mean_bi, color=PALETTE["orange"], lw=1.2, ls="--")
        ax.set_ylim(0.0, y_cap)
        ax.yaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{_short_region(age_band_label(lbl))}\n(n={int(k)})" for lbl, k in zip(t_use.labels, t_use.claims)], fontsize=8.4)
        ax.set_title(t_use.variable, fontsize=10.2)
        if idx % ncol == 0:
            ax.set_ylabel("Sévérité BI (€)", fontsize=9.2)
        sns.despine(ax=ax)

    for idx in range(n, nrow * ncol):
        axes[idx // ncol, idx % ncol].set_visible(False)

    handles = [
        Patch(facecolor=PALETTE["sky"], alpha=0.32, label="Nombre de sinistres BI (fond)"),
        Line2D([0], [0], color=PALETTE["green"], marker="o", lw=1.5, label="Moyenne ± 1,96 erreur-type"),
        Line2D([0], [0], color=PALETTE["black"], marker="D", ls="None", ms=4.5, label="Médiane"),
        Line2D([0], [0], color=PALETTE["orange"], lw=1.2, ls="--", label=f"Moyenne BI ({mean_bi:,.0f} €)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, fontsize=8.8)
    fig.suptitle(
        f"Sévérité corporelle ({claims_tot} sinistres ; moyenne = {mean_bi:,.0f} € ; "
        f"plafond {cap_val:,.0f} € : {n_at_cap} sin. = {share_cap:.1f} % de la charge)",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    out_p = Path(out_dir) / "fig12b_eda_severite_corporelle.png"
    save_figure(fig, str(out_p))
    return out_p
