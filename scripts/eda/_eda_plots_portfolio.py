"""Figures 1 à 4 de l'analyse exploratoire : qualité, structure temporelle, profil d'âge et corrélations."""

from __future__ import annotations

import os

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from actuarial_pricing import (
    DEFAULT_CRAMERS_NUMERIC_FEATURES,
    DEFAULT_NUMERICAL_FEATURES,
    DEFAULT_PCA_FEATURES,
    DRIVER_AGE_CAPPING_BOUNDS,
    VEHICLE_AGE_CAP,
    ModelingPhase,
    PolicyDataset,
    compute_cramers_v_matrix,
    compute_pca_diagnostics,
    compute_pearson_matrix,
    compute_spearman_matrix,
    cumulative_phase_features,
)
from actuarial_pricing.analytics.exposure import _garwood_interval
from actuarial_pricing.preprocessing import QuantileClipper

from _eda_style import OKABE_ITO, YEAR_PALETTE, save_figure

_INTEGER_HIST_COLUMNS = frozenset({"driv_m_age", "veh_age", "cont_seniority"})


def plot_fig1_data_quality(
    df: pd.DataFrame,
    out_dir: str,
    veh_bounds: dict[str, tuple[int | float, int | float]] | None = None,
) -> None:
    """Trace la grille 2x3 d'audit des valeurs manquantes et des distributions numériques."""
    fig = plt.figure(figsize=(15.5, 9.4))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1.15], hspace=0.40, wspace=0.28)

    ax_miss = fig.add_subplot(gs[0, 0])
    all_phase_features = cumulative_phase_features(ModelingPhase.PHASE_3_GEOGRAPHIC)
    cols_present = [c for c in all_phase_features if c in df.columns]
    miss_pct = (df[cols_present].isna().mean() * 100).sort_values(ascending=True)
    miss_display = miss_pct.tail(8)

    y_pos = np.arange(len(miss_display))
    colors = [OKABE_ITO["orange"] if v > 15 else OKABE_ITO["blue"] for v in miss_display.values]
    ax_miss.hlines(y=y_pos, xmin=0, xmax=miss_display.values, color=colors, linewidth=2.4)
    ax_miss.scatter(miss_display.values, y_pos, color=colors, s=55, zorder=3)
    for i, (col_name, v) in enumerate(miss_display.items()):
        extra = ""
        if col_name == "veh_years_claim_free" and "admi_risk_year" in df.columns:
            na_21 = df.loc[df["admi_risk_year"] == 2021, col_name].isna().mean() * 100
            na_22_24 = df.loc[df["admi_risk_year"] > 2021, col_name].isna().mean() * 100
            extra = f" (21: {na_21:.0f}% | 22-24: {na_22_24:.0f}%)"
        elif col_name == "driv_y_add_flg" and "admi_risk_year" in df.columns:
            na_21 = df.loc[df["admi_risk_year"] == 2021, col_name].isna().mean() * 100
            na_24 = df.loc[df["admi_risk_year"] == 2024, col_name].isna().mean() * 100
            extra = f" (21: {na_21:.0f}% | 24: {na_24:.0f}%)"
        elif col_name == "driv_y_age" and "driv_y_add_flg" in df.columns:
            na_flg1 = df.loc[df["driv_y_add_flg"] == 1, col_name].isna().mean() * 100
            extra = f" (si flg=1: {na_flg1:.1f}%)"
        ax_miss.text(v + 1.2, i, f"{v:.1f}%{extra}", va="center", fontsize=7.8, fontweight="bold")
    ax_miss.set_yticks(y_pos)
    ax_miss.set_yticklabels(miss_display.index)
    ax_miss.set_xlim(0, max(118, miss_display.max() * 1.48))
    ax_miss.set_xlabel("Proportion de valeurs manquantes (%)")
    ax_miss.set_title("A. Audit des valeurs manquantes (Train)")
    sns.despine(ax=ax_miss)

    vb = veh_bounds or {}
    num_specs = [
        ("driv_m_age", "B. Âge conducteur principal (driv_m_age)", "Âge (années)", OKABE_ITO["blue"], DRIVER_AGE_CAPPING_BOUNDS),
        ("veh_age", "C. Âge du véhicule (veh_age)", "Âge (années)", OKABE_ITO["green"], (0, VEHICLE_AGE_CAP)),
        ("veh_value", "D. Valeur véhicule (arrondie 1 000 €)", "Valeur (€)", OKABE_ITO["purple"], vb.get("veh_value")),
        ("veh_power", "E. Puissance moteur (pics de discrétisation kW)", "Puissance (kW)", OKABE_ITO["orange"], vb.get("veh_power")),
        ("cont_seniority", "F. Ancienneté du contrat (cont_seniority)", "Ancienneté (années)", OKABE_ITO["sky"], None),
    ]
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    for (col, title, xlabel, color, bounds), (r, c) in zip(num_specs, positions):
        ax = fig.add_subplot(gs[r, c])
        if col not in df.columns or df[col].dropna().empty:
            ax.text(0.5, 0.5, f"Colonne '{col}' absente", ha="center", va="center")
            continue

        series = df[col].dropna()
        p998 = float(series.quantile(0.998))
        is_truncated = float(series.max()) > p998 * 1.5
        if is_truncated:
            clip_hi = max(p998, float(bounds[1]) * 1.06 if bounds else p998)
            plot_series = series[series <= clip_hi]
            xlabel_full = f"{xlabel} [affiché <= P99,8 ({p998:,.0f}) ; max={series.max():,.0f}]"
        else:
            plot_series = series
            xlabel_full = xlabel

        if col in _INTEGER_HIST_COLUMNS:
            sns.histplot(plot_series, discrete=True, kde=True, color=color, edgecolor="white", alpha=0.65, ax=ax)
        else:
            sns.histplot(plot_series, bins=40, kde=True, color=color, edgecolor="white", alpha=0.65, ax=ax)
        med = float(series.median())
        q99 = float(series.quantile(0.99))
        ax.axvline(med, color=OKABE_ITO["black"], linestyle="--", lw=1.3, label=f"Médiane : {med:,.0f}")
        ax.axvline(q99, color=OKABE_ITO["orange"], linestyle=":", lw=1.5, label=f"P99 : {q99:,.0f}")
        if bounds:
            if plot_series.min() < bounds[0]:
                ax.axvspan(plot_series.min(), bounds[0], color="#FFDCDC", alpha=0.45)
            if plot_series.max() > bounds[1]:
                ax.axvspan(bounds[1], plot_series.max(), color="#FFDCDC", alpha=0.45, label=f"Écrêtement [{bounds[0]}, {bounds[1]}]")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.set_title(title)
        ax.set_xlabel(xlabel_full)
        ax.set_ylabel("Nombre de polices")
        leg_loc = "upper left" if col == "driv_m_age" else "upper right"
        ax.legend(loc=leg_loc, fontsize=7.8)
        sns.despine(ax=ax)

    save_figure(fig, os.path.join(out_dir, "fig1_eda_qualite_et_bornes.png"))


def plot_fig2_categorical_and_temporal(df: pd.DataFrame, out_dir: str) -> None:
    """Trace la grille 2x2 de répartition temporelle (polices vs exposition) et catégorielle."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2))
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    ax = axes[0, 0]
    yr_s = df["admi_risk_year"].dropna().astype(int)
    pol_shares = yr_s.value_counts(normalize=True).sort_index() * 100.0
    exp_by_yr = df.groupby(yr_s)["admi_risk_exposure"].sum().reindex(pol_shares.index)
    exp_shares = exp_by_yr / float(exp_by_yr.sum()) * 100.0

    x_yr = np.arange(len(pol_shares))
    w = 0.36
    b_pol = ax.bar(
        x_yr - w / 2,
        pol_shares.values,
        width=w,
        color=OKABE_ITO["blue"],
        edgecolor="#222222",
        alpha=0.88,
        label="Part des polices (%)",
    )
    b_exp = ax.bar(
        x_yr + w / 2,
        exp_shares.values,
        width=w,
        color=OKABE_ITO["green"],
        edgecolor="#222222",
        alpha=0.88,
        label="Part de l'exposition acquise (%)",
    )
    for b in list(b_pol) + list(b_exp):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=8.0)
    ax.set_xticks(x_yr)
    ax.set_xticklabels(pol_shares.index.astype(str))
    ax.set_ylim(0, max(float(pol_shares.max()), float(exp_shares.max())) * 1.25)
    ax.set_ylabel("Part du portefeuille d'entraînement (%)")
    ax.set_xlabel("Année d'observation (admi_risk_year)")
    ax.set_title("A. Répartition temporelle : polices vs exposition acquise (2021-2024)")
    ax.legend(loc="upper right", fontsize=8.5)
    sns.despine(ax=ax)

    ax = axes[0, 1]
    make_exp = (
        df.groupby(df["veh_make"].fillna("Missing"))["admi_risk_exposure"].sum()
        / df["admi_risk_exposure"].sum() * 100
    ).nlargest(12).sort_values(ascending=True)
    y_pos = np.arange(len(make_exp))
    ax.barh(y_pos, make_exp.values, color=OKABE_ITO["blue"], height=0.68, edgecolor="#222222", alpha=0.85)
    for i, v in enumerate(make_exp.values):
        ax.text(v + 0.3, i, f"{v:.2f} %", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([str(m).capitalize() for m in make_exp.index])
    ax.set_xlim(0, make_exp.max() * 1.18)
    ax.set_xlabel("Part de l'exposition acquise (%)")
    ax.set_title("B. Parts d'exposition par constructeur (veh_make)")
    sns.despine(ax=ax)

    ax = axes[1, 0]
    fuel_yr = pd.crosstab(df["veh_fuel"], yr_s, normalize="columns") * 100
    fuel_order = fuel_yr.mean(axis=1).sort_values(ascending=False).index
    fuel_yr = fuel_yr.loc[fuel_order]
    x = np.arange(len(fuel_order))
    years = sorted(fuel_yr.columns)
    width = 0.8 / max(len(years), 1)
    for idx, yr in enumerate(years):
        offset = (idx - (len(years) - 1) / 2) * width
        ax.bar(
            x + offset,
            fuel_yr[yr],
            width=width,
            label=str(yr),
            color=YEAR_PALETTE.get(yr, OKABE_ITO["grey"]),
            edgecolor="#222222",
            linewidth=0.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(f).capitalize() for f in fuel_order])
    ax.set_ylabel("Part intra-annuelle (%)")
    ax.set_title("C. Évolution du type de carburant (veh_fuel) de 2021 à 2024")
    ax.legend(title="Année")
    sns.despine(ax=ax)

    ax = axes[1, 1]
    use_type = pd.crosstab(df["veh_use"].fillna("Missing"), df["veh_type"].fillna("Missing"), normalize="all") * 100
    use_type = use_type.loc[use_type.sum(axis=1).sort_values(ascending=True).index]
    use_type.plot(
        kind="barh",
        stacked=False,
        color=[OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"]][: use_type.shape[1]],
        edgecolor="#222222",
        ax=ax,
        width=0.68,
    )
    if "veh_seats" in df.columns:
        seats = df["veh_seats"].dropna()
        s5_pct = (df["veh_seats"] == 5).mean() * 100.0
        s23_van_pct = (df.loc[df["veh_type"] == "van", "veh_seats"].isin([2, 3])).mean() * 100.0
        ax.text(
            0.97,
            0.18,
            f"Audit veh_seats ({int(seats.min())}-{int(seats.max())} places) :\n"
            f"- 5 places : {s5_pct:.1f}% des polices\n- Vans en 2-3 places : {s23_van_pct:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
        )
    ax.set_xlabel("Part du portefeuille (%)")
    ax.set_ylabel("Usage déclaré (veh_use)")
    ax.set_title("D. Croisement usage (veh_use), carrosserie (veh_type) & places (veh_seats)")
    ax.legend(title="veh_type")
    sns.despine(ax=ax)

    save_figure(fig, os.path.join(out_dir, "fig2_eda_categories_et_temps.png"))


plot_fig2_categorical_temporal = plot_fig2_categorical_and_temporal


def plot_fig3_actuarial_age_profile(df: pd.DataFrame, out_dir: str) -> None:
    """Trace la fréquence empirique (IC exact de Garwood à 95 %) et l'exposition par tranche d'âge."""
    age_bins = [17, 21, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75, 120]
    age_labels = [
        "[18,21)", "[21,25)", "[25,30)", "[30,35)", "[35,40)", "[40,45)",
        "[45,50)", "[50,55)", "[55,60)", "[60,65)", "[65,75)", "[75,80+]",
    ]
    df_age = df.dropna(subset=["driv_m_age", "admi_risk_year", "admi_risk_exposure"]).copy()
    df_age["admi_risk_year"] = df_age["admi_risk_year"].astype(int)
    df_age["age_band"] = pd.cut(df_age["driv_m_age"].clip(18, 100), bins=age_bins, labels=age_labels, right=False)

    agg = (
        df_age.groupby(["age_band", "admi_risk_year"], observed=False)
        .agg(exposure_sum=("admi_risk_exposure", "sum"), claims_tot=("claim_number", "sum"))
        .reset_index()
    )
    exp_arr = agg["exposure_sum"].to_numpy(dtype=np.float64)
    clm_arr = agg["claims_tot"].to_numpy(dtype=np.float64)
    agg["freq_tot"] = np.where(exp_arr > 0, (clm_arr / exp_arr) * 100.0, np.nan)
    ci_lo, ci_hi = _garwood_interval(clm_arr, exp_arr)
    agg["ci_low_pct"] = ci_lo * 100.0
    agg["ci_high_pct"] = ci_hi * 100.0

    fig = plt.figure(figsize=(14, 8.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.55, 1], hspace=0.14)
    ax_freq = fig.add_subplot(gs[0])
    ax_exp = fig.add_subplot(gs[1], sharex=ax_freq)

    years = sorted(agg["admi_risk_year"].dropna().unique())
    x = np.arange(len(age_labels))
    bar_w = 0.8 / max(len(years), 1)
    y_cap = 16.5
    max_ci_young = float(agg.loc[agg["age_band"] == "[18,21)", "ci_high_pct"].max())

    for idx, yr in enumerate(years):
        sub = agg[agg["admi_risk_year"] == yr].set_index("age_band").reindex(age_labels)
        color = YEAR_PALETTE.get(yr, OKABE_ITO["blue"])
        offset = (idx - (len(years) - 1) / 2) * bar_w
        f_vals = sub["freq_tot"].to_numpy(dtype=np.float64)
        lo_vals = sub["ci_low_pct"].to_numpy(dtype=np.float64)
        hi_vals = np.minimum(sub["ci_high_pct"].to_numpy(dtype=np.float64), y_cap - 0.25)

        ax_freq.errorbar(
            x + offset * 0.45,
            f_vals,
            yerr=[np.maximum(0.0, f_vals - lo_vals), np.maximum(0.0, hi_vals - f_vals)],
            fmt="-o",
            color=color,
            label=f"{yr}",
            capsize=2.5,
            markersize=5.5,
            linewidth=1.6,
            alpha=0.9,
        )
        ax_exp.bar(
            x + offset,
            sub["exposure_sum"],
            width=bar_w,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            alpha=0.85,
            label=f"{yr}",
        )

    ax_freq.set_ylim(0.0, y_cap)
    if np.isfinite(max_ci_young) and max_ci_young > y_cap:
        ax_freq.annotate(
            f"IC Garwood [18,21) tronqué\n(borne sup. max = {max_ci_young:.1f} %)",
            xy=(0.0, y_cap - 0.3),
            xytext=(0.85, y_cap - 2.3),
            fontsize=8.0,
            fontweight="bold",
            color=OKABE_ITO["black"],
            arrowprops=dict(arrowstyle="->", color=OKABE_ITO["grey"], lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9FA", ec="#CCCCCC"),
        )
    ax_freq.set_ylabel("Fréquence annualisée (%)\n[Sinistres / Exposition]")
    ax_freq.set_title("A. Fréquence empirique par tranche d'âge et par année (IC exact de Poisson Garwood à 95 %)")
    ax_freq.legend(title="admi_risk_year", loc="upper right", ncol=len(years))
    plt.setp(ax_freq.get_xticklabels(), visible=False)
    sns.despine(ax=ax_freq)

    ax_exp.set_xticks(x)
    ax_exp.set_xticklabels(age_labels, rotation=0)
    ax_exp.set_xlabel("Tranche d'âge du conducteur principal (driv_m_age, années)")
    ax_exp.set_ylabel("Exposition acquise\n(Années-Police)")
    ax_exp.set_title("B. Volume d'exposition au risque (poids d'offset) par tranche d'âge et année")
    sns.despine(ax=ax_exp)

    save_figure(fig, os.path.join(out_dir, "fig3_eda_profil_age_exposition.png"))


def plot_fig4_correlations(train_ds: PolicyDataset, df: pd.DataFrame, out_dir: str) -> None:
    """Grille 2x2 de colinéarité : Pearson pondéré, Spearman pondéré, V de Cramér et ACP pondérée."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.0))
    plt.subplots_adjust(hspace=0.34, wspace=0.30)

    num_cols = [c for c in DEFAULT_NUMERICAL_FEATURES if c != "veh_years_claim_free" and c in df.columns]
    pearson_res = compute_pearson_matrix(train_ds, columns=num_cols, weights="exposure")
    spearman_res = compute_spearman_matrix(train_ds, columns=num_cols, weights="exposure")
    pearson_corr = pd.DataFrame(pearson_res.matrix, index=pearson_res.feature_names, columns=pearson_res.feature_names)
    spearman_corr = pd.DataFrame(spearman_res.matrix, index=spearman_res.feature_names, columns=spearman_res.feature_names)
    mask_num = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)

    ax_pear = axes[0, 0]
    sns.heatmap(
        pearson_corr, mask=mask_num, cmap="RdBu_r", vmin=-1.0, vmax=1.0, center=0.0,
        annot=True, fmt=".2f", square=True, linewidths=0.6, annot_kws={"size": 8},
        cbar_kws={"label": "r de Pearson", "shrink": 0.80}, ax=ax_pear,
    )
    ax_pear.set_title("A. Pearson (r), pondéré par l'exposition\n[Sensible aux valeurs extrêmes et relations linéaires]")

    ax_spear = axes[0, 1]
    sns.heatmap(
        spearman_corr, mask=mask_num, cmap="RdBu_r", vmin=-1.0, vmax=1.0, center=0.0,
        annot=True, fmt=".2f", square=True, linewidths=0.6, annot_kws={"size": 8},
        cbar_kws={"label": "rho de Spearman", "shrink": 0.80}, ax=ax_spear,
    )
    ax_spear.set_title("B. Spearman (rho_S), pondéré par l'exposition\n[Robuste aux queues lourdes et relations monotones]")

    ax_cat = axes[1, 0]
    flag_cols = [c for c in ("flg_missing_ycf", "flg_driv_m_age", "flg_veh_age") if c in df.columns]
    cramer_res = compute_cramers_v_matrix(
        train_ds, n_bins=5, extra_arrays={c: df[c].to_numpy() for c in flag_cols},
    )
    cramer_labels = [f"{name}_bin" if name in DEFAULT_CRAMERS_NUMERIC_FEATURES else name for name in cramer_res.feature_names]
    cramer_mat = pd.DataFrame(cramer_res.matrix, index=cramer_labels, columns=cramer_labels)
    mask_cat = np.triu(np.ones_like(cramer_mat, dtype=bool), k=1)
    sns.heatmap(
        cramer_mat, mask=mask_cat, cmap="YlGnBu", vmin=0.0, vmax=1.0,
        annot=True, fmt=".2f", square=True, linewidths=0.6, annot_kws={"size": 7.5},
        cbar_kws={"label": "V de Cramér", "shrink": 0.80}, ax=ax_cat,
    )
    ax_cat.set_title("C. V de Cramér\n[Catégorielles, année, indicatrices + continues en 5 quantiles]")

    ax_pca = axes[1, 1]
    pca_cols = [c for c in DEFAULT_PCA_FEATURES if c in df.columns]
    if train_ds.size() > 50 and pca_cols:
        clipped_ds = QuantileClipper().fit(train_ds).transform_dataset(train_ds)
        pca_res = compute_pca_diagnostics(clipped_ds, columns=pca_cols, weights="exposure")
        loadings = pca_res["loadings"]
        var_exp = pca_res["explained_variance_ratio"][:2] * 100.0

        circle = plt.Circle((0, 0), 1.0, color="#888888", fill=False, linestyle="--", linewidth=1.0)
        ax_pca.add_artist(circle)
        ax_pca.axhline(0, color="#CCCCCC", lw=0.8)
        ax_pca.axvline(0, color="#CCCCCC", lw=0.8)

        label_specs: dict[str, tuple[float, float, str]] = {
            "veh_power": (0.0, 0.09, "center"),
            "veh_value": (0.04, -0.09, "center"),
            "veh_weight": (0.0, 0.09, "center"),
            "veh_age": (-0.04, -0.08, "center"),
            "driv_m_age": (-0.12, 0.04, "right"),
            "cont_seniority": (0.12, -0.11, "left"),
        }
        for idx, col_name in enumerate(pca_cols):
            x_v, y_v = float(loadings[idx, 0]), float(loadings[idx, 1])
            ax_pca.arrow(
                0, 0, x_v, y_v, head_width=0.038, head_length=0.038,
                fc=OKABE_ITO["blue"], ec=OKABE_ITO["blue"], lw=1.6, length_includes_head=True,
            )
            dx, dy, h_align = label_specs.get(col_name, (0.0, 0.0, "center"))
            ax_pca.text(
                x_v * 1.05 + dx, y_v * 1.05 + dy, col_name,
                fontsize=8.5, fontweight="bold", ha=h_align, va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#DDDDDD", alpha=0.9),
            )

        ax_pca.set_xlim(-1.32, 1.32)
        ax_pca.set_ylim(-1.32, 1.32)
        ax_pca.set_aspect("equal")
        ax_pca.set_xlabel(f"Axe Principal 1 ({var_exp[0]:.1f} % de variance pondérée)")
        ax_pca.set_ylabel(f"Axe Principal 2 ({var_exp[1]:.1f} % de variance pondérée)")
        ax_pca.set_title("D. Cercle des corrélations (ACP normée pondérée par l'exposition)\n[Orthogonalité bloc Véhicule vs bloc Conducteur]")

    save_figure(fig, os.path.join(out_dir, "fig4_eda_colinearite_spearman_cramer_acp.png"))


plot_fig4_collinearity_and_pca = plot_fig4_correlations
