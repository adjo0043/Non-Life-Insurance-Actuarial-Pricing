"""Génère les figures exploratoires du portefeuille : qualité des données, répartition temporelle, profil d'âge et colinéarité."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.spatial.distance as ssd
import seaborn as sns

from actuarial_pricing import (
    DEFAULT_CRAMERS_CATEGORICAL_FEATURES,
    DEFAULT_CRAMERS_NUMERIC_FEATURES,
    DEFAULT_NUMERICAL_FEATURES,
    DRIVER_AGE_CAPPING_BOUNDS,
    VEHICLE_AGE_CAP,
    ModelingPhase,
    PolicyDataset,
    compute_cramers_v_matrix,
    compute_spearman_matrix,
    cumulative_phase_features,
)
from actuarial_pricing.analytics.exposure import _garwood_interval
from actuarial_pricing.preprocessing import QuantileClipper

from _eda_style import B_LICENCE_MAX_MASS_KG, PALETTE, YEAR_STYLES, save_figure

def plot_fig1_data_quality(
    df: pd.DataFrame,
    out_dir: str | Path,
    veh_bounds: dict[str, tuple[int | float, int | float]] | None = None,
) -> Path:
    """Trace la grille d'audit des valeurs manquantes et des distributions numériques du portefeuille.

    Args:
        df: Tableau des polices de l'échantillon d'apprentissage.
        out_dir: Dossier de sortie où enregistrer la figure.
        veh_bounds: Bornes d'écrêtement optionnelles par caractéristique véhicule.

    Returns:
        Chemin de l'image générée.
    """
    fig = plt.figure(figsize=(17.5, 9.2))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.0, 1.08], hspace=0.42, wspace=0.30)

    ax_miss = fig.add_subplot(gs[0, 0])
    all_feats = cumulative_phase_features(ModelingPhase.PHASE_3_GEOGRAPHIC)
    cols_present = [c for c in all_feats if c in df.columns]
    miss_pct = (df[cols_present].isna().mean() * 100.0).sort_values(ascending=True)
    miss_disp = miss_pct[miss_pct > 0.0]

    if miss_disp.empty:
        ax_miss.text(0.5, 0.5, "Aucune valeur manquante\nsur l'échantillon train", ha="center", va="center", fontsize=10)
        ax_miss.set_xticks([])
        ax_miss.set_yticks([])
    else:
        y_pos = np.arange(len(miss_disp))
        colors = [PALETTE["orange"] if v > 15 else PALETTE["blue"] for v in miss_disp.values]
        ax_miss.hlines(y=y_pos, xmin=0, xmax=miss_disp.values, color=colors, linewidth=2.6)
        ax_miss.scatter(miss_disp.values, y_pos, color=colors, s=65, zorder=3)
        for i, (col_name, v) in enumerate(miss_disp.items()):
            extra = ""
            if col_name == "driv_y_age" and "driv_y_add_flg" in df.columns:
                na_flg1 = df.loc[df["driv_y_add_flg"] == 1, col_name].isna().mean() * 100.0
                extra = f" ({na_flg1:.0f} % si flg = 1)"
            ax_miss.text(v + 3.5 if v <= 60 else v, i if v <= 60 else i + 0.17, f"{v:.1f}%{extra}", ha="left" if v <= 60 else "right", va="center", fontsize=8.6, fontweight="bold")
        ax_miss.set_yticks(y_pos)
        ax_miss.set_yticklabels(miss_disp.index, fontsize=8.8)
        ax_miss.set_ylim(-0.5, len(miss_disp) - 0.3)
        ax_miss.set_xlim(0, max(118.0, float(miss_disp.max()) * 1.45))
        ax_miss.set_xlabel("Proportion de NA (%)")
    ax_miss.set_title("A. Valeurs manquantes (Train)")
    sns.despine(ax=ax_miss)

    vb = veh_bounds or {}
    specs = [
        ("driv_m_age", "B. Âge conducteur (driv_m_age)", "Âge (ans)", PALETTE["blue"], DRIVER_AGE_CAPPING_BOUNDS, True, None),
        ("veh_age", "C. Âge du véhicule (veh_age)", "Âge (ans)", PALETTE["green"], (0, VEHICLE_AGE_CAP), True, None),
        ("veh_weight", "D. Poids véhicule (veh_weight)", "Poids (kg)", PALETTE["purple"], vb.get("veh_weight"), False, B_LICENCE_MAX_MASS_KG),
        ("veh_value", "E. Valeur véhicule (arrondie 1 000 €)", "Valeur (€)", PALETTE["sky"], vb.get("veh_value"), False, None),
        ("veh_power", "F. Puissance moteur (kW)", "Puissance (kW)", PALETTE["orange"], vb.get("veh_power"), False, None),
        ("cont_seniority", "G. Ancienneté contrat", "Ancienneté (ans)", PALETTE["blue"], None, True, None),
        ("admi_risk_exposure", "H. Exposition brute (admi_risk_exposure)", "Exposition (AP)", PALETTE["green"], None, False, None),
    ]
    positions = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]

    for (col, title, xlabel, color, bounds, is_discrete, ref_line), (r, c) in zip(specs, positions):
        ax = fig.add_subplot(gs[r, c])
        if col not in df.columns or df[col].dropna().empty:
            ax.text(0.5, 0.5, f"Colonne '{col}' absente", ha="center", va="center")
            continue

        series = df[col].dropna()
        p998 = float(series.quantile(0.998))
        if col != "admi_risk_exposure" and float(series.max()) > p998 * 1.5:
            clip_hi = max(p998, float(bounds[1]) * 1.06 if bounds else p998)
            plot_s = series[series <= clip_hi]
            xlabel_full = f"{xlabel} [<= P99,8 ; max={series.max():,.0f}]"
        else:
            plot_s = series
            xlabel_full = xlabel

        if is_discrete:
            sns.histplot(plot_s, discrete=True, kde=False, color=color, edgecolor="white", alpha=0.72, ax=ax)
        else:
            sns.histplot(plot_s, bins=36, kde=False, color=color, edgecolor="white", alpha=0.72, ax=ax)

        med = float(series.median())
        q99 = float(series.quantile(0.99))
        fmt_num = "{:,.2f}" if col == "admi_risk_exposure" else "{:,.0f}"
        ax.axvline(med, color=PALETTE["black"], ls="--", lw=1.3, label=f"Médiane : {fmt_num.format(med)}")
        if col != "admi_risk_exposure":
            ax.axvline(q99, color=PALETTE["orange"], ls=":", lw=1.5, label=f"P99 : {fmt_num.format(q99)}")
        if ref_line is not None:
            ax.axvline(ref_line, color=PALETTE["black"], ls="-.", lw=1.2, label=f"Permis B ({ref_line:,.0f} kg)")

        if bounds:
            labeled_clip = False
            if plot_s.min() < bounds[0]:
                ax.axvspan(
                    plot_s.min(), bounds[0], facecolor="#E5E5E5", edgecolor="#666666",
                    hatch="//", alpha=0.65, label=f"Écrêtement [{bounds[0]:,}, {bounds[1]:,}]",
                )
                ax.axvline(bounds[0], color="#444444", ls="--", lw=1.0)
                labeled_clip = True
            if plot_s.max() > bounds[1]:
                ax.axvspan(
                    bounds[1], plot_s.max(), facecolor="#E5E5E5", edgecolor="#666666",
                    hatch="//", alpha=0.65, label=None if labeled_clip else f"Écrêtement [{bounds[0]:,}, {bounds[1]:,}]",
                )
                ax.axvline(bounds[1], color="#444444", ls="--", lw=1.0)

        if col == "veh_value":
            ax.set_xticks([0, 50_000, 100_000, 150_000])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.set_title(title, fontsize=10.6)
        ax.set_xlabel(xlabel_full, fontsize=9.2)
        ax.set_ylabel("Polices", fontsize=9.2)
        ax.legend(loc="upper left" if col in ("driv_m_age", "admi_risk_exposure") else "upper right", fontsize=8.2)
        sns.despine(ax=ax)

    out_p = Path(out_dir) / "fig01_eda_qualite_et_bornes.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig2_categorical_and_temporal(
    df: pd.DataFrame,
    out_dir: str | Path,
    geo_df: pd.DataFrame | None = None,
) -> Path:
    """Trace la répartition temporelle, catégorielle et régionale de l'exposition du portefeuille.

    Args:
        df: Tableau des polices de l'échantillon d'apprentissage.
        out_dir: Dossier de sortie où enregistrer la figure.
        geo_df: Tableau géographique optionnel fournissant la région par police.

    Returns:
        Chemin de l'image générée.
    """
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6))
    plt.subplots_adjust(hspace=0.40, wspace=0.30)

    ax = axes[0, 0]
    yr_s = df["admi_risk_year"].dropna().astype(int)
    pol_shares = yr_s.value_counts(normalize=True).sort_index() * 100.0
    exp_by_yr = df.groupby(yr_s)["admi_risk_exposure"].sum().reindex(pol_shares.index)
    exp_shares = exp_by_yr / float(exp_by_yr.sum()) * 100.0
    x_yr = np.arange(len(pol_shares))
    w = 0.36
    b1 = ax.bar(x_yr - w / 2, pol_shares.values, width=w, color=PALETTE["blue"], edgecolor="#222222", label="Part polices (%)")
    b2 = ax.bar(x_yr + w / 2, exp_shares.values, width=w, color=PALETTE["green"], edgecolor="#222222", label="Part exposition (%)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x_yr)
    ax.set_xticklabels(pol_shares.index.astype(str))
    ax.set_ylim(0, max(float(pol_shares.max()), float(exp_shares.max())) * 1.24)
    ax.set_ylabel("Part (%)")
    ax.set_title("A. Répartition temporelle (2021–2024)")
    ax.legend(loc="upper right", fontsize=8.0)
    sns.despine(ax=ax)

    # Évite une barre « Autres » à 0 % si tous les constructeurs tiennent dans le top 12
    ax = axes[0, 1]
    all_makes = (
        df.groupby(df["veh_make"].fillna("Missing"))["admi_risk_exposure"].sum()
        / df["admi_risk_exposure"].sum() * 100.0
    ).sort_values(ascending=False)
    n_makes = len(all_makes)
    if n_makes > 12:
        top_makes = all_makes.iloc[:12]
        top_cov = float(top_makes.sum())
        autres_val = max(0.0, 100.0 - top_cov)
        plot_makes = pd.concat([top_makes, pd.Series({f"Autres ({n_makes - 12})": autres_val})]).iloc[::-1]
        make_title = f"B. Constructeurs (Top 12 = {top_cov:.1f} % + Autres)"
    else:
        plot_makes = all_makes.iloc[::-1]
        make_title = f"B. Constructeurs ({n_makes} constructeurs = 100 %)"
    y_m = np.arange(len(plot_makes))
    cols_m = [PALETTE["grey"] if str(idx).startswith("Autres") else PALETTE["blue"] for idx in plot_makes.index]
    ax.barh(y_m, plot_makes.values, color=cols_m, height=0.70, edgecolor="#222222", alpha=0.88)
    for i, v in enumerate(plot_makes.values):
        ax.text(v + 0.25, i, f"{v:.1f} %", va="center", fontsize=7.8, fontweight="bold")
    ax.set_yticks(y_m)
    ax.set_yticklabels([str(m).capitalize() for m in plot_makes.index], fontsize=8.2)
    ax.set_xlim(0, float(plot_makes.max()) * 1.22)
    ax.set_xlabel("Part de l'exposition (%)")
    ax.set_title(make_title)
    sns.despine(ax=ax)

    ax = axes[0, 2]
    fuel_yr = pd.crosstab(df["veh_fuel"], yr_s, normalize="columns") * 100.0
    fuel_order = fuel_yr.mean(axis=1).sort_values(ascending=False).index
    fuel_yr = fuel_yr.loc[fuel_order]
    x_f = np.arange(len(fuel_order))
    years = sorted(fuel_yr.columns)
    width = 0.8 / max(len(years), 1)
    for idx, yr in enumerate(years):
        st = YEAR_STYLES.get(yr, {"color": PALETTE["grey"], "hatch": ""})
        offset = (idx - (len(years) - 1) / 2) * width
        ax.bar(
            x_f + offset, fuel_yr[yr], width=width, label=str(yr),
            color=st["color"], hatch=st["hatch"], edgecolor="#222222", linewidth=0.6,
        )
    ax.set_xticks(x_f)
    ax.set_xticklabels([str(f).capitalize() for f in fuel_order], rotation=20, ha="right")
    ax.set_ylabel("Part intra-annuelle (%)")
    ax.set_title("C. Évolution carburant (2021–2024)")
    ax.legend(title="Année", fontsize=8.0)
    sns.despine(ax=ax)

    ax = axes[1, 0]
    use_type = pd.crosstab(df["veh_use"].fillna("Missing"), df["veh_type"].fillna("Missing"), normalize="all") * 100.0
    use_type = use_type.loc[use_type.sum(axis=1).sort_values(ascending=True).index]
    use_type.plot(
        kind="barh", stacked=False,
        color=[PALETTE["blue"], PALETTE["orange"], PALETTE["green"]][: use_type.shape[1]],
        edgecolor="#222222", ax=ax, width=0.68,
    )
    ax.set_xlabel("Part du portefeuille (%)")
    ax.set_ylabel("Usage (veh_use)")
    ax.set_title("D. Croisement usage x carrosserie")
    ax.legend(title="veh_type", fontsize=8.0)
    sns.despine(ax=ax)

    ax = axes[1, 1]
    seats_grp = df["veh_seats"].fillna(-1).astype(int).astype(str)
    seats_ct = pd.crosstab(seats_grp, df["veh_type"].fillna("Missing"), normalize="all") * 100.0
    seats_ct = seats_ct.loc[seats_ct.sum(axis=1).sort_values(ascending=False).index]
    seats_ct.plot(
        kind="bar", stacked=True,
        color=[PALETTE["blue"], PALETTE["orange"], PALETTE["green"]][: seats_ct.shape[1]],
        edgecolor="#222222", ax=ax, width=0.62,
    )
    ax.set_xlabel("Nombre de places (veh_seats)")
    ax.set_ylabel("Part du portefeuille (%)")
    ax.set_title("E. Répartition des places (veh_seats x veh_type)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="veh_type", fontsize=8.0)
    sns.despine(ax=ax)

    ax = axes[1, 2]
    if geo_df is not None and "geo_region_fr" in geo_df.columns:
        reg_exp = (
            df.assign(reg=geo_df["geo_region_fr"].fillna("Missing").to_numpy())
            .groupby("reg")["admi_risk_exposure"].sum()
            / df["admi_risk_exposure"].sum() * 100.0
        ).sort_values(ascending=True)
        yr_pos = np.arange(len(reg_exp))
        ax.barh(yr_pos, reg_exp.values, color=PALETTE["sky"], edgecolor="#222222", height=0.55)
        for i, v in enumerate(reg_exp.values):
            ax.text(v + 0.6, i, f"{v:.1f} %", va="center", fontsize=8.2, fontweight="bold")
        ax.set_yticks(yr_pos)
        short = {"Région flamande": "Flandre", "Région wallonne": "Wallonie", "Région de Bruxelles-Capitale": "Bruxelles"}
        ax.set_yticklabels([short.get(str(r), str(r)) for r in reg_exp.index], fontsize=8.5)
        ax.set_xlim(0, float(reg_exp.max()) * 1.22)
        ax.set_xlabel("Part de l'exposition (%)")
        ax.set_title("F. Répartition régionale de l'exposition")
    else:
        ax.text(0.5, 0.5, "Colonnes régionales absentes", ha="center", va="center")
    sns.despine(ax=ax)

    out_p = Path(out_dir) / "fig02_eda_categories_et_temps.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig2b_temporal_drift(
    drift_df: pd.DataFrame,
    age_by_year_df: pd.DataFrame,
    out_dir: str | Path,
) -> Path:
    """Trace la dérive temporelle du mix de portefeuille et de l'âge conducteur (2021–2024).

    Args:
        drift_df: Tableau synthétique annuel issu de `audit_portfolio_temporal_drift`.
        age_by_year_df: Tableau annuel issu de `audit_driver_age_by_year`.
        out_dir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin de l'image générée.
    """
    d = drift_df.sort_values("admi_risk_year").reset_index(drop=True)
    a = age_by_year_df.sort_values("admi_risk_year").reset_index(drop=True)
    years = d["admi_risk_year"].astype(int).to_numpy()
    x = np.arange(len(years))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))
    plt.subplots_adjust(hspace=0.34, wspace=0.32, top=0.90)

    # A. Âge conducteur principal
    ax = axes[0, 0]
    q25 = a["driv_m_age_q25"].to_numpy(dtype=np.float64)
    q75 = a["driv_m_age_q75"].to_numpy(dtype=np.float64)
    med = a["driv_m_age_median"].to_numpy(dtype=np.float64)
    wmean = a["driv_m_age_weighted_mean"].to_numpy(dtype=np.float64)
    ax.fill_between(x, q25, q75, color=PALETTE["sky"], alpha=0.28, label="Intervalle interquartile")
    ax.plot(x, med, "-s", color=PALETTE["blue"], lw=1.8, ms=6, label="Médiane")
    ax.plot(x, wmean, "--o", color=PALETTE["orange"], lw=1.8, ms=6, label="Moyenne pondérée")
    for xi, (wm, n_lt, n_gt) in enumerate(zip(wmean, a["driv_m_age_below_min"], a["driv_m_age_above_max"])):
        ax.annotate(f"<18:{int(n_lt)}\n>80:{int(n_gt)}", (xi, q75[xi]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.0, color=PALETTE["grey"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel("Âge (ans)")
    ax.set_ylim(float(np.min(q25)) - 4.0, float(np.max(q75)) + 10.0)
    ax.set_title("A. Âge conducteur principal (driv_m_age)")
    ax.legend(loc="lower right", fontsize=8.5)
    sns.despine(ax=ax)

    # B. Valeur & puissance moyennes pondérées
    ax = axes[0, 1]
    val_k = d["veh_value_moy_pond"].to_numpy(dtype=np.float64) / 1000.0
    pwr = d["veh_power_moy_pond"].to_numpy(dtype=np.float64)
    l1 = ax.plot(x, val_k, "-o", color=PALETTE["blue"], lw=1.9, ms=6, label="Valeur moyenne (k€, gauche)")
    ax.set_ylabel("Valeur véhicule (k€)", color=PALETTE["blue"])
    ax.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax2 = ax.twinx()
    l2 = ax2.plot(x, pwr, "--s", color=PALETTE["orange"], lw=1.9, ms=6, label="Puissance moyenne (kW, droite)")
    ax2.set_ylabel("Puissance (kW)", color=PALETTE["orange"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["orange"])
    ax.set_title("B. Valeur & puissance moyennes pondérées")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # C. Âge véhicule & ancienneté contrat
    ax = axes[1, 0]
    v_age = d["veh_age_moy_pond"].to_numpy(dtype=np.float64)
    sen = d["cont_seniority_moy_pond"].to_numpy(dtype=np.float64)
    ax.plot(x, v_age, "-o", color=PALETTE["green"], lw=1.9, ms=6, label="Âge véhicule (veh_age)")
    ax.plot(x, sen, "--^", color=PALETTE["purple"], lw=1.9, ms=6, label="Ancienneté contrat (cont_seniority)")
    for xi, (va, sn) in enumerate(zip(v_age, sen)):
        ax.annotate(f"{va:.2f}", (xi, va), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.1, color=PALETTE["green"])
        ax.annotate(f"{sn:.2f}", (xi, sn), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.1, color=PALETTE["purple"])
    ax.set_ylim(float(np.min(sen)) - 0.35, float(np.max(v_age)) + 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlabel("Exercice de risque (admi_risk_year)")
    ax.set_ylabel("Années (moyenne pondérée)")
    ax.set_title("C. Âge moyen du parc & ancienneté contrat")
    ax.legend(loc="best", fontsize=8.5)
    sns.despine(ax=ax)

    # D. Mix carburant (barres empilées) & exposition moyenne (courbe droite)
    ax = axes[1, 1]
    fuel_specs = [
        ("part_petrol_pct", "Essence", PALETTE["blue"]),
        ("part_gasoil_pct", "Diesel (gasoil)", PALETTE["grey"]),
        ("part_hybrid_pct", "Hybride", PALETTE["green"]),
        ("part_electricity_pct", "Électrique", PALETTE["orange"]),
        ("part_autres_carburants_pct", "Autres", PALETTE["purple"]),
    ]
    bottom = np.zeros(len(years), dtype=np.float64)
    bar_handles = []
    for col, lbl, clr in fuel_specs:
        if col not in d.columns:
            continue
        vals = d[col].to_numpy(dtype=np.float64)
        if float(np.max(vals)) <= 0.05:
            continue
        h = ax.bar(x, vals, bottom=bottom, width=0.58, color=clr, edgecolor="#222222", lw=0.6, alpha=0.84, label=lbl)
        bar_handles.append(h)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlabel("Exercice de risque (admi_risk_year)")
    ax.set_ylabel("Part de l'exposition (%)")
    ax.set_ylim(0, 108)
    ax2 = ax.twinx()
    expo_m = d["exposition_moyenne"].to_numpy(dtype=np.float64)
    l_exp = ax2.plot(x, expo_m, "-D", color=PALETTE["black"], lw=2.0, ms=6.2, label="Expo moyenne (AP, droite)")
    ax2.set_ylabel("Exposition moyenne (AP/police)", color=PALETTE["black"])
    ax2.set_ylim(max(0.0, float(np.min(expo_m)) - 0.12), float(np.max(expo_m)) + 0.12)
    ax.set_title("D. Mix carburant & exposition moyenne")
    all_h = [bh for bh in bar_handles] + l_exp
    all_lbl = [bh.get_label() for bh in bar_handles] + [l_exp[0].get_label()]
    ax.legend(all_h, all_lbl, loc="lower left", fontsize=7.8, ncol=2)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    fig.suptitle("Dérive temporelle du mix de portefeuille (2021–2024, échantillon train)", fontsize=12.5, fontweight="bold")
    out_p = Path(out_dir) / "fig02b_eda_derive_temporelle_mix.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig3_actuarial_age_profile(df: pd.DataFrame, out_dir: str | Path) -> Path:
    """Trace la fréquence empirique et l'exposition par tranche d'âge du conducteur et par année.

    Args:
        df: Tableau des polices de l'échantillon d'apprentissage.
        out_dir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin de l'image générée.
    """
    age_bins = [17, 21, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75, 120]
    age_labels = [
        "[18,21)", "[21,25)", "[25,30)", "[30,35)", "[35,40)", "[40,45)",
        "[45,50)", "[50,55)", "[55,60)", "[60,65)", "[65,75)", "75+",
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
    agg["ci_low_pct"], agg["ci_high_pct"] = ci_lo * 100.0, ci_hi * 100.0

    fig = plt.figure(figsize=(14.2, 8.8))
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
        st = YEAR_STYLES.get(yr, {"color": PALETTE["blue"], "marker": "o", "ls": "-", "hatch": ""})
        offset = (idx - (len(years) - 1) / 2) * bar_w
        f_vals = sub["freq_tot"].to_numpy(dtype=np.float64)
        lo_vals = sub["ci_low_pct"].to_numpy(dtype=np.float64)
        hi_vals = np.minimum(sub["ci_high_pct"].to_numpy(dtype=np.float64), y_cap - 0.25)

        ax_freq.errorbar(
            x + offset, f_vals,
            yerr=[np.maximum(0.0, f_vals - lo_vals), np.maximum(0.0, hi_vals - f_vals)],
            fmt=st["marker"], linestyle=st["ls"], color=st["color"], label=f"{yr}",
            capsize=2.5, markersize=5.2, linewidth=1.6, alpha=0.95,
        )
        ax_exp.bar(
            x + offset, sub["exposure_sum"], width=bar_w, color=st["color"],
            hatch=st["hatch"], edgecolor="#222222", linewidth=0.5, alpha=0.88, label=f"{yr}",
        )

    ax_freq.set_ylim(0.0, y_cap)
    if np.isfinite(max_ci_young) and max_ci_young > y_cap:
        ax_freq.annotate(
            f"IC de Garwood [18,21) tronqué (max = {max_ci_young:.1f} %)",
            xy=(0.0, y_cap - 0.3), xytext=(0.9, y_cap - 2.1),
            fontsize=8.0, fontweight="bold", color=PALETTE["black"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9FA", ec="#CCCCCC"),
        )
    ax_freq.set_ylabel("Fréquence annualisée (%)")
    ax_freq.set_title("A. Fréquence empirique par tranche d'âge et année")
    ax_freq.legend(title="admi_risk_year", loc="upper right", ncol=len(years))
    plt.setp(ax_freq.get_xticklabels(), visible=False)
    sns.despine(ax=ax_freq)

    ax_exp.set_xticks(x)
    ax_exp.set_xticklabels(age_labels)
    ax_exp.set_xlabel("Tranche d'âge du conducteur principal (driv_m_age, années)")
    ax_exp.set_ylabel("Exposition acquise (AP)")
    ax_exp.set_title("B. Exposition par tranche d'âge et année")
    sns.despine(ax=ax_exp)

    out_p = Path(out_dir) / "fig03_eda_profil_age_exposition.png"
    save_figure(fig, str(out_p))
    return out_p

def _cluster_order(sim_mat: pd.DataFrame) -> list[str]:
    """Ordonne les variables d'une matrice de similarité par clustering hiérarchique."""
    vals = np.nan_to_num(sim_mat.to_numpy(dtype=np.float64), nan=0.0)
    dist = np.clip(1.0 - np.abs(vals), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    if dist.shape[0] <= 2:
        return list(sim_mat.index)
    link = sch.linkage(ssd.squareform(dist, checks=False), method="average")
    return [list(sim_mat.index)[i] for i in sch.leaves_list(link)]

def plot_fig4_correlations(
    train_ds: PolicyDataset,
    df: pd.DataFrame,
    out_dir: str | Path,
    clipped_ds: PolicyDataset | None = None,
) -> Path:
    """Trace les matrices de colinéarité de Spearman et de V de Cramér pondérées par l'exposition.

    Args:
        train_ds: Jeu d'apprentissage utilisé si aucun jeu écrêté n'est fourni.
        df: Tableau des polices contenant les colonnes numériques et indicatrices.
        out_dir: Dossier de sortie où enregistrer la figure.
        clipped_ds: Jeu d'apprentissage préalablement écrêté, ou `None` pour l'écrêter à la volée.

    Returns:
        Chemin de l'image générée.
    """
    fig, (ax_spear, ax_cat) = plt.subplots(1, 2, figsize=(17.6, 8.0))
    plt.subplots_adjust(wspace=0.34)

    ds_use = clipped_ds if clipped_ds is not None else QuantileClipper().fit(train_ds).transform_dataset(train_ds)

    num_cols = [c for c in (*DEFAULT_NUMERICAL_FEATURES, "admi_risk_exposure") if c != "veh_years_claim_free" and c in df.columns]
    sp_res = compute_spearman_matrix(ds_use, columns=num_cols, weights="exposure")
    sp_df = pd.DataFrame(sp_res.matrix, index=sp_res.feature_names, columns=sp_res.feature_names)
    sp_ord = _cluster_order(sp_df)
    sp_df = sp_df.loc[sp_ord, sp_ord]
    mask_sp = np.triu(np.ones_like(sp_df, dtype=bool), k=1)

    sns.heatmap(
        sp_df, mask=mask_sp, cmap="RdBu_r", vmin=-1.0, vmax=1.0, center=0.0,
        annot=True, fmt=".2f", square=True, linewidths=0.6, annot_kws={"size": 8.4},
        cbar_kws={"label": "rho de Spearman", "shrink": 0.80}, ax=ax_spear,
    )
    ax_spear.set_title("A. Corrélation de Spearman pondérée", pad=12)
    ax_spear.set_xticklabels(ax_spear.get_xticklabels(), rotation=35, ha="right")
    ax_spear.set_yticklabels(ax_spear.get_yticklabels(), rotation=0)

    cramer_num_cols = ("driv_m_age", "veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority", "admi_risk_exposure")
    cramer_cols = [c for c in (*DEFAULT_CRAMERS_CATEGORICAL_FEATURES, *cramer_num_cols) if c in df.columns]
    flag_cols = [c for c in ("flg_missing_ycf", "flg_driv_m_age", "flg_veh_age") if c in df.columns]
    cr_res = compute_cramers_v_matrix(
        ds_use,
        columns=cramer_cols,
        n_bins=5,
        extra_arrays={c: df[c].to_numpy() for c in flag_cols},
        weights="exposure",
    )
    cramer_num_set = set(cramer_num_cols) | set(DEFAULT_CRAMERS_NUMERIC_FEATURES)
    cr_labels = [f"{name}_bin" if name in cramer_num_set else name for name in cr_res.feature_names]
    cr_df = pd.DataFrame(cr_res.matrix, index=cr_labels, columns=cr_labels)
    cr_ord = _cluster_order(cr_df)
    cr_df = cr_df.loc[cr_ord, cr_ord]
    mask_cr = np.triu(np.ones_like(cr_df, dtype=bool), k=1)

    sns.heatmap(
        cr_df, mask=mask_cr, cmap="YlGnBu", vmin=0.0, vmax=1.0,
        annot=True, fmt=".2f", square=True, linewidths=0.6, annot_kws={"size": 7.3},
        cbar_kws={"label": "V de Cramér pondéré", "shrink": 0.80}, ax=ax_cat,
    )
    ax_cat.set_title("B. V de Cramér pondéré\n(variables continues en 5 quantiles)", pad=12)
    ax_cat.set_xticklabels(ax_cat.get_xticklabels(), rotation=35, ha="right")
    ax_cat.set_yticklabels(ax_cat.get_yticklabels(), rotation=0)

    out_p = Path(out_dir) / "fig04_eda_colinearite_spearman_cramer.png"
    save_figure(fig, str(out_p))
    return out_p

def plot_fig4b_pca_diagnostics(
    pca_res: dict[str, np.ndarray],
    pca_cols: tuple[str, ...],
    out_dir: str | Path,
) -> Path:
    """Trace l'éboulis des valeurs propres et le cercle des corrélations (PC1–PC2) de l'ACP pondérée.

    Args:
        pca_res: Dictionnaire retourné par `compute_pca_diagnostics`.
        pca_cols: Noms des variables incluses dans l'ACP.
        out_dir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin de l'image générée.
    """
    eig = np.asarray(pca_res["eigenvalues"], dtype=np.float64)
    evr = np.asarray(pca_res["explained_variance_ratio"], dtype=np.float64) * 100.0
    cvr = np.asarray(pca_res["cumulative_variance_ratio"], dtype=np.float64) * 100.0
    cond = np.asarray(pca_res["condition_indices"], dtype=np.float64)
    load = np.asarray(pca_res["loadings"], dtype=np.float64)

    fig, (ax_scree, ax_circ) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    plt.subplots_adjust(wspace=0.34, top=0.88)

    # A. Éboulis + variance cumulée
    x = np.arange(eig.size)
    bars = ax_scree.bar(x, eig, color=PALETTE["blue"], edgecolor="#222222", alpha=0.86, width=0.62, label="Valeur propre (λ)")
    ax_scree.axhline(1.0, color=PALETTE["orange"], ls="--", lw=1.3, label="Seuil de Kaiser (λ = 1)")
    for b, ev in zip(bars, evr):
        ax_scree.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{ev:.1f}%", ha="center", fontsize=8.4, fontweight="bold")
    ax_scree.set_xticks(x)
    ax_scree.set_xticklabels([f"PC{i + 1}" for i in range(eig.size)])
    ax_scree.set_ylabel("Valeur propre (λ)", color=PALETTE["blue"])
    ax_scree.set_ylim(0, float(np.max(eig)) * 1.24)
    ax2 = ax_scree.twinx()
    l_cum = ax2.plot(x, cvr, "-o", color=PALETTE["green"], lw=2.0, ms=6, label="Variance cumulée (%)")
    ax2.set_ylabel("Variance expliquée cumulée (%)", color=PALETTE["green"])
    ax2.set_ylim(0, 108)
    ax_scree.set_title(f"A. Éboulis des valeurs propres\n(indice de conditionnement max = {float(np.max(cond)):.2f})")
    h1, lb1 = ax_scree.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax_scree.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=8.4)
    ax_scree.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # B. Cercle des corrélations PC1 vs PC2
    theta = np.linspace(0, 2 * np.pi, 360)
    ax_circ.plot(np.cos(theta), np.sin(theta), color="#666666", lw=1.2)
    ax_circ.axhline(0, color="#CCCCCC", lw=0.9, ls="--")
    ax_circ.axvline(0, color="#CCCCCC", lw=0.9, ls="--")

    veh_block = {"veh_power", "veh_weight", "veh_value"}
    for i, name in enumerate(pca_cols):
        cx, cy = float(load[i, 0]), float(load[i, 1])
        clr = PALETTE["orange"] if name in veh_block else (PALETTE["green"] if name == "admi_risk_exposure" else PALETTE["blue"])
        ax_circ.arrow(0.0, 0.0, cx, cy, head_width=0.04, head_length=0.045, fc=clr, ec=clr, lw=1.8, length_includes_head=True, zorder=3)
        dx = 0.05 if cx >= 0 else -0.05
        dy = 0.06 if cy >= 0 else -0.07
        ha = "left" if cx >= 0 else "right"
        if name == "veh_power":
            dy += 0.10
        elif name == "veh_weight":
            dy -= 0.06
        elif name == "veh_value":
            dy -= 0.12
        ax_circ.text(cx + dx, cy + dy, name, fontsize=9.0, fontweight="bold", color=clr, ha=ha, va="center")

    ax_circ.set_xlim(-1.28, 1.28)
    ax_circ.set_ylim(-1.18, 1.18)
    ax_circ.set_aspect("equal", adjustable="box")
    ax_circ.set_xlabel(f"PC1 ({evr[0]:.1f} % de variance)")
    ax_circ.set_ylabel(f"PC2 ({evr[1]:.1f} % de variance)")
    ax_circ.set_title("B. Cercle des corrélations (PC1–PC2)\n[orange : bloc véhicule]")
    sns.despine(ax=ax_circ)

    fig.suptitle("ACP normée pondérée par l'exposition (variables numériques écrêtées)", fontsize=12.5, fontweight="bold")
    out_p = Path(out_dir) / "fig04b_eda_acp_colinearite.png"
    save_figure(fig, str(out_p))
    return out_p
