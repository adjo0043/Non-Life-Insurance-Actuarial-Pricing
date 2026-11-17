"""Audit statistique et visualisation des quatre variables cibles de sinistralité (MD et BI).

S'appuie sur ``PolicyDataset`` et ``actuarial_pricing.analytics`` pour garantir la cohérence
du parsing, des intervalles de confiance de Poisson (Garwood) et de l'analyse des valeurs extrêmes
(sévérités indexées au niveau 2024 et masquage de l'IC gaussien lorsque Hill >= 0,5).

Usage :
    python scripts/eda/inspect_target_claims.py -i Data/sample_auto_ulb.csv -o outputs/figures_targets_inspect
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from actuarial_pricing import (  # noqa: E402
    PolicyDataset,
    compute_hill_estimator,
    compute_mean_excess,
    select_extreme_claim_threshold,
)
from actuarial_pricing.analytics.exposure import (  # noqa: E402
    _garwood_interval,
    severity_inflation_index,
)
from actuarial_pricing.domain._parsing import (  # noqa: E402
    parse_exposure,
    reduce_to,
)

REFERENCE_YEAR: int = 2024
MIN_EXCEEDANCES: int = 30


def apply_simon_r_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Applique la réparation officielle du package (_parsing) aux colonnes d'exposition et coordonnées."""
    print("[INFO] Application de la correction via actuarial_pricing.domain._parsing (--apply-simon-r-fix)...")
    df = df.copy()
    if "admi_risk_exposure" in df.columns:
        df["admi_risk_exposure"] = [parse_exposure(None if pd.isna(v) else str(v)) for v in df["admi_risk_exposure"]]
    if "geo_postcode_lng" in df.columns:
        df["geo_postcode_lng"] = [
            val if (val := reduce_to(None if pd.isna(v) else str(v), limit=6.0)) is not None else np.nan
            for v in df["geo_postcode_lng"]
        ]
    if "geo_postcode_lat" in df.columns:
        df["geo_postcode_lat"] = [
            val if (val := reduce_to(None if pd.isna(v) else str(v), limit=52.0)) is not None else np.nan
            for v in df["geo_postcode_lat"]
        ]
    return df


def load_and_prepare_data(
    filepath: str,
    apply_r_fix: bool = False,
) -> tuple[pd.DataFrame, PolicyDataset]:
    """Charge le portefeuille via PolicyDataset.from_csv_file et aligne les 4 cibles MD & BI."""
    if not os.path.exists(filepath):
        sys.exit(f"[ERREUR] Fichier introuvable : '{filepath}'")

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","

    print("=" * 94)
    print(f"1. LECTURE DE LA BASE DE DONNÉES VIA POLICYDATASET ({filepath})")
    print("=" * 94)

    dataset = PolicyDataset.from_csv_file(filepath, delimiter=sep)
    assert dataset._rep_ok()
    train_ds, game_ds = dataset.split_by_purpose()
    assert train_ds._rep_ok() and game_ds._rep_ok()

    df = pd.read_csv(
        filepath,
        sep=sep,
        dtype=str,
        encoding="utf-8",
        na_values=["", "NA", "na", "N/A", "null", "NULL"],
        keep_default_na=True,
        low_memory=False,
    )
    print(f"Dimensions totales : {len(df):,} lignes x {df.shape[1]} colonnes ({dataset.size():,} polices PolicyDataset).")
    print(f"Mode correction R : {'ACTIVÉ' if apply_r_fix else 'DÉSACTIVÉ (base validée par PolicyDataset)'}")

    if "claim_amt_cut_md" in df.columns and "claim_amt_cut_tpl_md" not in df.columns:
        df["claim_amt_cut_tpl_md"] = df["claim_amt_cut_md"]

    target_cols = [
        "claim_nb_tpl_md",
        "claim_nb_tpl_bi",
        "claim_amt_cut_tpl_md",
        "claim_amt_cut_tpl_bi",
    ]
    missing_cols = [c for c in target_cols if c not in df.columns]
    if missing_cols:
        sys.exit(f"[ERREUR] Colonnes cibles absentes du CSV : {missing_cols}")

    is_train = df["purpose"].astype(str).str.strip().str.lower() == "train"
    print("\n--- Contrôle d'intégrité numérique sur l'échantillon TRAIN ---")
    print(f"{'Variable':<24} | {'NA bruts':>10} | {'Valeurs non numériques':>24}")
    print("-" * 66)
    for col in ["admi_risk_exposure"] + target_cols:
        s_raw = df.loc[is_train, col]
        n_na = int(s_raw.isna().sum())
        s_num = pd.to_numeric(s_raw, errors="coerce")
        n_bad = int((s_raw.notna() & s_num.isna()).sum())
        print(f"{col:<24} | {n_na:>10,} | {n_bad:>24,}")

    if apply_r_fix:
        df = apply_simon_r_preprocessing(df)
    else:
        df["admi_risk_exposure"] = dataset.column_array("admi_risk_exposure")

    df["admi_risk_year"] = dataset.column_array("admi_risk_year")
    df["veh_value"] = dataset.column_array("veh_value")
    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df, train_ds


def inspect_targets_statistics(df: pd.DataFrame, train_ds: PolicyDataset | None = None) -> pd.DataFrame:
    """Calcule et affiche les statistiques descriptives des 4 variables cibles sur train."""
    target_cols = [
        "claim_nb_tpl_md",
        "claim_nb_tpl_bi",
        "claim_amt_cut_tpl_md",
        "claim_amt_cut_tpl_bi",
    ]

    print("\n" + "=" * 94)
    print("2. CONTRÔLE DU PARTITIONNEMENT (train vs game) & INVARIANTS LOGIQUES")
    print("=" * 94)

    purpose_s = df["purpose"].astype(str).str.strip().str.lower()
    for p_val in ["train", "game"]:
        sub = df.loc[purpose_s == p_val]
        na_counts = {c: int(sub[c].isna().sum()) for c in target_cols}
        print(f"Partition '{p_val:<5}' : {len(sub):>7,} polices | NA par cible : {na_counts}")

    df.loc[purpose_s == "game", target_cols] = np.nan
    df_train = df.loc[purpose_s == "train"].copy()

    for col in target_cols:
        if bool(df_train[col].isna().any()):
            raise ValueError(f"Target column '{col}' contains unexpected NaN values on train partition.")

    for peril, nb_col, amt_col in [
        ("TPL_MD (Matériel)", "claim_nb_tpl_md", "claim_amt_cut_tpl_md"),
        ("TPL_BI (Corporel)", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi"),
    ]:
        nb = df_train[nb_col]
        amt = df_train[amt_col]
        n_neg = int(((nb < 0) | (amt < 0)).sum())
        n_zero_nb_pos_amt = int(((nb == 0) & (amt > 0)).sum())
        n_pos_nb_zero_amt = int(((nb > 0) & (amt <= 0)).sum())
        print(
            f"  * {peril:<18} : N ou C < 0 = {n_neg} | "
            f"(N=0 & C>0) = {n_zero_nb_pos_amt} | (N>0 & C<=0) = {n_pos_nb_zero_amt}"
        )

    print("\n" + "=" * 94)
    print("3. DISTRIBUTION DES COMPTAGES (claim_nb_tpl_md & claim_nb_tpl_bi)")
    print("=" * 94)

    exp = df_train["admi_risk_exposure"]
    total_exp = float(exp.sum())
    n_pol = len(df_train)

    for label, col in [
        ("Dommages Matériels (claim_nb_tpl_md)", "claim_nb_tpl_md"),
        ("Dommages Corporels (claim_nb_tpl_bi)", "claim_nb_tpl_bi"),
    ]:
        counts = df_train[col].astype(int)
        val_counts = counts.value_counts().sort_index()
        tot_claims = int(counts.sum())
        freq_ann = (tot_claims / total_exp) * 100.0
        mean_raw = float(counts.mean())
        var_raw = float(counts.var(ddof=1))
        vmr_raw = var_raw / mean_raw if mean_raw > 0 else np.nan

        lambda_hat = tot_claims / total_exp
        mu_hat = exp * lambda_hat
        valid = mu_hat > 0
        phi_pearson = float(np.sum(((counts[valid] - mu_hat[valid]) ** 2) / mu_hat[valid]) / (valid.sum() - 1))

        print(f"\n>>> {label} <<<")
        print(
            f"  Total sinistres : {tot_claims:,} | Exposition : {total_exp:,.1f} AP | "
            f"Fréquence annualisée : {freq_ann:.3f} % | Dispersion Pearson phi_P : {phi_pearson:.4f} | "
            f"Var/Mean brut : {vmr_raw:.4f}"
        )
        for k_val, cnt in val_counts.items():
            exp_k = float(exp[counts == k_val].sum())
            print(
                f"    N = {k_val:<2d} : {cnt:>9,} polices ({cnt / n_pol * 100:>6.3f} %) | "
                f"Exposition = {exp_k:>10,.1f} AP ({exp_k / total_exp * 100:>6.2f} %)"
            )

    print("\n" + "=" * 94)
    print("4. DISTRIBUTION DES COÛTS (claim_amt_cut_*) & SÉVÉRITÉS PONDÉRÉES PAR SINISTRE (S_i = C_i / N_i)")
    print("=" * 94)

    for label, nb_col, amt_col in [
        ("TPL_MD (Matériel)", "claim_nb_tpl_md", "claim_amt_cut_tpl_md"),
        ("TPL_BI (Corporel)", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi"),
    ]:
        pos = df_train[df_train[nb_col] >= 1].copy()
        n_pos = len(pos)
        if n_pos == 0:
            continue

        c_i = pos[amt_col].to_numpy(dtype=np.float64)
        n_i = pos[nb_col].to_numpy(dtype=np.float64)
        s_i = c_i / n_i

        total_cost = float(c_i.sum())
        total_claims = float(n_i.sum())
        weighted_mean_sev = total_cost / total_claims
        if n_pos > 1:
            weighted_var_sev = float(np.sum(n_i * (s_i - weighted_mean_sev) ** 2) / float(n_pos - 1))
            std_sev = math.sqrt(weighted_var_sev)
        else:
            std_sev = float("nan")
        cv_sev = std_sev / weighted_mean_sev if weighted_mean_sev > 0 else float("nan")
        pure_premium = total_cost / total_exp

        q_levels = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        q_vals = np.quantile(s_i, q_levels)

        valid_val = pos["veh_value"] > 0
        ratios = s_i[valid_val] / pos.loc[valid_val, "veh_value"].to_numpy(dtype=np.float64)
        n_ratio_gt_1 = int((ratios > 1.0).sum())

        s_sorted = np.sort(s_i[s_i > 0])
        k_eval = min(50, max(len(s_sorted) - 1, 1))
        log_s = np.log(s_sorted)
        hill_50 = float(np.mean(log_s[-k_eval:] - log_s[-k_eval - 1])) if len(s_sorted) > k_eval else float("nan")

        print(f"\n>>> {label} ({amt_col}) - Polices sinistrées (N_i >= 1) : {n_pos:,} ({int(total_claims):,} sinistres) <<<")
        print(
            f"  Coût cumulé : {total_cost:,.2f} € | Sévérité moy. pondérée : {weighted_mean_sev:,.2f} € | "
            f"Écart-type pondéré : {std_sev:,.2f} € (CV={cv_sev:.2f}) | Prime pure : {pure_premium:,.2f} €"
        )
        print(
            f"  Min : {s_i.min():,.2f} € | Médiane : {q_vals[4]:,.2f} € | P90 : {q_vals[6]:,.2f} € | "
            f"P95 : {q_vals[7]:,.2f} € | P99 : {q_vals[8]:,.2f} € | Max : {s_i.max():,.2f} €"
        )
        print(
            f"  Micro-sinistres (< 50 €) : {int((s_i < 50).sum())} | > 10 000 € : {int((s_i > 10000).sum())} | "
            f"Ratio S_i / veh_value > 1 : {n_ratio_gt_1} | Hill (k=50) : {hill_50:.3f}"
        )

    print("\n" + "=" * 94)
    print("5. TABLE DE CONTINGENCE MATÉRIEL (TPL_MD) x CORPOREL (TPL_BI)")
    print("=" * 94)
    md_pos = df_train["claim_nb_tpl_md"] >= 1
    bi_pos = df_train["claim_nb_tpl_bi"] >= 1
    n_00 = int((~md_pos & ~bi_pos).sum())
    n_10 = int((md_pos & ~bi_pos).sum())
    n_01 = int((~md_pos & bi_pos).sum())
    n_11 = int((md_pos & bi_pos).sum())
    print(f"  - Aucun sinistre        (MD=0, BI=0) : {n_00:>8,} polices")
    print(f"  - Matériel uniquement   (MD>=1, BI=0): {n_10:>8,} polices")
    print(f"  - Corporel uniquement   (MD=0, BI>=1): {n_01:>8,} polices")
    print(f"  - Matériel ET Corporel  (MD>=1, BI>=1): {n_11:>8,} polices")
    print(f"  -> Total sinistrés MD = {n_10 + n_11:,} | Total sinistrés BI = {n_01 + n_11:,} | Total MD ou BI = {n_10 + n_11 + n_01:,}")
    _ = train_ds
    return df_train


def set_plot_style() -> None:
    """Configure le style visuel des graphiques de diagnostic des cibles."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })


def plot_fig1_counts_and_cooccurrence(df_train: pd.DataFrame, outdir: str) -> str:
    """Figure 1 : Comptages MD vs BI, co-occurrence MD x BI et fréquences annuelles avec IC de Poisson 95 %."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    ax = axes[0]
    md_counts = df_train["claim_nb_tpl_md"].astype(int).value_counts().sort_index()
    bi_counts = df_train["claim_nb_tpl_bi"].astype(int).value_counts().sort_index()
    all_k = sorted(set(md_counts.index).union(set(bi_counts.index)))
    x = np.arange(len(all_k))
    width = 0.36

    bars_md = ax.bar(x - width / 2, [md_counts.get(k, 0) for k in all_k], width, label="Matériel (claim_nb_tpl_md)", color="#1E40AF")
    bars_bi = ax.bar(x + width / 2, [bi_counts.get(k, 0) for k in all_k], width, label="Corporel (claim_nb_tpl_bi)", color="#D97706")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {k}" for k in all_k])
    ax.set_ylabel("Nombre de polices (échelle log)")
    ax.set_title("A. Distribution des comptages (MD vs BI)")
    ax.legend(frameon=True)

    for b in list(bars_md) + list(bars_bi):
        h = b.get_height()
        if h > 0:
            ax.annotate(
                f"{int(h):,}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax = axes[1]
    md_pos = df_train["claim_nb_tpl_md"] >= 1
    bi_pos = df_train["claim_nb_tpl_bi"] >= 1
    categories = ["MD uniquement\n(MD>=1, BI=0)", "Mixte MD & BI\n(MD>=1, BI>=1)", "BI uniquement\n(MD=0, BI>=1)"]
    values = [int((md_pos & ~bi_pos).sum()), int((md_pos & bi_pos).sum()), int((~md_pos & bi_pos).sum())]
    bars = ax.bar(categories, values, color=["#2563EB", "#7C3AED", "#EA580C"], width=0.55)
    ax.set_ylabel("Nombre de polices sinistrées")
    n_md = f"{values[0] + values[1]:,}".replace(",", " ")
    n_tot = f"{sum(values):,}".replace(",", " ")
    ax.set_title(f"B. Croisement des sinistrés ({n_md} MD vs {n_tot} Total)")
    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{h:,} polices",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(values) * 1.15)

    # Panneau C : Fréquences annuelles avec intervalles de confiance exacts de Poisson (Garwood 95 %) et origine à 0
    ax = axes[2]
    ax_bi = ax.twinx()
    ax_bi.grid(False)

    grp_yr = (
        df_train.groupby(df_train["admi_risk_year"].dropna().astype(int))
        .agg(
            exp=("admi_risk_exposure", "sum"),
            clm_md=("claim_nb_tpl_md", "sum"),
            clm_bi=("claim_nb_tpl_bi", "sum"),
        )
        .sort_index()
    )
    years = [str(y) for y in grp_yr.index]
    x_yr = np.arange(len(years))
    exp_arr = grp_yr["exp"].to_numpy(dtype=np.float64)
    md_arr = grp_yr["clm_md"].to_numpy(dtype=np.float64)
    bi_arr = grp_yr["clm_bi"].to_numpy(dtype=np.float64)

    freq_md = (md_arr / exp_arr) * 100.0
    freq_bi = (bi_arr / exp_arr) * 100.0
    md_lo, md_hi = _garwood_interval(md_arr, exp_arr)
    bi_lo, bi_hi = _garwood_interval(bi_arr, exp_arr)
    md_lo_pct, md_hi_pct = md_lo * 100.0, md_hi * 100.0
    bi_lo_pct, bi_hi_pct = bi_lo * 100.0, bi_hi * 100.0

    ax.errorbar(
        x_yr - 0.05,
        freq_md,
        yerr=[freq_md - md_lo_pct, md_hi_pct - freq_md],
        fmt="-o",
        linewidth=2.0,
        capsize=4,
        color="#1E40AF",
        label="Fréq. MD +/- IC 95 % (%)",
    )
    ax.fill_between(x_yr - 0.05, md_lo_pct, md_hi_pct, color="#1E40AF", alpha=0.14)

    ax_bi.errorbar(
        x_yr + 0.05,
        freq_bi,
        yerr=[freq_bi - bi_lo_pct, bi_hi_pct - freq_bi],
        fmt="--s",
        linewidth=2.0,
        capsize=4,
        color="#D97706",
        label="Fréq. BI +/- IC 95 % (%)",
    )
    ax_bi.fill_between(x_yr + 0.05, bi_lo_pct, bi_hi_pct, color="#D97706", alpha=0.14)

    ax.set_xticks(x_yr)
    ax.set_xticklabels(years)
    ax.set_ylim(0.0, max(float(md_hi_pct.max()) * 1.35, 7.5))
    ax_bi.set_ylim(0.0, max(float(bi_hi_pct.max()) * 1.65, 0.75))
    ax.set_xlabel("Année de souscription (admi_risk_year)")
    ax.set_ylabel("Fréquence Matérielle MD (%)", color="#1E40AF")
    ax_bi.set_ylabel("Fréquence Corporelle BI (%)", color="#D97706")
    ax.set_title("C. Fréquences annuelles et IC Poisson 95 % (2021-2024)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_bi.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle("Diagnostic Visuel 1 - Comptages, Co-occurrence et Stabilité Temporelle des Fréquences (TRAIN)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    outpath = os.path.join(outdir, "target_claims_fig1_counts_frequencies.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


plot_fig1_counts_and_frequencies = plot_fig1_counts_and_cooccurrence


def plot_fig2_severity_distributions(df_train: pd.DataFrame, outdir: str) -> str:
    """Figure 2 : Distribution des coûts moyens par sinistre S_i = C_i / N_i (MD vs BI)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    pos_md = df_train[df_train["claim_nb_tpl_md"] >= 1]
    pos_bi = df_train[df_train["claim_nb_tpl_bi"] >= 1]
    s_md = (pos_md["claim_amt_cut_tpl_md"] / pos_md["claim_nb_tpl_md"]).dropna().to_numpy(dtype=np.float64)
    s_bi = (pos_bi["claim_amt_cut_tpl_bi"] / pos_bi["claim_nb_tpl_bi"]).dropna().to_numpy(dtype=np.float64)
    mean_md_w = float(pos_md["claim_amt_cut_tpl_md"].sum() / pos_md["claim_nb_tpl_md"].sum())

    ax = axes[0, 0]
    p99_md = float(np.quantile(s_md, 0.99)) if len(s_md) > 0 else 1.0
    ax.hist(s_md[s_md <= p99_md], bins=45, color="#1E40AF", alpha=0.82, edgecolor="white")
    ax.axvline(mean_md_w, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Moyenne : {mean_md_w:,.0f} €")
    ax.axvline(float(np.median(s_md)), color="#10B981", linestyle="-.", linewidth=1.8, label=f"Médiane : {np.median(s_md):,.0f} €")
    ax.set_xlabel("Coût par sinistre S_i (€) [jusqu'au P99]")
    ax.set_ylabel("Nombre de polices sinistrées")
    ax.set_title(f"A. Distribution de claim_amt_cut_tpl_md (n = {len(s_md):,})")
    ax.legend(frameon=True)

    ax = axes[0, 1]
    log_md = np.log10(s_md[s_md > 0])
    log_bi = np.log10(s_bi[s_bi > 0])
    ax.hist(log_md, bins=40, density=True, alpha=0.65, color="#1E40AF", label=f"TPL_MD (n={len(s_md):,})")
    if len(log_bi) > 0:
        ax.hist(log_bi, bins=25, density=True, alpha=0.65, color="#D97706", label=f"TPL_BI (n={len(s_bi):,})")
    ax.set_xlabel("log10(Coût par sinistre en €)")
    ax.set_ylabel("Densité empirique")
    ax.set_title("B. Comparaison des distributions sur échelle log10 (MD vs BI)")
    ax.legend(frameon=True)

    ax = axes[1, 0]
    data_box = [log_md] + ([log_bi] if len(log_bi) > 0 else [])
    labels_box = ["Matériel\n(claim_amt_cut_tpl_md)"] + (["Corporel\n(claim_amt_cut_tpl_bi)"] if len(log_bi) > 0 else [])
    bp = ax.boxplot(data_box, vert=False, patch_artist=True, widths=0.45)
    ax.set_yticks(np.arange(1, len(labels_box) + 1))
    ax.set_yticklabels(labels_box)
    for patch, col in zip(bp["boxes"], ["#93C5FD", "#FCD34D"]):
        patch.set_facecolor(col)
    ax.set_xlabel("log10(Coût par sinistre S_i en €)")
    ax.set_title("C. Dispersion et valeurs extrêmes (échelle log10)")

    ax = axes[1, 1]
    years, sev_md_yr, sev_bi_yr = [], [], []
    for yr, grp in df_train.groupby(df_train["admi_risk_year"].dropna().astype(int)):
        years.append(str(yr))
        n_m = float(grp["claim_nb_tpl_md"].sum())
        c_m = float(grp["claim_amt_cut_tpl_md"].sum())
        n_b = float(grp["claim_nb_tpl_bi"].sum())
        c_b = float(grp["claim_amt_cut_tpl_bi"].sum())
        sev_md_yr.append(c_m / n_m if n_m > 0 else 0.0)
        sev_bi_yr.append(c_b / n_b if n_b > 0 else 0.0)

    x = np.arange(len(years))
    w = 0.36
    b1 = ax.bar(x - w / 2, sev_md_yr, w, label="Sévérité moy. MD (€)", color="#1E40AF")
    b2 = ax.bar(x + w / 2, sev_bi_yr, w, label="Sévérité moy. BI (€)", color="#D97706")
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_xlabel("Année de souscription (admi_risk_year)")
    ax.set_ylabel("Coût moyen par sinistre (€)")
    ax.set_title("D. Évolution annuelle des sévérités moyennes (2021-2024)")
    ax.legend(frameon=True)

    for b in list(b1) + list(b2):
        h = b.get_height()
        if h > 0:
            ax.annotate(
                f"{h:,.0f}€",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Diagnostic Visuel 2 - Sévérités Unitaires et Dynamique Annuelle (TRAIN)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    outpath = os.path.join(outdir, "target_claims_fig2_severities.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def plot_fig3_tails_and_joint_behavior(
    df_train: pd.DataFrame,
    outdir: str,
    train_ds: PolicyDataset | None = None,
) -> str:
    """Figure 3 : Queues de sévérité TPL_MD indexées 2024 (Mean Excess & Hill via analytics) et co-occurrence MD x BI."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))

    if train_ds is not None and train_ds.filter_positive_claims().size() >= MIN_EXCEEDANCES:
        inflation_index = severity_inflation_index(train_ds, base_year=REFERENCE_YEAR)
        claims_ds = train_ds.filter_positive_claims()
        sev_raw = claims_ds.column_array("claim_amount") / claims_ds.column_array("claim_number")
        years = claims_ds.column_array("admi_risk_year").astype(np.int64)
        factors = np.array([inflation_index[int(y)] for y in years], dtype=np.float64)
        s_idx = np.sort((sev_raw * factors)[sev_raw > 0.0])
        p95 = float(np.quantile(s_idx, 0.95))
        p99 = float(np.quantile(s_idx, 0.99))

        me = compute_mean_excess(train_ds, min_exceedances=MIN_EXCEEDANCES, inflation_index=inflation_index)
        evt = select_extreme_claim_threshold(train_ds, min_exceedances=MIN_EXCEEDANCES, inflation_index=inflation_index)
        u_star = evt.recommended_threshold
        u, e_u, reliable = me["thresholds"], me["mean_excess"], me["ci_reliable"]

        ax = axes[0]
        ax.plot(u, e_u, color="#1E40AF", marker="o", markersize=3.8, linewidth=1.7, label="Excès moyen e_n(u)")
        ax.fill_between(
            u, me["ci_lower"], me["ci_upper"], where=reliable,
            color="#93C5FD", alpha=0.38, label="IC 95 % (k >= 30, Hill < 1/2)",
        )
        ax.axvline(p95, color="#059669", linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
        ax.axvline(p99, color="#DC2626", linestyle=":", lw=1.5, label=f"P99 : {p99:,.0f} €")
        ax.axvline(u_star, color="#7C3AED", linestyle="-.", lw=1.3, label=f"u* : {u_star:,.0f} €")
        ax.set_xlabel(f"Seuil u (€ indexés {REFERENCE_YEAR})")
        ax.set_ylabel("Excès moyen E[S - u | S > u] (€)")
        ax.set_title(f"A. Mean Excess Plot - TPL_MD (indexé {REFERENCE_YEAR})")
        ax.legend(frameon=True, fontsize=7.8, loc="upper left")

        ax = axes[1]
        hill = compute_hill_estimator(train_ds, min_k=MIN_EXCEEDANCES, max_k=250, inflation_index=inflation_index)
        k_vals = hill["k_values"].astype(np.float64)
        hill_vals = hill["hill_estimates"]
        se_vals = hill_vals / np.sqrt(k_vals)
        ax.plot(k_vals, hill_vals, color="#047857", linewidth=2.0, label="Indice de Hill xi_hat(k)")
        ax.fill_between(
            k_vals,
            hill_vals - 1.96 * se_vals,
            hill_vals + 1.96 * se_vals,
            color="#6EE7B7",
            alpha=0.35,
            label="IC asymptotique 95 %",
        )
        ax.axhline(0.5, color="#DC2626", linestyle=":", lw=1.4, label="Seuil variance infinie (xi = 0,5)")
        ax.set_xlabel("Nombre d'excès d'ordre k")
        ax.set_ylabel("Indice de queue de Hill xi_hat")
        ax.set_title(f"B. Hill Plot - TPL_MD (indexé {REFERENCE_YEAR})")
        ax.legend(frameon=True, fontsize=8, loc="upper left")

    ax = axes[2]
    both = df_train[(df_train["claim_nb_tpl_md"] >= 1) & (df_train["claim_nb_tpl_bi"] >= 1)]
    if len(both) > 0:
        x_md = both["claim_amt_cut_tpl_md"].to_numpy(dtype=np.float64)
        y_bi = both["claim_amt_cut_tpl_bi"].to_numpy(dtype=np.float64)
        ax.scatter(x_md, y_bi, alpha=0.65, color="#7C3AED", edgecolors="black", linewidth=0.4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        corr_s = both["claim_amt_cut_tpl_md"].corr(both["claim_amt_cut_tpl_bi"], method="spearman")
        ax.set_xlabel("Coût Matériel claim_amt_cut_tpl_md (€, log)")
        ax.set_ylabel("Coût Corporel claim_amt_cut_tpl_bi (€, log)")
        ax.set_title(f"C. Sinistres mixtes MD & BI (n={len(both)}, Spearman={corr_s:.2f})")
    else:
        ax.text(0.5, 0.5, "Aucun sinistre mixte MD & BI", ha="center", va="center")

    fig.suptitle(
        f"Diagnostic Visuel 3 - Valeurs Extrêmes (TPL_MD indexé {REFERENCE_YEAR}) et Dépendance Coûts MD x BI",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    outpath = os.path.join(outdir, "target_claims_fig3_extremes_joint.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def main() -> None:
    """Point d'entrée CLI pour l'inspection statistique et visuelle des 4 variables cibles."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Audit statistique et visualisation des 4 variables cibles (MD & BI).")
    parser.add_argument("--input", "-i", type=str, default="Data/sample_auto_ulb.csv", help="Chemin vers le fichier CSV")
    parser.add_argument("--outdir", "-o", type=str, default="outputs/figures_targets_inspect", help="Dossier de sauvegarde des figures")
    parser.add_argument("--apply-simon-r-fix", action="store_true", default=False, help="Active la réparation _parsing sur le DataFrame")
    parser.add_argument("--no-plots", action="store_true", default=False, help="Désactive la génération des graphiques")
    args = parser.parse_args()

    df, train_ds = load_and_prepare_data(args.input, apply_r_fix=args.apply_simon_r_fix)
    df_train = inspect_targets_statistics(df, train_ds=train_ds)

    if not args.no_plots:
        os.makedirs(args.outdir, exist_ok=True)
        set_plot_style()
        print("\n" + "=" * 94)
        print(f"6. GÉNÉRATION DES VISUALISATIONS DANS '{args.outdir}'")
        print("=" * 94)
        f1 = plot_fig1_counts_and_cooccurrence(df_train, args.outdir)
        print(f"  [OK] Figure 1 sauvegardée : {f1}")
        f2 = plot_fig2_severity_distributions(df_train, args.outdir)
        print(f"  [OK] Figure 2 sauvegardée : {f2}")
        f3 = plot_fig3_tails_and_joint_behavior(df_train, args.outdir, train_ds=train_ds)
        print(f"  [OK] Figure 3 sauvegardée : {f3}")

    print("\n" + "=" * 94)


if __name__ == "__main__":
    main()
