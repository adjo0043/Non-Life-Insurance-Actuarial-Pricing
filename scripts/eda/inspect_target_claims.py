"""Audit statistique et visualisation des quatre variables cibles de sinistralité (MD et BI).

Usage :
    python scripts/eda/inspect_target_claims.py -i Data/sample_auto_ulb.csv -o outputs/audit_targets
"""

import argparse
import math
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# 1. FONCTIONS DE RÉPARATION DU SCRIPT R (OPTIONNELLES / AU CAS OÙ)
# ==============================================================================
def to_num_scalar(val) -> float:
    """Équivalent exact de to_num <- function(x) suppressWarnings(as.numeric(x))."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return np.nan
    s = str(val).strip()
    if s in ("", "NA", "na", "N/A", "null", "NULL", "None", "nan"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def no_dots_scalar(val) -> float:
    """Équivalent exact de no_dots <- function(x) to_num(gsub('.', '', x, fixed=TRUE))."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return np.nan
    s = str(val).strip().replace(".", "")
    return to_num_scalar(s)


def reduce_to_scalar(val, limit: float) -> float:
    """
    Équivalent exact de reduce_to <- function(x, limit) de data_preprocessing.R :
    y <- no_dots(x) ; y / 10^pmax(ceiling(log10(y / limit)), 0)
    Conservé uniquement en secours si --apply-simon-r-fix est activé.
    """
    direct = to_num_scalar(val)
    if not np.isnan(direct) and 0.0 <= direct <= limit:
        return direct
    y = no_dots_scalar(val)
    if np.isnan(y) or y <= 0.0:
        return 0.0 if y == 0.0 else np.nan
    power = max(math.ceil(math.log10(y / limit)), 0)
    return y / (10.0 ** power)


def apply_simon_r_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Applique la correction historique data_preprocessing.R (uniquement si demandé)."""
    print("[INFO] Application de la correction R (--apply-simon-r-fix activé)...")
    df = df.copy()
    if "admi_risk_exposure" in df.columns:
        df["admi_risk_exposure"] = [
            reduce_to_scalar(v, limit=2.0) for v in df["admi_risk_exposure"]
        ]
    if "geo_postcode_lng" in df.columns:
        df["geo_postcode_lng"] = [
            reduce_to_scalar(v, limit=6.0) for v in df["geo_postcode_lng"]
        ]
    if "geo_postcode_lat" in df.columns:
        df["geo_postcode_lat"] = [
            reduce_to_scalar(v, limit=52.0) for v in df["geo_postcode_lat"]
        ]
    return df


def hill_estimator(posit_series: np.ndarray, k: int) -> float:
    """Calcule l'estimateur de Hill xi_hat sur les k plus grandes valeurs."""
    s = np.sort(posit_series[posit_series > 0])
    n = len(s)
    if n <= k or k < 1:
        return np.nan
    log_s = np.log(s)
    return float(np.mean(log_s[-k:] - log_s[-k - 1]))


# ==============================================================================
# 2. CHARGEMENT DE LA BASE CORRIGÉE ET AUDIT DE PARSING
# ==============================================================================
def load_and_prepare_data(filepath: str, apply_r_fix: bool = False) -> pd.DataFrame:
    if not os.path.exists(filepath):
        sys.exit(f"[ERREUR] Fichier introuvable : '{filepath}'")

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","

    print("=" * 94)
    print(f"1. LECTURE DE LA BASE DE DONNÉES ({filepath})")
    print("=" * 94)

    df = pd.read_csv(
        filepath,
        sep=sep,
        dtype=str,
        encoding="utf-8",
        na_values=["", "NA", "na", "N/A", "null", "NULL"],
        keep_default_na=True,
        low_memory=False,
    )
    print(f"Dimensions totales : {len(df):,} lignes x {df.shape[1]} colonnes.")
    print(f"Mode correction R : {'ACTIVÉ' if apply_r_fix else 'DÉSACTIVÉ (base déjà corrigée)'}")

    # Gestion transparente de l'alias claim_amt_cut_md <-> claim_amt_cut_tpl_md
    if "claim_amt_cut_md" in df.columns and "claim_amt_cut_tpl_md" not in df.columns:
        print("[NOTE] Alias détecté : 'claim_amt_cut_md' -> 'claim_amt_cut_tpl_md'")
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

    # Contrôle rapide d'intégrité numérique avant conversion
    is_train = df["purpose"].astype(str).str.strip().str.lower() == "train"
    print("\n--- Contrôle d'intégrité numérique sur l'échantillon TRAIN ---")
    print(f"{'Variable':<24} | {'NA bruts':>10} | {'Valeurs non numériques':>24}")
    print("-" * 66)
    for col in ["admi_risk_exposure"] + target_cols:
        if col not in df.columns:
            continue
        s_raw = df.loc[is_train, col]
        n_na = int(s_raw.isna().sum())
        s_num = pd.to_numeric(s_raw, errors="coerce")
        n_bad = int((s_raw.notna() & s_num.isna()).sum())
        print(f"{col:<24} | {n_na:>10,} | {n_bad:>24,}")

    # Application optionnelle du correctif R de Simon
    if apply_r_fix:
        df = apply_simon_r_preprocessing(df)
    else:
        df["admi_risk_exposure"] = pd.to_numeric(df["admi_risk_exposure"], errors="coerce")

    # Conversion numérique standard des variables utiles
    df["admi_risk_year"] = pd.to_numeric(df.get("admi_risk_year"), errors="coerce")
    df["veh_value"] = pd.to_numeric(df.get("veh_value"), errors="coerce")
    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ==============================================================================
# 3. ANALYSE STATISTIQUE DES 4 VARIABLES CIBLES SUR TRAIN
# ==============================================================================
def inspect_targets_statistics(df: pd.DataFrame) -> pd.DataFrame:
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
        counts = df_train[col].fillna(0).astype(int)
        val_counts = counts.value_counts().sort_index()
        tot_claims = int(counts.sum())
        freq_ann = (tot_claims / total_exp) * 100.0
        mean_raw = float(counts.mean())
        var_raw = float(counts.var(ddof=1))
        vmr_raw = var_raw / mean_raw if mean_raw > 0 else np.nan

        lambda_hat = tot_claims / total_exp
        mu_hat = exp * lambda_hat
        valid = mu_hat > 0
        phi_pearson = float(
            np.sum(((counts[valid] - mu_hat[valid]) ** 2) / mu_hat[valid]) / (valid.sum() - 1)
        )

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
    print("4. DISTRIBUTION DES COÛTS (claim_amt_cut_*) & SÉVÉRITÉS (S_i = C_i / N_i)")
    print("=" * 94)

    for label, nb_col, amt_col in [
        ("TPL_MD (Matériel)", "claim_nb_tpl_md", "claim_amt_cut_tpl_md"),
        ("TPL_BI (Corporel)", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi"),
    ]:
        pos = df_train[df_train[nb_col] >= 1].copy()
        n_pos = len(pos)
        if n_pos == 0:
            continue

        c_i = pos[amt_col].values.astype(float)
        n_i = pos[nb_col].values.astype(float)
        s_i = c_i / n_i

        total_cost = float(c_i.sum())
        weighted_mean_sev = total_cost / float(n_i.sum())
        std_sev = float(np.std(s_i, ddof=1))
        cv_sev = std_sev / float(np.mean(s_i))
        pure_premium = total_cost / total_exp

        q_levels = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        q_vals = np.quantile(s_i, q_levels)

        valid_val = pos["veh_value"] > 0
        ratios = s_i[valid_val] / pos.loc[valid_val, "veh_value"].values
        n_ratio_gt_1 = int((ratios > 1.0).sum())

        hill_50 = hill_estimator(s_i, k=min(50, max(len(s_i) - 1, 1)))

        print(f"\n>>> {label} ({amt_col}) - Polices sinistrées (N_i >= 1) : {n_pos:,} <<<")
        print(
            f"  Coût cumulé : {total_cost:,.2f} € | Sévérité moy. : {weighted_mean_sev:,.2f} € | "
            f"Écart-type : {std_sev:,.2f} € (CV={cv_sev:.2f}) | Prime pure : {pure_premium:,.2f} €"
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
    md_pos = df_train["claim_nb_tpl_md"].fillna(0) >= 1
    bi_pos = df_train["claim_nb_tpl_bi"].fillna(0) >= 1
    n_00 = int((~md_pos & ~bi_pos).sum())
    n_10 = int((md_pos & ~bi_pos).sum())
    n_01 = int((~md_pos & bi_pos).sum())
    n_11 = int((md_pos & bi_pos).sum())
    print(f"  - Aucun sinistre        (MD=0, BI=0) : {n_00:>8,} polices")
    print(f"  - Matériel uniquement   (MD>=1, BI=0): {n_10:>8,} polices")
    print(f"  - Corporel uniquement   (MD=0, BI>=1): {n_01:>8,} polices")
    print(f"  - Matériel ET Corporel  (MD>=1, BI>=1): {n_11:>8,} polices")
    print(f"  -> Total sinistrés MD = {n_10 + n_11:,} | Total sinistrés BI = {n_01 + n_11:,} | Total MD ou BI = {n_10 + n_11 + n_01:,}")

    return df_train


# ==============================================================================
# 4. MODULE DE VISUALISATION DES 4 VARIABLES CIBLES (3 FIGURES)
# ==============================================================================
def set_plot_style() -> None:
    plt.rcParams.update(
        {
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
        }
    )


def plot_fig1_counts_and_cooccurrence(df_train: pd.DataFrame, outdir: str) -> str:
    """
    Figure 1 : Distribution des nombres de sinistres (MD vs BI), co-occurrence MD x BI
    et évolution annuelle des fréquences (2021-2024).
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panneau A : Comptages MD vs BI (échelle log pour visualiser les classes rares)
    ax = axes[0]
    md_counts = df_train["claim_nb_tpl_md"].fillna(0).astype(int).value_counts().sort_index()
    bi_counts = df_train["claim_nb_tpl_bi"].fillna(0).astype(int).value_counts().sort_index()
    all_k = sorted(set(md_counts.index).union(set(bi_counts.index)))
    x = np.arange(len(all_k))
    width = 0.36

    bars_md = ax.bar(
        x - width / 2,
        [md_counts.get(k, 0) for k in all_k],
        width,
        label="Matériel (claim_nb_tpl_md)",
        color="#1E40AF",
    )
    bars_bi = ax.bar(
        x + width / 2,
        [bi_counts.get(k, 0) for k in all_k],
        width,
        label="Corporel (claim_nb_tpl_bi)",
        color="#D97706",
    )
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

    # Panneau B : Répartition des polices sinistrées (MD seul, Mixte MD+BI, BI seul)
    ax = axes[1]
    md_pos = df_train["claim_nb_tpl_md"].fillna(0) >= 1
    bi_pos = df_train["claim_nb_tpl_bi"].fillna(0) >= 1
    categories = [
        "MD uniquement\n(MD>=1, BI=0)",
        "Mixte MD & BI\n(MD>=1, BI>=1)",
        "BI uniquement\n(MD=0, BI>=1)",
    ]
    values = [
        int((md_pos & ~bi_pos).sum()),
        int((md_pos & bi_pos).sum()),
        int((~md_pos & bi_pos).sum()),
    ]
    colors = ["#2563EB", "#7C3AED", "#EA580C"]
    bars = ax.bar(categories, values, color=colors, width=0.55)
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

    # Panneau C : Fréquence annualisée 2021-2024 (MD sur axe gauche, BI sur axe droit)
    ax = axes[2]
    ax_bi = ax.twinx()
    ax_bi.grid(False)

    years, freq_md, freq_bi = [], [], []
    for yr, grp in df_train.groupby(df_train["admi_risk_year"].dropna().astype(int)):
        e_sum = float(grp["admi_risk_exposure"].sum())
        years.append(str(yr))
        freq_md.append(float(grp["claim_nb_tpl_md"].sum()) / e_sum * 100.0)
        freq_bi.append(float(grp["claim_nb_tpl_bi"].sum()) / e_sum * 100.0)

    l1 = ax.plot(years, freq_md, marker="o", linewidth=2.2, color="#1E40AF", label="Fréq. MD (%)")
    l2 = ax_bi.plot(years, freq_bi, marker="s", linewidth=2.2, linestyle="--", color="#D97706", label="Fréq. BI (%)")
    ax.set_xlabel("Année de souscription (admi_risk_year)")
    ax.set_ylabel("Fréquence Matérielle MD (%)", color="#1E40AF")
    ax_bi.set_ylabel("Fréquence Corporelle BI (%)", color="#D97706")
    ax.set_title("C. Évolution temporelle des fréquences (2021-2024)")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", frameon=True)

    fig.suptitle("Diagnostic Visuel 1 - Comptages, Co-occurrence et Fréquences (TRAIN)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    outpath = os.path.join(outdir, "target_claims_fig1_counts_frequencies.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def plot_fig2_severity_distributions(df_train: pd.DataFrame, outdir: str) -> str:
    """
    Figure 2 : Distribution des coûts moyens par sinistre S_i = C_i / N_i (MD vs BI),
    log-densité, boxplots comparatifs et évolution annuelle de la sévérité / prime pure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    pos_md = df_train[df_train["claim_nb_tpl_md"] >= 1]
    pos_bi = df_train[df_train["claim_nb_tpl_bi"] >= 1]
    s_md = (pos_md["claim_amt_cut_tpl_md"] / pos_md["claim_nb_tpl_md"]).dropna().values
    s_bi = (pos_bi["claim_amt_cut_tpl_bi"] / pos_bi["claim_nb_tpl_bi"]).dropna().values

    # Panneau A : Histogramme des coûts MD (tronqué à P99 pour lisibilité)
    ax = axes[0, 0]
    p99_md = float(np.quantile(s_md, 0.99)) if len(s_md) > 0 else 1.0
    ax.hist(s_md[s_md <= p99_md], bins=45, color="#1E40AF", alpha=0.82, edgecolor="white")
    ax.axvline(np.mean(s_md), color="#DC2626", linestyle="--", linewidth=1.8, label=f"Moyenne : {np.mean(s_md):,.0f} €")
    ax.axvline(np.median(s_md), color="#10B981", linestyle="-.", linewidth=1.8, label=f"Médiane : {np.median(s_md):,.0f} €")
    ax.set_xlabel("Coût par sinistre S_i (€) [jusqu'au P99]")
    ax.set_ylabel("Nombre de polices sinistrées")
    ax.set_title(f"A. Distribution de claim_amt_cut_tpl_md (n = {len(s_md):,})")
    ax.legend(frameon=True)

    # Panneau B : Histogramme sur échelle log10 (superposition MD vs BI)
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

    # Panneau C : Boxplots horizontaux sur échelle log10 + quantiles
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

    # Panneau D : Évolution annuelle (2021-2024) de la sévérité moyenne MD & BI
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


def plot_fig3_tails_and_joint_behavior(df_train: pd.DataFrame, outdir: str) -> str:
    """
    Figure 3 : Analyse des queues de sévérité (Mean Excess Plot, Hill Plot sur TPL_MD)
    et nuage de points conjoint des coûts (MD vs BI) sur les sinistres mixtes.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    pos_md = df_train[df_train["claim_nb_tpl_md"] >= 1]
    s_md = np.sort((pos_md["claim_amt_cut_tpl_md"] / pos_md["claim_nb_tpl_md"]).dropna().values)

    # Panneau A : Mean Excess Plot e_n(u) = E[S - u | S > u] avec contrainte k(u) >= 30
    ax = axes[0]
    if len(s_md) > 40:
        u_grid = np.linspace(np.quantile(s_md, 0.50), np.quantile(s_md, 0.99), 40)
        u_valid, me_vals, ci_low, ci_high = [], [], [], []
        for u in u_grid:
            exc = s_md[s_md > u] - u
            if len(exc) >= 30:
                u_valid.append(u)
                m = float(np.mean(exc))
                se = float(np.std(exc, ddof=1) / np.sqrt(len(exc)))
                me_vals.append(m)
                ci_low.append(m - 1.96 * se)
                ci_high.append(m + 1.96 * se)

        ax.plot(u_valid, me_vals, color="#1E40AF", marker="o", markersize=4, linewidth=1.8, label="Excès moyen e_n(u)")
        ax.fill_between(u_valid, ci_low, ci_high, color="#93C5FD", alpha=0.35, label="IC 95 % (k >= 30)")
        p95 = float(np.quantile(s_md, 0.95))
        ax.axvline(p95, color="#DC2626", linestyle="--", label=f"P95 = {p95:,.0f} €")
        ax.set_xlabel("Seuil u (€)")
        ax.set_ylabel("Excès moyen E[S - u | S > u] (€)")
        ax.set_title("A. Mean Excess Plot - Sévérité TPL_MD")
        ax.legend(frameon=True, fontsize=8)

    # Panneau B : Estimateur de Hill xi_hat(k) pour k in [20, 250]
    ax = axes[1]
    max_k = min(250, len(s_md) - 2)
    if max_k >= 25:
        k_vals = np.arange(20, max_k + 1)
        hill_vals = [hill_estimator(s_md, int(k)) for k in k_vals]
        se_vals = [val / np.sqrt(k) for val, k in zip(hill_vals, k_vals)]
        ax.plot(k_vals, hill_vals, color="#047857", linewidth=2.0, label="Indice de Hill xi_hat(k)")
        ax.fill_between(
            k_vals,
            np.array(hill_vals) - 1.96 * np.array(se_vals),
            np.array(hill_vals) + 1.96 * np.array(se_vals),
            color="#6EE7B7",
            alpha=0.35,
            label="IC asymptotique 95 %",
        )
        ax.axhline(0.5, color="#DC2626", linestyle=":", label="Seuil variance infinie (xi = 0.5)")
        ax.set_xlabel("Nombre d'excès d'ordre k")
        ax.set_ylabel("Indice de queue de Hill xi_hat")
        ax.set_title("B. Hill Plot - Queue Pareto TPL_MD")
        ax.legend(frameon=True, fontsize=8)

    # Panneau C : Co-occurrence des coûts sur les polices ayant MD >= 1 et BI >= 1
    ax = axes[2]
    both = df_train[(df_train["claim_nb_tpl_md"] >= 1) & (df_train["claim_nb_tpl_bi"] >= 1)]
    if len(both) > 0:
        x_md = both["claim_amt_cut_tpl_md"].values
        y_bi = both["claim_amt_cut_tpl_bi"].values
        ax.scatter(x_md, y_bi, alpha=0.65, color="#7C3AED", edgecolors="black", linewidth=0.4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        corr_s = both["claim_amt_cut_tpl_md"].corr(both["claim_amt_cut_tpl_bi"], method="spearman")
        ax.set_xlabel("Coût Matériel claim_amt_cut_tpl_md (€, log)")
        ax.set_ylabel("Coût Corporel claim_amt_cut_tpl_bi (€, log)")
        ax.set_title(f"C. Sinistres mixtes MD & BI (n={len(both)}, Spearman={corr_s:.2f})")
    else:
        ax.text(0.5, 0.5, "Aucun sinistre mixte MD & BI", ha="center", va="center")

    fig.suptitle("Diagnostic Visuel 3 - Valeurs Extrêmes (TPL_MD) et Dépendance Coûts MD x BI", fontsize=13, fontweight="bold")
    fig.tight_layout()
    outpath = os.path.join(outdir, "target_claims_fig3_extremes_joint.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


# ==============================================================================
# 5. POINT D'ENTRÉE PRINCIPAL (CLI)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Audit statistique et visualisation des 4 variables cibles (MD & BI)."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="Data/sample_auto_ulb.csv",
        help="Chemin vers le fichier CSV (défaut: Data/sample_auto_ulb.csv)",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        type=str,
        default="outputs/figures_targets_inspect",
        help="Dossier de sauvegarde des figures (défaut: outputs/figures_targets_inspect)",
    )
    parser.add_argument(
        "--apply-simon-r-fix",
        action="store_true",
        default=False,
        help="Active la réparation R (reduce_to). Désactivé par défaut car la nouvelle base est déjà corrigée.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Désactive la génération des graphiques si on souhaite uniquement la sortie console.",
    )
    args = parser.parse_args()

    df = load_and_prepare_data(args.input, apply_r_fix=args.apply_simon_r_fix)
    df_train = inspect_targets_statistics(df)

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
        f3 = plot_fig3_tails_and_joint_behavior(df_train, args.outdir)
        print(f"  [OK] Figure 3 sauvegardée : {f3}")

    print("\n" + "=" * 94)


if __name__ == "__main__":
    main()