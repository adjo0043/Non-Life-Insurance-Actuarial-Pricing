"""Compare les quatre variables cibles de sinistralité matérielle (MD) et corporelle (BI)."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

_EDA_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EDA_DIR.parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
for _p in (str(_SRC_DIR), str(_EDA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from actuarial_pricing import PolicyDataset  # noqa: E402
from _eda_style import PALETTE, euro_tick_fmt, save_figure, setup_publication_style  # noqa: E402

_TARGET_COLS: tuple[str, ...] = (
    "claim_nb_tpl_md",
    "claim_nb_tpl_bi",
    "claim_amt_cut_tpl_md",
    "claim_amt_cut_tpl_bi",
)

def load_and_prepare_data(filepath: str) -> tuple[pd.DataFrame, PolicyDataset]:
    """Charge le fichier CSV via `PolicyDataset` et prépare les quatre variables cibles MD et BI.

    Args:
        filepath: Chemin vers le fichier CSV du portefeuille (absolu ou relatif à la racine du projet).

    Returns:
        Couple `(df, train_ds)` regroupant le tableau complet typé et le jeu d'apprentissage `PolicyDataset`.

    Raises:
        SystemExit: Si le fichier est introuvable ou si des colonnes cibles manquent.
    """
    if not os.path.exists(filepath):
        candidate = _PROJECT_ROOT / filepath
        if not os.path.isabs(filepath) and candidate.exists():
            filepath = str(candidate)
        else:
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

    missing_cols = [c for c in _TARGET_COLS if c not in df.columns]
    if missing_cols:
        sys.exit(f"[ERREUR] Colonnes cibles absentes du CSV : {missing_cols}")

    is_train = df["purpose"].astype(str).str.strip().str.lower() == "train"
    print("\n--- Contrôle d'intégrité numérique sur l'échantillon TRAIN ---")
    print(f"{'Variable':<24} | {'NA bruts':>10} | {'Valeurs non numériques':>24}")
    print("-" * 66)
    for col in ("admi_risk_exposure", *_TARGET_COLS):
        s_raw = df.loc[is_train, col]
        n_na = int(s_raw.isna().sum())
        s_num = pd.to_numeric(s_raw, errors="coerce")
        n_bad = int((s_raw.notna() & s_num.isna()).sum())
        print(f"{col:<24} | {n_na:>10,} | {n_bad:>24,}")

    df["admi_risk_exposure"] = dataset.column_array("admi_risk_exposure")

    df["admi_risk_year"] = dataset.column_array("admi_risk_year")
    for col in _TARGET_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df, train_ds

def inspect_targets_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule et affiche les statistiques comparatives des cibles MD et BI sur la partition `train`.

    Args:
        df: Tableau complet contenant la colonne `purpose`, l'exposition et les quatre variables cibles.

    Returns:
        Sous-tableau filtré sur la partition `train` après contrôle d'intégrité.

    Raises:
        ValueError: Si une colonne cible contient des valeurs manquantes sur la partition `train`.
    """
    print("\n" + "=" * 94)
    print("2. CONTRÔLE DU PARTITIONNEMENT (train vs game) & INVARIANTS LOGIQUES")
    print("=" * 94)

    purpose_s = df["purpose"].astype(str).str.strip().str.lower()
    for p_val in ("train", "game"):
        sub = df.loc[purpose_s == p_val]
        na_counts = {c: int(sub[c].isna().sum()) for c in _TARGET_COLS}
        print(f"Partition '{p_val:<5}' : {len(sub):>7,} polices | NA par cible : {na_counts}")

    df.loc[purpose_s == "game", list(_TARGET_COLS)] = np.nan
    df_train = df.loc[purpose_s == "train"].copy()

    for col in _TARGET_COLS:
        if bool(df_train[col].isna().any()):
            raise ValueError(f"Target column '{col}' contains unexpected NaN values on train partition.")

    for peril, nb_col, amt_col in (
        ("TPL_MD (Matériel)", "claim_nb_tpl_md", "claim_amt_cut_tpl_md"),
        ("TPL_BI (Corporel)", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi"),
    ):
        nb, amt = df_train[nb_col], df_train[amt_col]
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

    for label, col in (
        ("Dommages Matériels (claim_nb_tpl_md)", "claim_nb_tpl_md"),
        ("Dommages Corporels (claim_nb_tpl_bi)", "claim_nb_tpl_bi"),
    ):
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

    for label, nb_col, amt_col in (
        ("TPL_MD (Matériel)", "claim_nb_tpl_md", "claim_amt_cut_tpl_md"),
        ("TPL_BI (Corporel)", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi"),
    ):
        pos = df_train[df_train[nb_col] >= 1]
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
        q_vals = np.quantile(s_i, [0.50, 0.90, 0.95, 0.99])

        print(f"\n>>> {label} ({amt_col}) - Polices sinistrées (N_i >= 1) : {n_pos:,} ({int(total_claims):,} sinistres) <<<")
        print(
            f"  Coût cumulé : {total_cost:,.2f} € | Sévérité moy. pondérée : {weighted_mean_sev:,.2f} € | "
            f"Écart-type pondéré : {std_sev:,.2f} € (CV={cv_sev:.2f}) | Prime pure : {pure_premium:,.2f} €"
        )
        print(
            f"  Min : {s_i.min():,.2f} € | Médiane : {q_vals[0]:,.2f} € | P90 : {q_vals[1]:,.2f} € | "
            f"P95 : {q_vals[2]:,.2f} € | P99 : {q_vals[3]:,.2f} € | Max : {s_i.max():,.2f} €"
        )
        print(f"  Micro-sinistres (< 10 €) : {int((s_i < 10).sum())} | > 10 000 € : {int((s_i > 10000).sum())}")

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
    print(
        f"  -> Total sinistrés MD = {n_10 + n_11:,} | Total sinistrés BI = {n_01 + n_11:,} | "
        f"Total MD ou BI = {n_10 + n_11 + n_01:,}"
    )
    return df_train

def set_plot_style() -> None:
    """Configure la charte graphique utilisée pour les figures de diagnostic des cibles."""
    setup_publication_style()

def build_target_claims_dataframe(train_ds: PolicyDataset) -> pd.DataFrame:
    """Construit le tableau des variables cibles MD et BI à partir d'un `PolicyDataset`.

    Args:
        train_ds: Jeu d'apprentissage contenant l'exposition, l'année de risque et les sinistres MD/BI.

    Returns:
        DataFrame regroupant les colonnes d'exposition, d'année et de sinistralité matérielle et corporelle.
    """
    return pd.DataFrame({
        "admi_risk_year": train_ds.column_array("admi_risk_year").astype(int),
        "admi_risk_exposure": train_ds.column_array("admi_risk_exposure").astype(float),
        "claim_nb_tpl_md": train_ds.column_array("claim_number_md").astype(float),
        "claim_amt_cut_tpl_md": train_ds.column_array("claim_amount_md").astype(float),
        "claim_nb_tpl_bi": train_ds.column_array("claim_number_bi").astype(float),
        "claim_amt_cut_tpl_bi": train_ds.column_array("claim_amount_bi").astype(float),
    })

def plot_fig1_counts_and_cooccurrence(df_train: pd.DataFrame, outdir: str | Path) -> str:
    """Trace la distribution des comptages MD et BI ainsi que leur co-occurrence.

    Args:
        df_train: Tableau d'apprentissage contenant les comptages matériels et corporels.
        outdir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin du fichier image sauvegardé.
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    plt.subplots_adjust(wspace=0.28)

    md_c = df_train["claim_nb_tpl_md"].astype(int).value_counts().sort_index()
    bi_c = df_train["claim_nb_tpl_bi"].astype(int).value_counts().sort_index()
    all_k = sorted(set(md_c.index) | set(bi_c.index))
    xk = np.arange(len(all_k))
    w = 0.36
    b_md = ax_a.bar(xk - w / 2, [md_c.get(k, 0) for k in all_k], w, color=PALETTE["blue"], edgecolor="#222222", label="Matériel (MD)")
    b_bi = ax_a.bar(xk + w / 2, [bi_c.get(k, 0) for k in all_k], w, color=PALETTE["orange"], edgecolor="#222222", label="Corporel (BI)")
    ax_a.set_yscale("log")
    ax_a.set_xticks(xk)
    ax_a.set_xticklabels([f"N={k}" for k in all_k])
    ax_a.set_ylabel("Polices (log)")
    ax_a.set_title("A. Distribution des comptages (MD vs BI)")
    ax_a.legend(fontsize=8.2)
    for b in list(b_md) + list(b_bi):
        h = b.get_height()
        if h > 0:
            ax_a.annotate(f"{int(h):,}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold")
    sns.despine(ax=ax_a)

    md_pos, bi_pos = df_train["claim_nb_tpl_md"] >= 1, df_train["claim_nb_tpl_bi"] >= 1
    cats = ["MD seul\n(MD>=1, BI=0)", "Mixte\n(MD>=1, BI>=1)", "BI seul\n(MD=0, BI>=1)"]
    vals = [int((md_pos & ~bi_pos).sum()), int((md_pos & bi_pos).sum()), int((~md_pos & bi_pos).sum())]
    bars = ax_b.bar(cats, vals, color=[PALETTE["blue"], PALETTE["purple"], PALETTE["orange"]], edgecolor="#222222", width=0.55)
    for b in bars:
        h = b.get_height()
        ax_b.annotate(f"{h:,}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax_b.set_ylim(0, max(vals) * 1.16)
    ax_b.set_ylabel("Polices sinistrées")
    ax_b.set_title("B. Co-occurrence MD x BI")
    sns.despine(ax=ax_b)

    outpath = os.path.join(str(outdir), "target_claims_fig1_counts_frequencies.png")
    save_figure(fig, outpath)
    return outpath

def plot_fig2_severity_distributions(df_train: pd.DataFrame, outdir: str | Path) -> str:
    """Trace la distribution de sévérité MD et l'évolution annuelle des coûts moyens MD et BI.

    Args:
        df_train: Tableau d'apprentissage contenant les montants, comptages et années de risque.
        outdir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin du fichier image sauvegardé.
    """
    pos_md = df_train[df_train["claim_nb_tpl_md"] >= 1]
    s_md = (pos_md["claim_amt_cut_tpl_md"] / pos_md["claim_nb_tpl_md"]).dropna().to_numpy(dtype=np.float64)
    s_md = s_md[s_md > 0]
    mean_md_w = float(pos_md["claim_amt_cut_tpl_md"].sum() / pos_md["claim_nb_tpl_md"].sum())

    fig, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    plt.subplots_adjust(wspace=0.26)

    p99_md = float(np.quantile(s_md, 0.99)) if len(s_md) > 0 else 1.0
    ax_s1.hist(s_md[s_md <= p99_md], bins=45, color=PALETTE["blue"], alpha=0.80, edgecolor="white")
    ax_s1.axvline(mean_md_w, color=PALETTE["orange"], ls="--", lw=1.9, label=f"Moyenne : {mean_md_w:,.0f} €")
    ax_s1.axvline(float(np.median(s_md)), color=PALETTE["black"], ls="-.", lw=1.9, label=f"Médiane : {np.median(s_md):,.0f} €")
    ax_s1.xaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
    ax_s1.set_xlabel("Coût par sinistre MD (€, <= P99)")
    ax_s1.set_ylabel("Sinistrés")
    ax_s1.set_title(f"A. Distribution MD (n={len(s_md):,})")
    ax_s1.legend(fontsize=8.2)
    sns.despine(ax=ax_s1)

    yrs_l, sm_l, sb_l = [], [], []
    for yr, g in df_train.groupby(df_train["admi_risk_year"].dropna().astype(int)):
        yrs_l.append(str(yr))
        sm_l.append(float(g["claim_amt_cut_tpl_md"].sum() / max(g["claim_nb_tpl_md"].sum(), 1)))
        sb_l.append(float(g["claim_amt_cut_tpl_bi"].sum() / max(g["claim_nb_tpl_bi"].sum(), 1)))
    x_s = np.arange(len(yrs_l))
    b1 = ax_s2.bar(x_s - 0.18, sm_l, 0.36, color=PALETTE["blue"], edgecolor="#222222", label="Sévérité moy. MD")
    b2 = ax_s2.bar(x_s + 0.18, sb_l, 0.36, color=PALETTE["orange"], edgecolor="#222222", label="Sévérité moy. BI")
    for b in list(b1) + list(b2):
        h = b.get_height()
        if h > 0:
            ax_s2.annotate(euro_tick_fmt(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.6)
    ax_s2.set_xticks(x_s)
    ax_s2.set_xticklabels(yrs_l)
    ax_s2.yaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
    ax_s2.set_ylabel("Coût moyen (€)")
    ax_s2.set_title("B. Évolution annuelle MD vs BI (2021–2024)")
    ax_s2.legend(fontsize=8.2)
    sns.despine(ax=ax_s2)

    outpath = os.path.join(str(outdir), "target_claims_fig2_severities.png")
    save_figure(fig, outpath)
    return outpath

def plot_fig3_mixed_claims_dependence(df_train: pd.DataFrame, outdir: str | Path) -> str:
    """Trace le nuage de points des coûts matériels et corporels pour les sinistres mixtes.

    Args:
        df_train: Tableau d'apprentissage contenant les comptages et montants MD et BI.
        outdir: Dossier de sortie où enregistrer la figure.

    Returns:
        Chemin du fichier image sauvegardé.
    """
    both = df_train[(df_train["claim_nb_tpl_md"] >= 1) & (df_train["claim_nb_tpl_bi"] >= 1)]
    fig, ax = plt.subplots(figsize=(6.8, 5.6))

    if len(both) > 0:
        x_m = both["claim_amt_cut_tpl_md"].to_numpy(dtype=np.float64)
        y_b = both["claim_amt_cut_tpl_bi"].to_numpy(dtype=np.float64)
        ax.scatter(x_m, y_b, color=PALETTE["blue"], alpha=0.72, edgecolors="#222222", lw=0.4, s=40, label=f"Sinistres mixtes (n={len(both)})")
        lo_v = min(float(x_m.min()), float(y_b.min())) * 0.8
        hi_v = max(float(x_m.max()), float(y_b.max())) * 1.2
        ax.plot([lo_v, hi_v], [lo_v, hi_v], "--", color=PALETTE["orange"], lw=1.6, label=f"Parité BI = MD ({100.0 * np.mean(y_b > x_m):.1f} % avec BI > MD)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
        ax.yaxis.set_major_formatter(FuncFormatter(euro_tick_fmt))
        corr_s = both["claim_amt_cut_tpl_md"].corr(both["claim_amt_cut_tpl_bi"], method="spearman")
        ax.set_xlabel("Coût Matériel MD (€, log)")
        ax.set_ylabel("Coût Corporel BI (€, log)")
        ax.set_title(f"Sinistres mixtes MD & BI (Spearman = {corr_s:.2f})")
        ax.legend(loc="upper left", fontsize=8.4)
    else:
        ax.text(0.5, 0.5, "Aucun sinistre mixte MD & BI", ha="center", va="center")
        ax.set_title("Sinistres mixtes MD & BI")
    sns.despine(ax=ax)

    outpath = os.path.join(str(outdir), "target_claims_fig3_sinistres_mixtes.png")
    save_figure(fig, outpath)
    return outpath

def plot_all_target_claim_figures(df_train: pd.DataFrame, outdir: str | Path) -> tuple[str, str, str]:
    """Génère l'ensemble des trois figures d'audit des variables cibles MD et BI.

    Args:
        df_train: Tableau d'apprentissage contenant les variables cibles MD et BI.
        outdir: Dossier de sortie où enregistrer les figures.

    Returns:
        Triplet des chemins des trois images générées.
    """
    os.makedirs(str(outdir), exist_ok=True)
    return (
        plot_fig1_counts_and_cooccurrence(df_train, outdir),
        plot_fig2_severity_distributions(df_train, outdir),
        plot_fig3_mixed_claims_dependence(df_train, outdir),
    )

def main() -> None:
    """Exécute en ligne de commande l'audit statistique et visuel des cibles MD et BI."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Audit comparatif des 4 variables cibles (MD & BI).")
    parser.add_argument("--input", "-i", type=str, default="Data/sample_auto_ulb.csv", help="Chemin vers le fichier CSV")
    parser.add_argument("--outdir", "-o", type=str, default="outputs/figures_targets_inspect", help="Dossier de sauvegarde des figures")
    parser.add_argument("--no-plots", action="store_true", default=False, help="Désactive la génération des graphiques")
    args = parser.parse_args()

    df, _ = load_and_prepare_data(args.input)
    df_train = inspect_targets_statistics(df)

    if not args.no_plots:
        os.makedirs(args.outdir, exist_ok=True)
        set_plot_style()
        print("\n" + "=" * 94)
        print(f"6. GÉNÉRATION DES VISUALISATIONS DANS '{args.outdir}'")
        print("=" * 94)
        for idx, fn in enumerate(
            (plot_fig1_counts_and_cooccurrence, plot_fig2_severity_distributions, plot_fig3_mixed_claims_dependence),
            start=1,
        ):
            outpath = fn(df_train, args.outdir)
            print(f"  [OK] Figure {idx} sauvegardée : {outpath}")

    print("\n" + "=" * 94)

if __name__ == "__main__":
    main()