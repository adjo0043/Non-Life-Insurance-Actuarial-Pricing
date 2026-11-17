"""Charte graphique, constantes et utilitaires d'export pour l'analyse exploratoire (EDA)."""

from __future__ import annotations

import os
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from actuarial_pricing.analytics import GroupedClaimsTable  # noqa: E402

# ==============================================================================
# 0. PARAMÈTRES DE L'ANALYSE EXPLORATOIRE
# ==============================================================================
REFERENCE_YEAR: int = 2024
MIN_EXCEEDANCES: int = 30
RARE_LEVEL_MIN_EXPOSURE: float = 100.0
N_QUANTILE_BINS: int = 8
GEO_COORD_QUANTILE_BINS: int = 20

# Variables des analyses univariées : (colonne, discrétisation par quantiles ?)
ONE_WAY_VARIABLES: tuple[tuple[str, bool], ...] = (
    ("veh_power", True),
    ("veh_value", True),
    ("veh_weight", True),
    ("veh_age", True),
    ("cont_seniority", True),
    ("veh_years_claim_free", True),
    ("veh_fuel", False),
    ("veh_use", False),
    ("veh_type", False),
    ("veh_make", False),
    ("veh_seats", False),
    ("driv_y_add_flg", False),
)

# ==============================================================================
# 1. PALETTES ACCESSIBLES (OKABE-ITO) & CHARTE GRAPHIQUE
# ==============================================================================
OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "yellow": "#F0E442",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "black": "#222222",
    "grey": "#7F7F7F",
}
PALETTE: dict[str, str] = OKABE_ITO

YEAR_PALETTE: dict[int, str] = {
    2021: "#0072B2",  # Bleu (Année COVID)
    2022: "#56B4E9",  # Bleu ciel
    2023: "#009E73",  # Vert
    2024: "#D55E00",  # Orange / Vermillon (Année de référence)
}


def setup_publication_style() -> None:
    """Configure le style graphique Matplotlib pour une intégration directe dans le rapport."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E5E5E5",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


set_infovis_style = setup_publication_style


def save_figure(fig: plt.Figure, out_path: str) -> None:
    """Sauvegarde une figure Matplotlib sur disque sans masquer les erreurs d'écriture."""
    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    try:
        fig.savefig(out_path)
    finally:
        plt.close(fig)
    print(f"[SAUVEGARDÉ] {out_path}")


def save_table(df: pd.DataFrame | pd.Series, out_path: str, *, index: bool = False) -> None:
    """Sauvegarde un DataFrame ou une Series Pandas au format CSV (séparateur ';')."""
    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(out_path, sep=";", index=index, encoding="utf-8")


def format_cat_series(series: pd.Series, is_int_code: bool = False) -> pd.Series:
    """Normalise une série catégorielle en chaîne de caractères pour l'audit des modalités."""
    if is_int_code:
        num = pd.to_numeric(series, errors="coerce")
        return pd.Series(
            [f"{int(v)}" if not np.isnan(v) else "Missing" for v in num],
            index=series.index,
            dtype=str,
        )
    return series.fillna("Missing").astype(str).str.strip()


def _quantile_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Bornes [a, b) de classes quantiles d'une variable continue (NaN ignorés)."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return [0.0, 1.0]
    q = np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)))
    if q.size < 2:
        low = float(v.min())
        return [low, low + 1.0]
    edges = [float(x) for x in q]
    edges[-1] = float(np.nextafter(edges[-1], np.inf)) + 1e-9 * max(abs(edges[-1]), 1.0)
    return edges


def _print_grouped_table(table: GroupedClaimsTable, *, extra: dict[str, np.ndarray] | None = None) -> None:
    """Affiche un GroupedClaimsTable dans le terminal."""
    head = (
        f"   {'Groupe':<26} | {'Polices':>9} | {'Expo (AP)':>10} | {'Sin.':>6} | {'Fréq. (%)':>9} | "
        f"{'IC 95 % (%)':>15} | {'Sév. moy (€)':>12} | {'Sév. méd (€)':>12}"
    )
    extra = extra or {}
    for name in extra:
        head += f" | {name:>10}"
    print(head)
    for i, lab in enumerate(table.labels):
        line = (
            f"   {lab:<26} | {int(table.n_policies[i]):>9,} | {table.exposure[i]:>10,.1f} | "
            f"{int(table.claims[i]):>6,} | {100 * table.frequency[i]:>9.2f} | "
            f"[{100 * table.freq_ci_low[i]:>5.2f} ; {100 * table.freq_ci_high[i]:>5.2f}] | "
            f"{table.severity_mean[i]:>12,.0f} | {table.severity_median[i]:>12,.0f}"
        )
        for arr in extra.values():
            line += f" | {arr[i]:>10.4f}"
        print(line)


def export_tables(results: dict[str, object], one_way: list[GroupedClaimsTable], out_dir: str) -> None:
    """Exporte les tableaux de diagnostics en CSV (séparateur ';', décimale '.') pour le rapport."""
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(tab_dir, exist_ok=True)
    audit = results["exposure_audit"]
    df_exp = pd.DataFrame(audit.table.to_records())  # type: ignore[attr-defined]
    df_exp["pearson_share"] = audit.pearson_share  # type: ignore[attr-defined]
    save_table(df_exp, os.path.join(tab_dir, "exposure_bands.csv"))
    save_table(
        pd.DataFrame([{
            "lambda_hat": audit.lambda_hat,  # type: ignore[attr-defined]
            "phi_pearson_homogeneous": audit.phi_pearson,  # type: ignore[attr-defined]
            "beta_log_exposure": audit.beta_log_exposure,  # type: ignore[attr-defined]
            "se_beta_log_exposure": audit.se_beta_log_exposure,  # type: ignore[attr-defined]
            "deviance_offset": audit.deviance_offset,  # type: ignore[attr-defined]
            "deviance_free": audit.deviance_free,  # type: ignore[attr-defined]
            "lr_statistic": audit.lr_statistic,  # type: ignore[attr-defined]
            "lr_p_value": audit.lr_p_value,  # type: ignore[attr-defined]
        }]),
        os.path.join(tab_dir, "exposure_test.csv"),
    )
    for key in ("year_x_flg_missing_ycf", "year_x_driv_y_add_flg"):
        save_table(pd.DataFrame(results[key].to_records()), os.path.join(tab_dir, f"{key}.csv"))  # type: ignore[attr-defined]
    save_table(
        pd.DataFrame([r for t in one_way for r in t.to_records()]),
        os.path.join(tab_dir, "one_way_frequency_severity.csv"),
    )
    save_table(
        pd.Series(dict(results["inflation_index"]), name="factor").rename_axis("admi_risk_year"),  # type: ignore[arg-type]
        os.path.join(tab_dir, "severity_inflation_index.csv"),
        index=True,
    )
    if "vehicle_outliers" in results:
        save_table(results["vehicle_outliers"], os.path.join(tab_dir, "outliers_vehicule.csv"))  # type: ignore[arg-type]
    if "geo_redundancy" in results:
        save_table(results["geo_redundancy"], os.path.join(tab_dir, "geo_redundancy.csv"), index=True)  # type: ignore[arg-type]
    if "one_way_indexed" in results:
        save_table(
            pd.DataFrame([r for t in results["one_way_indexed"] for r in t.to_records()]),  # type: ignore[attr-defined]
            os.path.join(tab_dir, "severite_one_way_indexee.csv"),
        )
    for key, name in (("weighted_pca", "acp_ponderee.csv"), ("censoring_audit", "audit_ecretement.csv")):
        if key in results:
            save_table(results[key], os.path.join(tab_dir, name))  # type: ignore[arg-type]
    print(f"[SAUVEGARDÉ] tableaux CSV dans {tab_dir}")
