"""Charte graphique, constantes et utilitaires d'export pour l'analyse exploratoire (EDA)."""

from __future__ import annotations

import os
import re
from typing import Final

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import Formatter  # noqa: E402

from actuarial_pricing.analytics import GroupedClaimsTable  # noqa: E402

REFERENCE_YEAR: Final[int] = 2024
INFLATION_CAP_QUANTILE: Final[float] = 0.95
RARE_LEVEL_MIN_EXPOSURE: Final[float] = 100.0
N_QUANTILE_BINS: Final[int] = 8
DRIVER_AGE_HIGH_CAP: Final[int] = 80

# Colonnes véhicule écrêtées aux quantiles [0,5 % ; 99,5 %] par QuantileClipper.
VEHICLE_QUANTILE_COLUMNS: Final[tuple[str, ...]] = ("veh_power", "veh_value", "veh_weight")

# Seuils des règles de cohérence entre variables d'une même police.
CAR_MAX_PLAUSIBLE_WEIGHT_KG: Final[float] = 5_000.0
B_LICENCE_MAX_MASS_KG: Final[float] = 3_500.0
SUPERCAR_POWER_TO_WEIGHT_KW_PER_KG: Final[float] = 0.35
B_LICENCE_MIN_AGE: Final[int] = 18
ACCOMPANIED_DRIVING_MIN_AGE: Final[int] = 17
MICRO_CLAIM_EUR: Final[float] = 10.0  # Seuil de coût unitaire en dessous duquel un sinistre est signalé.

# Couples (colonne, discrétisation par quantiles) ; driv_m_age a sa propre figure de fréquence.
ONE_WAY_VARIABLES: Final[tuple[tuple[str, bool], ...]] = (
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

# Inclut driv_m_age, absent des analyses univariées de fréquence.
SEVERITY_ONE_WAY_VARIABLES: Final[tuple[tuple[str, bool], ...]] = (
    ("driv_m_age", True),
) + ONE_WAY_VARIABLES

PALETTE: Final[dict[str, str]] = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "yellow": "#F0E442",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "black": "#222222",
    "grey": "#7F7F7F",
}

YEAR_PALETTE: Final[dict[int, str]] = {
    2021: "#0072B2",  # Année COVID
    2022: "#56B4E9",
    2023: "#009E73",
    2024: "#D55E00",  # Année de référence
}

# Rampe monotone en luminance (2021-2023), orange saillant pour 2024 et styles redondants.
YEAR_STYLES: Final[dict[int, dict[str, str]]] = {
    2021: {"color": "#9ECAE1", "marker": "o", "ls": ":", "hatch": ".."},
    2022: {"color": "#4292C6", "marker": "s", "ls": "--", "hatch": "//"},
    2023: {"color": "#084594", "marker": "^", "ls": "-.", "hatch": "\\"},
    2024: {"color": "#D55E00", "marker": "D", "ls": "-", "hatch": ""},
}

def euro_tick_fmt(val: float, _pos: int | None = None) -> str:
    """Formate une graduation monétaire en euros ou kilo-euros lisibles.

    Args:
        val: Valeur numérique à formater.
        _pos: Position de la graduation transmise par Matplotlib (non utilisée).

    Returns:
        Chaîne formatée (par exemple `10 €`, `1 k€`, `2,5 k€`), ou chaîne vide
        si `val` est non positive ou non finie.
    """
    if not np.isfinite(val) or val <= 0.0:
        return ""
    if val >= 1000.0:
        v_k = val / 1000.0
        return f"{v_k:,.0f} k€" if abs(v_k - round(v_k)) < 1e-6 else f"{v_k:,.1f} k€"
    return f"{val:,.0f} €" if abs(val - round(val)) < 1e-6 else f"{val:,.1f} €"

def shorten_bin_label(lbl: str) -> str:
    """Compacte un libellé d'intervalle `[a, b)` en `a–b` avec suffixe `k`.

    Args:
        lbl: Libellé brut de l'intervalle ou de la catégorie.

    Returns:
        Libellé abrégé si `lbl` représente un intervalle numérique, sinon `lbl`
        converti en chaîne.
    """
    m = re.match(r"^\[([^,]+),\s*([^)\]]+)[)\]]$", str(lbl).strip())
    if not m:
        return "Manquant" if str(lbl) == "Missing" else str(lbl)
    try:
        a, b = float(m.group(1)), float(m.group(2))
    except ValueError:
        return str(lbl)

    def _fmt(v: float) -> str:
        """Formate une borne numérique avec suffixe `k` au-delà du millier."""
        if abs(v) >= 1000.0:
            vk = v / 1000.0
            return f"{vk:.0f}k" if abs(vk - round(vk)) < 1e-6 else f"{vk:.1f}k"
        return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"

    return f"{_fmt(a)}–{_fmt(b)}"

def age_band_label(lbl: str) -> str:
    """Écrit les classes d'âge extrêmes `[16, 30)` et `[60, 120)` sous la forme `< 30` et `≥ 60`."""
    m = re.match(r"^\[(\d+),\s*(\d+)\)$", str(lbl).strip())
    if not m:
        return str(lbl)
    low, high = int(m.group(1)), int(m.group(2))
    if low < B_LICENCE_MIN_AGE:
        return f"< {high}"
    return f"≥ {low}" if high > 100 else str(lbl)

def setup_publication_style() -> None:
    """Configure les paramètres globaux Matplotlib pour des figures prêtes à l'export."""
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
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

_NUMERIC_INTERVAL: Final[re.Pattern[str]] = re.compile(r"\[(-?[\d.]+),\s*(-?[\d.]+)\)")
_NUMERIC_PAIR: Final[re.Pattern[str]] = re.compile(r"\[(-?[\d.]+),\s*(-?[\d.]+)\]")

def french_numbers(text: str) -> str:
    """Convertit les nombres et intervalles d'un texte de figure à la typographie française.

    Args:
        text: Texte contenant des nombres au format anglais.

    Returns:
        Texte avec virgule décimale, espace des milliers et intervalles `[a ; b[`.
    """
    if "$" in text:
        return text
    out = re.sub(r"(\[-?[\d.,]*\d),\s(?=-?\d)", r"\1 ; ", text)
    out = re.sub(r"(\[-?[\d.,]+ ; -?[\d.,]+)\)", r"\1[", out)
    out = _NUMERIC_INTERVAL.sub(r"[\1 ; \2[", out)
    out = _NUMERIC_PAIR.sub(r"[\1 ; \2]", out)
    out = re.sub(r"\b[1-9]\d{0,2}(?:,\d{3})+(?!\d)", lambda m: m.group(0).replace(",", "\u202f"), out)
    out = re.sub(r"(?<=\d)\.(?=\d)", ",", out)
    return re.sub(r"(?<=\d)%", "\u202f%", out)

class _FrenchFormatter(Formatter):
    """Applique la typographie française aux graduations d'un formateur existant."""

    def __init__(self, inner: Formatter) -> None:
        """Conserve le formateur d'origine."""
        self._inner = inner

    def __call__(self, x: float, pos: int | None = None) -> str:
        """Formate une graduation puis convertit ses nombres."""
        return french_numbers(self._inner(x, pos))

    def set_locs(self, locs: object) -> None:
        """Transmet les positions au formateur d'origine."""
        self._inner.set_axis(self.axis)
        self._inner.set_locs(locs)

def apply_french_typography(fig: plt.Figure) -> None:
    """Convertit les textes et les graduations d'une figure à la typographie française."""
    for axes in fig.axes:
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_formatter(_FrenchFormatter(axis.get_major_formatter()))
    for artist in fig.findobj(Text):
        artist.set_text(french_numbers(artist.get_text()))

def save_figure(fig: plt.Figure, out_path: str) -> None:
    """Enregistre une figure Matplotlib sur disque puis ferme son contexte.

    Args:
        fig: Figure Matplotlib à sauvegarder.
        out_path: Chemin du fichier image de destination.
    """
    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    apply_french_typography(fig)
    try:
        fig.savefig(out_path)
    finally:
        plt.close(fig)
    print(f"[SAUVEGARDÉ] {out_path}")

def save_table(df: pd.DataFrame | pd.Series, out_path: str, *, index: bool = False) -> None:
    """Enregistre un DataFrame ou une Series Pandas au format CSV (séparateur `;`).

    Args:
        df: Tableau ou série à exporter.
        out_path: Chemin du fichier CSV de destination.
        index: Indique s'il faut inclure l'index dans le fichier CSV.
    """
    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    df.to_csv(out_path, sep=";", index=index, encoding="utf-8")

def _quantile_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Calcule les bornes `[a, b)` des classes quantiles d'une variable continue."""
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
    """Affiche un `GroupedClaimsTable` formaté dans la sortie standard."""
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

def export_tables(results: dict[str, object], one_way_freq: list[GroupedClaimsTable], out_dir: str) -> None:
    """Exporte l'ensemble des tableaux de diagnostics EDA au format CSV.

    Args:
        results: Dictionnaire de résultats retourné par les audits EDA.
        one_way_freq: Tableaux univariés de fréquence et sévérité.
        out_dir: Dossier racine dans lequel créer le sous-dossier `tables`.
    """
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
        pd.DataFrame([r for t in one_way_freq for r in t.to_records()]),
        os.path.join(tab_dir, "one_way_frequency_severity.csv"),
    )
    save_table(
        pd.Series(dict(results["inflation_index"]), name="factor").rename_axis("admi_risk_year"),  # type: ignore[arg-type]
        os.path.join(tab_dir, "severity_inflation_index.csv"),
        index=True,
    )

    if "one_way_indexed" in results:
        save_table(
            pd.DataFrame([r for t in results["one_way_indexed"] for r in t.to_records()]),  # type: ignore[attr-defined]
            os.path.join(tab_dir, "severite_one_way_indexee.csv"),
        )

    if "bi_one_way" in results:
        save_table(
            pd.DataFrame([r for t in results["bi_one_way"] for r in t.to_records()]),  # type: ignore[attr-defined]
            os.path.join(tab_dir, "frequence_corporelle_one_way.csv"),
        )

    for key, filename in (
        ("geo_hierarchy", "geo_hierarchie.csv"),
        ("train_vs_game_audit", "train_vs_game_audit.csv"),
        ("vehicle_outliers", "outliers_vehicule.csv"),
        ("record_consistency", "incoherences_polices.csv"),
        ("censoring_audit", "audit_ecretement.csv"),
        ("data_dictionary", "dictionnaire_variables.csv"),
        ("pca_variance", "pca_diagnostics.csv"),
        ("pca_loadings", "pca_loadings.csv"),
        ("portfolio_temporal_drift", "derive_temporelle_portefeuille.csv"),
        ("driver_age_by_year", "derive_age_conducteur_annuel.csv"),
        ("micro_claims_audit", "audit_micro_sinistres.csv"),
    ):
        if key in results:
            save_table(results[key], os.path.join(tab_dir, filename))  # type: ignore[arg-type]

    print(f"[SAUVEGARDÉ] tableaux CSV dans {tab_dir}")