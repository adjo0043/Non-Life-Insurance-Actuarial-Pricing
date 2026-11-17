"""Analyse exploratoire et génération des figures et tableaux de diagnostic du portefeuille.

Point d'entrée CLI orchestrant les sous-modules spécialisés :
- ``_eda_style`` : Charte graphique Okabe-Ito, constantes et utilitaires d'export CSV/PNG.
- ``_eda_audits`` : Chargement via PolicyDataset, contrôles d'intégrité et audits statistiques.
- ``_eda_plots_portfolio`` : Figures 1 à 4 (qualité, structure temporelle, profil d'âge, corrélations).
- ``_eda_plots_claims`` : Figures 5 à 9 (sévérité/extrêmes, entonnoir spatial, offset, one-way, redondance géo).

Usage :
    python scripts/eda/generate_eda_figures.py -i Data/sample_auto_ulb.csv -o outputs/figures_eda
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Permet d'importer src/actuarial_pricing et les sous-modules scripts/eda/ lors d'une exécution directe.
_EDA_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EDA_DIR.parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
for _p in (str(_SRC_DIR), str(_EDA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eda_audits import (  # noqa: E402
    _audit_amount_censoring,
    _censoring_row,
    _quantile_bin_codes,
    _verify_csv_integrity,
    _weighted_pca_table,
    audit_categories_and_time,
    audit_correlations_and_missing_ycf,
    audit_driver_age_and_exposure,
    audit_missing_and_bounds,
    audit_one_way,
    audit_outliers_and_censoring,
    audit_severity_and_extremes,
    audit_spatial,
    build_dataframe_from_dataset,
    compute_geo_redundancy,
    compute_one_way_tables,
    load_and_filter_train_data,
    print_complementary_eda_diagnostics,
    print_yearly_summary,
)
from _eda_plots_claims import (  # noqa: E402
    plot_fig5_severity_and_extremes,
    plot_fig6_spatial_postcode2,
    plot_fig7_exposure_proportionality,
    plot_fig8_one_way,
    plot_fig8_univariate_frequency,
    plot_fig8b_severity_one_way,
    plot_fig9_geo_redundancy,
)
from _eda_plots_portfolio import (  # noqa: E402
    plot_fig1_data_quality,
    plot_fig2_categorical_and_temporal,
    plot_fig2_categorical_temporal,
    plot_fig3_actuarial_age_profile,
    plot_fig4_collinearity_and_pca,
    plot_fig4_correlations,
)
from _eda_style import (  # noqa: E402
    GEO_COORD_QUANTILE_BINS,
    MIN_EXCEEDANCES,
    N_QUANTILE_BINS,
    OKABE_ITO,
    ONE_WAY_VARIABLES,
    PALETTE,
    RARE_LEVEL_MIN_EXPOSURE,
    REFERENCE_YEAR,
    YEAR_PALETTE,
    _print_grouped_table,
    _quantile_edges,
    export_tables,
    format_cat_series,
    save_figure,
    save_table,
    set_infovis_style,
    setup_publication_style,
)

__all__ = [
    "GEO_COORD_QUANTILE_BINS",
    "MIN_EXCEEDANCES",
    "N_QUANTILE_BINS",
    "OKABE_ITO",
    "ONE_WAY_VARIABLES",
    "PALETTE",
    "RARE_LEVEL_MIN_EXPOSURE",
    "REFERENCE_YEAR",
    "YEAR_PALETTE",
    "_audit_amount_censoring",
    "_censoring_row",
    "_print_grouped_table",
    "_quantile_bin_codes",
    "_quantile_edges",
    "_verify_csv_integrity",
    "_weighted_pca_table",
    "audit_categories_and_time",
    "audit_correlations_and_missing_ycf",
    "audit_driver_age_and_exposure",
    "audit_missing_and_bounds",
    "audit_one_way",
    "audit_outliers_and_censoring",
    "audit_severity_and_extremes",
    "audit_spatial",
    "build_dataframe_from_dataset",
    "compute_geo_redundancy",
    "compute_one_way_tables",
    "export_tables",
    "format_cat_series",
    "load_and_filter_train_data",
    "main",
    "plot_fig1_data_quality",
    "plot_fig2_categorical_and_temporal",
    "plot_fig2_categorical_temporal",
    "plot_fig3_actuarial_age_profile",
    "plot_fig4_collinearity_and_pca",
    "plot_fig4_correlations",
    "plot_fig5_severity_and_extremes",
    "plot_fig6_spatial_postcode2",
    "plot_fig7_exposure_proportionality",
    "plot_fig8_one_way",
    "plot_fig8_univariate_frequency",
    "plot_fig8b_severity_one_way",
    "plot_fig9_geo_redundancy",
    "print_complementary_eda_diagnostics",
    "print_yearly_summary",
    "save_figure",
    "save_table",
    "set_infovis_style",
    "setup_publication_style",
]


def main() -> None:
    """Exécute le pipeline complet d'analyse exploratoire et génère les 10 figures et 11 tableaux CSV."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Génère les 10 figures EDA, les diagnostics et les tableaux CSV.")
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(_PROJECT_ROOT / "Data" / "sample_auto_ulb.csv"),
        help="Chemin du fichier CSV",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        type=str,
        default=str(_PROJECT_ROOT / "outputs" / "figures_eda"),
        help="Dossier de sortie",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Désactive l'indexation des sévérités au niveau de l'année de référence (fig5, fig8b et table associée).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists() and not input_path.is_absolute():
        candidate = _PROJECT_ROOT / input_path
        if candidate.exists():
            input_path = candidate
    args.input = str(input_path)

    os.makedirs(args.outdir, exist_ok=True)
    setup_publication_style()

    train_ds, game_ds, df_train, df_game = load_and_filter_train_data(args.input)
    print_yearly_summary(train_ds)
    results = print_complementary_eda_diagnostics(train_ds, game_ds, df_train, df_game)
    results["geo_redundancy"] = compute_geo_redundancy(args.input, train_ds)

    one_way = compute_one_way_tables(train_ds)
    active_index = None if args.no_index else dict(results["inflation_index"])  # type: ignore[arg-type]
    results["one_way_indexed"] = compute_one_way_tables(train_ds, severity_index=active_index)

    claims_arr = train_ds.column_array("claim_number")
    amounts_arr = train_ds.column_array("claim_amount")
    if active_index is not None:
        years = train_ds.column_array("admi_risk_year").astype(int)
        scaled_amounts = amounts_arr * np.array([active_index[int(y)] for y in years], dtype=np.float64)
        mean_ref_severity = float(scaled_amounts.sum() / claims_arr.sum())
        print(f"\n[INFO] Sévérité moyenne indexée au niveau de {REFERENCE_YEAR} : {mean_ref_severity:,.2f} €")
    else:
        mean_ref_severity = float(amounts_arr.sum() / claims_arr.sum())
        print(f"\n[INFO] Sévérité moyenne nominale (--no-index activé) : {mean_ref_severity:,.2f} €")

    plot_fig1_data_quality(df_train, args.outdir, veh_bounds=results.get("vehicle_bounds"))  # type: ignore[arg-type]
    plot_fig2_categorical_and_temporal(df_train, args.outdir)
    plot_fig3_actuarial_age_profile(df_train, args.outdir)
    plot_fig4_correlations(train_ds, df_train, args.outdir)
    plot_fig5_severity_and_extremes(train_ds, args.outdir, active_index)
    plot_fig6_spatial_postcode2(train_ds, args.outdir)
    plot_fig7_exposure_proportionality(results["exposure_audit"], args.outdir)
    plot_fig8_univariate_frequency(one_way, results["exposure_audit"].lambda_hat, args.outdir)  # type: ignore[attr-defined]
    plot_fig8b_severity_one_way(
        results["one_way_indexed"],  # type: ignore[arg-type]
        mean_ref_severity,
        args.outdir,
        indexed=not args.no_index,
    )
    plot_fig9_geo_redundancy(results["geo_redundancy"], args.outdir)  # type: ignore[arg-type]

    results["weighted_pca"] = _weighted_pca_table(train_ds)
    results["censoring_audit"] = _audit_amount_censoring(args.input, train_ds)
    export_tables(results, one_way, args.outdir)

    print(f"\n[TERMINÉ] 10 figures et tableaux CSV générés dans '{args.outdir}'")


if __name__ == "__main__":
    main()
