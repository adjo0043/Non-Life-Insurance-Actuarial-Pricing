"""Analyse exploratoire et génération des figures et tableaux de diagnostic du portefeuille.

Point d'entrée CLI orchestrant les sous-modules spécialisés :
- ``_eda_style`` : Charte graphique Okabe-Ito, constantes et utilitaires d'export CSV/PNG.
- ``_eda_audits`` : Chargement via PolicyDataset, contrôles d'intégrité, audit train vs game et diagnostics.
- ``_eda_plots_portfolio`` : Figures 1 à 4 (qualité, structure temporelle, profil d'âge, colinéarité pondérée).
- ``_eda_plots_claims`` : Figures 5 à 8b et 10 (sévérité, entonnoir spatial, offset, one-way, fréquence corporelle).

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
    audit_bi_frequency,
    audit_geographic_cardinalities,
    audit_one_way,
    load_aligned_geo_columns,
    load_and_filter_train_data,
    print_complementary_eda_diagnostics,
    print_yearly_summary,
)
from _eda_plots_claims import (  # noqa: E402
    plot_fig5_severity_distribution,
    plot_fig6_spatial_postcode2,
    plot_fig7_exposure_proportionality,
    plot_fig8_univariate_frequency,
    plot_fig8b_severity_one_way,
    plot_fig10_bi_frequency,
)
from _eda_plots_portfolio import (  # noqa: E402
    plot_fig1_data_quality,
    plot_fig2_categorical_and_temporal,
    plot_fig3_actuarial_age_profile,
    plot_fig4_correlations,
)
from _eda_style import (  # noqa: E402
    ONE_WAY_VARIABLES,
    REFERENCE_YEAR,
    SEVERITY_ONE_WAY_VARIABLES,
    export_tables,
    setup_publication_style,
)


def main() -> None:
    """Exécute le pipeline complet d'analyse exploratoire (10 figures et 13 tableaux CSV)."""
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

    train_ds, game_ds, df_train = load_and_filter_train_data(args.input)
    print_yearly_summary(train_ds)
    results = print_complementary_eda_diagnostics(train_ds, game_ds)
    geo = load_aligned_geo_columns(args.input, train_ds)
    results.update(audit_geographic_cardinalities(geo, train_ds))
    results["bi_one_way"] = audit_bi_frequency(train_ds, geo)

    one_way_freq = audit_one_way(train_ds, variables=ONE_WAY_VARIABLES)
    active_index = None if args.no_index else dict(results["inflation_index"])  # type: ignore[arg-type]
    results["one_way_indexed"] = audit_one_way(
        train_ds, variables=SEVERITY_ONE_WAY_VARIABLES, severity_index=active_index
    )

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
    plot_fig5_severity_distribution(train_ds, args.outdir, active_index)
    plot_fig6_spatial_postcode2(train_ds, args.outdir)
    plot_fig7_exposure_proportionality(results["exposure_audit"], args.outdir)
    plot_fig8_univariate_frequency(one_way_freq, results["exposure_audit"].lambda_hat, args.outdir)  # type: ignore[attr-defined]
    plot_fig8b_severity_one_way(
        results["one_way_indexed"],  # type: ignore[arg-type]
        mean_ref_severity,
        args.outdir,
        indexed=not args.no_index,
    )
    plot_fig10_bi_frequency(results["bi_one_way"], args.outdir)  # type: ignore[arg-type]

    results["censoring_audit"] = _audit_amount_censoring(train_ds)
    export_tables(results, one_way_freq, args.outdir)

    print(f"\n[TERMINÉ] 10 figures et 13 tableaux CSV générés dans '{args.outdir}'")


if __name__ == "__main__":
    main()