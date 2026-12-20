"""Orchestre l'analyse exploratoire et génère l'ensemble des figures et tableaux de diagnostic."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Ajoute src et scripts/eda au path pour permettre l'exécution directe du script.
_EDA_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EDA_DIR.parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
for _p in (str(_SRC_DIR), str(_EDA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from actuarial_pricing.preprocessing import QuantileClipper  # noqa: E402
from _eda_audits import (  # noqa: E402
    _audit_amount_censoring,
    audit_bi_frequency,
    audit_data_dictionary,
    audit_geographic_cardinalities,
    audit_micro_claims,
    audit_one_way,
    audit_pca_and_collinearity,
    audit_portfolio_temporal_drift,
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
    plot_fig10b_bi_severity,
    plot_fig11_missing_confounding,
)
from _eda_plots_portfolio import (  # noqa: E402
    plot_fig1_data_quality,
    plot_fig2_categorical_and_temporal,
    plot_fig2b_temporal_drift,
    plot_fig3_actuarial_age_profile,
    plot_fig4_correlations,
    plot_fig4b_pca_diagnostics,
)
from _eda_style import (  # noqa: E402
    ONE_WAY_VARIABLES,
    REFERENCE_YEAR,
    SEVERITY_ONE_WAY_VARIABLES,
    export_tables,
    setup_publication_style,
)
from inspect_target_claims import (  # noqa: E402
    build_target_claims_dataframe,
    plot_all_target_claim_figures,
)

def main() -> None:
    """Exécute la chaîne complète d'analyse exploratoire et exporte figures et tableaux."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Génère les figures EDA harmonisées, les diagnostics et les tableaux CSV.")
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
        help="Désactive l'indexation des sévérités au niveau de l'année de référence (fig05, fig07, fig09 et table associée).",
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
    clipped_train_ds = QuantileClipper().fit(train_ds).transform_dataset(train_ds)

    print_yearly_summary(train_ds)
    results = print_complementary_eda_diagnostics(train_ds, game_ds)
    geo = load_aligned_geo_columns(args.input, train_ds)
    results.update(audit_geographic_cardinalities(geo, train_ds))
    results["bi_one_way"] = audit_bi_frequency(train_ds, geo)

    censoring_df = _audit_amount_censoring(train_ds)
    results["censoring_audit"] = censoring_df
    print("\n8. AUDIT D'ÉCRÊTEMENT / CENSURE DES MONTANTS (MD & BI)")
    print("-" * 95)
    print(censoring_df.round(4).to_string(index=False))

    results.update(audit_data_dictionary(args.input, train_ds, game_ds))
    results.update(audit_pca_and_collinearity(clipped_train_ds))
    results.update(audit_portfolio_temporal_drift(train_ds))
    results.update(audit_micro_claims(train_ds))

    active_index = None if args.no_index else dict(results["inflation_index"])  # type: ignore[arg-type]
    one_way_freq = audit_one_way(train_ds, variables=ONE_WAY_VARIABLES, clipped_ds=clipped_train_ds)
    results["one_way_indexed"] = audit_one_way(
        train_ds, variables=SEVERITY_ONE_WAY_VARIABLES, severity_index=active_index, clipped_ds=clipped_train_ds,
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
    plot_fig2_categorical_and_temporal(df_train, args.outdir, geo_df=geo)
    plot_fig2b_temporal_drift(
        results["portfolio_temporal_drift"],  # type: ignore[arg-type]
        results["driver_age_by_year"],  # type: ignore[arg-type]
        args.outdir,
    )
    plot_fig3_actuarial_age_profile(df_train, args.outdir)
    plot_fig4_correlations(train_ds, df_train, args.outdir, clipped_ds=clipped_train_ds)
    plot_fig4b_pca_diagnostics(
        results["pca_result"],  # type: ignore[arg-type]
        results["pca_columns"],  # type: ignore[arg-type]
        args.outdir,
    )
    plot_fig5_severity_distribution(train_ds, args.outdir, active_index)
    plot_fig6_spatial_postcode2(train_ds, args.outdir, phi_p=results["exposure_audit"].phi_pearson)  # type: ignore[attr-defined]
    plot_fig7_exposure_proportionality(results["exposure_audit"], args.outdir, train_ds=train_ds, inflation_index=active_index)
    plot_fig8_univariate_frequency(one_way_freq, results["exposure_audit"].lambda_hat, args.outdir)  # type: ignore[attr-defined]
    plot_fig8b_severity_one_way(
        results["one_way_indexed"],  # type: ignore[arg-type]
        mean_ref_severity,
        args.outdir,
        indexed=not args.no_index,
    )
    plot_fig11_missing_confounding(results, args.outdir)
    plot_fig10_bi_frequency(results["bi_one_way"], args.outdir)  # type: ignore[arg-type]
    plot_fig10b_bi_severity(results["bi_one_way"], train_ds, args.outdir)  # type: ignore[arg-type]

    df_tgt = build_target_claims_dataframe(train_ds)
    plot_all_target_claim_figures(df_tgt, Path(args.outdir) / "targets_md_bi")

    export_tables(results, one_way_freq, args.outdir)

    print(f"\n[TERMINÉ] 19 figures harmonisées (fig01–fig12b + targets_md_bi) et 19 tableaux CSV générés dans '{args.outdir}'")

if __name__ == "__main__":
    main()
