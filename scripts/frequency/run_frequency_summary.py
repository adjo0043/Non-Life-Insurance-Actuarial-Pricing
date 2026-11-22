"""Synthèse consolidée du tournoi de fréquence MD à partir du cache hors pli (.cache_oof).

Usage :
    python scripts/frequency/run_frequency_summary.py -i Data/sample_auto_ulb.csv -o outputs/frequence_synthese

Sorties : benchmark_frequence_md.csv, stabilite_annuelle_oof.csv et calibration_deciles_oof.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_FREQ_DIR = Path(__file__).resolve().parent
if str(_FREQ_DIR) not in sys.path:
    sys.path.insert(0, str(_FREQ_DIR))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.frequency.baseline import BaselineExposureFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import build_cv_signature, load_cached_oof_cv  # noqa: E402
from actuarial_pricing.modeling.validation import oof_calibration_table, oof_deviance_by_year  # noqa: E402
from run_frequency_rf import _transformers  # noqa: E402
from run_game_audit import OOF_CACHE_KEYS, _models as _kept_models  # noqa: E402

TOURNAMENT_ORDER: tuple[str, ...] = ("M0", "GLM", "GAM_final", "GAM_2", "Forêt", "GBM", "Réseau")


def _tournament_entries(seed: int, outputs_root: str) -> list[tuple[str, Any, list, tuple[str, ...], frozenset[str]]]:
    """Construit la liste ordonnée des modèles du tournoi MD sans les ajuster."""
    kept = _kept_models(seed, outputs_root)
    entries: list[tuple[str, Any, list, tuple[str, ...], frozenset[str]]] = [
        (
            "M0",
            BaselineExposureFrequencyModel(phase=ModelingPhase.PHASE_1_DRIVER_VEHICLE),
            _transformers(),
            ("M0", "GLM_M0"),
            frozenset(),
        )
    ]
    for name in TOURNAMENT_ORDER[1:]:
        model, transformers = kept[name]
        cache_key, ignore_hp = OOF_CACHE_KEYS[name]
        entries.append((name, model, transformers, (cache_key,), ignore_hp))
    return entries


def main() -> None:
    """Relit les prédictions OOF en cache et produit les tableaux consolidés du tournoi MD."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_synthese")
    parser.add_argument("--outputs", default=None, help="dossier racine contenant .cache_oof et les grilles")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    outputs_root = str(Path(args.outdir).resolve().parent) if args.outputs is None else str(Path(args.outputs).resolve())
    cache_dir = Path(outputs_root) / ".cache_oof"

    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    y_train = np.asarray(train.column_array("claim_number"), dtype=np.float64)
    total_claims = float(np.sum(y_train))

    loaded: list[tuple[str, Any, np.ndarray]] = []
    for name, model, transformers, candidate_keys, ignore_hp in _tournament_entries(args.seed, outputs_root):
        sig = build_cv_signature(
            train.copy(),
            model,
            transformers,
            n_splits=5,
            strategy="stratified_kfold",
            random_state=42,
            ignore_hyperparams=ignore_hp,
        )
        hit = None
        if cache_dir.exists():
            for key in candidate_keys:
                hit = load_cached_oof_cv(cache_dir, key, sig, expected_size=train.size(), require_oof=True)
                if hit is not None:
                    break
        if hit is None or hit[1] is None:
            print(f"[ABSENT DU CACHE] {name} : aucune entrée OOF valide trouvée dans {cache_dir}, modèle ignoré.", flush=True)
            continue
        report, oof, _ = hit
        loaded.append((name, report, oof))

    if not loaded:
        print(f"[AVERTISSEMENT] Aucun modèle OOF disponible dans {cache_dir} ; aucun tableau généré.", flush=True)
        return

    m0_dev = next((rep.mean_score for name, rep, _ in loaded if name == "M0"), np.nan)

    bench_rows: list[dict[str, Any]] = []
    year_rows: list[dict[str, Any]] = []
    cal_frames: list[pd.DataFrame] = []

    for name, report, oof in loaded:
        gain_vs_m0 = float(m0_dev - report.mean_score) if np.isfinite(m0_dev) else np.nan
        gain_pct = float(100.0 * gain_vs_m0 / m0_dev) if np.isfinite(gain_vs_m0) and m0_dev > 0.0 else np.nan
        equilibre_oof = float(total_claims / float(np.sum(oof)))
        bench_rows.append(
            {
                "modele": name,
                "dev_cv": float(report.mean_score),
                "dev_cv_sd": float(report.std_score),
                "gain_dev_vs_m0": gain_vs_m0,
                "gain_pct_vs_m0": gain_pct,
                "equilibre_oof": equilibre_oof,
                **{f"pli_{k + 1}": float(s) for k, s in enumerate(report.fold_scores)},
            }
        )

        by_yr = oof_deviance_by_year(train, oof)
        yr_vals = list(by_yr.values())
        year_rows.append(
            {
                "modele": name,
                **{str(yr): float(val) for yr, val in by_yr.items()},
                "ecart_type_annuel": float(np.std(yr_vals, ddof=0)) if yr_vals else np.nan,
                "etendue_annuelle": float(max(yr_vals) - min(yr_vals)) if yr_vals else np.nan,
            }
        )

        cal_df = oof_calibration_table(train, oof, n_bins=10)
        cal_df.insert(0, "modele", name)
        cal_frames.append(cal_df)

    bench_df = pd.DataFrame(bench_rows)
    year_df = pd.DataFrame(year_rows)
    cal_all_df = pd.concat(cal_frames, ignore_index=True)

    bench_df.to_csv(os.path.join(args.outdir, "benchmark_frequence_md.csv"), sep=";", index=False, encoding="utf-8")
    year_df.to_csv(os.path.join(args.outdir, "stabilite_annuelle_oof.csv"), sep=";", index=False, encoding="utf-8")
    cal_all_df.to_csv(os.path.join(args.outdir, "calibration_deciles_oof.csv"), sep=";", index=False, encoding="utf-8")

    print("\nBenchmark consolidé MD (OOF / 5-CV) :")
    print(bench_df.round(6).to_string(index=False))
    print("\nStabilité annuelle OOF (déviance de Poisson par exercice) :")
    print(year_df.round(6).to_string(index=False))
    print(f"\nCalibration par déciles exportée ({len(loaded)} modèle(s)) dans {args.outdir}")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
