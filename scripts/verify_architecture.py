"""Vérification de bout en bout du package `actuarial_pricing` sur un échantillon du portefeuille."""

from __future__ import annotations

import csv
import dataclasses
import io
import sys
from pathlib import Path

import numpy as np

# Permet d'importer le dossier src lorsque le script est exécuté directement.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from actuarial_pricing.domain import (  # noqa: E402
    ClaimOutcome,
    ModelingPhase,
    PolicyDataset,
)
from actuarial_pricing.modeling import (  # noqa: E402
    BaselineExposureFrequencyModel,
    BaselineMeanSeverityModel,
)
from actuarial_pricing.preprocessing import (  # noqa: E402
    CategoryHarmonizer,
    DriverAgeCapper,
)
from actuarial_pricing.pricing import TechnicalTariffEngine  # noqa: E402

DEFAULT_CSV_PATH = _PROJECT_ROOT / "Data" / "sample_auto_ulb.csv"
DEFAULT_SAMPLE_ROWS = 1_000

def load_sample_dataset(
    csv_path: Path = DEFAULT_CSV_PATH,
    max_rows: int = DEFAULT_SAMPLE_ROWS,
) -> PolicyDataset:
    """Charge un échantillon stratifié d'au plus `max_rows` lignes dans un `PolicyDataset`.

    Prélève les premières lignes ainsi que des polices `train` sinistrées et des polices
    `game` afin de permettre une vérification complète sur un extrait réduit.

    Args:
        csv_path: Chemin vers le fichier CSV source.
        max_rows: Nombre maximal de lignes à charger (au moins 10).

    Returns:
        Instance `PolicyDataset` validée contenant au plus `max_rows` lignes.

    Raises:
        RuntimeError: Si le fichier CSV est vide.
    """
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        first_line = fh.readline().lstrip("\ufeff")
        if not first_line:
            raise RuntimeError(f"{csv_path}: fichier CSV vide")

        sep = ";" if ";" in first_line else ","
        fh.seek(0)
        reader = csv.reader(fh, delimiter=sep)
        raw_cols = next(reader, None)
        if not raw_cols:
            raise RuntimeError(f"{csv_path}: fichier CSV vide")
        cols = [c.lstrip("\ufeff").strip() for c in raw_cols]
        idx_nb_md = cols.index("claim_nb_tpl_md")
        idx_purpose = cols.index("purpose")

        leading_rows: list[list[str]] = []
        claiming_rows: list[list[str]] = []
        game_rows: list[list[str]] = []

        target_claiming = min(100, max_rows // 10)
        target_game = min(100, max_rows // 10)
        target_leading = max_rows - target_claiming - target_game

        for parts in reader:
            if len(parts) != len(cols):
                continue
            if len(leading_rows) < target_leading:
                leading_rows.append(parts)
                continue
            purpose = parts[idx_purpose].strip()
            if (
                purpose == "train"
                and len(claiming_rows) < target_claiming
                and parts[idx_nb_md].strip() not in ("0", "NA")
            ):
                claiming_rows.append(parts)
            elif purpose == "game" and len(game_rows) < target_game:
                game_rows.append(parts)

            if len(claiming_rows) >= target_claiming and len(game_rows) >= target_game:
                break

        selected_rows = (leading_rows + claiming_rows + game_rows)[:max_rows]
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=sep, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(selected_rows)
        return PolicyDataset.from_csv_text(buf.getvalue(), delimiter=sep)

def ensure_train_and_game_splits(
    dataset: PolicyDataset,
) -> tuple[PolicyDataset, PolicyDataset]:
    """Sépare `dataset` en `(train_ds, game_ds)` en garantissant la présence de `game` et d'un sinistre.

    Args:
        dataset: Jeu de données à découper.

    Returns:
        Tuple `(train_ds, game_ds)` prêt pour l'ajustement et la prédiction.
    """
    train_ds, game_ds = dataset.split_by_purpose()
    if game_ds.size() == 0:
        n_game = max(1, train_ds.size() // 10)
        synthetic_game_records = [
            dataclasses.replace(
                train_ds[i],
                policy_id=train_ds[i].policy_id + 90_000_000,
                purpose="game",
                outcome=None,
                outcome_bi=None,
            )
            for i in range(n_game)
        ]
        game_ds = PolicyDataset(synthetic_game_records)

    # Garantit au moins un sinistre positif si l'extrait fourni n'en contient aucun.
    if train_ds.filter_positive_claims().size() == 0:
        records = list(train_ds)
        records[0] = dataclasses.replace(
            records[0],
            outcome=ClaimOutcome(claim_number=1, claim_amount=1500.0),
        )
        train_ds = PolicyDataset(records)

    return train_ds, game_ds

def run_verification(csv_path: Path = DEFAULT_CSV_PATH, max_rows: int = DEFAULT_SAMPLE_ROWS) -> TechnicalTariffEngine:
    """Exécute la vérification de bout en bout du pipeline et affiche un résumé dans le terminal.

    Args:
        csv_path: Chemin vers le fichier CSV du portefeuille.
        max_rows: Nombre maximal de lignes chargées pour la vérification.

    Returns:
        Moteur `TechnicalTariffEngine` ajusté et validé.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dataset = load_sample_dataset(csv_path=csv_path, max_rows=max_rows)
    assert dataset._rep_ok(), "Échec de l'étape 1 : PolicyDataset._rep_ok() a retourné False"

    # Vérifie la détection de colonnes constantes sur la tranche initiale de l'échantillon.
    leading_slice = dataset.subset_by_indices(range(min(500, dataset.size())))
    detected_degenerate = sorted(leading_slice.degenerate_columns())

    train_ds, game_ds = ensure_train_and_game_splits(dataset)
    assert train_ds._rep_ok() and game_ds._rep_ok(), "Échec de l'étape 2 : sous-ensembles invalides"

    age_capper = DriverAgeCapper(min_age=18, max_age=80).fit(train_ds)
    assert age_capper.is_fitted and age_capper._rep_ok(), "Échec de l'étape 3 : DriverAgeCapper invalide"
    train_capped = age_capper.transform_dataset(train_ds)

    harmonizer = CategoryHarmonizer().fit(train_capped)
    assert harmonizer.is_fitted and harmonizer._rep_ok(), "Échec de l'étape 3 : CategoryHarmonizer invalide"
    train_transformed = harmonizer.transform_dataset(train_capped)
    game_transformed = harmonizer.transform_dataset(age_capper.transform_dataset(game_ds))
    assert train_transformed._rep_ok() and game_transformed._rep_ok()

    phase = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    freq_model = BaselineExposureFrequencyModel(phase).fit(train_transformed)
    sev_model = BaselineMeanSeverityModel(phase).fit(train_transformed)

    for model in (freq_model, sev_model):
        assert model.is_fitted and model._rep_ok(), f"Échec de l'étape 4 : {model!r} invalide"

    engine = TechnicalTariffEngine(
        freq_model=freq_model,
        sev_model=sev_model,
        calibration_factor=1.0,
    )
    assert engine._rep_ok(), "Échec de l'étape 5 : TechnicalTariffEngine._rep_ok() a retourné False"

    freq_train = engine.predict_frequency(train_transformed)
    sev_train = engine.predict_severity(train_transformed)
    tech_prem_train = engine.predict_technical_premium(train_transformed)
    tech_prem_game = engine.predict_technical_premium(game_transformed)

    recalibrated_engine = engine.with_recalibrated_factor(1.05)
    assert recalibrated_engine._rep_ok()
    assert np.allclose(recalibrated_engine.predict_technical_premium(train_transformed), 1.05 * tech_prem_train)

    print("=" * 72)
    print("RÉSUMÉ DE LA VÉRIFICATION DU PIPELINE DE TARIFICATION ACTUARIELLE")
    print("=" * 72)
    print(f"[1] Jeu de données chargé : {dataset.size():,d} polices (valide={dataset._rep_ok()})")
    print(f"    Colonnes constantes   : {detected_degenerate}")
    print(
        f"[2] Découpage train/game  : train={train_ds.size():,d} polices, "
        f"game={game_ds.size():,d} polices"
    )
    print(
        f"[3] Prétraitement         : DriverAgeCapper[{age_capper.min_age}, {age_capper.max_age}] "
        f"& CategoryHarmonizer (marques connues={len(harmonizer.known_veh_make)})"
    )
    print(
        f"[4] Modèles de référence  : "
        f"frequence_moy={freq_model.lambda_bar:.4f}, severite_moy={sev_model.severity_bar:,.2f} EUR"
    )
    print(
        f"[5] Moteur de tarif       : valide={engine._rep_ok()} | "
        f"facteur_calibration={engine.calibration_factor:.2f}"
    )
    print("-" * 72)
    print(f"    Fréquence moyenne (train)       : {float(freq_train.mean()):10.4f}")
    print(f"    Sévérité moyenne (train)        : {float(sev_train.mean()):10.2f} EUR")
    print(f"    Prime technique moyenne (train) : {float(tech_prem_train.mean()):10.2f} EUR")
    print(f"    Prime technique moyenne (game)  : {float(tech_prem_game.mean()):10.2f} EUR")
    print("=" * 72)
    print("STATUT : TOUTES LES VÉRIFICATIONS ONT RÉUSSI AVEC SUCCÈS.")
    print("=" * 72)

    return engine

if __name__ == "__main__":
    run_verification()
