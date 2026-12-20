"""Utilitaires partagés par les scripts de sévérité (MD et BI) : mêmes 5 plis que la fréquence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.base import PHASE_FEATURES, SeverityModel  # noqa: E402
from actuarial_pricing.modeling.severity._design import (  # noqa: E402
    weighted_gamma_deviance,
    weighted_gamma_deviance_totals,
)
from actuarial_pricing.modeling.severity.glm import GammaGLMSeverityModel, load_severity_glm  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    CrossValidationReport,
    build_cv_report,
    paired_fold_comparison,
    prepare_cv_folds,
)
from actuarial_pricing.preprocessing.transformers import (  # noqa: E402
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    QuantileClipper,
    UpperBoundCapper,
)

__all__ = [
    "BLUE",
    "CV_SEED",
    "DECIMAL_COMMA",
    "GLM_SEV_DIR",
    "GREY",
    "GRID",
    "LIGHT",
    "N_SPLITS",
    "ORANGE",
    "PERILS",
    "PHASE",
    "PerilSeverityData",
    "_transformers",
    "apply_transformers",
    "assess_severity",
    "cross_validate_severity",
    "load_severity_perils",
    "null_severity_oof",
    "outputs_root",
    "phase_severity_candidates",
    "plain_log_axis",
    "save_table",
    "selected_severity_glm",
    "severity_calibration_table",
    "write_game_severity_predictions",
]

PERILS: tuple[str, ...] = ("md", "bi")
PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
GLM_SEV_DIR: str = "severite_glm"
N_SPLITS: int = 5
CV_SEED: int = 42

BLUE, ORANGE, GREY, LIGHT, GRID = "#2a78d6", "#d55e00", "#8c8c8c", "#56b4e9", "#e6e6e6"
DECIMAL_COMMA = FuncFormatter(lambda v, _pos: f"{v:.3g}".replace(".", ","))

def _transformers() -> list[Any]:
    """Retourne la chaîne standard de prétraitement, identique à celle de la fréquence."""
    return [
        DriverAgeCapper(18, 80),
        QuantileClipper(),
        UpperBoundCapper({"veh_age": 25}),
        CategoryHarmonizer(min_exposure=100.0),
        MissingValueImputer(),
    ]

def apply_transformers(transformers: Sequence[Any], fit_part: Any, *others: Any) -> tuple[Any, ...]:
    """Ajuste chaque transformateur sur `fit_part` puis l'applique à tous les échantillons.

    Args:
        transformers: Séquence de transformateurs à ajuster puis appliquer dans l'ordre.
        fit_part: Jeu de données servant à l'ajustement.
        *others: Jeux de données supplémentaires transformés avec les mêmes paramètres.

    Returns:
        Tuple contenant `fit_part` puis `others`, tous transformés.
    """
    parts = (fit_part, *others)
    for tr in transformers:
        fitted = tr.fit(parts[0])
        parts = tuple(fitted.transform_dataset(p) for p in parts)
    return parts

def phase_severity_candidates() -> dict[ModelingPhase, tuple[str, ...]]:
    """Retourne les variables candidates par phase en sévérité, sans `veh_years_claim_free`.

    Returns:
        Dictionnaire associant chaque phase de modélisation à ses variables candidates.
    """
    return {
        ModelingPhase.PHASE_1_DRIVER_VEHICLE: PHASE_FEATURES[ModelingPhase.PHASE_1_DRIVER_VEHICLE]
        + ("flg_driv_m_age", "flg_driv_y_age", "flg_veh_age"),
        ModelingPhase.PHASE_2_CONTRACT_HISTORY: ("cont_seniority", "flg_missing_ycf"),
        ModelingPhase.PHASE_3_GEOGRAPHIC: PHASE_FEATURES[ModelingPhase.PHASE_3_GEOGRAPHIC],
    }

def outputs_root(outdir: str | Path) -> Path:
    """Retourne le dossier racine des sorties, parent de `outdir`.

    Args:
        outdir: Sous-dossier de sortie d'un script.

    Returns:
        Chemin résolu du dossier parent de `outdir`.
    """
    return Path(outdir).resolve().parent

def selected_severity_glm(peril: str, outputs: str | Path) -> GammaGLMSeverityModel:
    """Relit le GLM de sévérité sélectionné par `run_severity_glm.py` pour `peril`.

    Args:
        peril: Nom du péril (`md` ou `bi`).
        outputs: Dossier racine contenant le sous-dossier des spécifications GLM.

    Returns:
        Modèle `GammaGLMSeverityModel` chargé depuis le fichier JSON.

    Raises:
        FileNotFoundError: Si le fichier de spécification du péril est introuvable.
    """
    path = Path(outputs) / GLM_SEV_DIR / f"sev_glm_{peril}_spec.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : exécuter d'abord scripts/severity/run_severity_glm.py")
    return load_severity_glm(path)

@dataclass(frozen=True)
class PerilSeverityData:
    """Données préparées d'un péril (apprentissage, sinistrés, 5 plis communs et jeu `game`)."""

    peril: str
    train: PolicyDataset
    claiming: PolicyDataset
    claiming_pos_map: Mapping[int, int]
    folds: tuple
    prepared: PolicyDataset
    prepared_claiming: PolicyDataset
    game: PolicyDataset

    @property
    def tag(self) -> str:
        """Retourne le code du péril en majuscules."""
        return self.peril.upper()

    @property
    def observed_severity(self) -> np.ndarray:
        """Retourne les coûts moyens unitaires bruts observés sur les polices sinistrées."""
        c = np.asarray(self.claiming.column_array("claim_amount"), dtype=np.float64)
        n = np.asarray(self.claiming.column_array("claim_number"), dtype=np.float64)
        return c / n

    @property
    def claim_weights(self) -> np.ndarray:
        """Retourne les nombres de sinistres utilisés comme poids sur les polices sinistrées."""
        return np.asarray(self.claiming.column_array("claim_number"), dtype=np.float64)

def load_severity_perils(path: str, perils: Sequence[str]) -> dict[str, PerilSeverityData]:
    """Charge le portefeuille et prépare les 5 plis stratifiés communs pour chaque péril.

    Args:
        path: Chemin vers le fichier CSV du portefeuille.
        perils: Périls à charger.

    Returns:
        Dictionnaire associant chaque péril à son conteneur `PerilSeverityData`.
    """
    csv_path = Path(path)
    if not csv_path.exists() and not csv_path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / csv_path
        if candidate.exists():
            csv_path = candidate
    train_all, game_all = PolicyDataset.from_csv_file(csv_path).split_by_purpose()
    out: dict[str, PerilSeverityData] = {}
    for peril in perils:
        ds = train_all.for_peril(peril)
        claiming = ds.filter_positive_claims()
        claim_ids = claiming.column_array("id").tolist()
        pos_map = {int(pid): idx for idx, pid in enumerate(claim_ids)}
        folds = prepare_cv_folds(ds, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
        prepared, game_prepared = apply_transformers(_transformers(), ds, game_all.for_peril(peril))
        out[peril] = PerilSeverityData(
            peril=peril,
            train=ds,
            claiming=claiming,
            claiming_pos_map=pos_map,
            folds=folds,
            prepared=prepared,
            prepared_claiming=prepared.filter_positive_claims(),
            game=game_prepared,
        )
    return out

def cross_validate_severity(
    model: SeverityModel,
    data: PerilSeverityData,
) -> tuple[CrossValidationReport, np.ndarray, np.ndarray, np.ndarray]:
    """Évalue un `SeverityModel` sur les 5 plis communs face à la cible brute non modifiée.

    Args:
        model: Modèle de sévérité à évaluer par validation croisée.
        data: Données et plis de validation du péril.

    Returns:
        Tuple `(cv_report, oof_claiming_preds, fold_ids_claiming, fold_gamma_deviance_totals)`.
    """
    n_clm = data.claiming.size()
    oof_clm = np.full(n_clm, np.nan, dtype=np.float64)
    fids_clm = np.full(n_clm, -1, dtype=np.int64)
    fold_means: list[float] = []
    fold_weights: list[float] = []
    fold_totals: list[float] = []

    for k, (train_fold, val_fold, _) in enumerate(data.folds):
        fitted = model.fit(train_fold)
        val_pos = val_fold.filter_positive_claims()
        preds = fitted.predict(val_pos)
        # Cible brute non modifiée pour une comparaison équitable (notamment avec min_severity_floor > 0)
        y_raw = np.asarray(val_pos.column_array("claim_amount"), dtype=np.float64) / np.asarray(
            val_pos.column_array("claim_number"), dtype=np.float64
        )
        w = np.asarray(val_pos.column_array("claim_number"), dtype=np.float64)
        w_fold = float(np.sum(w))
        mean_dev = weighted_gamma_deviance(y_raw, preds, w)
        fold_means.append(mean_dev)
        fold_weights.append(w_fold)
        fold_totals.append(mean_dev * w_fold)

        val_ids = val_pos.column_array("id").tolist()
        for pid, pr in zip(val_ids, preds.tolist()):
            pos = data.claiming_pos_map[int(pid)]
            oof_clm[pos] = float(pr)
            fids_clm[pos] = k

    assert np.all(np.isfinite(oof_clm)) and np.all(fids_clm >= 0)
    return build_cv_report(fold_means, fold_weights=fold_weights), oof_clm, fids_clm, np.asarray(fold_totals, dtype=np.float64)

def null_severity_oof(data: PerilSeverityData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule hors pli les prédictions et déviances du modèle constant (moyenne par pli).

    Args:
        data: Données et plis de validation du péril.

    Returns:
        Tuple `(oof_preds, fold_ids, fold_deviance_totals)` sur les polices sinistrées.
    """
    n_clm = data.claiming.size()
    oof = np.empty(n_clm, dtype=np.float64)
    fids = np.empty(n_clm, dtype=np.int64)
    for k, (train_fold, val_fold, _) in enumerate(data.folds):
        tr_pos = train_fold.filter_positive_claims()
        va_pos = val_fold.filter_positive_claims()
        s_bar = float(np.sum(tr_pos.column_array("claim_amount")) / np.sum(tr_pos.column_array("claim_number")))
        for pid in va_pos.column_array("id").tolist():
            pos = data.claiming_pos_map[int(pid)]
            oof[pos] = s_bar
            fids[pos] = k
    totals = weighted_gamma_deviance_totals(data.observed_severity, oof, data.claim_weights, fids)
    return oof, fids, totals

def severity_calibration_table(
    claiming_ds: PolicyDataset,
    oof_preds: np.ndarray,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Construit la table observé/attendu hors pli par tranche quantile de sévérité prédite.

    Args:
        claiming_ds: Jeu de données restreint aux polices sinistrées.
        oof_preds: Sévérités prédites hors pli alignées sur `claiming_ds`.
        n_bins: Nombre maximal de tranches quantiles.

    Returns:
        DataFrame des ratios observé/attendu par tranche, complété d'une ligne `Total`.
    """
    y = np.asarray(claiming_ds.column_array("claim_amount"), dtype=np.float64) / np.asarray(
        claiming_ds.column_array("claim_number"), dtype=np.float64
    )
    w = np.asarray(claiming_ds.column_array("claim_number"), dtype=np.float64)
    preds = np.asarray(oof_preds, dtype=np.float64)
    q = min(int(n_bins), claiming_ds.size())
    if q <= 1 or float(np.ptp(preds)) <= 1e-9:
        codes = np.zeros(claiming_ds.size(), dtype=np.int64)
    else:
        codes = np.asarray(pd.qcut(preds, q=q, labels=False, duplicates="drop"), dtype=np.int64)

    rows: list[dict[str, Any]] = []
    for b in sorted(set(codes.tolist())):
        m = codes == b
        w_sum = float(np.sum(w[m]))
        obs_tot = float(np.sum(w[m] * y[m]))
        exp_tot = float(np.sum(w[m] * preds[m]))
        rows.append(
            {
                "bin": str(b + 1),
                "n_policies": int(np.sum(m)),
                "claims_weight": w_sum,
                "observed_severity": obs_tot / max(w_sum, 1e-12),
                "expected_severity": exp_tot / max(w_sum, 1e-12),
                "oe_ratio": obs_tot / max(exp_tot, 1e-12),
            }
        )
    w_all = float(np.sum(w))
    obs_all = float(np.sum(w * y))
    exp_all = float(np.sum(w * preds))
    rows.append(
        {
            "bin": "Total",
            "n_policies": int(claiming_ds.size()),
            "claims_weight": w_all,
            "observed_severity": obs_all / max(w_all, 1e-12),
            "expected_severity": exp_all / max(w_all, 1e-12),
            "oe_ratio": obs_all / max(exp_all, 1e-12),
        }
    )
    return pd.DataFrame(rows)

def assess_severity(
    name: str,
    cv: CrossValidationReport,
    oof_claiming: np.ndarray,
    fold_totals: np.ndarray,
    data: PerilSeverityData,
    ref_fold_totals: np.ndarray,
    *,
    null_total_dev: float | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Construit la synthèse hors pli d'un modèle de sévérité et sa table de calibration.

    Args:
        name: Nom du modèle évalué.
        cv: Rapport de validation croisée du modèle.
        oof_claiming: Prédictions hors pli sur les polices sinistrées.
        fold_totals: Déviances Gamma totales par pli.
        data: Données du péril.
        ref_fold_totals: Déviances Gamma totales par pli du modèle de référence.
        null_total_dev: Déviance Gamma totale du modèle constant, pour le gain relatif.

    Returns:
        Tuple `(ligne_synthese, table_calibration)`.
    """
    y = data.observed_severity
    w = data.claim_weights
    w_sum = max(float(np.sum(w)), 1e-12)
    pair = paired_fold_comparison(fold_totals, ref_fold_totals, min_tolerance=0.5)
    n_bins = 10 if data.peril == "md" else 5
    cal = severity_calibration_table(data.claiming, oof_claiming, n_bins=n_bins)
    sub_cal = cal.loc[cal["bin"].astype(str) != "Total", "oe_ratio"].to_numpy(dtype=float)
    max_gap = float(np.max(np.abs(sub_cal - 1.0))) if sub_cal.size > 0 else abs(float(cal["oe_ratio"].iloc[-1]) - 1.0)
    rmse = float(np.sqrt(np.sum(w * (y - oof_claiming) ** 2) / w_sum))
    mae = float(np.sum(w * np.abs(y - oof_claiming)) / w_sum)
    tot_dev = float(fold_totals.sum())

    row: dict[str, Any] = {
        "peril": data.peril,
        "modele": name,
        "dev_gamma_cv": cv.mean_score,
        "dev_gamma_sd": cv.std_score,
        "oof_total_deviance": tot_dev,
        "rmse_oof": rmse,
        "mae_oof": mae,
        **{f"pli_{k + 1}": float(s) for k, s in enumerate(cv.fold_scores)},
        "ecart_vs_glm": pair.delta,
        "et_vs_glm": pair.std_error,
        "plis_gagnes_vs_glm": pair.folds_won,
        "verdict_vs_glm": "référence" if np.allclose(fold_totals, ref_fold_totals, rtol=1e-12, atol=1e-12) else pair.verdict,
        "equilibre_oof": float(np.sum(w * y) / max(float(np.sum(w * oof_claiming)), 1e-12)),
        "ecart_calibration_max": max_gap,
    }
    if null_total_dev is not None and null_total_dev > 0.0:
        row["oof_gain_pct"] = 100.0 * (1.0 - tot_dev / null_total_dev)
    return row, cal

def save_table(outdir: str | Path, name: str, table: pd.DataFrame, show: bool = False) -> None:
    """Enregistre un tableau au format CSV (séparateur `;`) et l'affiche si demandé.

    Args:
        outdir: Dossier de destination.
        name: Nom du fichier sans l'extension `.csv`.
        table: Tableau à exporter.
        show: Si vrai, imprime le tableau dans la sortie standard.
    """
    table.to_csv(Path(outdir) / f"{name}.csv", sep=";", index=False, encoding="utf-8")
    if show:
        print(f"\n### {name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.5g}')}", flush=True)

def write_game_severity_predictions(
    model: SeverityModel,
    data: PerilSeverityData,
    outdir: str | Path,
    tag: str,
    *,
    ref_year: int = 2024,
) -> None:
    """Exporte sur `game` le coût moyen prédit à l'exercice observé et à l'exercice de référence.

    Args:
        model: Modèle de sévérité ajusté.
        data: Données du péril contenant le jeu `game`.
        outdir: Dossier de sortie du fichier CSV.
        tag: Étiquette du modèle intégrée au nom du fichier.
        ref_year: Exercice de référence utilisé pour la projection.
    """
    sev_obs = model.predict(data.game)
    sev_ref = model.predict(data.game.with_risk_year(ref_year))
    pd.DataFrame(
        {
            "id": data.game.column_array("id"),
            "admi_risk_year": data.game.column_array("admi_risk_year"),
            "admi_risk_exposure": data.game.column_array("admi_risk_exposure"),
            f"severity_{data.peril}": sev_obs,
            f"severity_{data.peril}_ref{ref_year}": sev_ref,
        }
    ).to_csv(Path(outdir) / f"game_predictions_sev_{tag}_{data.peril}.csv", sep=";", index=False, encoding="utf-8")

def plain_log_axis(ax: plt.Axes) -> None:
    """Formate l'axe des ordonnées en échelle logarithmique avec virgule décimale.

    Args:
        ax: Axe Matplotlib à configurer.
    """
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    subs = (1.0, 2.0, 5.0) if high / max(low, 1e-12) > 8.0 else (1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=12))
    ax.yaxis.set_major_formatter(DECIMAL_COMMA)
    ax.yaxis.set_minor_formatter(NullFormatter())
