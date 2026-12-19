"""Utilitaires partagés par les scripts de modélisation de la fréquence (données, prétraitement, CV et sorties).

Centralise la préparation des périls MD et BI sur les mêmes plis stratifiés, la gestion du cache hors pli,
la comparaison appariée au GLM retenu par `run_frequency_glm.py`, les graphiques de dépendance partielle
et l'export des prédictions sur `game`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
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
from actuarial_pricing.modeling.base import FrequencyModel, cumulative_phase_features  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel, load_glm  # noqa: E402
from actuarial_pricing.modeling.oof_cache import cached_cross_validate_with_oof, resolve_oof_cache_dir  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    CrossValidationReport,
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
    "DECIMAL_COMMA",
    "ML_FEATURES",
    "PDP_TERMS",
    "PERILS",
    "PHASE",
    "PerilData",
    "_transformers",
    "apply_transformers",
    "assess",
    "cache_key",
    "cross_validate",
    "exposure_hist_bins",
    "glm_benchmark",
    "load_perils",
    "outputs_root",
    "plain_log_axis",
    "plot_partial_dependence",
    "save_table",
    "selected_glm",
    "write_game_predictions",
]

PERILS: tuple[str, ...] = ("md", "bi")
PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
GLM_DIR: str = "frequence_glm"
N_SPLITS: int = 5
CV_SEED: int = 42
# Variables des modèles d'apprentissage automatique : trois phases et indicatrices, sans veh_years_claim_free.
ML_FEATURES: tuple[str, ...] = tuple(
    f
    for f in cumulative_phase_features(PHASE)
    + ("flg_driv_m_age", "flg_driv_y_age", "flg_veh_age", "flg_missing_ycf")
    if f != "veh_years_claim_free"
)
# Variables des dépendances partielles : (valeur de référence, libellé).
PDP_TERMS: dict[str, tuple[float, str]] = {
    "driv_m_age": (49.0, "Âge du conducteur principal (ans)"),
    "veh_age": (6.0, "Âge du véhicule (ans)"),
    "cont_seniority": (3.0, "Ancienneté du contrat (ans)"),
}
BLUE, ORANGE, GREY, LIGHT, GRID = "#2a78d6", "#d55e00", "#8c8c8c", "#56b4e9", "#e6e6e6"
DECIMAL_COMMA = FuncFormatter(lambda v, _pos: f"{v:.3g}".replace(".", ","))

def _transformers() -> list[Any]:
    """Construit la chaîne standard de prétraitement, réajustée dans chaque pli."""
    return [
        DriverAgeCapper(18, 80),
        QuantileClipper(),
        UpperBoundCapper({"veh_age": 25}),
        CategoryHarmonizer(min_exposure=100.0),
        MissingValueImputer(),
    ]

def apply_transformers(transformers: Sequence[Any], fit_part: Any, *others: Any) -> tuple[Any, ...]:
    """Ajuste chaque transformateur sur `fit_part` puis l'applique à tous les échantillons fournis.

    Args:
        transformers: Suite de transformateurs à ajuster et appliquer dans l'ordre.
        fit_part: Échantillon d'apprentissage servant à ajuster les transformateurs.
        *others: Échantillons supplémentaires transformés sans réajustement.

    Returns:
        Tuple contenant `fit_part` suivi des éléments de `others` après transformation.
    """
    parts = (fit_part, *others)
    for tr in transformers:
        fitted = tr.fit(parts[0])
        parts = tuple(fitted.transform_dataset(p) for p in parts)
    return parts

def cache_key(model: str, peril: str) -> str:
    """Construit la clé de cache hors pli d'un modèle pour un péril donné.

    Args:
        model: Nom court du modèle (tel que `GBM`).
        peril: Code du péril (`md` ou `bi`).

    Returns:
        Clé au format `<model>_<peril>`.
    """
    return f"{model}_{peril}"

def outputs_root(outdir: str | Path) -> Path:
    """Retourne le dossier racine des sorties à partir du sous-dossier d'un script.

    Args:
        outdir: Sous-dossier de sortie spécifique à un script.

    Returns:
        Chemin résolu du dossier parent de `outdir`.
    """
    return Path(outdir).resolve().parent

def selected_glm(peril: str, outputs: str | Path) -> PoissonGLMFrequencyModel:
    """Charge le GLM non ajusté sélectionné par `run_frequency_glm.py` pour un péril.

    Args:
        peril: Code du péril (`md` ou `bi`).
        outputs: Dossier racine des sorties contenant le sous-dossier GLM.

    Returns:
        Modèle `PoissonGLMFrequencyModel` non ajusté correspondant à la spécification retenue.

    Raises:
        FileNotFoundError: Si le fichier de spécification JSON du péril est introuvable.
    """
    path = Path(outputs) / GLM_DIR / f"glm_{peril}_spec.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : exécuter d'abord scripts/frequency/run_frequency_glm.py")
    return load_glm(path)

@dataclass(frozen=True)
class PerilData:
    """Regroupe les jeux de données et plis de validation préparés pour un péril."""

    peril: str
    train: PolicyDataset
    folds: tuple
    prepared: PolicyDataset
    game: PolicyDataset

    @property
    def tag(self) -> str:
        """Libellé du péril en majuscules."""
        return self.peril.upper()

    @property
    def claims(self) -> np.ndarray:
        """Vecteur des nombres de sinistres de l'échantillon d'apprentissage."""
        return np.asarray(self.train.column_array("claim_number"), dtype=np.float64)

    @property
    def exposure(self) -> np.ndarray:
        """Vecteur des expositions au risque de l'échantillon d'apprentissage."""
        return np.asarray(self.train.column_array("admi_risk_exposure"), dtype=np.float64)

_PRELOAD_COLS: tuple[str, ...] = (
    "id", "admi_risk_year", "admi_risk_exposure", "cont_seniority",
    "veh_age", "veh_power", "veh_value", "veh_weight", "veh_seats",
    "veh_fuel", "veh_make", "veh_type", "veh_use", "veh_years_claim_free",
    "driv_m_age", "driv_y_age", "driv_y_add_flg", "geo_postcode_2digits",
)


def load_perils(path: str, perils: Sequence[str]) -> dict[str, PerilData]:
    """Charge le portefeuille et prépare les plis et échantillons transformés par péril.

    Args:
        path: Chemin vers le fichier CSV du portefeuille (absolu ou relatif à la racine du projet).
        perils: Liste des codes de périls à préparer.

    Returns:
        Dictionnaire associant chaque péril à son objet `PerilData`.
    """
    csv_path = Path(path)
    if not csv_path.exists() and not csv_path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / csv_path
        if candidate.exists():
            csv_path = candidate
    train, game = PolicyDataset.from_csv_file(csv_path).split_by_purpose()
    for col in _PRELOAD_COLS:
        train.column_array(col)
    prepared_base, game_prepared_base = apply_transformers(_transformers(), train, game)
    out = {}
    for peril in perils:
        ds = train.for_peril(peril)
        folds = prepare_cv_folds(ds, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
        out[peril] = PerilData(peril, ds, folds, prepared_base.for_peril(peril), game_prepared_base.for_peril(peril))
    return out

def cross_validate(model: FrequencyModel, data: PerilData, cache_dir: Path, key: str, **cache_kwargs: Any) -> tuple[CrossValidationReport, np.ndarray, np.ndarray]:
    """Exécute la validation croisée à 5 plis avec lecture et mise en cache des prédictions hors pli.

    Args:
        model: Modèle de fréquence à évaluer.
        data: Données et plis préparés du péril.
        cache_dir: Répertoire de stockage du cache hors pli.
        key: Clé d'identification du modèle dans le cache.
        **cache_kwargs: Options supplémentaires transmises au gestionnaire de cache.

    Returns:
        Tuple `(rapport_cv, predictions_oof, indices_plis)`.
    """
    return cached_cross_validate_with_oof(model, data.train, cache_dir=cache_dir, model_key=key, n_splits=N_SPLITS,
                                          transformers=_transformers(), random_state=CV_SEED, prepared_folds=data.folds, **cache_kwargs)

def glm_benchmark(data: PerilData, outdir: str | Path) -> tuple[PoissonGLMFrequencyModel, CrossValidationReport]:
    """Charge le GLM sélectionné du péril, l'ajuste sur l'apprentissage et récupère sa validation croisée.

    Args:
        data: Données et plis préparés du péril.
        outdir: Sous-dossier de sortie du script appelant.

    Returns:
        Tuple `(glm_ajuste, rapport_cv)`.
    """
    glm = selected_glm(data.peril, outputs_root(outdir))
    cv, _, _ = cross_validate(glm, data, resolve_oof_cache_dir(outdir), cache_key("GLM", data.peril))
    return glm.fit(data.prepared), cv

def assess(name: str, cv: CrossValidationReport, oof: np.ndarray, data: PerilData, glm_cv: CrossValidationReport) -> dict[str, Any]:
    """Construit la ligne de synthèse des performances hors pli d'un modèle face au GLM.

    Args:
        name: Nom du modèle évalué.
        cv: Rapport de validation croisée du modèle.
        oof: Prédictions hors pli du nombre de sinistres.
        data: Données et plis préparés du péril.
        glm_cv: Rapport de validation croisée du GLM de référence.

    Returns:
        Dictionnaire contenant les scores CV, la comparaison appariée au GLM et l'équilibre hors pli.
    """
    y = data.claims
    n_valid = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    pair = paired_fold_comparison(np.asarray(cv.fold_scores) * n_valid, np.asarray(glm_cv.fold_scores) * n_valid, min_tolerance=0.0)
    return {
        "peril": data.peril, "modele": name, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
        **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)},
        "ecart_vs_glm": pair.delta, "et_vs_glm": pair.std_error, "plis_gagnes_vs_glm": pair.folds_won, "verdict_vs_glm": pair.verdict,
        "equilibre_oof": float(y.sum() / oof.sum()),
    }

def exposure_hist_bins(values: np.ndarray, max_bins: int = 40, *, max_unit_span: int = 80) -> np.ndarray | int:
    """Calcule des bornes d'histogramme centrées sur les entiers pour les variables discrètes, sinon `max_bins`.

    Placer les bornes à mi-chemin entre entiers évite les effets de repliement sur les variables entières
    (comme `driv_m_age` ou `veh_age`), avec une classe par entier jusqu'à `max_unit_span` valeurs puis un pas
    entier au-delà.

    Args:
        values: Valeurs numériques de la variable.
        max_bins: Nombre maximal de classes au-delà de `max_unit_span` valeurs entières.
        max_unit_span: Étendue maximale pour tracer une classe par valeur entière.

    Returns:
        Tableau des bornes de classes pour une variable entière, ou `max_bins` pour une variable continue.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0 or not bool(np.all(np.isclose(x, np.round(x)))):
        return max_bins
    lo, hi = float(np.min(x)), float(np.max(x))
    span = hi - lo + 1.0
    step = 1 if span <= max_unit_span else max(1, math.ceil(span / max_bins))
    return np.arange(lo - 0.5, hi + step + 0.5, step, dtype=np.float64)

def save_table(outdir: str | Path, name: str, table: pd.DataFrame, show: bool = False) -> None:
    """Exporte un tableau au format CSV (séparateur `;`) et l'affiche optionnellement en console.

    Args:
        outdir: Dossier de destination du fichier CSV.
        name: Nom de base du fichier (sans extension).
        table: Tableau de données à enregistrer.
        show: Si vrai, imprime également le tableau sur la sortie standard.
    """
    table.to_csv(Path(outdir) / f"{name}.csv", sep=";", index=False, encoding="utf-8")
    if show:
        print(f"\n### {name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.5g}')}", flush=True)

def write_game_predictions(model: FrequencyModel, data: PerilData, outdir: str | Path, tag: str, *, ref_year: int = 2024) -> None:
    """Exporte les prédictions sur `game` (fréquences annuelles observée et de référence, sinistres attendus).

    Args:
        model: Modèle de fréquence ajusté.
        data: Données préparées du péril incluant l'échantillon `game`.
        outdir: Dossier de sortie du fichier CSV.
        tag: Identifiant court du modèle intégré au nom du fichier.
        ref_year: Exercice de référence utilisé pour la fréquence annualisée normalisée.
    """
    rate_obs_year = model.predict_annual_frequency(data.game)
    expected_period = model.predict(data.game)
    rate_ref_year = model.predict_annual_frequency(data.game.with_risk_year(ref_year))
    pd.DataFrame(
        {
            "id": data.game.column_array("id"),
            "admi_risk_year": data.game.column_array("admi_risk_year"),
            "admi_risk_exposure": data.game.column_array("admi_risk_exposure"),
            f"frequency_{data.peril}": rate_obs_year,
            f"expected_claims_{data.peril}": expected_period,
            f"frequency_{data.peril}_ref{ref_year}": rate_ref_year,
        }
    ).to_csv(Path(outdir) / f"game_predictions_{tag}_{data.peril}.csv", sep=";", index=False, encoding="utf-8")

def plot_partial_dependence(model: FrequencyModel, glm: PoissonGLMFrequencyModel, data: PerilData, path: str | Path, label: str) -> None:
    """Trace la dépendance partielle d'un modèle face à l'effet continu du GLM retenu.

    Args:
        model: Modèle de fréquence ajusté à représenter.
        glm: GLM de référence ajusté pour superposer ses effets continus.
        data: Données préparées du péril.
        path: Chemin du fichier image à enregistrer.
        label: Libellé du modèle dans la légende du graphique.
    """
    prepared = data.prepared
    expo = prepared.column_array("admi_risk_exposure")
    fig, axes = plt.subplots(1, len(PDP_TERMS), figsize=(5.0 * len(PDP_TERMS), 4.4))
    for ax, (col, (ref, xlabel)) in zip(np.atleast_1d(axes), PDP_TERMS.items()):
        vals = prepared.column_array(col)
        grid = np.arange(vals.min(), vals.max() + 1.0)
        if ref not in grid:
            ref = float(grid[np.argmin(np.abs(grid - ref))])
        pdp = model.partial_dependence(prepared, col, grid.tolist())
        ref_freq = float(pdp.loc[pdp["value"] == ref, "annual_frequency"].iloc[0])
        ax2 = ax.twinx()
        ax2.hist(vals, bins=np.arange(vals.min() - 0.5, vals.max() + 1.5), weights=expo, color=LIGHT, alpha=0.25)
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(grid, pdp["annual_frequency"] / ref_freq, color=BLUE, lw=2, label=label)
        try:
            ax.plot(grid, glm.continuous_effect(col, grid, reference=ref)["relativity"], "--", color=ORANGE, lw=1.6, label="GLM sélectionné")
        except KeyError:
            pass
        ax.axhline(1.0, color="#222222", lw=0.8)
        ax.axvline(ref, color=GREY, lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"Relativité (réf. {ref:g})")
        ax.spines[["top"]].set_visible(False)
    legend_map: dict[str, Any] = {}
    for ax_item in np.atleast_1d(axes):
        for h, lbl in zip(*ax_item.get_legend_handles_labels()):
            legend_map.setdefault(lbl, h)
    fig.legend(list(legend_map.values()), list(legend_map.keys()), loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"{data.tag} : dépendances partielles", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plain_log_axis(ax: plt.Axes) -> None:
    """Configure un axe des ordonnées logarithmique gradué en nombres décimaux avec virgule.

    Args:
        ax: Axe Matplotlib à formater.
    """
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    subs = (1.0, 2.0, 5.0) if high / max(low, 1e-12) > 8.0 else (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 6.0, 8.0)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=12))
    ax.yaxis.set_major_formatter(DECIMAL_COMMA)
    ax.yaxis.set_minor_formatter(NullFormatter())
