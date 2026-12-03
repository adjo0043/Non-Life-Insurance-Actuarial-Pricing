"""Données par péril, prétraitement, comparaison au GLM et sorties partagés par les scripts de fréquence.

Chaque script de modèle traite les périls MD et BI de la même manière : mêmes plis (5 plis stratifiés,
graine 42), même prétraitement réajusté dans chaque pli, prédictions hors pli mises en cache sous la clé
``<MODÈLE>_<péril>``, comparaison appariée pli par pli au GLM sélectionné par ``run_frequency_glm.py``,
diagnostics hors pli et prédictions de fréquence annuelle sur ``game``.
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
# Variables des modèles d'apprentissage automatique (forêt, GBM, réseau) : toutes les variables des trois
# phases et les indicatrices de bornes et de valeur manquante, sans la valeur des années sans sinistre.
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
    """Chaîne standard de prétraitement, réajustée dans chaque pli."""
    return [
        DriverAgeCapper(18, 80),
        QuantileClipper(),
        UpperBoundCapper({"veh_age": 25}),
        CategoryHarmonizer(min_exposure=100.0),
        MissingValueImputer(),
    ]


def apply_transformers(transformers: Sequence[Any], fit_part: Any, *others: Any) -> tuple[Any, ...]:
    """Ajuste chaque transformateur sur ``fit_part`` puis l'applique à ``fit_part`` et aux autres échantillons."""
    parts = (fit_part, *others)
    for tr in transformers:
        fitted = tr.fit(parts[0])
        parts = tuple(fitted.transform_dataset(p) for p in parts)
    return parts


def cache_key(model: str, peril: str) -> str:
    """Clé du cache hors pli d'un modèle pour un péril, par exemple ``GBM_bi``."""
    return f"{model}_{peril}"


def outputs_root(outdir: str | Path) -> Path:
    """Dossier racine des sorties : parent du sous-dossier ``outdir`` d'un script."""
    return Path(outdir).resolve().parent


def selected_glm(peril: str, outputs: str | Path) -> PoissonGLMFrequencyModel:
    """GLM sélectionné par ``run_frequency_glm.py`` pour ``peril`` (non ajusté).

    Raises:
        FileNotFoundError: Si la sélection n'a pas encore été exécutée.
    """
    path = Path(outputs) / GLM_DIR / f"glm_{peril}_spec.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : exécuter d'abord scripts/frequency/run_frequency_glm.py")
    return load_glm(path)


@dataclass(frozen=True)
class PerilData:
    """Échantillons d'un péril : apprentissage brut, plis préparés, apprentissage et game préparés."""

    peril: str
    train: PolicyDataset
    folds: tuple
    prepared: PolicyDataset
    game: PolicyDataset

    @property
    def tag(self) -> str:
        return self.peril.upper()

    @property
    def claims(self) -> np.ndarray:
        return np.asarray(self.train.column_array("claim_number"), dtype=np.float64)

    @property
    def exposure(self) -> np.ndarray:
        return np.asarray(self.train.column_array("admi_risk_exposure"), dtype=np.float64)


def load_perils(path: str, perils: Sequence[str]) -> dict[str, PerilData]:
    """Lit le portefeuille et prépare, pour chaque péril, les plis et les échantillons transformés."""
    csv_path = Path(path)
    if not csv_path.exists() and not csv_path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / csv_path
        if candidate.exists():
            csv_path = candidate
    train, game = PolicyDataset.from_csv_file(csv_path).split_by_purpose()
    out = {}
    for peril in perils:
        ds = train.for_peril(peril)
        folds = prepare_cv_folds(ds, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
        prepared, game_prepared = apply_transformers(_transformers(), ds, game.for_peril(peril))
        out[peril] = PerilData(peril, ds, folds, prepared, game_prepared)
    return out


def cross_validate(model: FrequencyModel, data: PerilData, cache_dir: Path, key: str, **cache_kwargs: Any) -> tuple[CrossValidationReport, np.ndarray, np.ndarray]:
    """Validation croisée 5 plis avec prédictions hors pli, relues dans le cache si elles y sont."""
    return cached_cross_validate_with_oof(model, data.train, cache_dir=cache_dir, model_key=key, n_splits=N_SPLITS,
                                          transformers=_transformers(), random_state=CV_SEED, prepared_folds=data.folds, **cache_kwargs)


def glm_benchmark(data: PerilData, outdir: str | Path) -> tuple[PoissonGLMFrequencyModel, CrossValidationReport]:
    """GLM sélectionné du péril, ajusté sur l'apprentissage, et sa validation croisée (cache ``GLM_<péril>``)."""
    glm = selected_glm(data.peril, outputs_root(outdir))
    cv, _, _ = cross_validate(glm, data, resolve_oof_cache_dir(outdir), cache_key("GLM", data.peril))
    return glm.fit(data.prepared), cv


def assess(name: str, cv: CrossValidationReport, oof: np.ndarray, data: PerilData, glm_cv: CrossValidationReport) -> dict[str, Any]:
    """Ligne de synthèse d'un modèle.

    La ligne contient la déviance moyenne 5-CV, les déviances par pli, l'écart apparié au GLM du même
    péril (somme des écarts par pli, erreur-type, plis gagnés, verdict) et l'équilibre global hors pli
    (somme des sinistres observés sur somme des sinistres prédits hors pli).
    """
    y = data.claims
    n_valid = np.array([len(idx) for _, _, idx in data.folds], dtype=np.float64)
    pair = paired_fold_comparison(np.asarray(cv.fold_scores) * n_valid, np.asarray(glm_cv.fold_scores) * n_valid)
    return {
        "peril": data.peril, "modele": name, "dev_cv": cv.mean_score, "dev_cv_sd": cv.std_score,
        **{f"pli_{k + 1}": s for k, s in enumerate(cv.fold_scores)},
        "ecart_vs_glm": pair.delta, "et_vs_glm": pair.std_error, "plis_gagnes_vs_glm": pair.folds_won, "verdict_vs_glm": pair.verdict,
        "equilibre_oof": float(y.sum() / oof.sum()),
    }


def exposure_hist_bins(values: np.ndarray, max_bins: int = 40, *, max_unit_span: int = 80) -> np.ndarray | int:
    """Bornes d'histogramme adaptées à une variable entière (âges, puissance, poids), sinon ``max_bins``.

    Sur une variable à valeurs entières, ``bins=40`` répartit les entiers inégalement entre les classes
    (repliement) : certaines classes en reçoivent deux, d'autres un seul ou aucun, ce qui dessine des dents
    de scie ou des trous. Les bornes sont donc placées à mi-chemin entre entiers : une classe par entier
    tant que l'étendue compte au plus ``max_unit_span`` valeurs (``driv_m_age``, ``veh_age``), sinon un pas
    entier ``ceil(étendue / max_bins)`` (``veh_power``, ``veh_weight``).

    Args:
        values: Valeurs finies de la variable.
        max_bins: Nombre maximal de classes au-delà de ``max_unit_span`` valeurs.
        max_unit_span: Nombre maximal de valeurs entières tracées une par une.

    Returns:
        Bornes des classes (variable entière) ou ``max_bins`` (variable continue).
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
    """Écrit un tableau CSV (séparateur ;) et l'affiche si demandé."""
    table.to_csv(Path(outdir) / f"{name}.csv", sep=";", index=False, encoding="utf-8")
    if show:
        print(f"\n### {name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.5g}')}", flush=True)


def write_game_predictions(model: FrequencyModel, data: PerilData, outdir: str | Path, tag: str, *, ref_year: int = 2024) -> None:
    """Écrit sur game la fréquence annuelle (exercice observé et réf. 2024) et le nombre attendu sur l'exposition observée."""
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
    """Dépendance partielle d'un modèle face à l'effet du GLM (quand le GLM traite la variable en continu)."""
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
    """Axe des ordonnées logarithmique gradué en nombres décimaux (0,8 ; 1 ; 1,25 ; 2…)."""
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    subs = (1.0, 2.0, 5.0) if high / max(low, 1e-12) > 8.0 else (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 6.0, 8.0)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=12))
    ax.yaxis.set_major_formatter(DECIMAL_COMMA)
    ax.yaxis.set_minor_formatter(NullFormatter())
