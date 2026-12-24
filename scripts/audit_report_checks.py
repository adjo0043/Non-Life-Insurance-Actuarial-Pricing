"""Recalcule les chiffres ajoutés au rapport : exposant d'exposition, durée en sévérité et fuite géographique."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    cross_validate_frequency_with_oof,
    fold_deviance_totals,
    paired_fold_comparison,
)

def _load_common(folder: str) -> ModuleType:
    """Charge le module `_common` du dossier `folder` sous un nom distinct."""
    path = ROOT / "scripts" / folder / "_common.py"
    spec = importlib.util.spec_from_file_location(f"common_{folder}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def _row(check: str, peril: str, candidate: np.ndarray, reference: np.ndarray, **extra: float) -> dict[str, object]:
    """Résume la comparaison appariée de deux vecteurs de déviance par pli."""
    pair = paired_fold_comparison(candidate, reference, min_tolerance=0.0)
    return {"controle": check, "peril": peril, "ecart": pair.delta, "et": pair.std_error, "plis_gagnes": pair.folds_won, **extra}

def geo_leakage_folds(zones: np.ndarray, y: np.ndarray, mu: np.ndarray, folds: np.ndarray, n_groups: int, leak: bool) -> np.ndarray:
    """Calcule la déviance par pli après correction du GLM par groupes de zones.

    Args:
        zones: Zone de chaque police.
        y: Nombre de sinistres observé.
        mu: Prédictions hors pli du GLM.
        folds: Numéro de pli de chaque police.
        n_groups: Nombre de groupes de zones.
        leak: Si vrai, le classement des zones utilise aussi le pli de validation.

    Returns:
        Déviance de Poisson totale de chaque pli.
    """
    names, idx = np.unique(zones.astype(str), return_inverse=True)

    def ranking(mask: np.ndarray) -> np.ndarray:
        obs = np.bincount(idx[mask], y[mask], names.size)
        exp = np.bincount(idx[mask], mu[mask], names.size)
        ranks = np.argsort(np.argsort(obs / np.maximum(exp, 1e-9)))
        return ranks * n_groups // names.size

    everyone = np.ones(y.size, dtype=bool)
    totals = []
    for k in np.unique(folds):
        fit = folds != k
        group = ranking(everyone if leak else fit)[idx]
        factor = np.maximum(np.bincount(group[fit], y[fit], n_groups), 1e-3) / np.bincount(group[fit], mu[fit], n_groups)
        pred, obs = (mu * factor[group])[~fit], y[~fit]
        totals.append(2.0 * np.sum(np.where(obs > 0, -np.log(pred), 0.0) - (obs - pred)))
    return np.asarray(totals)

def check_frequency(path: str, outputs: Path) -> list[dict[str, object]]:
    """Compare l'offset unitaire à un exposant libre et mesure la fuite du regroupement des zones."""
    common = _load_common("frequency")
    rows = []
    for peril, data in common.load_perils(path, ["md", "bi"]).items():
        glm = common.selected_glm(peril, outputs)

        def cv(model: PoissonGLMFrequencyModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            _, oof, ids = cross_validate_frequency_with_oof(
                model, data.train, n_splits=common.N_SPLITS, transformers=common._transformers(),
                random_state=common.CV_SEED, prepared_folds=data.folds)
            return fold_deviance_totals(data.claims, oof, ids), oof, ids

        base, oof, ids = cv(glm)
        free_model = PoissonGLMFrequencyModel(glm.spec, exposure_treatment="free")
        free, _, _ = cv(free_model)
        fitted = free_model.fit(data.prepared)
        exponent = dict(zip(fitted._names, fitted._beta))["log_exposure"]
        rows.append(_row("exposant libre contre offset", peril, free, base, coefficient=float(exponent)))
        if peril == "bi":
            zones = np.asarray(data.train.column_array("geo_postcode_2digits"))
            for leak in (True, False):
                label = "3 groupes de zones, avec fuite" if leak else "3 groupes de zones, sans fuite"
                rows.append(_row(label, peril, geo_leakage_folds(zones, data.claims, oof, ids, 3, leak), base))
    return rows

def check_severity(path: str, outputs: Path) -> list[dict[str, object]]:
    """Teste l'ajout du logarithme de l'exposition dans les modèles de sévérité retenus."""
    common = _load_common("severity")
    family = sm.families.Gamma(sm.families.links.Log())
    rows = []
    for peril, data in common.load_severity_perils(path, ["md", "bi"]).items():
        glm = common.selected_severity_glm(peril, outputs)
        _, oof, folds, _ = common.cross_validate_severity(glm, data)
        cost = data.observed_severity
        exposure = np.asarray(data.claiming.column_array("admi_risk_exposure"), dtype=np.float64)
        base = np.ones((cost.size, 1))
        if peril == "md":
            year = np.asarray(data.claiming.column_array("admi_risk_year"), dtype=np.int64)
            age = np.clip(np.asarray(data.claiming.column_array("driv_m_age"), dtype=np.float64), 18, 80)
            missing_ycf = np.asarray(data.claiming.column_array("flg_missing_ycf"), dtype=np.float64)
            base = np.column_stack([base, year == 2021, np.log(age), missing_ycf]).astype(np.float64)
            for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.999), (0.999, 2.0)):
                m = (exposure >= lo) & (exposure < hi)
                rows.append({"controle": f"O/E sévérité, durée [{lo} ; {hi})", "peril": peril, "coefficient": cost[m].sum() / oof[m].sum()})
        full = np.column_stack([base, np.log(exposure)])

        def deviance(x: np.ndarray) -> np.ndarray:
            out = []
            for k in range(common.N_SPLITS):
                fit = folds != k
                ratio = cost[~fit] / sm.GLM(cost[fit], x[fit], family=family).fit().predict(x[~fit])
                out.append(2.0 * np.sum(ratio - 1.0 - np.log(ratio)))
            return np.asarray(out)

        robust = sm.GLM(cost, full, family=family).fit(cov_type="HC0")
        rows.append(_row("ajout de log(exposition) en sévérité", peril, deviance(full), deviance(base),
                         coefficient=float(robust.params[-1]), et_robuste=float(robust.bse[-1])))
    return rows

def main() -> None:
    """Exécute les contrôles et enregistre le tableau de synthèse."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outputs", "-o", default="outputs", help="Dossier racine contenant frequence_glm et severite_glm")
    args = parser.parse_args()
    outputs = Path(args.outputs)
    table = pd.DataFrame(check_frequency(args.input, outputs) + check_severity(args.input, outputs))
    target = outputs / "controles_rapport.csv"
    table.to_csv(target, sep=";", index=False, encoding="utf-8")
    print(table.round(3).to_string(index=False))
    print(f"[TERMINÉ] {target}")

if __name__ == "__main__":
    main()
