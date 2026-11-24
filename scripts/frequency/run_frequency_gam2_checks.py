"""Vérifie trois choix de spécification du GAM_2 et fixe sa forme finale.

Usage :
    python scripts/frequency/run_frequency_gam2_checks.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gam2

Sorties : verifications_gam2.csv et specification_gam2.txt.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import DEFAULT_SMOOTH_TERMS, PoissonGAMFrequencyModel, SmoothTerm  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir, save_cached_oof_cv, build_cv_signature  # noqa: E402
from actuarial_pricing.modeling.validation import cross_validate_frequency_with_oof, prepare_cv_folds  # noqa: E402
from actuarial_pricing.preprocessing.transformers import (  # noqa: E402
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    QuantileClipper,
    UpperBoundCapper,
)
from _common import INTERACTIONS, M_FINAL_FEATURES, M_FINAL_KEPT_LEVELS, PHASE  # noqa: E402


@dataclass(frozen=True)
class GamSpec:
    """Spécification d'un GAM : variables, modalités gardées, interactions et termes lisses."""

    features: tuple[str, ...]
    kept: tuple[tuple[str, tuple[str, ...]], ...]
    interactions: tuple[tuple[str, str], ...]
    smooth: tuple[SmoothTerm, ...]

    def gam(self) -> PoissonGAMFrequencyModel:
        """GAM correspondant."""
        return PoissonGAMFrequencyModel(
            PHASE,
            features=self.features,
            include_risk_year=True,
            interaction_terms=self.interactions,
            kept_category_levels=dict(self.kept) or None,
            smooth_terms=self.smooth,
        )

    def glm(self) -> PoissonGLMFrequencyModel:
        """Partie paramétrique, avec le terme quadratique de l'âge à la place de sa spline (comme M_final)."""
        return PoissonGLMFrequencyModel(
            PHASE,
            features=self.features,
            include_risk_year=True,
            interaction_terms=self.interactions,
            kept_category_levels=dict(self.kept) or None,
            include_quadratic_age=True,
        )


GAM_FINAL = GamSpec(M_FINAL_FEATURES, tuple(M_FINAL_KEPT_LEVELS.items()), INTERACTIONS, DEFAULT_SMOOTH_TERMS)

YEAR_PAIRS = tuple(("flg_missing_ycf", f"admi_risk_year[T.{y}]") for y in (2021, 2022, 2023))
VEH_AGE_CAP = {"veh_age": 25}
SENIORITY_CAP = 20
# Spécification GAM_2 de départ : ajout de veh_type à GAM_FINAL.
GAM_2_START = replace(GAM_FINAL, features=GAM_FINAL.features + ("veh_type",))


@dataclass(frozen=True)
class Variant:
    """Spécification du GAM et plafonds appliqués avant l'ajustement."""

    spec: GamSpec
    caps: tuple[tuple[str, int], ...] = tuple(VEH_AGE_CAP.items())

    def transformers(self) -> list:
        """Chaîne de prétraitement, réajustée dans chaque pli."""
        return [DriverAgeCapper(18, 80), QuantileClipper(), UpperBoundCapper(dict(self.caps)), CategoryHarmonizer(min_exposure=100.0), MissingValueImputer()]

    def prepare(self, data: PolicyDataset) -> PolicyDataset:
        """Applique la chaîne ajustée sur data elle-même."""
        out = data
        for tr in self.transformers():
            out = tr.fit(out).transform_dataset(out)
        return out


# Forme finale issue de ces vérifications : sans les années sans sinistre, ancienneté plafonnée à 20 ans.
GAM_2_FINAL = Variant(
    replace(GAM_2_START, features=tuple(f for f in GAM_2_START.features if f != "veh_years_claim_free")),
    caps=(("veh_age", 25), ("cont_seniority", SENIORITY_CAP)),
)


def _changes(current: Variant) -> list[tuple[str, Variant, bool]]:
    """Les changements restant à tester ; le booléen vaut True pour une simplification."""
    out = []
    if "veh_years_claim_free" in current.spec.features:
        out.append(("sans années sans sinistre", replace(current, spec=replace(current.spec, features=tuple(f for f in current.spec.features if f != "veh_years_claim_free"))), True))
    if YEAR_PAIRS[0] not in current.spec.interactions:
        out.append(("indicateur ycf manquant x exercice", replace(current, spec=replace(current.spec, interactions=current.spec.interactions + YEAR_PAIRS)), False))
    if "cont_seniority" not in dict(current.caps):
        out.append((f"ancienneté plafonnée à {SENIORITY_CAP} ans", replace(current, caps=current.caps + (("cont_seniority", SENIORITY_CAP),)), True))
    return out


def _fit_summary(variant: Variant, train: PolicyDataset, *, prepared: PolicyDataset | None = None) -> dict:
    """Ajuste le GAM et sa partie paramétrique sur toutes les polices de train."""
    prepared_ds = variant.prepare(train) if prepared is None else prepared
    gam = variant.spec.gam().fit(prepared_ds)
    s = gam.diagnostics_summary()
    return {"aic": s["aic"], "bic": s["bic"], "edf": s["edf_total"], "glm": variant.spec.glm().fit(prepared_ds)}


def _evaluate(
    label: str,
    cand: Variant,
    simplifies: bool,
    current: Variant,
    current_fit: dict,
    current_folds: np.ndarray,
    train: PolicyDataset,
    *,
    prepared_folds=None,
    prepared_full: PolicyDataset | None = None,
) -> dict:
    """Compare un changement à la spécification courante."""
    start = time.time()
    cv, oof, fids = cross_validate_frequency_with_oof(
        cand.spec.gam(),
        train,
        n_splits=5,
        transformers=cand.transformers(),
        random_state=42,
        prepared_folds=prepared_folds,
    )
    fit = _fit_summary(cand, train, prepared=prepared_full)
    gain = current_folds - np.array(cv.fold_scores)
    df_cand = fit["glm"].diagnostics_summary()["df_model"]
    df_curr = current_fit["glm"].diagnostics_summary()["df_model"]
    if cand.caps == current.caps and df_cand != df_curr:
        small, big = (fit["glm"], current_fit["glm"]) if df_cand < df_curr else (current_fit["glm"], fit["glm"])
        test = small.compare_nested(big)
    else:
        test = None
    d_aic, d_bic = fit["aic"] - current_fit["aic"], fit["bic"] - current_fit["bic"]
    keep = bool(not (d_aic > 0 and d_bic > 0)) if simplifies else bool(d_aic < 0 and d_bic < 0)
    row = {"changement": label, "simplification": simplifies, "dev_cv": cv.mean_score, "gain_cv": float(gain.mean()), "plis_gagnes": int((gain > 0).sum()),
           "delta_aic": d_aic, "delta_bic": d_bic, "edf": fit["edf"], "delta_df": test["delta_df"] if test else 0.0,
           "p_f": test["f_p_value_qp"] if test else np.nan, "garde": keep}
    print(f"  {label:38s} Delta AIC={d_aic:+8.2f} Delta BIC={d_bic:+8.2f} gain 5-CV={gain.mean():+.6f} ({row['plis_gagnes']}/5) p_F={row['p_f']:.4f} {'GARDÉ' if keep else ''} ({time.time() - start:.0f} s)", flush=True)
    return {**row, "folds": np.array(cv.fold_scores), "cv_report": cv, "oof": oof, "fids": fids, "variant": cand, "fit": fit}


def main() -> None:
    """Teste les changements pas à pas et écrit la spécification finale."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_gam2")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    cache_dir = resolve_oof_cache_dir(args.outdir)

    def _get_prepared(variant: Variant, folds_map: dict, full_map: dict) -> tuple:
        if variant.caps not in folds_map:
            folds_map[variant.caps] = prepare_cv_folds(train, n_splits=5, transformers=variant.transformers(), random_state=42)
            full_map[variant.caps] = variant.prepare(train)
        return folds_map[variant.caps], full_map[variant.caps]

    folds_cache: dict = {}
    full_cache: dict = {}
    current = Variant(GAM_2_START)
    cur_folds_prep, cur_full_prep = _get_prepared(current, folds_cache, full_cache)
    cv, cur_oof, cur_fids = cross_validate_frequency_with_oof(
        current.spec.gam(),
        train,
        n_splits=5,
        transformers=current.transformers(),
        random_state=42,
        prepared_folds=cur_folds_prep,
    )
    current_report = cv
    current_folds, current_fit = np.array(cv.fold_scores), _fit_summary(current, train, prepared=cur_full_prep)
    print(f"GAM_2 de départ : déviance 5-CV={cv.mean_score:.6f} AIC={current_fit['aic']:.2f} BIC={current_fit['bic']:.2f} edf={current_fit['edf']:.2f}", flush=True)
    rows = [{"etape": 0, "changement": "GAM_2 de départ", "dev_cv": cv.mean_score, "aic": current_fit["aic"], "bic": current_fit["bic"], "edf": current_fit["edf"]}]
    for step in range(1, 4):
        pending = _changes(current)
        if not pending:
            break
        print(f"Étape {step} : {len(pending)} changements", flush=True)
        for _, cand, _ in pending:
            _get_prepared(cand, folds_cache, full_cache)
        results = Parallel(n_jobs=args.jobs)(
            delayed(_evaluate)(
                lab,
                cand,
                simp,
                current,
                current_fit,
                current_folds,
                train,
                prepared_folds=folds_cache[cand.caps],
                prepared_full=full_cache[cand.caps],
            )
            for lab, cand, simp in pending
        )
        for r in results:
            rows.append({"etape": step, **{k: v for k, v in r.items() if k not in ("folds", "cv_report", "oof", "fids", "variant", "fit")}, "aic": r["fit"]["aic"], "bic": r["fit"]["bic"]})
        kept = [r for r in results if r["garde"]]
        if not kept:
            break
        winner = min(kept, key=lambda r: r["delta_bic"])
        current, current_folds, current_fit = winner["variant"], winner["folds"], winner["fit"]
        current_report, cur_oof, cur_fids = winner["cv_report"], winner["oof"], winner["fids"]
        print(f"-> retenu : {winner['changement']}", flush=True)

    gam2_sig = build_cv_signature(train, current.spec.gam(), current.transformers(), n_splits=5, random_state=42)
    save_cached_oof_cv(cache_dir, "GAM_2", gam2_sig, current_report, cur_oof, cur_fids)
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "verifications_gam2.csv"), sep=";", index=False, encoding="utf-8")
    text = (f"variables = {current.spec.features}\nmodalités gardées = {dict(current.spec.kept)}\ninteractions = {current.spec.interactions}\n"
            f"termes lisses = {[t.name for t in current.spec.smooth]}\nplafonds = {dict(current.caps)}\n"
            f"AIC = {current_fit['aic']:.2f}  BIC = {current_fit['bic']:.2f}  edf = {current_fit['edf']:.2f}  déviance 5-CV = {current_folds.mean():.6f}\n")
    if current != GAM_2_FINAL:
        print("ATTENTION : la forme trouvée diffère de GAM_2_FINAL ; mettre la constante à jour.", flush=True)
    with open(os.path.join(args.outdir, "specification_gam2.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
