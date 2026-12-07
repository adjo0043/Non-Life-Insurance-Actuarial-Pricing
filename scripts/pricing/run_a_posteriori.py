"""Tarification a posteriori de la fréquence (MD et BI) par le modèle Poisson-Gamma."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "frequency", PROJECT_ROOT / "scripts" / "pricing"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.a_posteriori import (  # noqa: E402
    AEstimate,
    estimate_a,
    exposure_recalibration,
    loglik_a,
    posterior_factor,
)
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from _common import BLUE, GREY, ORANGE, cache_key, cross_validate, load_perils, outputs_root, save_table, selected_glm  # noqa: E402
from run_game_tariff import _resolve_severity_model  # noqa: E402

PERILS = ("md", "bi")
EXPOSURE_BANDS = (5, 10, 20)
DEFAULT_BANDS = 10
FACTOR_GRID = (0.5, 1.0, 2.0, 5.0)

def _parse_a(value: str) -> str | float:
    """Analyse la valeur de `a` passée en ligne de commande (`auto`, `inf` ou réel strictement positif)."""
    if value in ("auto", "inf"):
        return value if value == "auto" else math.inf
    a = float(value)
    if a <= 0:
        raise argparse.ArgumentTypeError("a doit être strictement positif")
    return a

def _estimates(peril: str, base: str, claims: np.ndarray, mu: np.ndarray, exposure: np.ndarray) -> list[tuple[str, str, str, AEstimate]]:
    """Calcule les estimateurs de `a`, avec et sans recalage sur 5, 10 et 20 tranches d'exposition."""
    rows: list[tuple[str, AEstimate]] = []
    for method in ("moments", "nb2", "censure"):
        rows.append((method, estimate_a(claims, mu, method)))
    for k in EXPOSURE_BANDS:
        rows.append((f"censure_expo{k}", estimate_a(claims, exposure_recalibration(claims, mu, exposure, k), "censure")))
    return [(peril, base, name, est) for name, est in rows]

def _fisher_theta0(mu: np.ndarray) -> float:
    """Calcule l'information de Fisher de `theta = 1 / a` en `theta = 0` sous vraisemblance censurée."""
    m = np.asarray(mu, dtype=np.float64)
    return float(np.sum(m**4 * np.exp(-m) / (4.0 * -np.expm1(-m))))

def _profile(claims: np.ndarray, mu: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Calcule le gain `2 * (l(a) - l(+inf))` de log-vraisemblance censurée sur `grid`."""
    ll_inf = loglik_a(math.inf, claims, mu, "censure")
    return np.array([2.0 * (loglik_a(float(a), claims, mu, "censure") - ll_inf) for a in grid])

def _plot_profiles(curves: dict[str, dict[str, np.ndarray]], grid: np.ndarray, path: Path) -> None:
    """Trace les profils de vraisemblance censurée par péril et sauvegarde la figure."""
    fig, axes = plt.subplots(1, len(curves), figsize=(10.5, 3.6), sharey=False)
    for ax, (peril, by_label) in zip(np.atleast_1d(axes), curves.items()):
        for (label, values), color in zip(by_label.items(), (ORANGE, BLUE)):
            ax.plot(grid, values, color=color, lw=2, label=label)
        ax.axhline(0.0, color="#222222", lw=0.8)
        ax.axhline(-3.841, color=GREY, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("a (échelle logarithmique)")
        ax.set_ylabel("2 [ℓ(a) − ℓ(Poisson)]")
        ax.set_title(peril.upper(), loc="left", fontsize=10)
        top = max(float(v.max()) for v in by_label.values())
        ax.set_ylim(max(-25.0, float(min(v.min() for v in by_label.values()))), 1.15 * top + 1.0)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    """Estime `a`, calcule les primes a posteriori sur l'échantillon d'apprentissage et exporte les résultats."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/a_posteriori")
    parser.add_argument("--a-md", type=_parse_a, default="auto", help="a retenu en MD : auto (censure_expo10), inf ou un réel")
    parser.add_argument("--a-bi", type=_parse_a, default=math.inf, help="a retenu en BI : auto, inf (défaut) ou un réel")
    args = parser.parse_args()

    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    root = outputs_root(outdir)
    data = load_perils(args.input, PERILS)
    retained_arg = {"md": args.a_md, "bi": args.a_bi}

    est_rows, curves, factors, summary = [], {}, [], []
    policies = pd.DataFrame({"id": data["md"].train.column_array("id")})
    grid = np.exp(np.linspace(math.log(1e-3), math.log(1e4), 241))

    for peril in PERILS:
        d = data[peril]
        claims, exposure = d.claims, d.exposure
        glm = selected_glm(peril, root).fit(d.prepared)
        mu_in = np.asarray(glm.predict(d.prepared), dtype=np.float64)
        lam = np.asarray(glm.predict_annual_frequency(d.prepared), dtype=np.float64)
        _, oof, _ = cross_validate(selected_glm(peril, root), d, resolve_oof_cache_dir(outdir), cache_key("GLM", peril))
        mu_oof = np.asarray(oof, dtype=np.float64)

        rows = _estimates(peril, "train", claims, mu_in, exposure) + _estimates(peril, "hors pli", claims, mu_oof, exposure)
        for p, base, name, est in rows:
            est_rows.append({"peril": p, "mu": base, "estimateur": name, "a": est.a, "ic_bas": est.ci_low, "ic_haut": est.ci_high,
                             "gain_loglik_vs_poisson": est.loglik_gain, "polices": est.n, "sinistres": est.claims})
            print(f"[{peril.upper()}] {base:8s} {name:16s} a = {est.a:.4g}  IC 95 % [{est.ci_low:.3g} ; {est.ci_high:.3g}]"
                  f"  gain = {est.loglik_gain:.3f}", flush=True)

        mu_corr = exposure_recalibration(claims, mu_in, exposure, DEFAULT_BANDS)
        curves[peril] = {"μ du GLM": _profile(claims, mu_in, grid),
                         f"μ recalés sur {DEFAULT_BANDS} tranches d'exposition": _profile(claims, mu_corr, grid)}

        choice = retained_arg[peril]
        a_ret = estimate_a(claims, mu_corr, "censure").a if choice == "auto" else float(choice)
        print(f"[{peril.upper()}] a retenu = {a_ret:.4g}", flush=True)

        q = np.quantile(mu_in, (0.10, 0.50, 0.90))
        for a in sorted({*FACTOR_GRID, a_ret, math.inf}):
            for lab, m in zip(("P10", "P50", "P90"), q):
                factors.append({"peril": peril, "a": a, "retenu": a == a_ret, "quantile_mu": lab, "mu": m,
                                "facteur_sans_sinistre": float(posterior_factor(a, np.zeros(1), np.array([m]))[0]),
                                "facteur_un_sinistre": float(posterior_factor(a, np.ones(1), np.array([m]))[0])})

        # Prime a posteriori sur la période suivante à covariables et exercice inchangés.
        sev_model, sev_label = _resolve_severity_model(peril, root, "auto")
        sev = np.asarray(sev_model.fit(d.prepared).predict(d.prepared), dtype=np.float64)
        fac = posterior_factor(a_ret, claims, mu_in)
        lam_post = lam * fac
        policies[f"N_{peril}"] = claims
        policies[f"mu_{peril}"] = mu_in
        policies[f"lambda_apriori_{peril}"] = lam
        policies[f"facteur_{peril}"] = fac
        policies[f"lambda_aposteriori_{peril}"] = lam_post
        policies[f"severite_{peril}"] = sev
        policies[f"prime_apriori_{peril}"] = lam * sev
        policies[f"prime_aposteriori_{peril}"] = lam_post * sev
        has = claims > 0
        info = _fisher_theta0(mu_corr)
        summary.append({
            "peril": peril,
            "inv_a_moments": float(np.sum((claims - mu_in) ** 2 - claims) / np.sum(mu_in**2)),
            "info_fisher_inv_a": info, "et_inv_a_poisson": info ** -0.5, "a_min_approx": 1.0 / (1.96 * info ** -0.5),
            "a_retenu": a_ret, "severite": sev_label, "polices": int(claims.size), "polices_sinistrees": int(has.sum()),
            "facteur_moyen_sans_sinistre": float(fac[~has].mean()), "facteur_moyen_avec_sinistre": float(fac[has].mean()) if has.any() else math.nan,
            "facteur_min": float(fac.min()), "facteur_max": float(fac.max()),
            "equilibre_frequence": float((lam * fac).sum() / lam.sum()),
            "prime_apriori_moyenne": float((lam * sev).mean()), "prime_aposteriori_moyenne": float((lam_post * sev).mean()),
        })

    policies["prime_apriori_totale"] = policies["prime_apriori_md"] + policies["prime_apriori_bi"]
    policies["prime_aposteriori_totale"] = policies["prime_aposteriori_md"] + policies["prime_aposteriori_bi"]
    policies.insert(1, "admi_risk_year", data["md"].train.column_array("admi_risk_year"))
    policies.insert(2, "admi_risk_exposure", data["md"].exposure)

    save_table(outdir, "a_estimations", pd.DataFrame(est_rows))
    save_table(outdir, "a_posteriori_facteurs", pd.DataFrame(factors))
    save_table(outdir, "a_posteriori_synthese", pd.DataFrame(summary))
    save_table(outdir, "train_a_posteriori", policies)
    _plot_profiles(curves, grid, outdir / "fig_a_profil_vraisemblance.png")
    print(pd.DataFrame(summary).T.to_string(), flush=True)
    print(f"[TERMINÉ] {time.time() - t0:.1f} s -> {outdir}", flush=True)

if __name__ == "__main__":
    main()
