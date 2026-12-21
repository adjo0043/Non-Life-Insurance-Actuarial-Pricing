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
from scipy import stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "frequency", PROJECT_ROOT / "scripts" / "pricing"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.modeling.frequency.a_posteriori import (  # noqa: E402
    AEstimate,
    BOUNDARY_LR_CRIT_95,
    apply_exposure_recalibration,
    estimate_a,
    exposure_recalibration,
    fit_exposure_recalibration,
    loglik_a,
    posterior_factor,
)
from actuarial_pricing.modeling.oof_cache import resolve_oof_cache_dir  # noqa: E402
from _common import BLUE, GREY, ORANGE, cache_key, cross_validate, load_perils, outputs_root, save_table  # noqa: E402
from run_game_tariff import (  # noqa: E402
    DEFAULT_FREQ_BY_PERIL,
    DEFAULT_SEV_BY_PERIL,
    FREQ_CHOICES,
    SEV_CHOICES,
    _frequency_cache_name,
    _frequency_label,
    _resolve_frequency_model,
    _resolve_peril_family,
    _resolve_severity_model,
)

PERILS = ("md", "bi")
EXPOSURE_BANDS = (5, 10, 20)
DEFAULT_BANDS = 10
FACTOR_GRID = (0.5, 1.0, 2.0, 5.0)

def _parse_a(value: str) -> str | float:
    """Analyse la valeur de `a` passée en ligne de commande (`auto`, `point`, `inf` ou réel strictement positif)."""
    if value in ("auto", "point", "inf"):
        return math.inf if value == "inf" else value
    a = float(value)
    if a <= 0:
        raise argparse.ArgumentTypeError("a doit être strictement positif")
    return a

def _oof_exposure_recalibration(
    claims: np.ndarray,
    mu_oof: np.ndarray,
    exposure: np.ndarray,
    folds: tuple,
    n_bands: int,
) -> np.ndarray:
    """Recale `mu_oof` par tranches d'exposition en ajustant chaque tranche strictement hors pli."""
    out = np.empty_like(mu_oof, dtype=np.float64)
    n = mu_oof.size
    for _, _, va_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[va_idx] = False
        recal = fit_exposure_recalibration(claims[tr_mask], mu_oof[tr_mask], exposure[tr_mask], n_bands)
        out[va_idx] = apply_exposure_recalibration(recal, mu_oof[va_idx], exposure[va_idx])
    return out

def _estimates(
    peril: str,
    base: str,
    claims: np.ndarray,
    mu: np.ndarray,
    exposure: np.ndarray,
    *,
    folds: tuple | None = None,
) -> list[tuple[str, str, str, AEstimate]]:
    """Calcule les estimateurs de `a`, avec et sans recalage sur 5, 10 et 20 tranches d'exposition."""
    is_binary = bool(np.max(claims) <= 1.0)
    methods = ("censure",) if is_binary else ("moments", "nb2", "censure")
    rows: list[tuple[str, AEstimate]] = [(method, estimate_a(claims, mu, method)) for method in methods]
    for k in EXPOSURE_BANDS:
        mu_k = (
            _oof_exposure_recalibration(claims, mu, exposure, folds, k)
            if folds is not None
            else exposure_recalibration(claims, mu, exposure, k)
        )
        rows.append((f"censure_expo{k}", estimate_a(claims, mu_k, "censure")))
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
    """Trace les profils de vraisemblance censurée hors pli par péril et sauvegarde la figure."""
    fig, axes = plt.subplots(1, len(curves), figsize=(10.5, 3.8), sharey=False)
    for ax, (title, by_label) in zip(np.atleast_1d(axes), curves.items()):
        for (label, values), color in zip(by_label.items(), (ORANGE, BLUE)):
            ax.plot(grid, values, color=color, lw=2, label=label)
        ax.axhline(0.0, color="#222222", lw=0.8)
        ax.axhline(BOUNDARY_LR_CRIT_95, color=GREY, lw=0.9, ls="--", label=f"Seuil 5 % au bord (+{BOUNDARY_LR_CRIT_95:.3f})")
        ax.axhline(-3.841, color=GREY, lw=0.8, ls=":", label="Seuil IC 95 % profilé (−3,841)")
        ax.set_xscale("log")
        ax.set_xlabel("a (échelle logarithmique)")
        ax.set_ylabel("2 [ℓ(a) − ℓ(Poisson)]")
        ax.set_title(title, loc="left", fontsize=10)
        top = max(float(v.max()) for v in by_label.values())
        ax.set_ylim(max(-25.0, float(min(v.min() for v in by_label.values()))), max(1.15 * top + 1.0, BOUNDARY_LR_CRIT_95 + 1.0))
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    """Estime `a` hors pli, calcule les primes a posteriori sur l'échantillon d'apprentissage et exporte les résultats."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/a_posteriori")
    parser.add_argument("--a-md", type=_parse_a, default="auto", help="a retenu en MD : auto (LRT 5 %% hors pli), point (estimation ponctuelle), inf ou réel")
    parser.add_argument("--a-bi", type=_parse_a, default="auto", help="a retenu en BI : auto (LRT 5 %% hors pli), point (estimation ponctuelle), inf ou réel")
    parser.add_argument("--freq-family", choices=FREQ_CHOICES, default=None, help="Famille de fréquence appliquée aux deux périls (défaut : MD=gam, BI=glm)")
    parser.add_argument("--freq-md", choices=FREQ_CHOICES, default=None, help="Famille de fréquence pour MD (défaut : gam)")
    parser.add_argument("--freq-bi", choices=FREQ_CHOICES, default=None, help="Famille de fréquence pour BI (défaut : glm)")
    parser.add_argument("--sev-family", choices=SEV_CHOICES, default=None, help="Famille de sévérité appliquée aux deux périls (défaut : MD=glm, BI=baseline)")
    parser.add_argument("--sev-md", choices=SEV_CHOICES, default=None, help="Famille de sévérité pour MD (défaut : glm)")
    parser.add_argument("--sev-bi", choices=SEV_CHOICES, default=None, help="Famille de sévérité pour BI (défaut : baseline)")
    args = parser.parse_args()

    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    root = outputs_root(outdir)
    data = load_perils(args.input, PERILS)
    retained_arg = {"md": args.a_md, "bi": args.a_bi}
    freq_families = {
        p: _resolve_peril_family(p, getattr(args, f"freq_{p}"), args.freq_family, DEFAULT_FREQ_BY_PERIL)
        for p in PERILS
    }
    sev_families = {
        p: _resolve_peril_family(p, getattr(args, f"sev_{p}"), args.sev_family, DEFAULT_SEV_BY_PERIL)
        for p in PERILS
    }

    est_rows, curves, factors, summary = [], {}, [], []
    policies = pd.DataFrame({"id": data["md"].train.column_array("id")})
    grid = np.exp(np.linspace(math.log(1e-3), math.log(1e4), 241))
    z95 = float(stats.norm.ppf(0.95))

    for peril in PERILS:
        d = data[peril]
        claims, exposure = d.claims, d.exposure
        is_binary = bool(np.max(claims) <= 1.0)
        freq_template = _resolve_frequency_model(peril, root, freq_families[peril])
        freq_label = _frequency_label(freq_template)
        sev_model, sev_label = _resolve_severity_model(peril, root, sev_families[peril])
        print(
            f"[{peril.upper()}] Modèle a priori : Fréquence={freq_label} ({type(freq_template).__name__}), "
            f"Sévérité={sev_label} ({type(sev_model).__name__})",
            flush=True,
        )
        freq_fit = freq_template.fit(d.prepared)
        mu_in = np.asarray(freq_fit.predict(d.prepared), dtype=np.float64)
        _, oof, _ = cross_validate(
            freq_template,
            d,
            resolve_oof_cache_dir(outdir),
            cache_key(_frequency_cache_name(freq_template), peril),
        )
        mu_oof = np.asarray(oof, dtype=np.float64)

        rows = (
            _estimates(peril, "train", claims, mu_in, exposure)
            + _estimates(peril, "hors pli", claims, mu_oof, exposure, folds=d.folds)
        )
        for p, base, name, est in rows:
            lr_stat = 2.0 * est.loglik_gain if math.isfinite(est.loglik_gain) else math.nan
            est_rows.append({
                "peril": p,
                "mu": base,
                "estimateur": name,
                "a": est.a,
                "ic_bas": est.ci_low,
                "ic_haut": est.ci_high,
                "ic_bas_sature": est.ci_low_at_bound,
                "gain_loglik_vs_poisson": est.loglik_gain,
                "lr_stat_2gain": lr_stat,
                "lr_pvalue_bord": est.lr_pvalue,
                "rejet_poisson_5pct": bool(math.isfinite(est.lr_pvalue) and est.lr_pvalue < 0.05),
                "polices": est.n,
                "sinistres": est.claims,
            })
            print(
                f"[{peril.upper()}] {base:8s} {name:16s} a = {est.a:.4g}  IC 95 % [{est.ci_low:.3g} ; {est.ci_high:.3g}]"
                f"  2Δℓ = {lr_stat:.3f} (p={est.lr_pvalue:.3g})",
                flush=True,
            )

        mu_oof_corr = _oof_exposure_recalibration(claims, mu_oof, exposure, d.folds, DEFAULT_BANDS)
        curves[f"{peril.upper()} ({freq_label})"] = {
            "d·λ hors pli du modèle a priori": _profile(claims, mu_oof, grid),
            f"d·λ hors pli recalés ({DEFAULT_BANDS} tranches)": _profile(claims, mu_oof_corr, grid),
        }

        est_auto = estimate_a(claims, mu_oof_corr, "censure")
        reject_5pct = bool(math.isfinite(est_auto.lr_pvalue) and est_auto.lr_pvalue < 0.05)
        choice = retained_arg[peril]
        if choice == "auto":
            a_ret = est_auto.a if reject_5pct else math.inf
        elif choice == "point":
            a_ret = est_auto.a
        else:
            a_ret = float(choice)
        print(
            f"[{peril.upper()}] a estimé hors pli = {est_auto.a:.4g} (p={est_auto.lr_pvalue:.3g}) -> a retenu = {a_ret:.4g}",
            flush=True,
        )

        # Recalage d'exposition appliqué aux seuls sinistres attendus observés (mu) pour estimer le facteur a posteriori,
        # en conservant la fréquence annuelle a priori (lambda) alignée avec le tarif technique annuel.
        recal_full = fit_exposure_recalibration(claims, mu_in, exposure, DEFAULT_BANDS)
        mu_applied = apply_exposure_recalibration(recal_full, mu_in, exposure)
        lam_applied = np.asarray(freq_fit.predict_annual_frequency(d.prepared), dtype=np.float64)

        q = np.quantile(mu_applied, (0.10, 0.50, 0.90))
        for a in sorted({*FACTOR_GRID, est_auto.a, a_ret, math.inf}):
            for lab, m in zip(("P10", "P50", "P90"), q):
                factors.append({
                    "peril": peril,
                    "a": a,
                    "retenu": a == a_ret,
                    "quantile_mu": lab,
                    "mu": m,
                    "facteur_sans_sinistre": float(posterior_factor(a, np.zeros(1), np.array([m]), censored=is_binary)[0]),
                    "facteur_un_sinistre": float(posterior_factor(a, np.ones(1), np.array([m]), censored=is_binary)[0]),
                })

        # Prime a posteriori alignée avec le calibrage global du moteur tarifaire (TechnicalTariffEngine).
        sev_raw = np.asarray(sev_model.fit(d.prepared).predict(d.prepared), dtype=np.float64)
        obs_loss = np.asarray(d.train.column_array("claim_amount"), dtype=np.float64)
        full_cal = float(np.sum(obs_loss) / max(float(np.sum(mu_in * sev_raw)), 1e-12))
        sev = full_cal * sev_raw
        fac = posterior_factor(a_ret, claims, mu_applied, censored=is_binary)
        lam_post = lam_applied * fac
        policies[f"N_{peril}"] = claims
        policies[f"mu_{peril}"] = mu_applied
        policies[f"lambda_apriori_{peril}"] = lam_applied
        policies[f"facteur_{peril}"] = fac
        policies[f"lambda_aposteriori_{peril}"] = lam_post
        policies[f"severite_{peril}"] = sev
        policies[f"prime_apriori_{peril}"] = lam_applied * sev
        policies[f"prime_aposteriori_{peril}"] = lam_post * sev

        has = claims > 0
        info = _fisher_theta0(mu_oof_corr)
        n_unique_ids = int(np.unique(d.train.column_array("id")).size)
        summary.append({
            "peril": peril,
            "reponse_binaire": is_binary,
            "panel_n_moyen": float(claims.size / max(n_unique_ids, 1)),
            "inv_a_moments": math.nan if is_binary else float(np.sum((claims - mu_oof) ** 2 - claims) / np.sum(mu_oof**2)),
            "info_fisher_inv_a": info,
            "et_inv_a_poisson": info ** -0.5,
            "a_min_approx": 1.0 / (z95 * info ** -0.5),
            "a_estime_hors_pli": est_auto.a,
            "a_retenu": a_ret,
            "lr_stat_2gain": 2.0 * est_auto.loglik_gain,
            "lr_pvalue_bord": est_auto.lr_pvalue,
            "rejet_poisson_5pct": reject_5pct,
            "ic_bas_sature": est_auto.ci_low_at_bound,
            "frequence": freq_label,
            "severite": sev_label,
            "calibration_full_tarif": full_cal,
            "polices": int(claims.size),
            "polices_sinistrees": int(has.sum()),
            "facteur_moyen_sans_sinistre": float(fac[~has].mean()),
            "facteur_moyen_avec_sinistre": float(fac[has].mean()) if has.any() else math.nan,
            "facteur_min": float(fac.min()),
            "facteur_max": float(fac.max()),
            "equilibre_sinistres": float((mu_applied * fac).sum() / mu_applied.sum()),
            "equilibre_frequence_annuelle": float((lam_applied * fac).sum() / lam_applied.sum()),
            "prime_apriori_moyenne": float((lam_applied * sev).mean()),
            "prime_aposteriori_moyenne": float((lam_post * sev).mean()),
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
