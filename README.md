# Tarification Actuarielle en Assurance Automobile Non-Vie

Bienvenue sur le dépôt du projet de tarification en assurance automobile ! Ce projet met en place une architecture complète en Python pour nettoyer les données du portefeuille, modéliser séparément la fréquence et la sévérité des sinistres en binôme, et calculer la prime pure.

---

## 1. Présentation du Projet

L'objectif du projet est de prédire la **fréquence** (nombre attendu de sinistres) et le **coût moyen** (sévérité) des sinistres automobiles afin de calculer la **prime pure** (`prime_pure = frequence * severite`) sur les **42 573 contrats** du jeu d'évaluation (`purpose == "game"`), à partir des **127 745 contrats** d'entraînement (`purpose == "train"`) observés entre **2021 et 2024** (soit 170 318 polices au total dans `Data/Database.csv`).

Le pipeline prend déjà en charge :
- le nettoyage automatique du fichier CSV (`to_num`, `no_dots`, `reduce_to`), la normalisation des codes postaux sur 2 chiffres (`6000 -> 60`) et la protection du jeu d'évaluation (`outcome = None` sur `game`) ;
- le prétraitement sans fuite de données (`DriverAgeCapper`, `CategoryHarmonizer`, `MissingValueImputer`) et l'analyse exploratoire (corrélations de Pearson et Spearman, V de Cramér, ACP, audit d'âge par année, excès moyen, indice de Hill, ratio coût/valeur et seuils de grands sinistres) ;
- les modèles de référence fonctionnels (`BaselineExposureFrequencyModel` et `BaselineMeanSeverityModel`), le modèle GLM de fréquence (`PoissonGLMFrequencyModel`), la validation croisée et le moteur de tarification (`TechnicalTariffEngine`).

---

## 2. Arborescence du Dépôt

```text
.
├── Data/
│   └── Database.csv                 # Base de données (170 318 contrats : 127 745 train, 42 573 game)
├── docs/
│   └── Architecture.md              # Documentation technique détaillée du pipeline
├── outputs/
│   └── figures_eda/                 # 7 planches d'analyse exploratoire (EDA) générées
├── scripts/
│   ├── generate_eda_figures.py      # Génération des figures d'analyse exploratoire (EDA)
│   ├── run_frequency_glm_diagnostics.py # Sélection séquentielle et diagnostics du GLM de fréquence
│   └── verify_architecture.py       # Script de vérification rapide de bout en bout
├── src/
│   └── actuarial_pricing/
│       ├── domain/                  # Lecture CSV, nettoyage (reduce_to) et objets métier
│       ├── preprocessing/           # Plafonnement de l'âge, catégories inconnues et imputation
│       ├── analytics/               # Corrélations (Pearson, Spearman, Cramér), ACP, audits et valeurs extrêmes
│       ├── modeling/
│       │   ├── base.py              # Classes mères FrequencyModel, SeverityModel et phases
│       │   ├── validation.py        # Validation croisée et stabilité temporelle
│       │   ├── frequency/           # Dossier Étudiant 1 (modèles de fréquence)
│       │   ├── severity/            # Dossier Étudiant 2 (modèles de sévérité)
│       │   └── families.py          # Façade ré-exportant les 12 modèles
│       └── pricing/
│           └── tariff.py            # Assemblage final (TechnicalTariffEngine)
└── tests/                           # Suite complète de tests unitaires pytest
```

---

## 3. Installation Rapide (Windows / Mac / Linux)

### Étape 1 : Créer et activer l'environnement virtuel `.venv`

**Sous Windows (PowerShell) :**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Sous Mac / Linux (Bash / Zsh) :**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Étape 2 : Installer les dépendances

```bash
pip install numpy pandas scipy statsmodels scikit-learn lightgbm matplotlib seaborn pytest
```
*(ou `pip install -e .` si un fichier de configuration d'installation locale est ajouté).*

### Étape 3 : Placer les données

Assurez-vous que le fichier `Database.csv` est bien présent dans le dossier `Data/` à la racine du projet (`Data/Database.csv`).

---

## 4. Répartition du Travail en Binôme (Zéro Conflit Git)

Le dossier `src/actuarial_pricing/modeling/` est séparé en deux sous-dossiers indépendants pour permettre à chaque membre du binôme de coder ses modèles sur sa propre branche sans jamais modifier les mêmes fichiers :

### Étudiant 1 — Modélisation de la Fréquence (`src/actuarial_pricing/modeling/frequency/`)
Tous les modèles héritent de `FrequencyModel` (ajustement sur toutes les polices d'entraînement avec `offset = log(exposition)`) :
- `baseline.py` : `BaselineExposureFrequencyModel` *(déjà fonctionnel)*
- `glm.py` : `PoissonGLMFrequencyModel` *(implémenté et fonctionnel)*
- `gam.py` : `GAMFrequencyModel` *(à compléter)*
- `random_forest.py` : `RandomForestFrequencyModel` *(à compléter)*
- `gbm.py` : `GBMFrequencyModel` *(à compléter)*
- `neural_net.py` : `NeuralNetFrequencyModel` *(à compléter)*

### Étudiant 2 — Modélisation de la Sévérité (`src/actuarial_pricing/modeling/severity/`)
Tous les modèles héritent de `SeverityModel` (filtrage automatique sur les polices sinistrées `claim_number >= 1` et pondération par `claim_number`) :
- `baseline.py` : `BaselineMeanSeverityModel` *(déjà fonctionnel)*
- `glm.py` : `GammaGLMSeverityModel` *(à compléter)*
- `gam.py` : `GAMSeverityModel` *(à compléter)*
- `random_forest.py` : `RandomForestSeverityModel` *(à compléter)*
- `gbm.py` : `GBMSeverityModel` *(à compléter)*
- `neural_net.py` : `NeuralNetSeverityModel` *(à compléter)*

### Comment implémenter un modèle ?
La validation des données, le filtrage des colonnes dégénérées, le filtrage `claim_number >= 1` pour la sévérité et la vérification des hyperparamètres sont déjà gérés par les classes mères.
Pour coder un modèle, il suffit d'ouvrir le fichier correspondant et de remplacer les `NotImplementedError` dans les deux méthodes :
1. `_fit_impl(self, prepared_dataset: PolicyDataset)` : ajuste le modèle sur `prepared_dataset` et renvoie une instance marquée comme entraînée via `self._fitted_copy(prepared_dataset, ...)`.
2. `_predict_impl(self, dataset: PolicyDataset)` : calcule et renvoie le tableau NumPy 1D des prédictions strictement positives pour chaque contrat de `dataset`.

---

## 5. Commandes Utiles et Documentation

Lancer l'ensemble des tests unitaires :
```bash
pytest -v
```

Exécuter le script de vérification de bout en bout du pipeline :
```bash
python scripts/verify_architecture.py
```

Générer les figures d'analyse exploratoire (`outputs/figures_eda/`) et afficher les diagnostics méthodologiques :
```bash
python scripts/generate_eda_figures.py
```

Exécuter la sélection séquentielle et les diagnostics du GLM de fréquence :
```bash
python scripts/run_frequency_glm_diagnostics.py
```

Pour tous les détails sur les classes du projet, le nettoyage CSV, les phases de variables (`ModelingPhase`) et le moteur de tarification (`TechnicalTariffEngine`), consultez la documentation technique dans [`docs/Architecture.md`](docs/Architecture.md).

