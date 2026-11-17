# Architecture du Projet de Tarification Non-Vie

Ce document décrit l'architecture du package `actuarial_pricing` et l'organisation du pipeline de tarification automobile, depuis la lecture et le nettoyage de `Data/sample_auto_ulb.csv` jusqu'à la prédiction de la prime pure finale.

---

## 1. Vue d'Ensemble du Pipeline

Le pipeline de tarification suit cinq étapes successives :

1. **Chargement et nettoyage du CSV (`domain/_parsing.py`, `domain/policy.py`, `domain/dataset.py`)** :
   - Lecture des 170 318 polices de `Data/sample_auto_ulb.csv` (127 745 contrats d'entraînement `train` observés entre 2021 et 2024 et 42 573 contrats d'évaluation `game`).
   - Réparation automatique des nombres décimaux altérés par des points de séparation de milliers grâce aux fonctions `to_num`, `no_dots` et `reduce_to` (notamment `admi_risk_exposure` avec `limit=1.01`, correspondant à `EXPOSURE_UPPER_BOUND`).
   - Normalisation du code postal `geo_postcode_2digits` sur 2 chiffres (`6000 -> 60`).
   - Forçage systématique de `outcome = None` pour toutes les lignes où `purpose == "game"`.
2. **Séparation et inspection du portefeuille (`PolicyDataset`)** :
   - Découpage en deux sous-ensembles `train_ds` et `game_ds` via `split_by_purpose()`.
   - Identification automatique des variables explicatives constantes ou entièrement manquantes via `degenerate_columns()`.
3. **Prétraitement et analyse exploratoire (`preprocessing/` et `analytics/`)** :
   - Plafonnement de l'âge des conducteurs dans `[18, 80]` (`DriverAgeCapper`), plafonnement entier supérieur (`UpperBoundCapper`), écrêtement par quantiles des variables véhicule (`QuantileClipper`), regroupement des modalités catégorielles rares ou inconnues (`CategoryHarmonizer`) et imputation médiane des valeurs manquantes (`MissingValueImputer`) tout en conservant les indicateurs `flg_driv_m_age`, `flg_veh_age` et `flg_missing_ycf` (tous ré-exportés par `preprocessing/__init__.py`).
   - Étude de la proportionnalité à l'exposition (`audit_exposure_proportionality`), tables de sinistralité univariées et croisements annuels (`one_way_claims_table`, `claims_by_year_and_level`, `summarize_claims_by_group`, `severity_inflation_index`), dépendances entre variables (corrélations de Pearson et Spearman, V de Cramér, ACP pondérée par l'exposition), audit annuel de l'âge des conducteurs (`audit_driver_age_by_year`) et analyse des queues de sévérité (`compute_mean_excess`, `compute_hill_estimator`, `audit_claim_to_value_ratio`, `select_extreme_claim_threshold`) — ré-exportés par `analytics/__init__.py`.
4. **Modélisation séparée en binôme (`modeling/frequency/` et `modeling/severity/`)** :
   - **Étudiant 1 (Fréquence)** : modélise le nombre de sinistres sur l'ensemble des contrats d'entraînement en intégrant la durée d'exposition via `offset = log(exposition)` (GLM, GAM, Forêt aléatoire, GBM, Réseau de neurones, CANN).
   - **Étudiant 2 (Sévérité)** : modélise le coût moyen par sinistre sur le sous-ensemble des contrats sinistrés (`claim_number >= 1`) en pondérant chaque observation par `claim_number`.
   - Évaluation hors échantillon par validation croisée (`cross_validate_model`, `cross_validate_frequency_with_oof`), mesures de lift (`modeling/lift.py`) et stabilité temporelle (`evaluate_temporal_stability`).
5. **Calcul de la prime pure et de la prime technique (`pricing/tariff.py`)** :
   - Assemblage des prédictions de fréquence et de sévérité dans `TechnicalTariffEngine` selon la formule `prime_pure = frequence * severite` (avec prise en charge optionnelle d'une couche de grands sinistres et d'un facteur de calibration global).

```text
src/actuarial_pricing/
├── __init__.py
├── domain/                  # Structures de données et nettoyage CSV
│   ├── __init__.py
│   ├── _parsing.py          # Fonctions de nettoyage (to_num, no_dots, reduce_to)
│   ├── exceptions.py        # Exceptions personnalisées et ModelingPhase
│   ├── primitives.py        # ClaimOutcome, VehicleSpec, DriverProfile
│   ├── policy.py            # PolicyRecord (contrat d'assurance individuel)
│   └── dataset.py           # PolicyDataset (collection de polices et vues NumPy)
├── preprocessing/           # Transformateurs de variables explicatives
│   ├── __init__.py
│   └── transformers.py      # DriverAgeCapper, UpperBoundCapper, QuantileClipper, CategoryHarmonizer, MissingValueImputer
├── analytics/               # Analyse exploratoire et valeurs extrêmes
│   ├── __init__.py
│   ├── exposure.py          # Proportionnalité à l'exposition, analyses univariées et croisements annuels
│   ├── correlation.py       # Pearson, Spearman, V de Cramér, ACP et audit d'âge annuel
│   └── extremes.py          # Excès moyen, indice de Hill, ratio coût/valeur et seuil u*
├── modeling/                # Modélisation de la fréquence et de la sévérité
│   ├── __init__.py
│   ├── base.py              # ActuarialModel, FrequencyModel, SeverityModel, phases
│   ├── validation.py        # Validation croisée, prédictions hors pli et stabilité temporelle
│   ├── lift.py              # Courbes de concentration/Lorenz, ICC, ILC, ABC et Gini (ordonné)
│   ├── frequency/           # Dossier Étudiant 1 : Modèles de fréquence
│   │   ├── __init__.py
│   │   ├── _tree_features.py # Préparation commune et dépendance partielle pour les arbres
│   │   ├── baseline.py      # BaselineExposureFrequencyModel (fonctionnel)
│   │   ├── glm.py           # PoissonGLMFrequencyModel (fonctionnel)
│   │   ├── gam.py           # PoissonGAMFrequencyModel / GAMFrequencyModel (fonctionnel)
│   │   ├── random_forest.py # PoissonRandomForestFrequencyModel / RandomForestFrequencyModel (fonctionnel)
│   │   ├── gbm.py           # GBMFrequencyModel (fonctionnel)
│   │   ├── neural_network.py # PoissonNeuralNetworkFrequencyModel / NeuralNetFrequencyModel (fonctionnel)
│   │   └── cann.py          # CANNFrequencyModel (fonctionnel)
│   ├── severity/            # Dossier Étudiant 2 : Modèles de sévérité
│   │   ├── __init__.py
│   │   ├── baseline.py      # BaselineMeanSeverityModel (fonctionnel)
│   │   ├── glm.py           # GammaGLMSeverityModel (squelette à compléter)
│   │   ├── gam.py           # GAMSeverityModel (squelette à compléter)
│   │   ├── random_forest.py # RandomForestSeverityModel (squelette à compléter)
│   │   ├── gbm.py           # GBMSeverityModel (squelette à compléter)
│   │   └── neural_net.py    # NeuralNetSeverityModel (squelette à compléter)
│   └── families.py          # Façade ré-exportant les classes de modèles
└── pricing/                 # Assemblage du tarif technique
    ├── __init__.py
    └── tariff.py            # TechnicalTariffEngine
```

---

## 2. Structure des Données (`domain/`)

### 2.1 Nettoyage CSV (`_parsing.py`)

Certaines valeurs décimales de `Data/Database.csv` contiennent plusieurs points de séparation de milliers (par exemple `"10.020.533.881"` pour une exposition de `1.0020533881`). Le module `_parsing.py` répare ces valeurs à l'aide de trois fonctions :

- `to_num(val)` : convertit une chaîne en flottant ou renvoie `None` si la chaîne vaut `""`, `"NA"`, `"NaN"`, `"NULL"` ou comporte plusieurs points.
- `no_dots(val)` : supprime tous les points de la chaîne puis appelle `to_num`.
- `reduce_to(val, limit)` : récupère l'entier `y = no_dots(val)`, calcule la plus petite puissance de 10 permettant de ramener la valeur sous le plafond `limit` (`exp = max(math.ceil(math.log10(y / limit)), 0)`), et renvoie `y / (10 ** exp)`.

Règles appliquées lors de la lecture d'une ligne CSV :
- **`admi_risk_exposure`** : `parse_exposure` tente d'abord `to_num(raw)`, puis appelle `reduce_to(raw, limit=1.01)` si la chaîne contient plusieurs points (afin de respecter `EXPOSURE_UPPER_BOUND = 1.01`).
- **`geo_postcode_2digits`** : converti en entier via `to_num`, puis ramené sur 2 chiffres par division entière `val // 100` lorsque le code postal comporte 4 chiffres (`6000 -> 60`, compris dans `[10, 99]`).
- **Contrat d'évaluation (`purpose == "game"`)** : l'attribut `outcome` est systématiquement forcé à `None`.

### 2.2 Objets Métier (`primitives.py` et `policy.py`)

Toutes les structures de données sont des dataclasses immuables (`frozen=True`) qui valident leurs attributs dès l'initialisation via `_rep_ok()` :

- **`ClaimOutcome`** : regroupe la sinistralité observée sur la garantie étudiée :
  - `claim_number: int` (`>= 0`) : nombre de sinistres (`claim_nb_tpl_md`).
  - `claim_amount: float` (`>= 0.0`, nul lorsque `claim_number == 0`) : coût total des sinistres en euros (`claim_amt_cut_tpl_md`).
  - `average_severity` : renvoie le coût moyen par sinistre `claim_amount / claim_number` si `claim_number >= 1`, et `None` sinon.
  - `cap_and_floor(floor, cap)` : renvoie un nouveau `ClaimOutcome` dont le coût par sinistre est borné dans `[floor, cap]`.
- **`VehicleSpec`** et **`DriverProfile`** : contiennent les caractéristiques techniques et d'usage du véhicule (`veh_age`, `veh_power`, `veh_value`, `veh_weight`, `veh_seats`, `veh_fuel`, `veh_make`, `veh_type`, `veh_use`, `veh_years_claim_free`) ainsi que le profil des conducteurs (`driv_m_age`, `driv_y_age`, `driv_y_add_flg`).
- **`PolicyRecord`** : représente un contrat annuel complet identifié par `policy_id`, avec son échantillon (`purpose` égal à `"train"` ou `"game"`), son année de souscription (`admi_risk_year`), sa durée d'exposition (`admi_risk_exposure`), l'ancienneté du contrat (`cont_seniority`), le véhicule, le conducteur, la zone postale à 2 chiffres (`geo_postcode_2digits`) et le résultat de sinistralité (`outcome`).

### 2.3 Portefeuille de Polices (`PolicyDataset`)

La classe `PolicyDataset` stocke une collection ordonnée de `PolicyRecord` sans doublon d'identifiant `policy_id` :

- **Vues NumPy en lecture seule** : `column_array(col_name)` extrait n'importe quelle variable ou cible sous forme d'un tableau NumPy 1D mis en cache et verrouillé en lecture seule (`writeable = False`) afin d'empêcher toute modification accidentelle des données.
- **Découpage et filtrage** :
  - `split_by_purpose()` sépare le portefeuille en `(train_ds, game_ds)`.
  - `filter_positive_claims()` renvoie un nouveau `PolicyDataset` restreint aux polices ayant subi au moins un sinistre (`claim_number >= 1`).
  - `subset_by_indices(indices)` extrait un sous-échantillon selon une liste d'indices (utilisé notamment par la validation croisée).
- **Détection des colonnes dégénérées** : `degenerate_columns()` inspecte les variables explicatives et renvoie l'ensemble (`frozenset[str]`) des colonnes constantes, nulles ou intégralement manquantes sur le sous-échantillon courant (par exemple `veh_years_claim_free`, `driv_y_age` et `driv_y_add_flg` sur les premières tranches de l'année 2021).

---

## 3. Prétraitement et Exploration (`preprocessing/` et `analytics/`)

### 3.1 Prétraitement sans Fuite de Données (`preprocessing/transformers.py`)

Les transformateurs héritent de `FeatureTransformer`. Ils s'ajustent uniquement sur les données d'entraînement via `fit(train_ds)` et produisent un nouveau `PolicyDataset` via `transform_dataset(dataset)` :

- **`DriverAgeCapper(min_age=18, max_age=80)`** : ramène l'âge du conducteur principal (`driv_m_age`) et du jeune conducteur éventuel (`driv_y_age`) dans l'intervalle `[18, 80]`.
- **`UpperBoundCapper(bounds={"veh_age": 25})`** : plafonne des variables entières (`veh_age`, `cont_seniority`) à une borne supérieure tout en conservant l'indicateur d'origine (`flg_veh_age`).
- **`QuantileClipper(lower_q=0.005, upper_q=0.995)`** : écrête `veh_power`, `veh_value` et `veh_weight` entre les quantiles appris sur l'échantillon d'entraînement.
- **`CategoryHarmonizer(min_exposure=0.0, min_frequency=0.0, min_count=1)`** : enregistre l'ensemble des modalités suffisamment fréquentes observées à l'entraînement pour `veh_make`, `veh_fuel`, `veh_type` et `veh_use`. Lors de la transformation, toute modalité rare ou inconnue est remplacée par `"_OTHER_OR_UNSEEN_"`.
- **`MissingValueImputer()`** : calcule sur l'échantillon d'entraînement la médiane des années sans sinistre (`veh_years_claim_free`) et de l'âge du jeune conducteur (`driv_y_age` conditionnellement à `driv_y_add_flg == 1`), puis remplace les valeurs manquantes tout en conservant intact l'indicateur `flg_missing_ycf` calculé avant imputation.
- **Indicateurs de plafonnement et de valeurs manquantes** : les fonctions `extract_flg_driv_m_age`, `extract_flg_veh_age`, `extract_flg_missing_ycf` et `extract_capping_and_missingness_indicators` fournissent les variables indicatrices binaires `0.0 / 1.0` associées aux valeurs extrêmes (`driv_m_age` hors `[18, 80]`, `veh_age > 25`) ou manquantes. L'ensemble de ces transformateurs et extracteurs est ré-exporté dans `preprocessing/__init__.py`.

### 3.2 Analyse Exploratoire et Valeurs Extrêmes (`analytics/`)

Tous les objets et fonctions d'analyse ci-dessous sont exposés par `analytics/__init__.py` :

- **Sinistralité par groupe, proportionnalité à l'exposition et inflation (`analytics/exposure.py`)** :
  - `summarize_claims_by_group` et `one_way_claims_table` construisent un `GroupedClaimsTable` contenant l'exposition cumulée, le nombre de sinistres, la fréquence annualisée avec intervalle de confiance exact de Poisson (Garwood à 95 %), ainsi que la sévérité moyenne pondérée, sa médiane et son erreur-type (calculée avec $m - 1$ degrés de liberté sur les $m \ge 2$ polices sinistrées).
  - `audit_exposure_proportionality(dataset, band_edges)` teste l'hypothèse d'offset unitaire $\mathbb{E}[N_i] = \lambda e_i$ par tranche d'exposition et par régression de Poisson en $\log(e_i)$ (`ExposureProportionalityAudit`).
  - `claims_by_year_and_level(dataset, column)` croise l'exercice `admi_risk_year` avec une variable ou indicatrice (`flg_missing_ycf`, `driv_y_add_flg`), et `severity_inflation_index(dataset, base_year=2024)` calcule les facteurs d'indexation annuels des coûts moyens.
- **Corrélations, colinéarité et audit démographique (`analytics/correlation.py`)** :
  - `compute_correlation_matrix`, `compute_pearson_matrix` et `compute_spearman_matrix` calculent les matrices de corrélation linéaire (Pearson) et des rangs (Spearman), avec prise en charge de la pondération par l'exposition (`weights="exposure"`), dans `CorrelationMatrixResult`.
  - `compute_cramers_v_matrix(dataset, categorical_cols, n_bins=5)` calcule la matrice d'association du V de Cramér corrigé du biais dans `[0, 1]` entre variables catégorielles et variables numériques discrétisées (en excluant les `NaN` paire par paire).
  - `compute_pca_diagnostics(dataset, numerical_cols, n_components, weights="exposure")` effectue une Analyse en Composantes Principales normée (pondérée ou non par l'exposition) et renvoie les valeurs propres, parts de variance expliquée, coordonnées du cercle des corrélations (`loadings`), qualités de représentation (`cos2`) et indices de conditionnement.
  - `audit_driver_age_by_year(dataset, min_age=18, max_age=80)` détaille par année d'exercice (`admi_risk_year`) la distribution de `driv_m_age` et `driv_y_age`, les trois états de `driv_y_add_flg` et les taux d'écrêtement.
- **Queues de sévérité, surdispersion et seuil d'écrêtement (`analytics/extremes.py`)** :
  - `cameron_trivedi_test(dataset, mu_hat, form="linear")` exécute le test de surdispersion par régression auxiliaire de Cameron et Trivedi sous forme linéaire (NB1) ou quadratique (NB2) et renvoie un `CameronTrivediTestResult` (`alpha_hat`, `std_error`, `t_statistic`, `p_value_one_sided`, `p_value_two_sided`, `pearson_phi`, `var_mean_ratio`, `is_overdispersed`).
  - `compute_mean_excess(dataset, thresholds, min_exceedances=30, inflation_index=...)` et `compute_hill_estimator(dataset, min_k=30, max_k=400, inflation_index=...)` calculent l'excès moyen empirique (avec IC à 95 % masqué lorsque $\hat{\xi} \ge 0.5$) et l'indice de queue de Hill sur les sinistres positifs.
  - `audit_claim_to_value_ratio(dataset, ratio_threshold=1.0)` audite le ratio `average_severity / veh_value` et identifie les sinistrés dépassant la valeur assurée du véhicule.
  - `select_extreme_claim_threshold(dataset, candidate_thresholds, min_exceedances=30, inflation_index=...)` renvoie dans `ExtremeThresholdDiagnostics` le seuil d'écrêtement recommandé `u*` présentant la meilleure stabilité de queue.

---

## 4. Organisation de la Modélisation en Binôme (`modeling/frequency/` et `modeling/severity/`)

### 4.1 Classes Mères `FrequencyModel` et `SeverityModel` (`modeling/base.py`)

Tous les modèles héritent de la classe abstraite immuable `ActuarialModel`, qui vérifie les données d'entrée, retire automatiquement les colonnes dégénérées (`dataset.degenerate_columns()`) avant d'appeler `_fit_impl`, et contrôle que les prédictions retournées par `_predict_impl` sont finies et strictement positives :

- **`FrequencyModel`** (classe mère de tous les modèles de l'Étudiant 1) :
  - `_prepare_training_subset(dataset)` conserve **toutes les polices** d'entraînement (avec ou sans sinistre).
  - Fournit `_exposure(dataset)`, `_log_exposure_offset(dataset)` et `_total_log_offset(dataset)` pour intégrer `offset = log(exposition)` dans l'estimation et la prédiction du nombre attendu de sinistres `frequence_annuelle * exposition`.
- **`SeverityModel`** (classe mère de tous les modèles de l'Étudiant 2) :
  - `_prepare_training_subset(dataset)` filtre automatiquement le jeu d'entraînement via `dataset.filter_positive_claims()` afin de ne conserver que les polices vérifiant `claim_number >= 1`.
  - Fournit `_observed_average_severity(dataset)` (`claim_amount / claim_number`) et `_severity_weights(dataset)` pour pondérer chaque police sinistrée par son nombre de sinistres `claim_number`.
  - Propose l'option `model_value_ratio=True` permettant de modéliser le ratio `severite / veh_value` puis de remultiplier par `veh_value` en prédiction.

### 4.2 Les 3 Phases de Variables (`ModelingPhase`)

L'énumération `ModelingPhase` organise la construction progressive du tarif en trois blocs de variables cumulables via `cumulative_phase_features(phase)` :

1. **`ModelingPhase.PHASE_1_DRIVER_VEHICLE`** : caractéristiques a priori du conducteur et du véhicule (`driv_m_age`, `driv_y_age`, `driv_y_add_flg`, `veh_age`, `veh_power`, `veh_value`, `veh_weight`, `veh_seats`, `veh_fuel`, `veh_make`, `veh_type`, `veh_use`).
2. **`ModelingPhase.PHASE_2_CONTRACT_HISTORY`** : ajout de l'historique contractuel (`cont_seniority`, `veh_years_claim_free`).
3. **`ModelingPhase.PHASE_3_GEOGRAPHIC`** : ajout de la zone géographique (`geo_postcode_2digits`).

Les modèles peuvent également recevoir un `base_model` entraîné lors d'une phase précédente afin d'utiliser ses prédictions en offset logarithmique séquentiel, ainsi que les variables de contrôle `admi_risk_year`, `flg_driv_m_age`, `flg_veh_age` et `flg_missing_ycf`.

### 4.3 Répartition des Fichiers entre les Deux Étudiants

Les sous-packages `modeling/frequency/` et `modeling/severity/` sont totalement indépendants pour éviter tout conflit Git. L'ensemble des modèles de fréquence ainsi que le modèle de référence de sévérité sont implémentés et fonctionnels :

| Famille de modèle | Étudiant 1 : `modeling/frequency/` | Étudiant 2 : `modeling/severity/` | État actuel |
| :--- | :--- | :--- | :--- |
| **Modèle de référence** | `baseline.py` (`BaselineExposureFrequencyModel`) | `baseline.py` (`BaselineMeanSeverityModel`) | Fonctionnel (Fréquence & Sévérité) |
| **GLM** | `glm.py` (`PoissonGLMFrequencyModel`) | `glm.py` (`GammaGLMSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **GAM** | `gam.py` (`PoissonGAMFrequencyModel` / `GAMFrequencyModel`) | `gam.py` (`GAMSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **Forêt aléatoire** | `random_forest.py` (`PoissonRandomForestFrequencyModel` / `RandomForestFrequencyModel`) | `random_forest.py` (`RandomForestSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **Gradient Boosting** | `gbm.py` (`GBMFrequencyModel`) | `gbm.py` (`GBMSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **Réseau de neurones** | `neural_network.py` (`PoissonNeuralNetworkFrequencyModel` / `NeuralNetFrequencyModel`) | `neural_net.py` (`NeuralNetSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **CANN (combiné)** | `cann.py` (`CANNFrequencyModel`) | - | Fonctionnel (Fréquence) |

Le fichier `modeling/families.py` est une façade de ré-export regroupant l'ensemble de ces classes de modèles (`BaselineExposureFrequencyModel`, `BaselineMeanSeverityModel`, `PoissonGLMFrequencyModel`, `GammaGLMSeverityModel`, `PoissonGAMFrequencyModel`, `GAMFrequencyModel`, `GAMSeverityModel`, `PoissonRandomForestFrequencyModel`, `RandomForestFrequencyModel`, `RandomForestSeverityModel`, `GBMFrequencyModel`, `GBMSeverityModel`, `PoissonNeuralNetworkFrequencyModel`, `NeuralNetFrequencyModel`, `NeuralNetSeverityModel`, `CANNFrequencyModel`).

### 4.4 Modèle GLM de Fréquence (`PoissonGLMFrequencyModel`)

La classe `PoissonGLMFrequencyModel` (`src/actuarial_pricing/modeling/frequency/glm.py`) implémente un modèle linéaire généralisé de Poisson / Quasi-Poisson à lien logarithmique et offset d'exposition `offset = log(exposition)` :

- **Modélisation progressive par phases (Phases 1 à 3)** : sélection automatique ou explicite des variables explicatives de `ModelingPhase`, avec prise en charge optionnelle de l'année de risque `admi_risk_year` (dont l'année prospective la plus récente, 2024, sert de référence).
- **Modalité de référence à exposition maximale** : pour chaque facteur catégoriel, la modalité cumulant la plus forte exposition `admi_risk_exposure` sur l'échantillon d'entraînement est choisie comme niveau de base (`relativity = 1.0`).
- **Effets de structure et non-linéarités** :
  - ajout automatique de l'indicateur `flg_missing_ycf` lorsque `veh_years_claim_free` fait partie des variables explicatives ;
  - centrage de `driv_y_age` sur sa valeur d'imputation chez les polices sans second conducteur (`driv_y_add_flg == 0`) afin d'isoler l'effet propre de l'âge du second conducteur ;
  - terme quadratique d'âge centré `((driv_m_age - mean_age) / 10)^2` (`include_quadratic_age=True`) ;
  - termes d'interaction prédéfinis (`include_interactions=True`) ou personnalisés (`interaction_terms`).
- **Regroupement de modalités (`kept_category_levels`)** : permet de ne conserver comme indicatrices distinctes que les modalités explicitement listées pour une variable catégorielle et de fusionner toutes les autres modalités non significatives dans la modalité de référence.
- **Inférence, tests et diagnostics** :
  - estimation par IRLS (ou L-BFGS-B en cas de pénalisation L2) avec erreurs-types de Poisson et de Quasi-Poisson pondérées par `phi_pearson` ;
  - `relativity_table(use_quasipoisson=True)` : exporte un `DataFrame` complet des coefficients, erreurs-types, statistiques z/t, p-valeurs et relativités multiplicatives `exp(beta)` avec leurs intervalles de confiance à 95 % ;
  - `compare_nested(larger_model)` : réalise les tests de déviance emboîtés du rapport de vraisemblance (Chi2 de Poisson) et de Fisher (Quasi-Poisson) ainsi que les écarts d'AIC et de BIC ;
  - `diagnostics_summary()` : fournit la déviance, l'AIC/BIC, le pseudo-R2 de McFadden, le facteur d'équilibre global, la dispersion de Pearson et les tests de surdispersion de Cameron-Trivedi (formes linéaire NB1 et quadratique NB2).

---

## 5. Moteur de Tarification (`pricing/tariff.py`)

La classe immuable `TechnicalTariffEngine` combine un modèle de fréquence entraîné (`freq_model: FrequencyModel`) et un modèle de sévérité entraîné (`sev_model: SeverityModel`) pour produire les prédictions tarifaires sur n'importe quel `PolicyDataset` non vide :

- **Mode standard (sans couche de grands sinistres)** :
  - `predict_frequency(dataset)` renvoie le nombre attendu de sinistres `frequence = freq_model.predict(dataset)`.
  - `predict_severity(dataset)` renvoie le coût moyen attendu `severite = sev_model.predict(dataset)`.
  - `predict_technical_premium(dataset)` calcule `prime_technique = calibration_factor * frequence * severite` (où `prime_pure = frequence * severite` lorsque `calibration_factor == 1.0`).
- **Mode avec couche de grands sinistres (`propensity_model` et `excess_sev_model` fournis)** :
  - Lorsque les sinistres ont été écrêtés à un seuil lors de l'entraînement de `sev_model`, on peut fournir conjointement un modèle de propension à dépasser le seuil (`propensity_model`) et un modèle de sévérité d'excès (`excess_sev_model`).
  - `predict_severity(dataset)` renvoie alors `severite_totale = severite_base + propension * severite_exces`.
  - `predict_technical_premium(dataset)` calcule `prime_technique = calibration_factor * frequence * (severite_base + propension * severite_exces)`.
- **Recalibration** :
  - `with_recalibrated_factor(new_factor)` renvoie une nouvelle instance de `TechnicalTariffEngine` avec un facteur multiplicatif d'équilibre global mis à jour (`new_factor > 0.0`).

---

## 6. Validation Hors Échantillon et Stabilité Temporelle (`modeling/validation.py`)

Le module `validation.py` formalise l'évaluation des modèles de fréquence et de sévérité :

- **Déviances théoriques** :
  - `_poisson_deviance` : déviance unitaire moyenne de Poisson sur le nombre de sinistres.
  - `_gamma_deviance` : déviance unitaire moyenne Gamma pondérée par le nombre de sinistres sur le coût moyen.
- **Validation croisée étanche et prédictions hors pli (`cross_validate_model`, `cross_validate_frequency_with_oof`)** :
  - Prend en charge deux stratégies : K-fold stratifié par sinistre et année (`"stratified_kfold"`) ou découpage temporel séquentiel (`"forward_temporal"`).
  - Ajuste les transformateurs (`FeatureTransformer`) **uniquement sur le pli d'entraînement** de chaque itération, garantissant l'absence totale de fuite d'information.
  - Renvoie un `CrossValidationReport` (`fold_scores`, `mean_score`, `std_score`, `strategy`) ainsi que, pour `cross_validate_frequency_with_oof`, le vecteur des prédictions hors pli et l'identifiant du pli alignés sur le portefeuille.
- **Mesures de lift (`modeling/lift.py`)** :
  - Calcule les courbes de concentration et de Lorenz pondérées par l'exposition (`lift_curves`, `lift_summary`), leurs intégrales (`ICC`, `ILC`, `ABC`), l'indice de Gini, la courbe de Lorenz ordonnée et le Gini ordonné (`ordered_lorenz`, `ordered_gini`) ainsi que les intervalles de confiance par bootstrap apparié (`bootstrap_lift`).
- **Stabilité temporelle (`evaluate_temporal_stability`)** :
  - Ajuste le modèle sur une ou plusieurs années d'exercice de référence et mesure la dérive des prédictions et de la déviance sur chaque année `admi_risk_year`.

---

## 7. Scripts et Couverture des Tests (`scripts/` et `tests/`)

- **Scripts opérationnels (`scripts/`)** :
  - `scripts/eda/` : pipeline modulaire d'analyse exploratoire et d'audit des cibles :
    - `generate_eda_figures.py` : point d'entrée CLI orchestrant les audits, l'export des tableaux CSV et la génération des figures (`fig1` à `fig9`, dont `fig8b`).
    - `_eda_style.py` : palette graphique, configuration Matplotlib, formatage des étiquettes et sauvegarde sécurisée des figures et tableaux CSV.
    - `_eda_audits.py` : chargement via `PolicyDataset`, préparation analytique (`prepare_eda_data`) et audits tabulaires (`audit_capping`, `audit_vehicle_outliers`, `audit_year_confounding`, `audit_exposure`, `audit_one_way`, `compute_geo_redundancy`).
    - `_eda_plots_portfolio.py` : figures de qualité des données, distributions catégorielles/temporelles, profil d'âge actuariel et corrélations/ACP (`fig1` à `fig4`).
    - `_eda_plots_claims.py` : figures de sévérité et valeurs extrêmes, analyse spatiale, proportionnalité à l'exposition, analyses univariées fréquence/sévérité et redondance géographique (`fig5` à `fig9`, `fig8b`).
    - `inspect_target_claims.py` : audit statistique et graphique des 4 variables cibles (`claim_nb_tpl_md`, `claim_nb_tpl_bi`, `claim_amt_cut_tpl_md`, `claim_amt_cut_tpl_bi`).
  - `scripts/severity/` (`run_severity_threshold.py`) : ajustement de la loi de Pareto généralisée (GPD) par seuil, diagnostics de valeurs extrêmes et futurs scripts de sévérité.
  - `scripts/frequency/` :
    - `run_all_frequency.py` : exécute séquentiellement l'ensemble des scripts de fréquence dans l'ordre des dépendances.
    - `run_frequency_glm_phases.py` et `run_frequency_glm_diagnostics.py` : sélection par phases, tests emboîtés, VIF et diagnostics du GLM de fréquence.
    - `Run_frequency_gam.py`, `run_frequency_cann.py` et `run_frequency_gam2_checks.py` : ajustement du GAM de fréquence, modèle combiné GAM + réseau (CANN) et sélection pas à pas de `GAM_2`.
    - `run_frequency_rf.py`, `run_frequency_gbm.py`, `run_frequency_nn.py` et `run_frequency_ycf_check.py` : calibration et validation croisée de la forêt aléatoire, du GBM et du réseau de neurones (avec et sans années sans sinistre).
    - `run_frequency_lift.py`, `run_frequency_interpretation.py` et `run_frequency_temporal.py` : comparaison hors pli (déviance et lift à 7 modèles), dépendances partielles, importance par permutation, rapport observé/attendu et validation temporelle (`2021-2023 -> 2024`).
    - `run_game_audit.py` : prédiction de la fréquence sur le portefeuille `game` et contrôles de cohérence.
  - `scripts/verify_architecture.py` : vérifie le pipeline complet sur un échantillon représentatif de 1 000 polices.
- **Suite de tests automatisés (`tests/`)** :
  - Exécutée via `pytest` : `test_domain.py`, `test_preprocessing_analytics.py`, `test_modeling.py`, `Test_gam_frequency.py`, `Test_random_forest.py`, `test_pricing.py` et `test_architecture_contracts.py`.

