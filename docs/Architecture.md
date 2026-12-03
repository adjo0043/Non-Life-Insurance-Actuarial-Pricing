# Architecture du Projet de Tarification Non-Vie

Ce document décrit l'architecture du package `actuarial_pricing` et l'organisation du pipeline de tarification automobile, depuis la lecture et le nettoyage de `Data/sample_auto_ulb.csv` jusqu'à la prédiction de la prime pure finale sur les périls dommages matériels (**MD**) et dommages corporels (**BI**).

---

## 1. Vue d'Ensemble du Pipeline

Le pipeline de tarification suit cinq étapes successives :

1. **Chargement et nettoyage du CSV (`domain/_parsing.py`, `domain/policy.py`, `domain/dataset.py`)** :
   - Lecture des 170 318 polices de `Data/sample_auto_ulb.csv` (127 745 contrats d'entraînement `train` observés entre 2021 et 2024 et 42 573 contrats d'évaluation `game`), avec détection automatique du séparateur (`;` ou `,`).
   - Réparation automatique des nombres décimaux altérés par des points de séparation de milliers grâce aux fonctions `to_num`, `no_dots` et `reduce_to` (notamment `admi_risk_exposure` avec `limit=1.01`, correspondant à `EXPOSURE_UPPER_BOUND`), ainsi que réparation des montants de sinistres corrompus exportés avec 12 décimales fixes via `parse_amount`.
   - Normalisation du code postal `geo_postcode_2digits` sur 2 chiffres (`6000 -> 60`).
   - Lecture des deux périls RC : dommages matériels (`outcome` : `claim_nb_tpl_md`, `claim_amt_cut_tpl_md`) et dommages corporels (`outcome_bi` : `claim_nb_tpl_bi`, `claim_amt_cut_tpl_bi`), avec forçage systématique à `None` pour les deux périls lorsque `purpose == "game"`.
2. **Séparation, vues par péril et inspection du portefeuille (`PolicyDataset`)** :
   - Découpage en deux sous-ensembles `train_ds` et `game_ds` via `split_by_purpose()`.
   - Bascule vers le péril actif via `for_peril("md" | "bi")`, projections contrôlées `with_exposure()` et `with_risk_year()`.
   - Identification automatique des variables explicatives constantes, nulles ou entièrement manquantes via `degenerate_columns()`.
3. **Prétraitement et analyse exploratoire (`preprocessing/` et `analytics/`)** :
   - Plafonnement de l'âge des conducteurs dans `[18, 80]` (`DriverAgeCapper`), plafonnement entier supérieur (`UpperBoundCapper`), écrêtement par quantiles des variables véhicule (`QuantileClipper`), regroupement des modalités catégorielles rares ou inconnues (`CategoryHarmonizer`) et imputation médiane des valeurs manquantes (`MissingValueImputer`) tout en conservant les indicateurs `flg_driv_m_age`, `flg_driv_y_age`, `flg_veh_age` et `flg_missing_ycf` (tous ré-exportés par `preprocessing/__init__.py`).
   - Étude de la proportionnalité à l'exposition (`audit_exposure_proportionality`), tables de sinistralité univariées et croisements annuels (`one_way_claims_table`, `claims_by_year_and_level`, `summarize_claims_by_group`, `severity_inflation_index`), dépendances entre variables (corrélations de Pearson et Spearman, V de Cramér, ACP pondérée par l'exposition), audit annuel de l'âge des conducteurs (`audit_driver_age_by_year`) et analyse des queues de sévérité (`compute_mean_excess`, `compute_hill_estimator`, `audit_claim_to_value_ratio`, `cameron_trivedi_test`) — ré-exportés par `analytics/__init__.py`.
4. **Modélisation séparée en binôme (`modeling/frequency/` et `modeling/severity/`)** :
   - **Étudiant 1 (Fréquence MD et BI)** : modélise le nombre de sinistres sur l'ensemble des contrats d'entraînement en intégrant la durée d'exposition via `offset = log(exposition)` (ou en régresseur libre pour le GLM avec `exposure_treatment="free"`) : Baseline, GLM, GAM, Forêt aléatoire, GBM et Réseau de neurones.
   - **Étudiant 2 (Sévérité)** : modélise le coût moyen par sinistre sur le sous-ensemble des contrats sinistrés (`claim_number >= 1`) en pondérant chaque observation par `claim_number` (Baseline fonctionnel ; cinq familles à compléter).
   - Évaluation hors échantillon par validation croisée (`prepare_cv_folds`, `cross_validate_model`, `cross_validate_frequency_with_oof`, `oof_deviance_by_year`, `oof_exposure_table`, `paired_fold_comparison`) avec mise en cache disque des scores et prédictions hors pli dans `.cache_oof/` (`modeling/oof_cache.py`).
5. **Calcul de la prime pure et de la prime technique (`pricing/tariff.py`)** :
   - Assemblage des prédictions de fréquence et de sévérité dans `TechnicalTariffEngine` selon la formule `prime_pure = frequence * severite` (avec prise en charge optionnelle d'une couche de grands sinistres et d'un facteur de calibration global).

```text
src/actuarial_pricing/
├── __init__.py
├── domain/                       # Structures de données et nettoyage CSV
│   ├── __init__.py
│   ├── _parsing.py               # Fonctions de nettoyage (to_num, no_dots, reduce_to, parse_amount)
│   ├── exceptions.py             # Exceptions personnalisées et ModelingPhase
│   ├── primitives.py             # ClaimOutcome, VehicleSpec, DriverProfile
│   ├── policy.py                 # PolicyRecord (contrat individuel, outcome MD + outcome_bi)
│   └── dataset.py                # PolicyDataset (vues NumPy, for_peril, with_exposure, with_risk_year)
├── preprocessing/                # Transformateurs de variables explicatives
│   ├── __init__.py
│   └── transformers.py           # DriverAgeCapper, UpperBoundCapper, QuantileClipper, CategoryHarmonizer, MissingValueImputer, extract_flg_*
├── analytics/                    # Analyse exploratoire et valeurs extrêmes
│   ├── __init__.py
│   ├── exposure.py               # Proportionnalité à l'exposition, analyses univariées et croisements annuels
│   ├── correlation.py            # Pearson, Spearman, V de Cramér, ACP et audit d'âge annuel
│   └── extremes.py               # Excès moyen, indice de Hill, test de Cameron-Trivedi et ratio coût/valeur
├── modeling/                     # Modélisation de la fréquence et de la sévérité
│   ├── __init__.py
│   ├── base.py                   # ActuarialModel, FrequencyModel, SeverityModel et phases
│   ├── validation.py             # Validation croisée étanche, OOF, comparaison appariée et équilibre par durée d'exposition
│   ├── oof_cache.py              # Cache disque SHA-256 des scores CV et prédictions OOF (.cache_oof/)
│   ├── frequency/                # Dossier Étudiant 1 : Modèles de fréquence
│   │   ├── __init__.py
│   │   ├── _glm_design.py        # Matrice de design GLM, groupes de modalités et tranches numériques
│   │   ├── _glm_fitting.py       # Estimation IRLS/L-BFGS-B, AICc, tests emboîtés et résidus
│   │   ├── _tree_features.py     # Volume, sentinelle d'absence structurelle et dépendance partielle des modèles d'arbres
│   │   ├── baseline.py           # BaselineExposureFrequencyModel (fonctionnel)
│   │   ├── glm.py                # PoissonGLMFrequencyModel (fonctionnel)
│   │   ├── gam.py                # PoissonGAMFrequencyModel / GAMFrequencyModel (fonctionnel)
│   │   ├── boosted_glm.py        # BoostedGLMFrequencyModel : GLM en offset + GBM (fonctionnel)
│   │   ├── random_forest.py      # PoissonRandomForestFrequencyModel / RandomForestFrequencyModel (fonctionnel)
│   │   ├── gbm.py                # GBMFrequencyModel (fonctionnel)
│   │   └── neural_network.py     # PoissonNeuralNetworkFrequencyModel / NeuralNetworkFrequencyModel / NeuralNetFrequencyModel (fonctionnel)
│   ├── severity/                 # Dossier Étudiant 2 : Modèles de sévérité
│   │   ├── __init__.py
│   │   ├── baseline.py           # BaselineMeanSeverityModel (fonctionnel)
│   │   ├── glm.py                # GammaGLMSeverityModel (squelette à compléter)
│   │   ├── gam.py                # GAMSeverityModel (squelette à compléter)
│   │   ├── random_forest.py      # RandomForestSeverityModel (squelette à compléter)
│   │   ├── gbm.py                # GBMSeverityModel (squelette à compléter)
│   │   └── neural_net.py         # NeuralNetSeverityModel (squelette à compléter)
│   └── families.py               # Façade ré-exportant les 12 familles de modèles
└── pricing/                      # Assemblage du tarif technique
    ├── __init__.py
    └── tariff.py                 # TechnicalTariffEngine
```

---

## 2. Structure des Données (`domain/`)

### 2.1 Nettoyage CSV (`_parsing.py` et lecture dans `dataset.py`)

Certaines valeurs décimales issues de l'export du jeu de données `Data/sample_auto_ulb.csv` contiennent plusieurs points de séparation de milliers (par exemple `"10.020.533.881"` pour une exposition de `1.0020533881`, ou `"6.803.009.999.999.990"` pour un montant de sinistre de `6803.01` €). `PolicyDataset.from_csv_file()` détecte automatiquement le séparateur de colonnes (`;` par défaut, bascule sur `,` si `;` est absent de l'en-tête et `,` présent) et `_parsing.py` répare les valeurs brutes via :

- `to_num(val)` : convertit une chaîne en flottant ou renvoie `None` si la chaîne appartient à `NA_TOKENS` (`""`, `"NA"`, `"NaN"`, `"NULL"`, `"N/A"`, `"nan"`, `"null"`) ou comporte plusieurs points.
- `no_dots(val)` : supprime tous les points de la chaîne puis appelle `to_num`.
- `reduce_to(val, limit)` : récupère `y = no_dots(val)`, calcule la plus petite puissance de 10 permettant de ramener la valeur sous le plafond `limit` (`exp = max(math.ceil(math.log10(y / limit)), 0)`), et renvoie `y / (10 ** exp)`.
- `parse_amount(raw, field, repair_export=True)` : lit un montant de sinistre en euros ; lorsque la chaîne comporte plusieurs points et correspond à l'export à `AMOUNT_EXPORT_DECIMALS = 12` décimales fixes, divise l'entier sans points par $10^{12}$ puis arrondit au centime (`round(int(digits) / 10**12, 2)`).
- `parse_exposure(raw, field)` : tente d'abord `to_num(raw)`, puis applique `reduce_to(raw, limit=1.01)` afin de respecter `EXPOSURE_UPPER_BOUND = 1.01`.
- `parse_postcode_2digits(raw, field)` : lit l'entier et ramène tout code à 4 chiffres sur 2 chiffres (`val // 100` si `val >= 1000`, borné dans `POSTCODE_2DIGITS_RANGE = (10, 99)`).
- **Contrat d'évaluation (`purpose == "game"`)** : les attributs `outcome` et `outcome_bi` sont systématiquement forcés à `None` par `PolicyRecord._parse_outcome` et validés dans `_rep_violations()`.

### 2.2 Objets Métier (`primitives.py` et `policy.py`)

Toutes les structures de données sont des dataclasses immuables (`frozen=True`) qui valident leurs invariants dès l'initialisation via `_rep_ok()` :

- **`ClaimOutcome`** : représente la sinistralité observée pour un péril donné :
  - `claim_number: int` (`>= 0`) : nombre de sinistres sur la garantie active.
  - `claim_amount: float` (`>= 0.0`, nul lorsque `claim_number == 0`) : coût total des sinistres en euros.
  - `has_claim` : propriété booléenne valant `True` si `claim_number >= 1`.
  - `average_severity` : renvoie `claim_amount / claim_number` si `claim_number >= 1`, et `None` sinon.
  - `cap_and_floor(floor, cap)` : renvoie un nouveau `ClaimOutcome` dont le coût unitaire par sinistre est borné dans `[floor, cap]`.
- **`VehicleSpec`** et **`DriverProfile`** : regroupent les caractéristiques du véhicule (`veh_age`, `veh_power`, `veh_value`, `veh_weight`, `veh_seats`, `veh_fuel`, `veh_make`, `veh_type`, `veh_use`, `veh_years_claim_free`) et le profil des conducteurs (`driv_m_age`, `driv_y_age`, `driv_y_add_flg`), avec les constantes tarifaires `DRIVER_AGE_CAPPING_BOUNDS = (18, 80)` et `VEHICLE_AGE_CAP = 25`.
- **`PolicyRecord`** : contrat annuel identifié par `policy_id`, incluant `purpose`, `admi_risk_year`, `admi_risk_exposure`, `cont_seniority`, `vehicle`, `driver`, `geo_postcode_2digits`, ainsi que les deux blocs de sinistralité `outcome` (RC matérielle **MD** : `claim_nb_tpl_md`, `claim_amt_cut_tpl_md`) et `outcome_bi` (RC corporelle **BI** : `claim_nb_tpl_bi`, `claim_amt_cut_tpl_bi`). L'ensemble des 23 colonnes requises est défini dans `REQUIRED_COLUMNS`.

### 2.3 Portefeuille de Polices (`PolicyDataset`)

La classe `PolicyDataset` stocke une collection ordonnée de `PolicyRecord` sans doublon d'identifiant `policy_id` :

- **Vues NumPy en lecture seule et alias** : `column_array(col_name)` extrait n'importe quelle variable ou cible sous forme d'un tableau NumPy 1D mis en cache et verrouillé en lecture seule (`writeable = False`). Outre les noms canoniques, les alias `policy_id` (`id`), `claim_nb_tpl_md` (`claim_number_md`), `claim_amt_cut_tpl_md` (`claim_amount_md`), `claim_nb_tpl_bi` (`claim_number_bi`) et `claim_amt_cut_tpl_bi` (`claim_amount_bi`) sont pris en charge.
- **Vues multi-péril (`for_peril`)** : `for_peril("md" | "bi")` renvoie une vue légère partageant les `PolicyRecord` du portefeuille dont les colonnes actives `claim_number` et `claim_amount` basculent sur le péril demandé (MD par défaut), tandis que les colonnes explicites `*_md` et `*_bi` restent accessibles à tout moment. Tous les filtres, analyses et modèles lisent `claim_number` et `claim_amount` sur le péril actif.
- **Découpage, filtrage et projections tarifaires** :
  - `split_by_purpose()` sépare le portefeuille en `(train_ds, game_ds)`.
  - `positive_claim_indices()` et `filter_positive_claims()` isolent les polices sinistrées (`claim_number >= 1`) sur le péril actif.
  - `subset_by_indices(indices)` et `copy()` extraient ou dupliquent le portefeuille en propageant les colonnes en cache (y compris la vue de péril et les indicateurs `flg_*`).
  - `with_exposure(value=1.0)` et `with_risk_year(year)` renvoient une copie du portefeuille avec une exposition ou un exercice communs tout en conservant les indicateurs `flg_*` mis en cache.
  - `__getstate__()` / `__setstate__()` sérialisent les enregistrements ainsi que les colonnes substituées (`for_peril`) et indicateurs `flg_*` non reconstructibles après transformation.
- **Détection des colonnes dégénérées** : `degenerate_columns()` inspecte les 15 variables explicatives et renvoie l'ensemble (`frozenset[str]`) des colonnes constantes, nulles ou intégralement manquantes sur le sous-échantillon courant.

---

## 3. Prétraitement et Exploration (`preprocessing/` et `analytics/`)

### 3.1 Prétraitement sans Fuite de Données (`preprocessing/transformers.py`)

Les transformateurs héritent de `FeatureTransformer`. Ils s'ajustent uniquement sur les données d'entraînement via `fit(train_ds)` et produisent un nouveau `PolicyDataset` via `transform_dataset(dataset)` en préservant la vue de péril actif (`for_peril`) et en propageant les indicateurs d'origine `flg_*` mis en cache avant transformation :

- **`DriverAgeCapper(min_age=18, max_age=80)`** : ramène l'âge du conducteur principal (`driv_m_age`) et du jeune conducteur éventuel (`driv_y_age`) dans l'intervalle `[18, 80]`.
- **`UpperBoundCapper(bounds={"veh_age": 25})`** : plafonne des variables entières (`veh_age`, `cont_seniority`) à une borne supérieure tout en conservant l'indicateur d'origine (`flg_veh_age`).
- **`QuantileClipper(lower_q=0.005, upper_q=0.995)`** : écrête `veh_power`, `veh_value` et `veh_weight` entre les quantiles appris sur l'échantillon d'entraînement.
- **`CategoryHarmonizer(min_exposure=0.0, min_frequency=0.0, min_count=1)`** : enregistre l'ensemble des modalités suffisamment fréquentes observées à l'entraînement pour `veh_make`, `veh_fuel`, `veh_type` et `veh_use`. Lors de la transformation, toute modalité rare ou inconnue est remplacée par `UNSEEN_CATEGORY_TOKEN` (`"_OTHER_OR_UNSEEN_"`).
- **`MissingValueImputer()`** : calcule sur l'échantillon d'entraînement la médiane des années sans sinistre (`veh_years_claim_free`) et de l'âge du jeune conducteur (`driv_y_age` conditionnellement à `driv_y_add_flg == 1`), puis remplace les valeurs manquantes tout en conservant intact l'indicateur `flg_missing_ycf` calculé avant imputation.
- **Indicateurs de plafonnement et de valeurs manquantes** : les fonctions `extract_flg_driv_m_age`, `extract_flg_driv_y_age`, `extract_flg_veh_age`, `extract_flg_missing_ycf` et `extract_capping_and_missingness_indicators` fournissent les indicateurs binaires `0.0 / 1.0` associés aux valeurs extrêmes (`driv_m_age` ou `driv_y_age` hors `[18, 80]`, `veh_age > 25`) ou manquantes (`veh_years_claim_free is None`). L'ensemble est ré-exporté dans `preprocessing/__init__.py`.

### 3.2 Analyse Exploratoire et Valeurs Extrêmes (`analytics/`)

Tous les objets et fonctions d'analyse ci-dessous sont exposés par `analytics/__init__.py` et exploitent directement les colonnes `claim_number` et `claim_amount` du péril actif (MD ou vue `for_peril("bi")`) :

- **Sinistralité par groupe, proportionnalité à l'exposition et inflation (`analytics/exposure.py`)** :
  - `summarize_claims_by_group` et `one_way_claims_table` construisent un `GroupedClaimsTable` contenant l'exposition cumulée, le nombre de sinistres, la fréquence annualisée avec intervalle de confiance exact de Poisson (Garwood à 95 %), ainsi que la sévérité moyenne pondérée, sa médiane et son erreur-type (calculée avec $m - 1$ degrés de liberté sur les $m \ge 2$ polices sinistrées).
  - `audit_exposure_proportionality(dataset, band_edges)` teste l'hypothèse d'offset unitaire $\mathbb{E}[N_i] = \lambda e_i$ par tranche d'exposition et par régression de Poisson en $\log(e_i)$ (`ExposureProportionalityAudit`).
  - `claims_by_year_and_level(dataset, column)` croise l'exercice `admi_risk_year` avec une variable ou indicatrice (`flg_missing_ycf`, `driv_y_add_flg`), et `severity_inflation_index(dataset, base_year=2024)` calcule les facteurs d'indexation annuels des coûts moyens.
- **Corrélations, colinéarité et audit démographique (`analytics/correlation.py`)** :
  - `compute_correlation_matrix`, `compute_pearson_matrix` et `compute_spearman_matrix` calculent les matrices de corrélation linéaire (Pearson) et des rangs (Spearman), avec prise en charge de la pondération par l'exposition (`weights="exposure"`), dans `CorrelationMatrixResult`.
  - `compute_cramers_v_matrix(dataset, categorical_cols, n_bins=5)` calcule la matrice d'association du V de Cramér corrigé du biais dans `[0, 1]` entre variables catégorielles et variables numériques discrétisées (en excluant les `NaN` paire par paire).
  - `compute_pca_diagnostics(dataset, numerical_cols, n_components, weights="exposure")` effectue une ACP normée (pondérée ou non par l'exposition) et renvoie les valeurs propres, parts de variance expliquée, coordonnées du cercle des corrélations (`loadings`), qualités de représentation (`cos2`) et indices de conditionnement.
  - `audit_driver_age_by_year(dataset, min_age=18, max_age=80)` détaille par exercice (`admi_risk_year`) la distribution de `driv_m_age` et `driv_y_age`, les trois états de `driv_y_add_flg` et les taux d'écrêtement.
- **Queues de sévérité, surdispersion et ratio coût/valeur (`analytics/extremes.py`)** :
  - `cameron_trivedi_test(dataset, mu_hat, form="linear")` exécute le test de surdispersion par régression auxiliaire de Cameron et Trivedi sous forme linéaire (NB1) ou quadratique (NB2) et renvoie un `CameronTrivediTestResult` (`alpha_hat`, `std_error`, `t_statistic`, `p_value_one_sided`, `p_value_two_sided`, `pearson_phi`, `var_mean_ratio`, `is_overdispersed`).
  - `compute_mean_excess(dataset, thresholds, min_exceedances=30, inflation_index=...)` et `compute_hill_estimator(dataset, min_k=30, max_k=400, inflation_index=...)` calculent l'excès moyen empirique (avec IC à 95 % masqué lorsque $\hat{\xi} \ge 0.5$) et l'indice de queue de Hill sur les sinistres positifs.
  - `audit_claim_to_value_ratio(dataset, ratio_threshold=1.0)` audite le ratio `average_severity / veh_value` et identifie les sinistres dépassant la valeur assurée du véhicule.

---

## 4. Organisation de la Modélisation en Binôme (`modeling/`)

### 4.1 Classes Mères `ActuarialModel`, `FrequencyModel` et `SeverityModel` (`modeling/base.py`)

Tous les modèles héritent de la classe abstraite immuable `ActuarialModel`, qui valide les données d'entrée, retire automatiquement les colonnes dégénérées (`dataset.degenerate_columns()`) avant d'appeler `_fit_impl` (via `_with_active_features`), crée les instances entraînées via `_fitted_copy`, et contrôle que les prédictions retournées par `_predict_impl` sont finies et strictement positives :

- **Gestion des exercices (`_effective_risk_years`)** : chaque police conserve son exercice observé (`admi_risk_year`) à l'ajustement comme à la prédiction (y compris sur `game`) ; seul un exercice absent de `training_years` est rabattu sur `reference_prediction_year` (par défaut `2024`). Pour tarifer un portefeuille futur à année de risque fixée, on utilise `PolicyDataset.with_risk_year(year)`.
- **`FrequencyModel`** (classe mère de tous les modèles de l'Étudiant 1) :
  - `_prepare_training_subset(dataset)` conserve **toutes les polices** d'entraînement (avec ou sans sinistre).
  - Prend en charge `exposure_treatment` dans `EXPOSURE_TREATMENTS = ("offset", "free")` : par défaut `"offset"` (`offset = log(exposition)`), ou `"free"` pour les sous-classes déclarant `_SUPPORTS_FREE_EXPOSURE = True` (ajout du régresseur `LOG_EXPOSURE_TERM = "log_exposure"` via `_log_exposure_covariate`).
  - Fournit `_exposure(dataset)`, `_log_exposure_offset(dataset)`, `_total_log_offset(dataset)` et `predict_annual_frequency(dataset)` (équivalent à `predict(dataset.with_exposure(1.0))`).
- **`SeverityModel`** (classe mère de tous les modèles de l'Étudiant 2) :
  - `_prepare_training_subset(dataset)` filtre automatiquement le jeu d'entraînement via `dataset.filter_positive_claims()` afin de ne conserver que les polices vérifiant `claim_number >= 1`.
  - Fournit `_observed_average_severity(dataset)` (`claim_amount / claim_number`) et `_severity_weights(dataset)` pour pondérer chaque police sinistrée par `claim_number`.
  - Propose l'option `model_value_ratio=True` permettant de modéliser le ratio `severite / veh_value` puis de remultiplier par `veh_value` en prédiction.

### 4.2 Les 3 Phases de Variables (`ModelingPhase`)

L'énumération `ModelingPhase` organise la construction progressive du tarif en trois blocs de variables cumulables via `cumulative_phase_features(phase)` :

1. **`ModelingPhase.PHASE_1_DRIVER_VEHICLE`** : caractéristiques a priori du conducteur et du véhicule (`driv_m_age`, `driv_y_age`, `driv_y_add_flg`, `veh_age`, `veh_power`, `veh_value`, `veh_weight`, `veh_seats`, `veh_fuel`, `veh_make`, `veh_type`, `veh_use`).
2. **`ModelingPhase.PHASE_2_CONTRACT_HISTORY`** : ajout de l'historique contractuel (`cont_seniority`, `veh_years_claim_free`).
3. **`ModelingPhase.PHASE_3_GEOGRAPHIC`** : ajout de la zone géographique (`geo_postcode_2digits`).

Les modèles peuvent recevoir un `base_model` entraîné lors d'une phase précédente afin d'utiliser ses prédictions en offset logarithmique séquentiel, et accéder aux variables de `CONTROL_AND_INDICATOR_FEATURES` : `admi_risk_year`, `flg_driv_m_age`, `flg_driv_y_age`, `flg_veh_age` et `flg_missing_ycf`.

### 4.3 Répartition des Fichiers entre les Deux Étudiants

Les sous-packages `modeling/frequency/` et `modeling/severity/` sont totalement indépendants pour éviter tout conflit Git. L'ensemble des modèles de fréquence (compatibles MD et BI) ainsi que le modèle de référence de sévérité sont implémentés et fonctionnels :

| Famille de modèle | Étudiant 1 : `modeling/frequency/` | Étudiant 2 : `modeling/severity/` | État actuel |
| :--- | :--- | :--- | :--- |
| **Modèle de référence** | `baseline.py` (`BaselineExposureFrequencyModel`) | `baseline.py` (`BaselineMeanSeverityModel`) | Fonctionnel (Fréquence & Sévérité) |
| **GLM** | `glm.py` (`PoissonGLMFrequencyModel`) | `glm.py` (`GammaGLMSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **GAM** | `gam.py` (`PoissonGAMFrequencyModel` / `GAMFrequencyModel`) | `gam.py` (`GAMSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **Forêt aléatoire** | `random_forest.py` (`PoissonRandomForestFrequencyModel` / `RandomForestFrequencyModel`) | `random_forest.py` (`RandomForestSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **GLM boosté** | `boosted_glm.py` (`BoostedGLMFrequencyModel`) | — | Fonctionnel (Fréquence) |
| **Gradient Boosting** | `gbm.py` (`GBMFrequencyModel`) | `gbm.py` (`GBMSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |
| **Réseau de neurones** | `neural_network.py` (`PoissonNeuralNetworkFrequencyModel` / `NeuralNetworkFrequencyModel` / `NeuralNetFrequencyModel`) | `neural_net.py` (`NeuralNetSeverityModel`) | Fonctionnel (Fréquence) / Squelette (Sévérité) |

Dans `modeling/frequency/`, la logique partagée est structurée dans trois modules internes : `_glm_design.py`, `_glm_fitting.py` et `_tree_features.py`. La façade `modeling/families.py` ré-exporte les 12 familles de modèles et leurs alias (`GAMFrequencyModel`, `RandomForestFrequencyModel`, `NeuralNetFrequencyModel`).

### 4.4 Modèles de Fréquence Implémentés

#### 4.4.1 GLM de Fréquence (`PoissonGLMFrequencyModel`, `_glm_design.py`, `_glm_fitting.py`)
Implémente un modèle linéaire généralisé de Poisson / Quasi-Poisson à lien logarithmique :
- **Traitement de l'exposition (`exposure_treatment`)** : supporte `"offset"` (`offset = log(exposition)`, défaut) et `"free"` (`_SUPPORTS_FREE_EXPOSURE = True`, ajoutant `log_exposure` comme régresseur estimé).
- **Encodage de la matrice de design (`_glm_design.py`)** :
  - modalité de référence à exposition maximale (`relativity = 1.0`) pour chaque variable catégorielle ;
  - ajout automatique de `flg_missing_ycf` lorsque `veh_years_claim_free` est présent, centrage de `driv_y_age` sur sa valeur d'imputation lorsque `driv_y_add_flg == 0`, et terme quadratique d'âge centré (`include_quadratic_age=True`) ;
  - regroupement automatique des modalités faiblement exposées sous `_RARE_OR_OTHER_` via `min_category_exposure`, conservation ciblée via `kept_category_levels`, regroupement nommé via `category_groups` (ex. régions belges ou carburants en BI), discrétisation en tranches nommées via `numeric_bins` (ex. tranches d'âge en BI), et paires d'interactions (`include_interactions` / `interaction_terms`).
- **Estimation et diagnostics (`_glm_fitting.py`)** :
  - estimation par IRLS (ou IRLS régularisé L2 lorsque `alpha > 0.0`, `l1_ratio == 0.0`), facteur d'équilibre global, erreurs-types Poisson et Quasi-Poisson (`phi_pearson`) ;
  - `relativity_table(use_quasipoisson=True)`, `diagnostics_summary()` (déviance, `aic`, `aicc` via `compute_aicc`, `bic`, pseudo-R², `phi_pearson`, tests de Cameron-Trivedi NB1 et NB2), `residuals_summary(dataset)` (résidus de Pearson et de déviance) et `compare_nested(larger_model)` (Chi² Poisson et F Quasi-Poisson).

#### 4.4.2 GAM de Fréquence (`PoissonGAMFrequencyModel` / `GAMFrequencyModel`, `gam.py`)
Sous-classe de `PoissonGLMFrequencyModel` (avec `_SUPPORTS_FREE_EXPOSURE = False`) combinant une partie paramétrique GLM et des splines cubiques B-splines pénalisées :
- **Termes lisses (`SmoothTerm`)** : par défaut `DEFAULT_SMOOTH_TERMS` (`driv_m_age`, `veh_age`, `cont_seniority`), avec degré et ordre des différences configurables et interaction conditionnelle optionnelle `by=` ; contrainte d'orthogonalité par espace nul (`_constraint_null_space`) afin de séparer la pente linéaire de la composante non linéaire.
- **Estimation et lissage** : ajustement PIRLS par décomposition de Cholesky et sélection des paramètres de lissage `log10_lambdas` par le critère UBRE `RSS + 2 gamma edf` (`gamma = 1,5` ; `criterion="gcv"` reste possible), suivie d'un recalibrage par `balance_factor`.
- **Diagnostics** : `smooth_summary()`, `smooth_effect(term, grid, reference, use_quasipoisson)`, `relativity_table()`, `diagnostics_summary()` (`edf_total`, `aic`, `aicc`, `bic`, `gcv`, `phi_pearson`), et refus explicite de `compare_nested()` (les modèles à splines pénalisées se comparent par AIC/CV).

#### 4.4.3 Forêt Aléatoire de Fréquence (`PoissonRandomForestFrequencyModel` / `RandomForestFrequencyModel`, `random_forest.py`, `_tree_features.py`)
Ensemble d'arbres `DecisionTreeRegressor(criterion="poisson")` sur des tirages bootstrap uniformes des polices d'entraînement, ajustés sur `claim_number / volume` pondéré par `volume = exp(total_log_offset)` :
- **Encodage sans fuite, une colonne par variable** : géographie ramenée à la région et à la province (`geo_granularity="province_region"`), modalités exposées moins de `min_category_exposure` regroupées dans `_RARE_OR_UNSEEN_`, puis chaque modalité remplacée par sa fréquence de crédibilité Poisson-Gamma (`cat_smooth`). Sur les polices d'ajustement, les variables d'au moins trois modalités reçoivent un encodage hors pli (5 plis) : l'ordre des modalités ne dépend jamais du sinistre de la police elle-même ; `predict()` utilise les tables de tout l'échantillon. L'absence structurelle de `driv_y_age` est codée par la sentinelle 999 (et non par l'âge médian).
- **Feuilles** : volume minimal `min_leaf_exposure` (via `min_weight_fraction_leaf`) et fréquence a posteriori Poisson-Gamma de chaque feuille `(gamma + somme c y) / (gamma / lambda_b + somme c v)` avec `gamma = leaf_prior_gamma`.
- **Équilibre et trajectoire** : `balance_factor` global calculé sur l'encodage de `predict()` et appliqué aussi à l'erreur hors sac ; `fit_tree_checkpoints(dataset, tree_counts)` et `predict_checkpoints(models, dataset)` figent et prédisent toute la trajectoire du nombre d'arbres en un seul ajustement.
- **Interprétation et diagnostics** : `oob_deviance_path(dataset)`, `permutation_importance(dataset)` (sur les observations hors sac de chaque arbre) et `partial_dependence(dataset, feature)` (hérité de `TreeFeatureMixin`, sans la sentinelle dans la grille par défaut).

#### 4.4.4 Gradient Boosting de Fréquence (`GBMFrequencyModel`, `gbm.py`)
Boosting de Poisson à lien logarithmique sur arbres à profondeur contrôlée (`interaction_depth + 1` feuilles max), deux moteurs (`backend="sklearn"` ou `"lightgbm"`) partageant le même schéma de variables :
- **Schéma sans fuite** : géographie ramenée à la région (3 modalités) et à la province (11) belges (`geo_granularity="province_region"` par défaut ; `"region"`, `"all"` ou `"raw"` possibles), modalités peu exposées regroupées dans `_RARE_OR_UNSEEN_` (`min_category_exposure`, exposition seule) ; catégorielles natives régularisées (`cat_smooth`, `cat_l2`, `max_cat_to_onehot`) sous `lightgbm`, indicatrices sous `sklearn`, et encodage de crédibilité hors pli au-delà de 12 modalités sur les deux moteurs. Aucune modalité n'est remplacée par sa fréquence observée sur les polices qui font pousser les arbres. L'absence structurelle de `driv_y_age` reste distincte de tout âge (NaN natif ou sentinelle hors plage).
- **Apprentissage** : `sklearn` ajuste chaque arbre au critère de Newton (réponse `(y - mu) / mu` pondérée par la hessienne `mu`) puis estime chaque feuille par a posteriori Poisson-Gamma (`reg_lambda`) ; `lightgbm` utilise `min_sum_hessian_in_leaf` et `lambda_l2` exprimés en sinistres attendus. Sous-échantillonnage des polices (`subsample`) et des variables (`colsample_bytree`), contraintes de monotonie (`monotone_constraints`, `var.monotone`) appliquées par bornes propagées sur les deux moteurs.
- **Nombre d'arbres** : par défaut toutes les polices servent à l'apprentissage (`validation_fraction=None`) et `fit_tree_checkpoints(dataset, tree_counts)` fige la trajectoire à chaque point (modèles strictement équivalents à des `fit()` séparés) ; `predict_checkpoints(models, dataset)` prédit toute la trajectoire en un passage, ce qui permet de choisir `T` sur la courbe de déviance 5-CV avec la règle de parcimonie à une erreur-type. Une part tenue à l'écart avec arrêt anticipé (`validation_fraction`, `n_iter_no_change`) reste disponible.
- **Équilibre et diagnostics** : multiplication par `balance_factor`, `deviance_path()`, `relative_influence()` et `partial_dependence(dataset, feature)`.

#### 4.4.5 GLM Boosté de Fréquence (`BoostedGLMFrequencyModel`, `boosted_glm.py`)
`log mu = log e + eta_GLM(x) + f_GBM(x)` : le GLM sélectionné sert d'offset à un `GBMFrequencyModel` (`base_model`). Le GLM est passé non ajusté et réestimé à chaque `fit()`, donc dans chaque pli de validation croisée sur les seules polices d'apprentissage du pli. `n_estimators = 0` donne le GLM seul ; `fit_tree_checkpoints` / `predict_checkpoints` couvrent toute la trajectoire, 0 arbre compris. Les hyperparamètres (clé du cache hors pli) contiennent la spécification du GLM.

#### 4.4.6 Réseau de Neurones de Fréquence (`PoissonNeuralNetworkFrequencyModel` / `NeuralNetworkFrequencyModel` / `NeuralNetFrequencyModel`, `neural_network.py`)
Perceptron multicouche de Poisson à lien logarithmique et offset `log(volume)` :
- **Architecture et optimisation** : couches cachées configurables (`hidden_layers`), activations `"tanh"` ou `"sigmoid"`, optimiseurs `"adam"` ou `"momentum"` par mini-lots, pénalité `l2_penalty`, regroupement des modalités rares (`min_category_exposure`), initialisation de la couche de sortie `"random"` ou `"zero"` (départ exact depuis `base_model`), et moyennage d'un ensemble de `n_networks` réseaux (exécutés séquentiellement afin d'éviter les contentions OpenBLAS sous Windows).
- **Optimisation et diagnostics** : méthode `fit_epoch_checkpoints(dataset, epochs_list)` produisant en une seule passe les modèles figés à plusieurs nombres d'époques (strictement équivalents à des `fit()` séparés), `diagnostics_summary()` (`n_weights`, `best_epochs`, `validation_mean_deviances`) et `partial_dependence(dataset, feature)`.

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

## 6. Validation Hors Échantillon et Cache OOF (`modeling/validation.py` et `modeling/oof_cache.py`)

### 6.1 Validation Croisée et Diagnostics OOF (`modeling/validation.py`)

Le module `validation.py` formalise l'évaluation hors échantillon des modèles de fréquence et de sévérité :

- **Déviances théoriques** : `_poisson_deviance` (déviance unitaire moyenne de Poisson) et `_gamma_deviance` (déviance unitaire moyenne Gamma pondérée par `claim_number`).
- **Préparation réutilisable des plis (`prepare_cv_folds`)** : découpe une seule fois le portefeuille selon `"stratified_kfold"` (stratifié par sinistralité et exercice) ou `"forward_temporal"` (fenêtre temporelle croissante sur `admi_risk_year`), ajuste les `FeatureTransformer` **uniquement sur chaque pli d'entraînement** (`ensure_claim_in_train=True`) et renvoie des tuples `(train_fold, val_fold, val_idx)` réutilisables entre modèles.
- **Évaluation et prédictions hors pli** :
  - `cross_validate_model(...)` renvoie un `CrossValidationReport` (`fold_scores`, `mean_score`, `std_score`, `strategy`, construit via `build_cv_report`).
  - `out_of_fold_predictions(...)` et `cross_validate_frequency_with_oof(...)` calculent en une seule passe par pli le rapport de validation croisée, les prédictions hors pli alignées sur le portefeuille et le vecteur `fold_id`.
- **Contrôles de calibration et stabilité OOF** :
  - `oof_deviance_by_year(dataset, oof_predictions)` calcule la déviance de Poisson hors pli par exercice `admi_risk_year`.
  - `oof_exposure_table(dataset, oof_predictions)` construit la table observé / attendu hors pli par classe de durée d'exposition (test de l'offset `log(exposition)`).

### 6.2 Cache Disque des Prédictions Hors Pli (`modeling/oof_cache.py`)

Pour accélérer la réexécution des scripts et partager les vecteurs OOF avec les scripts de synthèse, d'interprétation et d'audit, `oof_cache.py` gère un cache disque partagé dans `.cache_oof/` (`resolve_oof_cache_dir(outdir)`) :

- **Signature canonique SHA-256 (`build_cv_signature`)** : identifie de façon unique un passage de validation croisée à partir du digest du jeu de données (`_dataset_digest` incluant identifiants, exposition, exercice, péril actif `claim_number`, colonnes du modèle et indicateurs `flg_*` en cache), des paramètres de découpage (`n_splits`, `strategy`, `random_state`), des transformateurs et de la spécification complète du modèle (avec possibilité d'exclure certains hyperparamètres sans impact sur la prédiction via `ignore_hyperparams`, par exemple `compute_oob`).
- **Stockage atomique** : `save_cached_oof_cv` et `load_cached_oof_cv` écrivent et relisent de façon atomique des paires `<model_key>_<hash>.json` (métadonnées et signature) et `.npz` (scores par pli, prédictions OOF et identifiants de plis).
- **Accès transparent** : `cached_cross_validate`, `cached_cross_validate_with_oof` et `cached_out_of_fold` restituent le cache en cas de correspondance exacte de signature, ou exécutent la validation croisée puis enregistrent le résultat.

---

## 7. Scripts et Couverture des Tests (`scripts/` et `tests/`)

- **Scripts d'analyse exploratoire (`scripts/eda/`)** :
  - `generate_eda_figures.py` : point d'entrée CLI générant 10 figures (`fig1` à `fig8b` et `fig10`) et 13 tableaux CSV (avec `--no-index` optionnel).
  - `_eda_style.py` : charte graphique Okabe-Ito, configuration Matplotlib, export sécurisé des figures et tableaux (`export_tables`).
  - `_eda_audits.py` : chargement via `PolicyDataset` (`load_and_filter_train_data`), contrôles d'intégrité, audits `train` vs `game` et temporels (`audit_train_vs_game`, `audit_categories_and_time`, `audit_exposure`, `audit_missingness_by_year`, `audit_severity_index_and_scope`, `_audit_amount_censoring`, `audit_vehicle_quantiles`, `audit_record_consistency`), chargement géographique aligné (`load_aligned_geo_columns`, `audit_geographic_cardinalities`), fréquence corporelle (`audit_bi_frequency`) et tables univariées (`audit_one_way`).
  - `_eda_plots_portfolio.py` : figures 1 à 4 (`fig1` qualité des données, `fig2` distributions catégorielles et temporelles, `fig3` profil d'âge actuariel, `fig4` corrélations et ACP pondérée).
  - `_eda_plots_claims.py` : figures 5 à 8b et 10 (`fig5` distribution de sévérité, `fig6` entonnoir spatial, `fig7` proportionnalité à l'exposition, `fig8` univarié fréquence, `fig8b` univarié sévérité, `fig10` fréquence corporelle BI).
  - `inspect_target_claims.py` : audit statistique et graphique des 4 variables cibles (`claim_nb_tpl_md`, `claim_nb_tpl_bi`, `claim_amt_cut_tpl_md`, `claim_amt_cut_tpl_bi`).
- **Scripts de sévérité (`scripts/severity/`)** :
  - `run_severity_threshold.py` : analyse EVT complète du péril `TPL_MD` (excès moyen empirique, estimateur de Hill, stabilité des paramètres GPD et QQ-plot au seuil retenu).
- **Scripts de fréquence (`scripts/frequency/`)** :
  - `_common.py` : constantes tarifaires partagées (`M_FINAL_FEATURES`, `RF_FEATURES`, `PDP_TERMS`), chaîne standard de transformateurs (`_transformers`) et lecture uniforme des grilles (`best_from_grid_csv`).
  - `run_all_frequency.py` : orchestrateur exécutant séquentiellement les étapes du pipeline de fréquence (avec `--jobs`, `--skip-comparison` et `--continue-on-error`) :
    1. `run_frequency_glm.py` : sélection par phases du GLM (blocs parent-enfant atomiques, réentrée et facteurs pré-fusionnés, interactions à 1 ddl en log ou charnière, exercice exclu des interactions), effets, équilibre par durée d'exposition et prédictions `game`.
    2. `run_frequency_gam.py` : GAM emboîtant le GLM (espace nul sur l'échelle log, nœuds hybrides, critère UBRE `gamma = 1,5`), interactions `ti` retenues seulement sous la règle 1-ET appariée.
    3. `run_frequency_boosted_glm.py` : GLM boosté, profondeur 1 à 3 et trajectoire du nombre d'arbres avec 0 arbre (GLM seul) sous la règle 1-ET ; écrit seulement `summary_boosted_glm.csv` et `game_predictions_boosted_glm_<péril>.csv`.
    4. `run_frequency_rf.py` : grille hors sac (`mtry = 1` compris), confirmation 5-CV des cinq meilleurs couples avec feuilles réduites à 80 % dans les plis (Slide 46), règle 1-ET, importance par permutation et dépendances partielles.
    5. `run_frequency_gbm.py` : grille en validation croisée, trajectoire d'apprentissage et influence relative du GBM.
    6. `run_frequency_nn.py` : grille en validation croisée (accélérée par `fit_epoch_checkpoints`) et trajectoires du réseau de neurones.
    7. `compare_frequency_models.py` : comparaison uniformisée (GLM, GAM, GLM+GBM, RF, GBM, NN) par péril depuis `.cache_oof/` : déviance 5-CV appariée au GLM, équilibre par durée d'exposition, calibration locale hors pli, importance et distribution des fréquences prédites sur `game`.
- **Vérification de bout en bout** :
  - `scripts/verify_architecture.py` : vérifie le pipeline complet sur un échantillon représentatif de 1 000 polices.
- **Suite de tests automatisés (`tests/`)** :
  - Exécutée via `pytest` (8 modules de tests + `conftest.py`) : `test_domain.py`, `test_preprocessing_analytics.py`, `test_modeling.py`, `test_gam_frequency.py`, `test_random_forest.py`, `test_pricing.py`, `test_architecture_contracts.py` et `test_speedup_equivalences.py` (vérifiant l'équivalence numérique et la non-régression des optimisations : `prepare_cv_folds`, signatures et isolation du cache OOF, propagation de colonnes, checkpoints NN, sélection $\lambda$ GAM, RF et GBM).
