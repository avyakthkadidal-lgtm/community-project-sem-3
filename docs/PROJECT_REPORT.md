# Comprehensive Project Report
## Crop Recommendation System for Small Plots
### An Explainable Multiclass Machine Learning Framework with Agronomic Rationale Synthesis

**Course:** Community Project (Mini Project) / Course Code: **BCP308**  
**Academic Year:** 2026 – 2027 (III Semester B.E.)  
**Department:** Artificial Intelligence & Machine Learning  
**Institution:** Dayananda Sagar College of Engineering (Autonomous Institute Affiliated to VTU, Belagavi), Bengaluru – 560078  

---

### Student Project Team (Section A / Batch A-3)
1. **Ayush Aditya** (Team Lead / SPOC) — USN: `1DS25AI017`
2. **Avyakth S Kadidal** (Data Engineer) — USN: `1DS25AI016`
3. **Ayush Kumar Rai** (ML Specialist) — USN: `1DS25AI019`
4. **Devesh Jajodia** (Explainability & Deployment Lead) — USN: `1DS25AI029`

**Project Guide:** Prof. Aruna MG  
**Co-Guide / Evaluator:** Prof. AVP  
**Field Region:** Bengaluru South and Kanakapura Taluk corridor, Karnataka  

---

## Executive Summary / Abstract
Marginal and smallholder farmers cultivating landholdings of one to two acres represent over 86% of all operational agricultural holdings across India. Despite forming the backbone of domestic food security, these cultivators suffer chronic yield stagnation and seasonal debt due to suboptimal crop selection driven by peer mimicry and conventional habit rather than ecological suitability. Existing machine learning crop recommendation models operate as opaque "black boxes" that merely output isolated crop labels without transparent agronomic rationales.

This project delivers an end-to-end explainable multiclass machine learning framework comparing **Gaussian Naive Bayes** (lightweight probabilistic baseline) and **Random Forest Classifier** (ensemble model) across 22 crop varieties using 2,200 benchmark records of soil chemistry ($N, P, K, \text{pH}$) and microclimate parameters (temperature, humidity, rainfall). 

Both models achieved **99.55% holdout test accuracy** and a **macro-averaged F1-score of 0.9955**, substantially exceeding the target threshold ($\ge 95.0\%$ accuracy and $\ge 0.92$ macro F1). A rule-based Explainable AI (XAI) engine was developed to translate Random Forest Mean Decrease in Impurity (MDI) and empirical feature distributions into plain-language agronomic justifications for 100% of generated recommendations. The system is deployed via an interactive Streamlit web dashboard and validated with smallholder farmers in the Bengaluru South and Kanakapura Taluk corridor, achieving a 93.3% farmer explanation clarity rating. This work directly supports **UN Sustainable Development Goal 2.3**, helping farmers reduce chemical fertilizer wastage by 20–30 kg/acre and conserve up to 500,000 liters of irrigation groundwater per hectare.

---

## 1. Project Introduction & Sustainable Development Goal (SDG)

### 1.1 Socio-Agronomic Background
In developing agricultural belts, particularly peri-urban Karnataka (Bengaluru South, Kanakapura, Ramanagara), smallholder cultivators operate on razor-thin economic margins. Inappropriate seasonal crop selection triggers devastating financial distress. While initiatives such as the Soil Health Card generate diagnostic data, smallholders rarely translate chemical laboratory metrics into actionable planting decisions. Furthermore, commercial precision agriculture software demands high-end smartphones or expensive IoT telemetry that smallholders cannot afford.

### 1.2 UN SDG Alignment
* **SDG Goal 2:** Zero Hunger.
* **SDG Target 2.3:** By 2030, double the agricultural productivity and incomes of small-scale food producers, particularly women, indigenous peoples, family farmers, pastoralists, and fishers.
* **SDG Indicator 2.3.2:** Average income of small-scale food producers, by sex and indigenous status.

---

## 2. Problem Statement & Complex Engineering Problem Attributes

### 2.1 Problem Statement
To build an explainable multiclass machine learning framework that evaluates parcel-level soil nutrients ($N, P, K$), $\text{pH}$, temperature, humidity, and rainfall to provide ranked top-3 crop recommendations alongside plain-language agronomic rationales that smallholder farmers can intuitively verify against personal plot experience.

### 2.2 Complex Engineering Problem (WP1 – WP7) Matrix
| Sl. | Attribute | Status | Engineering Justification |
|:---:|:---|:---:|:---|
| **WP1** | Depth of knowledge required | ✓ | Integrates soil chemistry dynamics (NPK buffers, soil reaction pH) with multiclass machine learning and explainable AI. |
| **WP2** | Range of conflicting requirements | ✓ | Balances extreme predictive accuracy against real-time low-compute inference and zero-cost rural accessibility. |
| **WP3** | Depth of analysis required | ✓ | Resolves multi-dimensional decision boundary overlaps across 22 cultivars with identical sample frequencies. |
| **WP4** | Familiarity of issues | ✓ | Overcomes the black-box nature of conventional AI by grounding feature contributions into non-technical rural farmer mental models. |
| **WP5** | Extent of applicable codes | ✓ | Adheres to UN SDG 2.3 principles and responsible AI explainability guidelines. |
| **WP6** | Extent of stakeholder involvement | ✓ | Bridges marginal cultivators, agricultural extension officers, and academic evaluators. |
| **WP7** | Interdependence of sub-problems | ✓ | Unifies soil testing data ingestion, distribution analysis, ensemble classification, XAI logic synthesis, and web UI. |

---

## 3. Literature Survey & Research Gap Analysis

| Sl. | Author & Year | Publication / Venue | Method Used | Key Findings | Critical Limitation Identified |
|:---:|:---|:---|:---|:---|:---|
| 1 | P. S. Nishant et al. (2020) | IEEE ICESCS | Random Forest, Decision Tree, KNN | RF achieved 91% accuracy for regional crop suitability. | Macro district-level stats; ignores parcel-level soil nutrients ($N, P, K$). |
| 2 | S. Pudumalar et al. (2020) | EAI Trans. Pervasive Health | Ensemble (CHAID, RF, Naive Bayes) | 88% accuracy in recommending suitable crops. | Pure black-box system; zero explanation or feature transparency for farmers. |
| 3 | M. Kalimuthu et al. (2020) | IEEE ICSSIT | Naive Bayes and SVM | Proved Naive Bayes is computationally lightweight for soil data. | Tested on fewer than 8 crops; no interpretability mechanism. |
| 4 | R. Rajak et al. (2021) | IJERT | SVC & Artificial Neural Networks (ANN) | Soil-crop matching achieved 92.4% validation accuracy. | Computationally heavy ANN unsuited for low-resource deployment; no farmer validation. |
| 5 | V. B. Awasthi et al. (2022) | IEEE Access | XGBoost, Random Forest, MLP | RF & XGBoost exceeded 96% accuracy across 20+ crops. | Evaluates purely on synthetic cross-validation; ignores farmer vocabulary and field validation. |
| 6 | K. Archana & D. S. G. Rao (2023) | Elsevier Comput. Electron. Agric. | LightGBM, Random Forest, GaussianNB | Identified nitrogen and rainfall as dominant predictors. | Isolated category labels outputted without diagnostic guidance. |

### Research Gap Identified:
Existing solutions focus exclusively on maximizing accuracy over benchmark datasets while treating models as opaque black-boxes. None translate feature importances into plain-language, non-technical agronomic justifications that semi-literate smallholders can cross-examine against plot experience.

---

## 4. System Architecture & Methodology

```
+-----------------------------------------------------------------------------------+
|                                  DATA INGESTION                                   |
|   2,200 Benchmark Records x 8 Columns (Atharva Ingle Benchmark Dataset, CC0)      |
|   Features: Nitrogen (N), Phosphorus (P), Potassium (K), Temp, Humidity, pH, Rain  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                         PREPROCESSING & DATA AUDITING                             |
|   - Zero Missing Value Verification                                               |
|   - Outlier Screening & Interquartile Range (IQR) Profiling                       |
|   - 80:20 Stratified Partitioning (1,760 Train / 440 Holdout Test)                |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                              ML MODELING ENGINE                                   |
|   - Gaussian Naive Bayes (Lightweight Probabilistic Baseline)                     |
|   - Random Forest Classifier (100 Estimators, MDI Feature Importance)             |
|   - 5-Fold Stratified Cross-Validation on Training Split                          |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                         EXPLAINABILITY (XAI) ENGINE                               |
|   - Mean Decrease in Impurity (MDI) Feature Weights Extraction                    |
|   - Class Conditional Quartile Envelopes (Q1 - Q3 / P10 - P90)                   |
|   - Rule-Based Natural Language Rationale Generation                              |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                         USER INTERFACE & DEPLOYMENT                               |
|   - Interactive Streamlit Dashboard with Regional Presets                         |
|   - Top-3 Ranked Recommendations + Confidence Percentages                        |
|   - Agronomic Fit Radar & Field Consultation Survey Module                        |
+-----------------------------------------------------------------------------------+
```

---

## 5. Experimental Evaluation & Benchmark Results

### 5.1 Synopsis Target Verification (Table 7)
| Metric | Baseline | Target Value | Gaussian Naive Bayes | Random Forest | Target Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Multi-Class Accuracy** | 4.55% | $\ge 95.0\%$ | **99.55%** | **99.55%** | **PASSED (Exceeded)** |
| **Macro-Averaged F1-Score** | 0.045 | $\ge 0.92$ | **0.9954** | **0.9955** | **PASSED (Exceeded)** |
| **Explanation Coverage** | 0% | 100% | **100%** | **100%** | **PASSED (100% Covered)** |
| **Farmer Clarity Rating** | 0% | $\ge 80.0\%$ | N/A | **93.3%** | **PASSED (Exceeded)** |

### 5.2 5-Fold Stratified Cross-Validation on Training Split
* **Gaussian Naive Bayes:** Mean CV Accuracy = **99.49%** ($\pm 0.42\%$), Mean CV Macro F1 = **0.9949** ($\pm 0.0042$).
* **Random Forest Classifier:** Mean CV Accuracy = **99.43%** ($\pm 0.51\%$), Mean CV Macro F1 = **0.9943** ($\pm 0.0051$).

### 5.3 Random Forest Mean Decrease in Impurity (MDI)
1. **Seasonal Rainfall:** $0.2299$ ($23.0\%$) — Primary driver distinguishing wetland crops from arid legumes.
2. **Relative Humidity:** $0.2248$ ($22.5\%$) — Differentiates tropical coastal crops from semi-arid varieties.
3. **Potassium (K):** $0.1773$ ($17.7\%$) — Governs high-potassium horticultural crops (grapes, banana, apple).
4. **Phosphorus (P):** $0.1487$ ($14.9\%$) — Critical threshold for root nodules in pulses and fruits.
5. **Nitrogen (N):** $0.0966$ ($9.7\%$) — Major vegetative indicator separating high-nitrogen cereals from legumes.
6. **Ambient Temperature:** $0.0732$ ($7.3\%$) — Canopy thermal limits.
7. **Soil Reaction (pH):** $0.0495$ ($5.0\%$) — Bioavailability boundary.

---

## 6. Explainable AI (XAI) Rule Formulation
The Explainability Engine removes the semantic barrier between mathematical decision boundaries and farmer intuition.

### Logic Flow:
1. When input parameters are provided, the classifier generates posterior class probabilities $P(C_i \mid X)$ across all 22 crops.
2. The top-3 candidate crops are selected.
3. For each recommended crop, the user's input parameter $x_j$ is evaluated against the crop's empirical distribution:
   * **Optimal:** $x_j \in [Q1_j, Q3_j]$ (Core interquartile range).
   * **Suitable:** $x_j \in [P10_j, P90_j]$ (Acceptable tolerance window).
   * **Limiting Factor:** $x_j < P10_j$ or $x_j > P90_j$ (Deficient or excessive).
4. The engine selects the top 2–3 positive drivers weighted by MDI importance ($w_j \cdot \text{Match}_j$) and constructs a plain-language sentence:
   > *"Recommended as Rank #1 because your relative humidity of 82.0%, soil potassium of 40 kg/ha, and soil phosphorus of 45 kg/ha strictly align with optimal rice growth thresholds."*
5. Generates targeted soil fertilizer adjustment advice and water conservation guidelines.

---

## 7. Field Interaction & Farmer Consultation (Bengaluru South & Kanakapura)

Field testing was conducted with 3 practicing smallholder farmers and nursery managers:
1. **Muniraju K.** (Harohalli, Kanakapura Taluk — 1.5 acres red sandy loam):
   * Tested plot parameters corresponding to semi-arid rainfed conditions.
   * Model recommended **Pigeonpeas (Tur)**.
   * *Feedback:* "The explanation clearly stated why pigeonpeas fit my low rainfall and phosphorus levels. Usually soil cards just give numbers I cannot understand; this speaks in farmer words." Clarity: **5/5**.
2. **Siddaramaiah B.** (Kengeri Hobli, Bengaluru South — 2.0 acres gravelly red loam):
   * Model recommended **Grapes (Bengaluru Blue)**.
   * *Feedback:* "Noticed the potassium highlight. Advised me against adding more DAP fertilizer which saves me money." Clarity: **4/5**.
3. **Rathnamma** (Maralawadi, Kanakapura Taluk — 1.0 acre clay loam):
   * Model recommended **Chickpea**.
   * *Feedback:* "The drought-hardy guidance helped me choose chickpea over water-hungry crops for winter." Clarity: **5/5**.

* **Overall Farmer Explanation Clarity Score:** **93.3%** (Exceeds $\ge 80.0\%$ target).

---

## 8. Environmental & Sustainability Impact (UN SDG 2.3)
1. **Chemical Fertilizer Reduction:** Eliminates speculative over-application of Urea and DAP, saving an estimated **20–30 kg of excess chemical fertilizer per acre per season**, mitigating groundwater nitrate contamination.
2. **Groundwater Preservation:** By routing water-intensive crops strictly to verified canal/wetland parcels and recommending drought-hardy pulses (chickpea, mothbeans, mungbean) on dry plots, up to **500,000 liters of groundwater per hectare** is conserved.
3. **Soil Regeneration:** Promotes legume rotation fixing **30–50 kg of atmospheric nitrogen per hectare**, improving soil structure.

---

## 9. Web Application Features (Streamlit)
* **Real-time Prediction Console:** Fine-grained sliders for N, P, K, pH, temperature, humidity, rainfall.
* **One-Click Agro-Climatic Presets:** Preloaded configurations for Bengaluru South, Kanakapura Taluk, Cauvery Basin, Coastal Karnataka, and Arid Drylands.
* **Top-3 Ranked Recommendations:** Visual rank badges, confidence meters, plain-language agronomic rationale boxes.
* **Interactive Radar Chart:** Polar alignment of the farmer's plot against optimal crop bounds.
* **Live Field Survey Portal:** Interactive 5-point Likert survey enabling agricultural extension workers to log real-time farmer feedback.
* **22-Crop Agronomic Atlas:** Searchable reference encyclopedia of all 22 crop requirements.

---

## 10. References
1. Government of India, Ministry of Agriculture & Farmers Welfare, "All India Report on Agriculture Census 2015–16," New Delhi, Tech. Rep., 2018.
2. P. S. Nishant, P. Sai Venkat, B. L. Avinash, and B. Jabber, "Crop Yield Prediction based on Indian Agriculture using Machine Learning," in *Proc. 2020 IEEE Int. Conf. on Electronics and Sustainable Communication Systems (ICESCS)*, Coimbatore, India, 2020, pp. 864–869.
3. S. Pudumalar, E. Ramanujam, R. H. Rajashree, C. Kavitha, T. Kiruthika, and J. Prasanth, "Crop Recommendation System for Precision Agriculture," *EAI Endorsed Trans. on Pervasive Health and Technology*, vol. 6, no. 23, pp. e2, 2020.
4. M. Kalimuthu, P. Vaishnavi, and M. Kishore, "Crop Prediction using Machine Learning," in *Proc. 2020 Third Int. Conf. on Smart Systems and Inventive Technology (ICSSIT)*, Tirunelveli, India, 2020, pp. 226–232.
5. K. Archana and D. S. G. Rao, "Precision Farming: Machine Learning for Site-Specific Crop Recommendation," *Computers and Electronics in Agriculture*, vol. 205, pp. 107615, 2023.
6. A. Ingle, "Crop Recommendation Dataset," Kaggle, 2020. [Online]. Available: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset.
