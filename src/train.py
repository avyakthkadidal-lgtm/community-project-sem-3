"""
Model Training and Evaluation Pipeline for Crop Recommendation
DSCE AIML Community Project - BCP308
Dataset: 2,200 records x 8 columns, 22 crop classes
Models: Gaussian Naive Bayes & Random Forest Classifier
"""

import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Set aesthetic styling for plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "figure.autolayout": True})

DATA_PATH = "data/Crop_recommendation.csv"
MODELS_DIR = "models"
EVAL_DIR = "evaluation"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

# Extended agronomic profile information for the 22 crops
AGRONOMIC_METADATA = {
    "rice": {
        "scientific_name": "Oryza sativa",
        "category": "Cereal / Grain",
        "season_karnataka": "Kharif (June - Nov)",
        "water_req_mm": "1000 - 1500 mm",
        "water_intensity": "Very High",
        "soil_suitability": "Clayey, alluvial soils with high water-retention capacity",
        "key_nutrient_driver": "High Nitrogen and consistent high moisture/rainfall",
        "bengaluru_kanakapura_viability": "Well-suited only in low-lying wetland parcels or canal-irrigated zones in Kanakapura river basin.",
    },
    "maize": {
        "scientific_name": "Zea mays",
        "category": "Cereal",
        "season_karnataka": "Kharif & Rabi",
        "water_req_mm": "500 - 800 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Well-drained deep loamy soils rich in organic matter",
        "key_nutrient_driver": "Balanced N-P-K with moderate moisture",
        "bengaluru_kanakapura_viability": "Extremely viable in red sandy loams of Bengaluru South and Ramanagara belt as dual grain/fodder.",
    },
    "chickpea": {
        "scientific_name": "Cicer arietinum",
        "category": "Pulse / Legume",
        "season_karnataka": "Rabi (Oct - Feb)",
        "water_req_mm": "350 - 500 mm",
        "water_intensity": "Low (Drought-hardy)",
        "soil_suitability": "Well-drained light-to-medium black or red loams",
        "key_nutrient_driver": "Low nitrogen requirement (fixes 30-40 kg N/ha), moderate phosphorus",
        "bengaluru_kanakapura_viability": "Ideal winter residual-moisture rotation crop, conserving groundwater and restoring soil fertility.",
    },
    "kidneybeans": {
        "scientific_name": "Phaseolus vulgaris",
        "category": "Pulse / Legume",
        "season_karnataka": "Rabi / Mild Kharif",
        "water_req_mm": "400 - 600 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Deep, fertile friable loam with neutral pH (6.0 - 7.0)",
        "key_nutrient_driver": "High Potassium and Phosphorus demand for pod development",
        "bengaluru_kanakapura_viability": "Feasible under drip-irrigated peri-urban vegetable micro-farms.",
    },
    "pigeonpeas": {
        "scientific_name": "Cajanus cajan (Tur / Arhar)",
        "category": "Pulse / Legume",
        "season_karnataka": "Kharif (June - Dec)",
        "water_req_mm": "600 - 850 mm",
        "water_intensity": "Low to Moderate",
        "soil_suitability": "Deep red loamy to medium black soils with good drainage",
        "key_nutrient_driver": "High Phosphorus requirement for deep root nodules",
        "bengaluru_kanakapura_viability": "Historically well-adapted intercrop with ragi or groundnut across Kanakapura taluk.",
    },
    "mothbeans": {
        "scientific_name": "Vigna aconitifolia",
        "category": "Pulse / Legume",
        "season_karnataka": "Kharif",
        "water_req_mm": "300 - 450 mm",
        "water_intensity": "Very Low (Arid)",
        "soil_suitability": "Sandy loam to light gravelly soils",
        "key_nutrient_driver": "Extremely low moisture tolerance, minimal fertilizer demand",
        "bengaluru_kanakapura_viability": "Suitable for dry, degraded peripheral plots prone to water shortages.",
    },
    "mungbean": {
        "scientific_name": "Vigna radiata (Green Gram)",
        "category": "Pulse / Legume",
        "season_karnataka": "Kharif & Summer",
        "water_req_mm": "350 - 500 mm",
        "water_intensity": "Low",
        "soil_suitability": "Well-drained fertile loam with neutral pH",
        "key_nutrient_driver": "Moderate Phosphorus, low Nitrogen input",
        "bengaluru_kanakapura_viability": "Short 65-day catch crop excellent for peri-urban vegetable rotations.",
    },
    "blackgram": {
        "scientific_name": "Vigna mungo (Urad)",
        "category": "Pulse / Legume",
        "season_karnataka": "Kharif & Rabi",
        "water_req_mm": "400 - 600 mm",
        "water_intensity": "Low to Moderate",
        "soil_suitability": "Medium to heavy loam or clay loam",
        "key_nutrient_driver": "Moderate P and K, self-fixing nitrogen",
        "bengaluru_kanakapura_viability": "Viable rainfed crop across red laterite soils in Bengaluru South.",
    },
    "lentil": {
        "scientific_name": "Lens culinaris",
        "category": "Pulse / Legume",
        "season_karnataka": "Rabi",
        "water_req_mm": "300 - 450 mm",
        "water_intensity": "Low",
        "soil_suitability": "Light loam and alluvial soils",
        "key_nutrient_driver": "Moderate Phosphorus, cool temperature tolerance",
        "bengaluru_kanakapura_viability": "Secondary winter legume for plots with low residual water reserves.",
    },
    "pomegranate": {
        "scientific_name": "Punica granatum",
        "category": "Horticultural Fruit",
        "season_karnataka": "Perennial (Mridag/Ambe bahar)",
        "water_req_mm": "500 - 700 mm",
        "water_intensity": "Moderate (Semi-arid)",
        "soil_suitability": "Well-drained deep loamy or light sandy soils, tolerant to alkaline pH",
        "key_nutrient_driver": "High Potassium for fruit size and rind color",
        "bengaluru_kanakapura_viability": "High cash value crop successfully cultivated in Kanakapura and Ramanagara horticulture belts.",
    },
    "banana": {
        "scientific_name": "Musa acuminata",
        "category": "Commercial Fruit",
        "season_karnataka": "Year-round planting",
        "water_req_mm": "1200 - 1800 mm",
        "water_intensity": "High",
        "soil_suitability": "Rich, loose, well-drained loamy soil with high organic matter",
        "key_nutrient_driver": "Extremely high Nitrogen and Potassium requirement",
        "bengaluru_kanakapura_viability": "Cultivated profitably in river valleys of Kanakapura where assured borewell irrigation exists.",
    },
    "mango": {
        "scientific_name": "Mangifera indica",
        "category": "Orchard Fruit",
        "season_karnataka": "Perennial (Flowering Dec-Jan, harvest April-June)",
        "water_req_mm": "600 - 1000 mm",
        "water_intensity": "Low to Moderate once established",
        "soil_suitability": "Deep, well-drained red gravelly or loamy soils with pH 5.5 - 7.5",
        "key_nutrient_driver": "Balanced N-P-K with distinct dry spell prior to flowering",
        "bengaluru_kanakapura_viability": "Major economic pillar in Ramanagara/Bengaluru South (Alphonso, Raspuri, Badami).",
    },
    "grapes": {
        "scientific_name": "Vitis vinifera",
        "category": "Vineyard Horticultural",
        "season_karnataka": "Pruning in Oct/April, harvest Feb-April",
        "water_req_mm": "500 - 700 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Well-drained sandy loam or gravelly red loam",
        "key_nutrient_driver": "High Potassium and Phosphorus, sensitive to waterlogging",
        "bengaluru_kanakapura_viability": "Famous Bengaluru Blue variety thrives in the microclimate of Bengaluru South.",
    },
    "watermelon": {
        "scientific_name": "Citrullus lanatus",
        "category": "Cucurbit / Fruit",
        "season_karnataka": "Summer / Late Rabi",
        "water_req_mm": "400 - 600 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Sandy loam, rich in humus with high drainage",
        "key_nutrient_driver": "High Potassium and temperature, warm sunshine",
        "bengaluru_kanakapura_viability": "Popular short-duration summer cash crop in river-bed sand patches.",
    },
    "muskmelon": {
        "scientific_name": "Cucumis melo",
        "category": "Cucurbit / Fruit",
        "season_karnataka": "Summer",
        "water_req_mm": "400 - 550 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Well-drained sandy loam with neutral pH",
        "key_nutrient_driver": "High Potassium, low humidity to prevent fungal mildew",
        "bengaluru_kanakapura_viability": "Lucrative urban peri-market supplier for Bengaluru fruit markets.",
    },
    "apple": {
        "scientific_name": "Malus domestica",
        "category": "Temperate Fruit",
        "season_karnataka": "Cold temperate climate requirement",
        "water_req_mm": "800 - 1100 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Deep loamy soil with high organic matter, pH 5.5 - 6.5",
        "key_nutrient_driver": "Very high Potassium and chill hour requirement",
        "bengaluru_kanakapura_viability": "Not recommended for plain Karnataka due to inadequate winter chill hours.",
    },
    "orange": {
        "scientific_name": "Citrus sinensis",
        "category": "Citrus Fruit",
        "season_karnataka": "Subtropical / Mild Tropical",
        "water_req_mm": "700 - 1100 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Well-drained light loamy soils with pH 6.0 - 7.5",
        "key_nutrient_driver": "Moderate Nitrogen and Potassium, low waterlogging tolerance",
        "bengaluru_kanakapura_viability": "Feasible in well-drained orchard pockets with moderate elevations.",
    },
    "papaya": {
        "scientific_name": "Carica papaya",
        "category": "Fast-growing Fruit",
        "season_karnataka": "Year-round in warm climate",
        "water_req_mm": "900 - 1300 mm",
        "water_intensity": "Moderate to High",
        "soil_suitability": "Deep, porous sandy loam; intolerant to water stagnation",
        "key_nutrient_driver": "Heavy feeder of Nitrogen and Potassium",
        "bengaluru_kanakapura_viability": "Highly remunerative 1-year crop for smallholders near Bengaluru markets.",
    },
    "coconut": {
        "scientific_name": "Cocos nucifera",
        "category": "Plantation Crop",
        "season_karnataka": "Perennial evergreen",
        "water_req_mm": "1300 - 2300 mm",
        "water_intensity": "High",
        "soil_suitability": "Coastal sand, red sandy loam or alluvial soil",
        "key_nutrient_driver": "High Potassium and sustained root-zone moisture",
        "bengaluru_kanakapura_viability": "Ubiquitous boundary and groove crop across rural Kanakapura and Bengaluru periphery.",
    },
    "cotton": {
        "scientific_name": "Gossypium hirsutum",
        "category": "Cash / Fiber Crop",
        "season_karnataka": "Kharif",
        "water_req_mm": "600 - 900 mm",
        "water_intensity": "Moderate",
        "soil_suitability": "Deep black cotton soils (regur) or deep red sandy loams",
        "key_nutrient_driver": "High Potassium for boll development, moderate Nitrogen",
        "bengaluru_kanakapura_viability": "Better suited to northern/central Karnataka black soils; limited in southern red soils.",
    },
    "jute": {
        "scientific_name": "Corchorus olitorius",
        "category": "Commercial Fiber",
        "season_karnataka": "Warm humid Kharif",
        "water_req_mm": "1200 - 1600 mm",
        "water_intensity": "High",
        "soil_suitability": "New alluvial silty loams",
        "key_nutrient_driver": "High Nitrogen and sustained atmospheric humidity",
        "bengaluru_kanakapura_viability": "Rarely grown locally; requires retting water tanks and humid river delta ecology.",
    },
    "coffee": {
        "scientific_name": "Coffea arabica / canephora",
        "category": "Plantation / Beverage",
        "season_karnataka": "Perennial hill crop",
        "water_req_mm": "1500 - 2000 mm",
        "water_intensity": "High (Shade-grown)",
        "soil_suitability": "Deep, porous, virgin forest loam rich in organic humus, pH 5.5 - 6.5",
        "key_nutrient_driver": "High Nitrogen, moderate Potassium, shaded humid microclimate",
        "bengaluru_kanakapura_viability": "Suited to Western Ghats estates (Chikkamagaluru, Kodagu); unsuited to hot southern plains.",
    },
}


def compute_crop_profiles(df: pd.DataFrame) -> dict:
    """Computes empirical agronomic statistical bounds for every crop."""
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    profiles = {}

    for crop, group in df.groupby("label"):
        profiles[crop] = {
            "metadata": AGRONOMIC_METADATA.get(crop, {}),
            "features": {},
        }
        for feat in features:
            s = group[feat]
            q25 = float(s.quantile(0.25))
            q75 = float(s.quantile(0.75))
            iqr = q75 - q25
            profiles[crop]["features"][feat] = {
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std()), 2),
                "median": round(float(s.median()), 2),
                "q25": round(q25, 2),
                "q75": round(q75, 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "p10": round(float(s.quantile(0.10)), 2),
                "p90": round(float(s.quantile(0.90)), 2),
                "iqr_lower": round(max(0.0, q25 - 1.5 * iqr), 2),
                "iqr_upper": round(q75 + 1.5 * iqr, 2),
            }

    return profiles


def train_and_evaluate():
    print("=" * 60)
    print("DSCE Community Mini Project: Crop Recommendation System")
    print("Phase: Model Training, 5-Fold Stratified CV & Holdout Evaluation")
    print("=" * 60)

    # 1. Ingest dataset
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset ingested: {df.shape[0]} samples, {df.shape[1]} columns")
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    target = "label"

    X = df[features]
    y = df[target]

    # Compute crop profiles
    crop_profiles = compute_crop_profiles(df)
    with open(os.path.join(MODELS_DIR, "crop_profiles.json"), "w") as f:
        json.dump(crop_profiles, f, indent=2)
    print(f"Saved agronomic profiles for {len(crop_profiles)} crops.")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    # 2. Stratified 80:20 Train-Test Split (as required by synopsis)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )
    print(f"Train samples: {len(X_train)} (80%), Test samples: {len(X_test)} (20%)")

    # Fit scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # 3. Model Definition
    # Model 1: Gaussian Naive Bayes (Lightweight probabilistic baseline)
    gnb = GaussianNB()

    # Model 2: Random Forest Classifier (Optimized ensemble)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )

    # 4. 5-Fold Stratified Cross Validation on Training Data
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]

    print("\n--- Running 5-Fold Stratified Cross-Validation on Training Set ---")
    cv_gnb = cross_validate(gnb, X_train, y_train, cv=skf, scoring=scoring)
    cv_rf = cross_validate(rf, X_train, y_train, cv=skf, scoring=scoring)

    print(
        f"GaussianNB  - 5-Fold CV Accuracy: {cv_gnb['test_accuracy'].mean():.4f} (+/- {cv_gnb['test_accuracy'].std():.4f})"
    )
    print(
        f"GaussianNB  - 5-Fold CV Macro F1: {cv_gnb['test_f1_macro'].mean():.4f} (+/- {cv_gnb['test_f1_macro'].std():.4f})"
    )
    print(
        f"RandomForest- 5-Fold CV Accuracy: {cv_rf['test_accuracy'].mean():.4f} (+/- {cv_rf['test_accuracy'].std():.4f})"
    )
    print(
        f"RandomForest- 5-Fold CV Macro F1: {cv_rf['test_f1_macro'].mean():.4f} (+/- {cv_rf['test_f1_macro'].std():.4f})"
    )

    # 5. Fit on full training set and evaluate on holdout test set (440 samples)
    gnb.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    joblib.dump(gnb, os.path.join(MODELS_DIR, "gaussian_nb.pkl"))
    joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.pkl"))

    # Holdout Predictions
    y_pred_gnb = gnb.predict(X_test)
    y_pred_rf = rf.predict(X_test)

    # Metrics computation
    metrics = {
        "Gaussian_Naive_Bayes": {
            "cv_accuracy_mean": float(cv_gnb["test_accuracy"].mean()),
            "cv_accuracy_std": float(cv_gnb["test_accuracy"].std()),
            "cv_f1_macro_mean": float(cv_gnb["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(cv_gnb["test_f1_macro"].std()),
            "test_accuracy": float(accuracy_score(y_test, y_pred_gnb)),
            "test_macro_f1": float(f1_score(y_test, y_pred_gnb, average="macro")),
            "test_weighted_f1": float(f1_score(y_test, y_pred_gnb, average="weighted")),
            "test_macro_precision": float(
                precision_score(y_test, y_pred_gnb, average="macro", zero_division=0)
            ),
            "test_macro_recall": float(
                recall_score(y_test, y_pred_gnb, average="macro", zero_division=0)
            ),
        },
        "Random_Forest": {
            "cv_accuracy_mean": float(cv_rf["test_accuracy"].mean()),
            "cv_accuracy_std": float(cv_rf["test_accuracy"].std()),
            "cv_f1_macro_mean": float(cv_rf["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(cv_rf["test_f1_macro"].std()),
            "test_accuracy": float(accuracy_score(y_test, y_pred_rf)),
            "test_macro_f1": float(f1_score(y_test, y_pred_rf, average="macro")),
            "test_weighted_f1": float(f1_score(y_test, y_pred_rf, average="weighted")),
            "test_macro_precision": float(
                precision_score(y_test, y_pred_rf, average="macro", zero_division=0)
            ),
            "test_macro_recall": float(
                recall_score(y_test, y_pred_rf, average="macro", zero_division=0)
            ),
        },
    }

    print("\n--- Holdout Test Performance (440 samples) ---")
    print(
        f"GaussianNB  Test Accuracy: {metrics['Gaussian_Naive_Bayes']['test_accuracy']*100:.2f}% | Macro F1: {metrics['Gaussian_Naive_Bayes']['test_macro_f1']:.4f}"
    )
    print(
        f"RandomForest Test Accuracy: {metrics['Random_Forest']['test_accuracy']*100:.2f}% | Macro F1: {metrics['Random_Forest']['test_macro_f1']:.4f}"
    )

    # Check synopsis targets
    print("\nTarget Check from Synopsis Table 7:")
    print(
        f"Target 1: Accuracy >= 95.0% -> RF: {metrics['Random_Forest']['test_accuracy']*100:.2f}% ({'PASSED' if metrics['Random_Forest']['test_accuracy'] >= 0.95 else 'FAILED'})"
    )
    print(
        f"Target 2: Macro F1 >= 0.92  -> RF: {metrics['Random_Forest']['test_macro_f1']:.4f} ({'PASSED' if metrics['Random_Forest']['test_macro_f1'] >= 0.92 else 'FAILED'})"
    )

    with open(os.path.join(EVAL_DIR, "metrics_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # 6. Detailed Classification Report & Per-Crop Metrics
    cr_dict = classification_report(
        y_test, y_pred_rf, target_names=le.classes_, output_dict=True
    )
    per_crop_records = []
    for cls in le.classes_:
        per_crop_records.append(
            {
                "Crop": cls,
                "Precision": cr_dict[cls]["precision"],
                "Recall": cr_dict[cls]["recall"],
                "F1-Score": cr_dict[cls]["f1-score"],
                "Support": int(cr_dict[cls]["support"]),
            }
        )
    per_crop_df = pd.DataFrame(per_crop_records)
    per_crop_df.to_csv(os.path.join(EVAL_DIR, "per_crop_metrics.csv"), index=False)

    # 7. Feature Importance Extraction (MDI - Mean Decrease in Impurity)
    mdi_importances = rf.feature_importances_
    feat_imp_df = (
        pd.DataFrame({"Feature": features, "Importance_MDI": mdi_importances})
        .sort_values(by="Importance_MDI", ascending=False)
        .reset_index(drop=True)
    )
    feat_imp_df.to_csv(
        os.path.join(EVAL_DIR, "feature_importance.csv"), index=False
    )
    print("\nRandom Forest MDI Feature Importances:")
    for _, row in feat_imp_df.iterrows():
        print(f"  - {row['Feature']:12s}: {row['Importance_MDI']:.4f} ({row['Importance_MDI']*100:.1f}%)")

    # 8. Visualizations
    # A. Feature Importance Bar Plot
    plt.figure(figsize=(9, 5))
    palette = sns.color_palette("viridis", len(feat_imp_df))
    bars = plt.barh(
        feat_imp_df["Feature"][::-1],
        feat_imp_df["Importance_MDI"][::-1],
        color=palette,
        edgecolor="black",
        linewidth=0.8,
    )
    plt.xlabel("Mean Decrease in Impurity (MDI) Importance", fontsize=12)
    plt.title(
        "Random Forest Feature Importance (Atharva Ingle Benchmark)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    for bar in bars:
        w = bar.get_width()
        plt.text(
            w + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{w*100:.1f}%",
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(
        os.path.join(EVAL_DIR, "feature_importance.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()

    # B. Confusion Matrix for Random Forest
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm_rf,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        cbar_kws={"label": "Sample Count"},
    )
    plt.title(
        "Random Forest Confusion Matrix (Holdout Test Set: 440 Samples)",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Predicted Crop Label", fontsize=12)
    plt.ylabel("True Ground Truth Crop", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.savefig(
        os.path.join(EVAL_DIR, "confusion_matrix_rf.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # C. Model Comparison Chart
    plt.figure(figsize=(8, 5))
    metrics_to_plot = ["test_accuracy", "test_macro_f1", "test_macro_precision", "test_macro_recall"]
    metric_labels = ["Accuracy", "Macro F1", "Precision", "Recall"]
    gnb_vals = [metrics["Gaussian_Naive_Bayes"][m] for m in metrics_to_plot]
    rf_vals = [metrics["Random_Forest"][m] for m in metrics_to_plot]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(
        x - width / 2,
        [v * 100 for v in gnb_vals],
        width,
        label="Gaussian Naive Bayes (Baseline)",
        color="#f39c12",
        edgecolor="black",
        linewidth=0.8,
    )
    rects2 = ax.bar(
        x + width / 2,
        [v * 100 for v in rf_vals],
        width,
        label="Random Forest (Ensemble)",
        color="#27ae60",
        edgecolor="black",
        linewidth=0.8,
    )

    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(
        "Model Comparison on Holdout Test Set (BCP308 Benchmark)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.legend(frameon=True, facecolor="white", edgecolor="gray")
    ax.set_ylim(85, 103)
    ax.axhline(95.0, color="red", linestyle="--", alpha=0.7, label="Target Accuracy (95%)")

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(
        os.path.join(EVAL_DIR, "model_comparison.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()

    print("\nAll model artifacts and evaluation plots successfully generated!")


if __name__ == "__main__":
    train_and_evaluate()
