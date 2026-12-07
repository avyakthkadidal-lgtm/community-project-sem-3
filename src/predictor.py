"""
Unified Predictor Service
Loads trained Gaussian Naive Bayes and Random Forest models and provides
Top-K predictions with comprehensive Explainable AI (XAI) justifications.
DSCE AIML Community Project - BCP308
"""

import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import numpy as np
import pandas as pd
from src.explainability import generate_plain_language_explanation
MODELS_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
CROP_IMAGES_DIR = os.path.join(BASE_DIR, "assets", "crops")


class CropPredictor:
    def __init__(self):
        self.rf_model = joblib.load(os.path.join(MODELS_DIR, "random_forest.pkl"))
        self.gnb_model = joblib.load(os.path.join(MODELS_DIR, "gaussian_nb.pkl"))
        self.le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))

        with open(os.path.join(MODELS_DIR, "crop_profiles.json"), "r") as f:
            self.crop_profiles = json.load(f)

        # Load feature importance weights
        feat_imp_path = os.path.join(EVAL_DIR, "feature_importance.csv")
        if os.path.exists(feat_imp_path):
            fi_df = pd.read_csv(feat_imp_path)
            self.mdi_weights = dict(zip(fi_df["Feature"], fi_df["Importance_MDI"]))
        else:
            self.mdi_weights = {
                "rainfall": 0.23,
                "humidity": 0.225,
                "K": 0.177,
                "P": 0.149,
                "N": 0.097,
                "temperature": 0.073,
                "ph": 0.050,
            }

        self.features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    def get_crop_image_path(self, crop_name: str):
        """Returns the local image file path for a predicted crop if available."""
        slug = crop_name.lower().strip()
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = os.path.join(CROP_IMAGES_DIR, f"{slug}{ext}")
            if os.path.isfile(candidate):
                return candidate
        return None

    def predict(self, input_dict: dict, model_type: str = "random_forest", top_k: int = 3) -> dict:
        """
        Executes prediction with the chosen model, returning top-k ranked crops
        accompanied by complete XAI plain-language reasoning.
        """
        # Validate and structure input DataFrame to preserve feature names
        X = pd.DataFrame([{f: float(input_dict[f]) for f in self.features}])

        if model_type == "gaussian_nb":
            model = self.gnb_model
            model_name = "Gaussian Naive Bayes (Lightweight Probabilistic Baseline)"
        elif model_type == "random_forest":
            model = self.rf_model
            model_name = "Random Forest Classifier (Ensemble MDI-Optimized)"
        else:
            # Combined: average probabilities from both models
            model = None
            model_name = "Both Models Combined (Averaged Probabilities)"

        if model_type == "combined":
            probs_nb = self.gnb_model.predict_proba(X)[0]
            probs_rf = self.rf_model.predict_proba(X)[0]
            probs = (probs_nb + probs_rf) / 2.0
        else:
            probs = model.predict_proba(X)[0]

        # Rank indices by descending probability
        top_indices = np.argsort(probs)[::-1][:top_k]

        recommendations = []
        for rank, idx in enumerate(top_indices, 1):
            crop_name = self.le.inverse_transform([idx])[0]
            prob = float(probs[idx])
            crop_profile = self.crop_profiles.get(crop_name, {})

            # Generate XAI Plain-Language Justification
            explanation = generate_plain_language_explanation(
                crop=crop_name,
                user_inputs=input_dict,
                crop_profile=crop_profile,
                model_prob=prob,
                rank=rank,
                mdi_weights=self.mdi_weights,
            )
            explanation["image_path"] = self.get_crop_image_path(crop_name)
            recommendations.append(explanation)

        return {
            "model_used": model_name,
            "inputs_provided": input_dict,
            "top_k": top_k,
            "recommendations": recommendations,
        }


# Quick sanity test
if __name__ == "__main__":
    predictor = CropPredictor()
    # Test sample resembling paddy/rice
    sample_paddy = {
        "N": 85,
        "P": 45,
        "K": 40,
        "temperature": 24.5,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.0,
    }
    result = predictor.predict(sample_paddy, model_type="random_forest", top_k=3)
    print("\n--- Model Test Prediction ---")
    print("Model:", result["model_used"])
    for r in result["recommendations"]:
        print(f"\nRank #{r['rank']}: {r['crop_display']} ({r['model_probability']}%)")
        print("  Rationale:", r["primary_justification"])
        print("  Suitability Score:", r["overall_compatibility_pct"], "%")
        print("  Regional Viability:", r["regional_viability"])
