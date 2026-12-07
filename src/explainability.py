"""
Explainable AI (XAI) Engine for Smallholder Crop Recommendation
Translates Random Forest MDI Feature Importances and Feature Distributions
into plain-language agronomic justifications for rural farmers.
DSCE AIML Community Project - BCP308
"""

FEATURE_LABELS = {
    "N": {"name": "Soil Nitrogen (N)", "unit": "kg/ha", "desc": "leaf and vegetative vigor"},
    "P": {"name": "Soil Phosphorus (P)", "unit": "kg/ha", "desc": "root development and early growth"},
    "K": {"name": "Soil Potassium (K)", "unit": "kg/ha", "desc": "disease resistance and grain/fruit filling"},
    "temperature": {"name": "Ambient Temperature", "unit": "°C", "desc": "canopy thermal tolerance"},
    "humidity": {"name": "Relative Humidity", "unit": "%", "desc": "transpiration and fungal vulnerability"},
    "ph": {"name": "Soil Reaction (pH)", "unit": "pH scale", "desc": "chemical nutrient bioavailability"},
    "rainfall": {"name": "Seasonal Rainfall", "unit": "mm", "desc": "soil moisture and irrigation demand"},
}

SIMPLE_FEATURE_LABELS = {
    "N": {"name": "Nitrogen (soil nutrient)", "short": "soil nitrogen", "unit": ""},
    "P": {"name": "Phosphorus (soil nutrient)", "short": "soil phosphorus", "unit": ""},
    "K": {"name": "Potassium (soil nutrient)", "short": "soil potassium", "unit": ""},
    "temperature": {"name": "Weather temperature", "short": "temperature", "unit": "°C"},
    "humidity": {"name": "Air humidity", "short": "air humidity", "unit": "%"},
    "ph": {"name": "Soil acidity (pH)", "short": "soil pH", "unit": ""},
    "rainfall": {"name": "Rainfall", "short": "rainfall", "unit": " mm"},
}


def evaluate_feature_match(user_val: float, stats: dict) -> dict:
    """
    Evaluates a user's soil or climate measurement against the empirical
    agronomic distribution of a crop.
    
    Returns status:
    - 'OPTIMAL': within Interquartile Range (Q1 to Q3)
    - 'SUITABLE': between 10th and 90th percentile
    - 'SLIGHTLY_LOW' / 'SLIGHTLY_HIGH': between min-P10 or P90-max
    - 'CRITICAL_LOW' / 'CRITICAL_HIGH': outside empirical range
    """
    q25 = stats["q25"]
    q75 = stats["q75"]
    p10 = stats["p10"]
    p90 = stats["p90"]
    mean = stats["mean"]
    std = max(stats["std"], 1e-4)

    # Calculate z-score distance
    z_score = abs(user_val - mean) / std

    # Calculate match percentage (100% at mean, decays with standard deviations)
    match_pct = max(10, min(100, int(100 * np.exp(-0.5 * (z_score ** 2)))))

    if q25 <= user_val <= q75:
        status = "OPTIMAL"
        status_label = "Optimal"
        simple_status = "Just right"
        badge_color = "#27ae60"  # green
        detail = "Within optimal core range"
    elif p10 <= user_val <= p90:
        status = "SUITABLE"
        status_label = "Suitable"
        simple_status = "Good"
        badge_color = "#2980b9"  # blue
        detail = "Within acceptable tolerance window"
    elif user_val < p10:
        if user_val < stats["min"]:
            status = "CRITICAL_LOW"
            status_label = "Deficient"
            simple_status = "Too low"
            badge_color = "#c0392b"  # red
            detail = f"Below recorded minimum ({stats['min']})"
        else:
            status = "SLIGHTLY_LOW"
            status_label = "Sub-optimal (Low)"
            simple_status = "A bit low"
            badge_color = "#e67e22"  # orange
            detail = f"Slightly below standard quartile ({q25})"
    else:
        if user_val > stats["max"]:
            status = "CRITICAL_HIGH"
            status_label = "Excessive"
            simple_status = "Too high"
            badge_color = "#c0392b"  # red
            detail = f"Exceeds recorded maximum ({stats['max']})"
        else:
            status = "SLIGHTLY_HIGH"
            status_label = "Sub-optimal (High)"
            simple_status = "A bit high"
            badge_color = "#e67e22"  # orange
            detail = f"Slightly above standard quartile ({q75})"

    return {
        "status": status,
        "status_label": status_label,
        "simple_status": simple_status,
        "badge_color": badge_color,
        "detail": detail,
        "match_pct": match_pct,
        "user_value": user_val,
        "optimal_range": f"{q25} - {q75}",
        "full_tolerance": f"{p10} - {p90}",
    }


import numpy as np


def generate_plain_language_explanation(
    crop: str,
    user_inputs: dict,
    crop_profile: dict,
    model_prob: float,
    rank: int,
    mdi_weights: dict = None,
) -> dict:
    """
    Generates rule-based plain-language explanations tailored for marginal smallholders,
    combining MDI importance, agronomic tolerances, and regional recommendations.
    """
    if mdi_weights is None:
        mdi_weights = {
            "rainfall": 0.23,
            "humidity": 0.225,
            "K": 0.177,
            "P": 0.149,
            "N": 0.097,
            "temperature": 0.073,
            "ph": 0.050,
        }

    feat_stats = crop_profile.get("features", {})
    metadata = crop_profile.get("metadata", {})

    evaluated_features = {}
    optimal_drivers = []
    suboptimal_factors = []
    weighted_scores = []

    for feat, val in user_inputs.items():
        if feat in feat_stats:
            stats = feat_stats[feat]
            eval_res = evaluate_feature_match(float(val), stats)
            eval_res["mdi_weight"] = mdi_weights.get(feat, 0.14)
            label_info = FEATURE_LABELS.get(feat, {"name": feat, "unit": ""})
            eval_res["feature_name"] = label_info["name"]
            eval_res["unit"] = label_info["unit"]
            eval_res["feature_desc"] = label_info["desc"]

            evaluated_features[feat] = eval_res
            weighted_scores.append(eval_res["match_pct"] * eval_res["mdi_weight"])

            if eval_res["status"] in ["OPTIMAL", "SUITABLE"]:
                optimal_drivers.append((feat, eval_res["match_pct"], eval_res["mdi_weight"]))
            else:
                suboptimal_factors.append((feat, eval_res["status"], eval_res["match_pct"]))

    # Sort drivers by (MDI weight * match_pct) descending
    optimal_drivers.sort(key=lambda x: x[1] * x[2], reverse=True)

    # Overall agronomic compatibility score (0 - 100%)
    overall_compatibility = int(sum(weighted_scores) / sum(mdi_weights.values()))

    # Build Plain-Language Rationale conforming to synopsis examples:
    # e.g., "Recommended because your soil nitrogen level of 85 kg/ha and rainfall of 202 mm match optimal paddy cultivation parameters"
    crop_display = crop.capitalize()
    sci_name = metadata.get("scientific_name", "")
    crop_title = f"{crop_display} ({sci_name})" if sci_name else crop_display

    top_reasons = []
    simple_reasons = []
    for feat, _, _ in optimal_drivers[:3]:
        lbl = FEATURE_LABELS[feat]["name"]
        u = FEATURE_LABELS[feat]["unit"]
        user_v = user_inputs[feat]
        top_reasons.append(f"{lbl.lower()} of {user_v} {u}")

        s_info = SIMPLE_FEATURE_LABELS.get(feat, {"short": feat, "unit": ""})
        simple_reasons.append(f"{s_info['short']} ({user_v}{s_info['unit']})")

    if top_reasons:
        if len(top_reasons) == 1:
            reasons_str = top_reasons[0]
            simple_reasons_str = simple_reasons[0]
        elif len(top_reasons) == 2:
            reasons_str = f"{top_reasons[0]} and {top_reasons[1]}"
            simple_reasons_str = f"{simple_reasons[0]} and {simple_reasons[1]}"
        else:
            reasons_str = f"{top_reasons[0]}, {top_reasons[1]}, and {top_reasons[2]}"
            simple_reasons_str = f"{simple_reasons[0]}, {simple_reasons[1]}, and {simple_reasons[2]}"
        primary_justification = (
            f"Recommended as Rank #{rank} because your {reasons_str} "
            f"strictly align with optimal {crop_display.lower()} growth thresholds."
        )
        simple_justification = (
            f"{crop_display} is a great fit for your conditions! Your {simple_reasons_str} "
            f"are right in the sweet spot for {crop_display.lower()}."
        )
    else:
        primary_justification = (
            f"Recommended as Rank #{rank} based on overall probabilistic multi-factor agro-climatic compatibility "
            f"({model_prob*100:.1f}% confidence)."
        )
        simple_justification = (
            f"Based on your overall soil and weather numbers, {crop_display.lower()} is one of the "
            f"better-matching crops ({model_prob*100:.0f}% match)."
        )

    # Agronomic Actionable Advice
    advisories = []
    simple_advisories = []
    if suboptimal_factors:
        for feat, status, _ in suboptimal_factors:
            lbl = FEATURE_LABELS[feat]["name"]
            user_v = user_inputs[feat]
            q25 = feat_stats[feat]["q25"]
            q75 = feat_stats[feat]["q75"]
            u = FEATURE_LABELS[feat]["unit"]
            s_info = SIMPLE_FEATURE_LABELS.get(feat, {"short": feat, "unit": ""})
            s_short = s_info["short"]
            s_u = s_info["unit"]
            if "LOW" in status:
                advisories.append(
                    f"Notice: {lbl} ({user_v} {u}) is below ideal ({q25} - {q75} {u}). "
                    f"Consider supplementary farmyard manure or tailored basal application."
                )
                simple_advisories.append(
                    f"Your {s_short} is a bit low ({user_v}{s_u}; best is around {q25}–{q75}{s_u}). "
                    f"Adding natural compost or a little extra fertilizer can help."
                )
            elif "HIGH" in status:
                advisories.append(
                    f"Notice: {lbl} ({user_v} {u}) exceeds target ({q25} - {q75} {u}). "
                    f"Avoid additional chemical dressing to prevent nutrient toxicity and save input costs."
                )
                simple_advisories.append(
                    f"Your {s_short} is already plenty ({user_v}{s_u}; best is around {q25}–{q75}{s_u}). "
                    f"Skip extra fertilizer here to save money."
                )
    else:
        advisories.append(
            "Balanced Plot Ecology: All major soil nutrients (N-P-K), pH, and climate indices fall comfortably inside the primary quartile envelope for this crop."
        )
        simple_advisories.append(
            "Everything looks balanced! Your soil nutrients, pH, and weather are already in a good range — no extra adjustments needed."
        )

    # Fertilizer & Water Conservation Advice (Relevance to UN SDG 2.3)
    water_intensity = metadata.get("water_intensity", "Moderate")
    water_lower = water_intensity.lower()
    water_guidance = ""
    if water_intensity in ["Low (Drought-hardy)", "Low", "Very Low (Arid)"]:
        water_guidance = (
            f"Groundwater Conservation Impact: {crop_display} is drought-hardy requiring only {metadata.get('water_req_mm', '350-500 mm')}. "
            f"Planting this cultivar conserves precious borewell water in dry Karnataka belts, saving up to 400,000 liters per hectare."
        )
    elif water_intensity in ["High", "Very High"]:
        water_guidance = (
            f"Irrigation Alert: {crop_display} requires substantial moisture ({metadata.get('water_req_mm', '1200+ mm')}). "
            f"Ensure reliable drip irrigation or canal supply before planting to avoid mid-season moisture stress."
        )
    else:
        water_guidance = (
            f"Moisture Management: {crop_display} has moderate water requirements ({metadata.get('water_req_mm', '500-800 mm')}). "
            f"Micro-sprinkler or alternate-furrow irrigation can further cut seasonal water consumption by 25%."
        )

    if "high" in water_lower:
        simple_water = (
            f"{crop_display} needs plenty of water — make sure you have regular watering or drip irrigation ready so the plants don't dry out."
        )
    elif "low" in water_lower and "moderate" not in water_lower:
        simple_water = (
            f"{crop_display} needs very little water — it handles dry weather well and helps save groundwater."
        )
    else:
        simple_water = (
            f"{crop_display} needs a moderate amount of water — normal seasonal rain or light watering is enough."
        )

    if model_prob >= 0.70:
        simple_fit_label = "Great fit"
    elif model_prob >= 0.35:
        simple_fit_label = "Good option"
    else:
        simple_fit_label = "Possible option"

    return {
        "crop": crop,
        "crop_display": crop_display,
        "scientific_name": sci_name,
        "category": metadata.get("category", "Field Crop"),
        "rank": rank,
        "model_probability": round(model_prob * 100, 1),
        "overall_compatibility_pct": overall_compatibility,
        "primary_justification": primary_justification,
        "advisories": advisories,
        "water_guidance": water_guidance,
        "simple_fit_label": simple_fit_label,
        "simple_justification": simple_justification,
        "simple_advisories": simple_advisories,
        "simple_water": simple_water,
        "season_karnataka": metadata.get("season_karnataka", "Kharif / Rabi"),
        "soil_suitability": metadata.get("soil_suitability", "Loamy soil"),
        "regional_viability": metadata.get(
            "bengaluru_kanakapura_viability",
            "Adapted to southern dry zone agro-climatic conditions."
        ),
        "feature_evaluations": evaluated_features,
    }
