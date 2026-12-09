"""
Agro-Climatic Regions & Geospatial Metadata for Karnataka Smallholder Presets.
Maps regional presets to real coordinates and supports nearest-zone matching
when a user clicks any plot location on the interactive map.
"""

import math
from typing import Optional

DEFAULT_MAP_CENTER = (13.05, 76.60)
DEFAULT_MAP_ZOOM = 7

DEFAULT_PLOT_PARAMS = {
    "N": 80.0,
    "P": 40.0,
    "K": 40.0,
    "temperature": 25.0,
    "humidity": 80.0,
    "ph": 6.5,
    "rainfall": 180.0,
}

REGIONS = [
    {
        "id": "bengaluru_south",
        "preset_label": "📍 Bengaluru South: Peri-Urban Sandy Loam (Grapes / Papaya)",
        "short_name": "Bengaluru South",
        "subtitle": "Peri-Urban Sandy Loam (Grapes / Papaya)",
        "lat": 12.905,
        "lon": 77.485,
        "radius_m": 14000,
        "color": "#7c3aed",
        "soil_type": "Gravelly red & sandy loam",
        "params": {
            "N": 35.0,
            "P": 130.0,
            "K": 200.0,
            "temperature": 23.5,
            "humidity": 81.0,
            "ph": 6.1,
            "rainfall": 68.0,
        },
    },
    {
        "id": "kanakapura",
        "preset_label": "📍 Kanakapura Taluk: Semi-Arid Rainfed Belt (Pigeonpeas / Pulses)",
        "short_name": "Kanakapura Taluk",
        "subtitle": "Semi-Arid Rainfed Belt (Pigeonpeas / Pulses)",
        "lat": 12.546,
        "lon": 77.420,
        "radius_m": 18000,
        "color": "#d97706",
        "soil_type": "Red sandy loam (Kempu mannu)",
        "params": {
            "N": 20.0,
            "P": 65.0,
            "K": 20.0,
            "temperature": 28.5,
            "humidity": 48.0,
            "ph": 6.2,
            "rainfall": 145.0,
        },
    },
    {
        "id": "cauvery_basin",
        "preset_label": "📍 Cauvery River Basin: Wetland Irrigated (Paddy Rice / Banana)",
        "short_name": "Cauvery River Basin",
        "subtitle": "Wetland Irrigated (Paddy Rice / Banana)",
        "lat": 12.522,
        "lon": 76.895,
        "radius_m": 22000,
        "color": "#059669",
        "soil_type": "Alluvial & canal-irrigated clay loam",
        "params": {
            "N": 85.0,
            "P": 45.0,
            "K": 40.0,
            "temperature": 24.5,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 205.0,
        },
    },
    {
        "id": "coastal_laterite",
        "preset_label": "📍 Karnataka Coastal Laterite: High Rainfall (Coconut)",
        "short_name": "Coastal Karnataka",
        "subtitle": "High Rainfall Laterite (Coconut)",
        "lat": 13.100,
        "lon": 74.850,
        "radius_m": 28000,
        "color": "#0284c7",
        "soil_type": "Coastal laterite & sandy alluvial",
        "params": {
            "N": 22.0,
            "P": 18.0,
            "K": 30.0,
            "temperature": 27.2,
            "humidity": 95.0,
            "ph": 5.9,
            "rainfall": 175.0,
        },
    },
    {
        "id": "arid_dryland",
        "preset_label": "📍 Drought-Prone Dryland: Low Soil Moisture (Mothbeans / Mung)",
        "short_name": "Drought-Prone Dryland",
        "subtitle": "Low Soil Moisture (Mothbeans / Mung)",
        "lat": 14.226,
        "lon": 76.400,
        "radius_m": 28000,
        "color": "#dc2626",
        "soil_type": "Shallow arid red & black soil",
        "params": {
            "N": 15.0,
            "P": 40.0,
            "K": 20.0,
            "temperature": 29.0,
            "humidity": 45.0,
            "ph": 7.0,
            "rainfall": 48.0,
        },
    },
]

REGION_BY_ID = {r["id"]: r for r in REGIONS}
REGION_BY_PRESET = {r["preset_label"]: r for r in REGIONS}

PRESETS = {"Select a preset or customize manually...": None}
for region in REGIONS:
    PRESETS[region["preset_label"]] = region["params"]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers between two lat/lon points."""
    r_earth_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    return 2.0 * r_earth_km * math.asin(min(1.0, math.sqrt(a)))


def find_nearest_region(lat: float, lon: float) -> tuple[dict, float]:
    """Returns the closest agro-climatic region and distance in km."""
    best_region: Optional[dict] = None
    best_dist = float("inf")
    for region in REGIONS:
        dist = haversine_km(lat, lon, region["lat"], region["lon"])
        if dist < best_dist:
            best_dist = dist
            best_region = region
    assert best_region is not None
    return best_region, round(best_dist, 1)
