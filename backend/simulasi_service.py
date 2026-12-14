import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent

ACTUATOR_MAP: Dict[str, Dict[str, Any]] = {
    "Aman": {"led": "hijau", "buzzer": False},
    "Waspada": {"led": "kuning", "buzzer": False},
    "Bahaya": {"led": "merah", "buzzer": True},
}

STATUS_RANK: Dict[str, int] = {
    "Aman": 0,
    "Waspada": 1,
    "Bahaya": 2,
}


def _resolve_metrics_file() -> Path:
    candidates = [
        BASE_DIR / "metrics.json",
        BASE_DIR / "models" / "metrics.json",
        BASE_DIR.parent / "metrics.json",
        BASE_DIR.parent / "models" / "metrics.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("File 'metrics.json' tidak ditemukan di direktori backend/ atau models/.")


def _load_baseline_rules() -> Dict[str, Any]:
    metrics_path = _resolve_metrics_file()
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    rules = metrics.get("best_rules_baseline_all")
    if not isinstance(rules, dict):
        raise ValueError("Key 'best_rules_baseline_all' tidak ditemukan di metrics.json.")
    return rules


def _predict_baseline(level: int, rain_adc: int, rules: Dict[str, Any]) -> str:
    min_lvl_bahaya = int(rules.get("min_lvl_bahaya", 3))
    adc_lvl2_bahaya = float(rules.get("adc_lvl2_bahaya", 1500))
    adc_lvl1_bahaya = float(rules.get("adc_lvl1_bahaya", 500))
    adc_lvl1_waspada = float(rules.get("adc_lvl1_waspada", 2500))
    adc_lvl0_waspada = float(rules.get("adc_lvl0_waspada", 1500))

    if level >= min_lvl_bahaya:
        return "Bahaya"
    if level == 2 and rain_adc <= adc_lvl2_bahaya:
        return "Bahaya"
    if level == 1 and rain_adc <= adc_lvl1_bahaya:
        return "Bahaya"
    if level >= 2:
        return "Waspada"
    if level == 1 and rain_adc <= adc_lvl1_waspada:
        return "Waspada"
    if level == 0 and rain_adc <= adc_lvl0_waspada:
        return "Waspada"
    return "Aman"


def prediksi_simulasi_realtime(
    features: Dict[str, Any],
    model: Any,
    feature_names: List[str],
) -> Dict[str, Any]:
    rules = _load_baseline_rules()

    feature_vector = np.array([[features[col] for col in feature_names]], dtype=float)
    pred_rf = str(model.predict(feature_vector)[0])

    probabilities: Dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feature_vector)[0]
        classes = [str(c) for c in model.classes_]
        probabilities = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}

    pred_baseline = _predict_baseline(
        level=int(features["level"]),
        rain_adc=int(features["rain_adc"]),
        rules=rules,
    )

    rf_rank = STATUS_RANK.get(pred_rf, 0)
    base_rank = STATUS_RANK.get(pred_baseline, 0)

    if rf_rank > base_rank:
        perbandingan = "Random Forest mendeteksi risiko lebih dini dibanding Baseline If-Else"
    elif rf_rank < base_rank:
        perbandingan = "Baseline If-Else memberikan status lebih tinggi dibanding Random Forest"
    else:
        perbandingan = "Random Forest dan Baseline If-Else memberikan status yang sama"

    return {
        "input_features": features,
        "random_forest": {
            "status": pred_rf,
            "probabilities": probabilities,
            "actuator": ACTUATOR_MAP.get(pred_rf, {"led": "kuning", "buzzer": False}),
        },
        "baseline_if_else": {
            "status": pred_baseline,
            "rules_used": rules,
            "actuator": ACTUATOR_MAP.get(pred_baseline, {"led": "kuning", "buzzer": False}),
        },
        "perbandingan": {
            "berbeda": pred_rf != pred_baseline,
            "rf_lebih_dini": rf_rank > base_rank,
            "keterangan": perbandingan,
        },
    }