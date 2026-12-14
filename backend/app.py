import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from simulasi_service import prediksi_simulasi_realtime

try:
    import firebase_admin
    from firebase_admin import credentials, db as firebase_db
except ImportError:
    firebase_admin = None
    credentials = None
    firebase_db = None

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("drainage-iot-api")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_rf.joblib"
FEATURES_PATH = BASE_DIR / "models" / "features.json"
FIREBASE_CRED_PATH = BASE_DIR / os.getenv("FIREBASE_CRED_PATH", "config/serviceAccountKey.json")
FIREBASE_DB_URL = os.getenv("FIREBASE_DB_URL", "").strip()

DT_DEFAULT = 5
RAIN_ADC_THRESHOLD = 3500
MAX_RAIN_INTENSITY_MM_PER_HOUR = 50.0
HISTORY_MAXLEN = 500

ACTUATOR_MAP: Dict[str, Dict[str, Any]] = {
    "Aman": {"led": "hijau", "buzzer": False},
    "Waspada": {"led": "kuning", "buzzer": False},
    "Bahaya": {"led": "merah", "buzzer": True},
}


class AppState:
    model: Any = None
    features: List[str] = []
    model_loaded: bool = False
    firebase_enabled: bool = False
    firebase_error: Optional[str] = None


app_state = AppState()


class DeviceMemory:
    def __init__(self) -> None:
        self.durasi_hujan_detik: int = 0
        self.akumulasi_hujan: float = 0.0
        self.level_window: Deque[Tuple[float, int]] = deque(maxlen=60)
        self.history: Deque[Dict[str, Any]] = deque(maxlen=HISTORY_MAXLEN)


device_states: Dict[str, DeviceMemory] = {}


def get_device_memory(device_id: str) -> DeviceMemory:
    if device_id not in device_states:
        device_states[device_id] = DeviceMemory()
    return device_states[device_id]


def load_ml_artifacts() -> None:
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model tidak ditemukan di {MODEL_PATH}")
        if not FEATURES_PATH.exists():
            raise FileNotFoundError(f"File fitur tidak ditemukan di {FEATURES_PATH}")

        app_state.model = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            raw_features = json.load(f)

        if isinstance(raw_features, dict) and "features" in raw_features:
            app_state.features = raw_features["features"]
        elif isinstance(raw_features, list):
            app_state.features = raw_features
        else:
            raise ValueError(
                "Format features.json tidak valid. Harus berupa list atau object dengan key 'features'."
            )

        app_state.model_loaded = True
        logger.info("Model ML dan features.json berhasil dimuat (%d fitur).", len(app_state.features))
    except Exception as e:
        app_state.model_loaded = False
        logger.error("Gagal memuat artefak ML: %s", e)


def init_firebase() -> None:
    if firebase_admin is None:
        app_state.firebase_enabled = False
        app_state.firebase_error = "Library firebase-admin tidak terinstal."
        logger.warning(app_state.firebase_error)
        return

    if not FIREBASE_DB_URL:
        app_state.firebase_enabled = False
        app_state.firebase_error = "FIREBASE_DB_URL kosong di environment."
        logger.warning("Mode Fallback aktif: %s", app_state.firebase_error)
        return

    if not FIREBASE_CRED_PATH.exists():
        app_state.firebase_enabled = False
        app_state.firebase_error = f"File kredensial tidak ditemukan: {FIREBASE_CRED_PATH}"
        logger.warning("Mode Fallback aktif: %s", app_state.firebase_error)
        return

    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(str(FIREBASE_CRED_PATH))
            firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
        app_state.firebase_enabled = True
        app_state.firebase_error = None
        logger.info("Firebase Realtime Database berhasil terhubung.")
    except Exception as e:
        app_state.firebase_enabled = False
        app_state.firebase_error = str(e)
        logger.warning("Gagal koneksi Firebase (Mode Fallback aktif): %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_ml_artifacts()
    init_firebase()
    yield


app = FastAPI(
    title="Malang Drainage Early Warning API",
    description="Backend IoT + Random Forest untuk prediksi risiko luapan air drainase Kota Malang.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SensorPayload(BaseModel):
    device_id: str = Field(default="esp32-malang-01", min_length=1, max_length=64)
    rain_adc: int = Field(..., ge=0, le=4095)
    xkc1: int = Field(..., ge=0, le=1)
    xkc2: int = Field(..., ge=0, le=1)
    xkc3: int = Field(..., ge=0, le=1)


class SimulasiPayload(BaseModel):
    rain_adc: int = Field(..., ge=0, le=4095)
    xkc1: int = Field(..., ge=0, le=1)
    xkc2: int = Field(..., ge=0, le=1)
    xkc3: int = Field(..., ge=0, le=1)
    level: int = Field(..., ge=0, le=3)
    laju_naik_level: float = Field(...)
    durasi_hujan_detik: int = Field(..., ge=0)
    akumulasi_hujan: float = Field(..., ge=0.0)


def compute_features(payload: SensorPayload, mem: DeviceMemory, now_ts: float) -> Dict[str, float]:
    level = int(payload.xkc1 + payload.xkc2 + payload.xkc3)

    while len(mem.level_window) > 1 and (now_ts - mem.level_window[0][0]) > 60.0:
        mem.level_window.popleft()

    if len(mem.level_window) == 0:
        laju_naik_level = 0.0
    else:
        oldest_ts, oldest_level = mem.level_window[0]
        elapsed_sec = max(now_ts - oldest_ts, float(DT_DEFAULT))
        laju_naik_level = round(((level - oldest_level) / elapsed_sec) * 60.0, 4)

    mem.level_window.append((now_ts, level))

    is_raining = payload.rain_adc < RAIN_ADC_THRESHOLD
    if is_raining:
        mem.durasi_hujan_detik += DT_DEFAULT
        rain_ratio = (RAIN_ADC_THRESHOLD - payload.rain_adc) / float(RAIN_ADC_THRESHOLD)
        intensity_mm_per_hour = max(0.0, rain_ratio * MAX_RAIN_INTENSITY_MM_PER_HOUR)
        mem.akumulasi_hujan = round(
            mem.akumulasi_hujan + (intensity_mm_per_hour * (DT_DEFAULT / 3600.0)),
            4,
        )
    else:
        mem.durasi_hujan_detik = max(0, mem.durasi_hujan_detik - DT_DEFAULT)

    return {
        "rain_adc": payload.rain_adc,
        "xkc1": payload.xkc1,
        "xkc2": payload.xkc2,
        "xkc3": payload.xkc3,
        "level": level,
        "laju_naik_level": laju_naik_level,
        "durasi_hujan_detik": mem.durasi_hujan_detik,
        "akumulasi_hujan": mem.akumulasi_hujan,
    }


def run_prediction(feature_dict: Dict[str, float]) -> Tuple[str, Dict[str, float]]:
    if not app_state.model_loaded or app_state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model ML belum dimuat. Pastikan models/model_rf.joblib dan models/features.json tersedia.",
        )

    try:
        feature_vector = np.array([[feature_dict[col] for col in app_state.features]], dtype=float)
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Fitur wajib tidak ditemukan: {e}")

    prediction = str(app_state.model.predict(feature_vector)[0])

    probabilities: Dict[str, float] = {}
    if hasattr(app_state.model, "predict_proba"):
        probs = app_state.model.predict_proba(feature_vector)[0]
        classes = [str(c) for c in app_state.model.classes_]
        probabilities = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}

    return prediction, probabilities


def sync_to_firebase(device_id: str, record: Dict[str, Any]) -> bool:
    if not app_state.firebase_enabled or firebase_db is None:
        return False

    try:
        base_ref = firebase_db.reference(f"devices/{device_id}")
        base_ref.child("latest").set(record)
        base_ref.child("history").push(record)
        return True
    except Exception as e:
        logger.warning("Gagal sinkronisasi ke Firebase (fallback ke memori lokal): %s", e)
        return False


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "Malang Drainage Early Warning API",
        "model_loaded": app_state.model_loaded,
        "features_expected": app_state.features,
        "firebase_connected": app_state.firebase_enabled,
        "firebase_note": app_state.firebase_error,
        "active_devices_in_memory": list(device_states.keys()),
    }


@app.post("/api/sensor")
def ingest_sensor_data(payload: SensorPayload):
    now_ts = time.time()
    timestamp_iso = datetime.now(timezone.utc).isoformat()
    mem = get_device_memory(payload.device_id)

    features = compute_features(payload, mem, now_ts)
    status_prediksi, probabilities = run_prediction(features)
    actuator = ACTUATOR_MAP.get(status_prediksi, {"led": "kuning", "buzzer": False})

    record = {
        "device_id": payload.device_id,
        "timestamp": timestamp_iso,
        "raw_sensor": {
            "rain_adc": payload.rain_adc,
            "xkc1": payload.xkc1,
            "xkc2": payload.xkc2,
            "xkc3": payload.xkc3,
        },
        "features": features,
        "prediction": {
            "status": status_prediksi,
            "horizon": "5 menit ke depan",
            "probabilities": probabilities,
        },
        "actuator": actuator,
    }

    firebase_synced = sync_to_firebase(payload.device_id, record)
    record["firebase_synced"] = firebase_synced
    mem.history.append(record)

    return record


@app.get("/api/latest")
def get_latest_reading(device_id: str = Query(default="esp32-malang-01")):
    mem = device_states.get(device_id)
    if mem and len(mem.history) > 0:
        return mem.history[-1]

    if app_state.firebase_enabled and firebase_db is not None:
        try:
            data = firebase_db.reference(f"devices/{device_id}/latest").get()
            if data:
                return data
        except Exception as e:
            logger.warning("Gagal membaca latest dari Firebase: %s", e)

    raise HTTPException(
        status_code=404,
        detail=f"Belum ada data sensor untuk device_id '{device_id}'.",
    )


@app.get("/api/history")
def get_sensor_history(
    device_id: str = Query(default="esp32-malang-01"),
    limit: int = Query(default=50, ge=1, le=500),
):
    mem = device_states.get(device_id)
    if mem and len(mem.history) > 0:
        items = list(mem.history)[-limit:]
        return {
            "device_id": device_id,
            "source": "memory",
            "count": len(items),
            "data": items,
        }

    if app_state.firebase_enabled and firebase_db is not None:
        try:
            raw = (
                firebase_db.reference(f"devices/{device_id}/history")
                .order_by_key()
                .limit_to_last(limit)
                .get()
            )
            if raw:
                items = list(raw.values())
                return {
                    "device_id": device_id,
                    "source": "firebase",
                    "count": len(items),
                    "data": items,
                }
        except Exception as e:
            logger.warning("Gagal membaca history dari Firebase: %s", e)

    return {
        "device_id": device_id,
        "source": "memory",
        "count": 0,
        "data": [],
    }


@app.post("/api/reset")
def reset_device_state(device_id: str = Query(default="esp32-malang-01")):
    device_states[device_id] = DeviceMemory()
    logger.info("State memori untuk device_id '%s' berhasil di-reset.", device_id)
    return {
        "status": "reset_success",
        "device_id": device_id,
        "message": "Buffer durasi_hujan_detik, akumulasi_hujan, laju_naik_level, dan riwayat lokal telah dikosongkan.",
    }


@app.post("/api/simulasi/prediksi")
def run_simulasi_prediksi(payload: SimulasiPayload):
    if not app_state.model_loaded or app_state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model ML belum dimuat. Pastikan models/model_rf.joblib dan models/features.json tersedia.",
        )

    try:
        return prediksi_simulasi_realtime(
            features=payload.model_dump(),
            model=app_state.model,
            feature_names=app_state.features,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Fitur wajib tidak ditemukan: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))