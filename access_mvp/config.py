from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "mvp.sqlite3"
WEB_DIR = ROOT_DIR / "web"
APP_VERSION = os.getenv("ACCESS_MVP_VERSION", "0.4.0")

HOST = os.getenv("ACCESS_MVP_HOST", "127.0.0.1")
PORT = int(os.getenv("ACCESS_MVP_PORT", "8080"))
PERCO_FEED_URL = os.getenv("PERCO_FEED_URL", "").strip()
PERCO_POLL_SECONDS = float(os.getenv("PERCO_POLL_SECONDS", "2.0"))
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "16.5"))
ROOM_FACE_MATCH_THRESHOLD = float(os.getenv("ROOM_FACE_MATCH_THRESHOLD", "13.5"))
ROOM_FACE_MIN_SIZE = int(os.getenv("ROOM_FACE_MIN_SIZE", "32"))
ROOM_FACE_MIN_QUALITY = float(os.getenv("ROOM_FACE_MIN_QUALITY", "0.35"))
ROOM_FACE_CENTER_WEIGHT = float(os.getenv("ROOM_FACE_CENTER_WEIGHT", "0.15"))
PENDING_FACE_TIMEOUT_SECONDS = int(os.getenv("PENDING_FACE_TIMEOUT_SECONDS", "15"))
QR_SIGNING_SECRET = os.getenv("QR_SIGNING_SECRET", "demo-secret-change-me").strip()
YOLO_MODEL_NAME = os.getenv("YOLO_MODEL_NAME", str(DATA_DIR / "models" / "yolov8n.pt")).strip()
YOLO_DEVICE = os.getenv("YOLO_DEVICE", "auto").strip()

PERCO_BASE_URL = os.getenv("PERCO_BASE_URL", "http://127.0.0.1").rstrip("/")
PERCO_LOGIN = os.getenv("PERCO_LOGIN", "admin").strip()
PERCO_PASSWORD = os.getenv("PERCO_PASSWORD", "Qwerty123987").strip()
PERCO_ALARM_ENABLED = os.getenv("PERCO_ALARM_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
PERCO_ALARM_URL = os.getenv("PERCO_ALARM_URL", "").strip()
PERCO_ALARM_PATH = os.getenv("PERCO_ALARM_PATH", "/api/incidents").strip()
PERCO_ALARM_CATEGORY = os.getenv("PERCO_ALARM_CATEGORY", "security_alarm").strip() or "security_alarm"
PERCO_ALARM_LOCATION = os.getenv("PERCO_ALARM_LOCATION", "servernaya").strip() or "servernaya"
PERCO_ALARM_SOURCE_LABEL = os.getenv("PERCO_ALARM_SOURCE_LABEL", "access_mvp").strip() or "access_mvp"
PERCO_ALARM_TITLE_PREFIX = os.getenv("PERCO_ALARM_TITLE_PREFIX", "").strip()
