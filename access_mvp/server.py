from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any
import numpy as np
import qrcode
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from access_mvp.config import (
    APP_VERSION,
    DB_PATH,
    FACE_MATCH_THRESHOLD,
    HOST,
    PENDING_FACE_TIMEOUT_SECONDS,
    PERCO_ALARM_ENABLED,
    PERCO_ALARM_CATEGORY,
    PERCO_ALARM_LOCATION,
    PERCO_ALARM_SOURCE_LABEL,
    PERCO_ALARM_TITLE_PREFIX,
    PERCO_BASE_URL,
    PORT,
    QR_SIGNING_SECRET,
    ROOM_FACE_MATCH_THRESHOLD,
    ROOM_FACE_MIN_QUALITY,
    ROOM_FACE_MIN_SIZE,
    WEB_DIR,
)
from access_mvp.perco import PercoPoller
from access_mvp.perco_api import PercoApiClient
from access_mvp.storage import Storage, json_serial, utc_now
from access_mvp.vision import (
    assess_reference_quality_from_data_url,
    assess_reference_quality_from_image_bytes,
    compare_fingerprints,
    detect_people_from_data_url,
    decode_qr_from_data_url,
    detect_face_candidates_from_rgb,
    extract_face_fingerprint_from_crop,
    extract_primary_face_fingerprint_from_data_url,
    extract_primary_face_fingerprint_from_image_bytes,
    data_url_to_rgb,
    validate_fingerprint,
    yolo_status,
)

ROOM_MISMATCH_STABILITY = 3
storage = Storage(DB_PATH)
perco_client = PercoApiClient()
app = FastAPI(title="Код доступа MVP", version=APP_VERSION)
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")
poller = PercoPoller(on_event=lambda item: handle_polled_perco_event(item), on_error=lambda message: handle_polled_perco_error(message))


class EmployeeCreate(BaseModel):
    name: str = Field(min_length=2)
    card_id: str = Field(min_length=3)


class EmployeeEnroll(BaseModel):
    employee_id: int
    snapshot_data_url: str = Field(min_length=32)


class AccessVerify(BaseModel):
    employee_id: int | None = None
    card_id: str | None = None
    direction: str = "entry"
    snapshot_data_url: str = ""
    timestamp: str = Field(default_factory=utc_now)
    notes: str = ""
    event_id: str | None = None
    door_id: str | None = None
    access_result: str = "granted"


class PercoEventIn(BaseModel):
    event_id: str = Field(min_length=3)
    occurred_at: str = Field(default_factory=utc_now)
    employee_id: int | None = None
    card_id: str | None = None
    door_id: str | None = None
    direction: str
    access_result: str = "granted"
    snapshot_data_url: str = ""
    notes: str = ""
    source_payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_identity(self) -> "PercoEventIn":
        if not self.employee_id and not self.card_id:
            raise ValueError("employee_id or card_id is required")
        return self


class RoomObservationIn(BaseModel):
    camera_id: str = Field(default="room-main", min_length=1)
    observed_at: str = Field(default_factory=utc_now)
    people_count: int = Field(ge=0)
    track_count: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    snapshot_data_url: str = ""
    source_payload: dict[str, Any] = Field(default_factory=dict)


class RoomUpdate(BaseModel):
    people_count: int = Field(ge=0)
    snapshot_data_url: str = Field(min_length=32)


class CardPresented(BaseModel):
    card_id: str = Field(min_length=1)
    source: str = "door_qr_demo"
    reader_id: str = "door-camera-1"
    timestamp: str = Field(default_factory=utc_now)
    direction: str = "entry"


class PendingFaceVerify(BaseModel):
    snapshot_data_url: str = Field(min_length=32)
    timestamp: str = Field(default_factory=utc_now)
    attempt_id: int | None = None


class FrameScanIn(BaseModel):
    snapshot_data_url: str = Field(min_length=32)
    direction: str = "entry"
    reader_id: str = "door-camera-1"
    source: str = "door_qr_demo"
    timestamp: str = Field(default_factory=utc_now)


class RoomAnalyzeIn(BaseModel):
    camera_id: str = Field(default="room-main", min_length=1)
    snapshot_data_url: str = Field(min_length=32)
    observed_at: str = Field(default_factory=utc_now)


def iso_after(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def room_monitor_state() -> dict[str, Any]:
    return storage.get_state("room_monitor", {"people_count": 0, "snapshot_data_url": "", "mismatch_active": False, "mismatch_streak": 0, "low_count_streak": 0, "last_observed_at": ""})


def perco_status_state() -> dict[str, Any]:
    default = {
        "base_url": PERCO_BASE_URL,
        "last_sync_at": "",
        "last_error": "",
        "staff_count": 0,
        "device_count": 0,
        "auth_ok": False,
        "alarm_enabled": PERCO_ALARM_ENABLED,
        "alarm_last_sync_at": "",
        "alarm_last_error": "",
        "alarm_last_payload_preview": {},
        "alarm_last_response_preview": {},
        "alarm_target": "",
    }
    return {**default, **storage.get_state("perco_api", default)}


def reference_diagnostics_state() -> dict[str, Any]:
    return storage.get_state("reference_diagnostics", {"items": {}})


def room_face_config_payload() -> dict[str, Any]:
    return {
        "match_threshold": ROOM_FACE_MATCH_THRESHOLD,
        "min_face_size": ROOM_FACE_MIN_SIZE,
        "min_quality": ROOM_FACE_MIN_QUALITY,
    }


def perco_alarm_config_payload() -> dict[str, Any]:
    return {
        "category": PERCO_ALARM_CATEGORY,
        "location": PERCO_ALARM_LOCATION,
        "source_label": PERCO_ALARM_SOURCE_LABEL,
        "title_prefix": PERCO_ALARM_TITLE_PREFIX,
    }


def perco_alarm_title(incident_type: str) -> str:
    titles = {
        "unknown_person_in_room": "Посторонний в серверной",
        "unexpected_person_inside": "Лишний человек в серверной",
        "person_left_inside": "Человек остался в серверной",
        "face_mismatch": "Несовпадение лица",
        "face_not_detected": "Лицо не распознано",
        "unknown_card": "Неизвестная карта",
        "double_entry": "Повторный вход",
        "exit_without_entry": "Выход без входа",
        "perco_sync_error": "Ошибка связи с PERCo",
        "no_reference": "Нет эталона лица",
    }
    title = titles.get(incident_type, "Тревога безопасности")
    return f"{PERCO_ALARM_TITLE_PREFIX} {title}".strip() if PERCO_ALARM_TITLE_PREFIX else title


def perco_alarm_priority(severity: str) -> str:
    return {"high": "critical", "medium": "warning", "low": "info"}.get(severity, severity or "warning")


def build_perco_alarm_payload(incident: dict[str, Any], active: bool) -> dict[str, Any]:
    details = _incident_details(incident)
    timestamp = utc_now()
    payload = {
        "alarm_id": f"incident-{incident['id']}",
        "incident_id": incident["id"],
        "incident_type": incident["incident_type"],
        "severity": incident["severity"],
        "priority": perco_alarm_priority(str(incident.get("severity") or "")),
        "category": PERCO_ALARM_CATEGORY,
        "panel_code": PERCO_ALARM_CATEGORY,
        "location": PERCO_ALARM_LOCATION,
        "source_system": PERCO_ALARM_SOURCE_LABEL,
        "title": perco_alarm_title(str(incident.get("incident_type") or "")),
        "message": incident["message"],
        "operator_text": incident["message"],
        "state": "active" if active else "cleared",
        "active": active,
        "timestamp": timestamp,
        "raised_at": incident.get("timestamp") or timestamp,
        "cleared_at": "" if active else timestamp,
        "snapshot_data_url": incident.get("snapshot_data_url") or "",
        "details": details,
        "panel": {
            "code": PERCO_ALARM_CATEGORY,
            "location": PERCO_ALARM_LOCATION,
            "title": perco_alarm_title(str(incident.get("incident_type") or "")),
        },
        "legacy": {
            "source": PERCO_ALARM_SOURCE_LABEL,
            "incident_id": incident["id"],
            "incident_type": incident["incident_type"],
            "severity": incident["severity"],
        },
    }
    return payload


def set_reference_diagnostic(employee_id: int, *, is_weak: bool, reason: str = "", quality: float | None = None) -> None:
    state = reference_diagnostics_state()
    items = state.setdefault("items", {})
    key = str(employee_id)
    if is_weak:
        items[key] = {"is_weak": True, "reason": reason, "quality": quality, "updated_at": utc_now()}
    else:
        items.pop(key, None)
    storage.set_state("reference_diagnostics", state)


def weak_reference_employee_ids() -> list[int]:
    items = reference_diagnostics_state().get("items", {})
    result: list[int] = []
    if isinstance(items, dict):
        for key, value in items.items():
            if isinstance(value, dict) and value.get("is_weak"):
                try:
                    result.append(int(key))
                except ValueError:
                    continue
    return sorted(result)


def employee_payload(employee: dict[str, Any]) -> dict[str, Any]:
    perco_payload = json.loads(employee.get("perco_payload_json") or "{}")
    photo_path = str(perco_payload.get("photo") or "").strip()
    if photo_path and not photo_path.startswith("http"):
        photo_path = f"{PERCO_BASE_URL}{'' if photo_path.startswith('/') else '/'}{photo_path}"
    
    fingerprint_raw = employee.get("fingerprint_json")
    has_ref = bool(fingerprint_raw)
    fingerprint_version = "unknown"
    if fingerprint_raw:
        try:
            fp_list = json.loads(fingerprint_raw)
            if isinstance(fp_list, list):
                if len(fp_list) == 272:
                    fingerprint_version = "2 (Spatial LBP)"
                elif len(fp_list) == 576:
                    fingerprint_version = "1 (Legacy Pixel-wise)"
                else:
                    fingerprint_version = f"custom ({len(fp_list)})"
        except Exception:
            pass

    reference_source = "perco" if employee.get("source") == "perco" and has_ref else "missing"
    if employee.get("source") != "perco" and has_ref:
        reference_source = "local"
    
    weak_refs = set(weak_reference_employee_ids())
    return {
        "id": employee["id"],
        "name": employee["name"],
        "card_id": employee["card_id"],
        "has_reference": has_ref,
        "has_local_fingerprint": has_ref, # In our current logic, fingerprint in DB is what we use
        "fingerprint_version": fingerprint_version,
        "reference_is_weak": int(employee["id"]) in weak_refs,
        "reference_snapshot": employee.get("reference_snapshot") or "",
        "reference_source": reference_source,
        "photo_url": photo_path,
        "source": employee.get("source", "local"),
        "perco_staff_id": employee.get("perco_staff_id"),
        "qr_url": f"/api/employees/{employee['id']}/qr",
    }


def presence_payload(item: dict[str, Any]) -> dict[str, Any]:
    return {"employee_id": item["employee_id"], "employee_name": item["employee_name"], "card_id": item["card_id"], "entered_at": item["entered_at"], "last_event_id": item["last_event_id"], "last_door_id": item["last_door_id"], "updated_at": item["updated_at"]}


def pending_payload(item: dict[str, Any] | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {"id": item["id"], "employee_id": item["employee_id"], "employee_name": item["employee_name"], "card_id": item["card_id"], "direction": item["direction"], "source": item["source"], "reader_id": item["reader_id"], "status": item["status"], "created_at": item["created_at"], "expires_at": item["expires_at"], "completed_at": item["completed_at"], "notes": item["notes"] or ""}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def sign_qr_payload(employee: dict[str, Any]) -> str:
    payload = {
        "v": 1,
        "employee_id": employee["id"],
        "perco_staff_id": employee.get("perco_staff_id"),
        "card_id": employee["card_id"],
        "issued_at": utc_now(),
    }
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=json_serial).encode("utf-8")
    signature = hmac.new(QR_SIGNING_SECRET.encode("utf-8"), payload_json, hashlib.sha256).digest()
    return f"{_b64url(payload_json)}.{_b64url(signature)}"


def verify_qr_token(token: str) -> dict[str, Any]:
    try:
        payload_part, signature_part = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Malformed QR payload") from exc
    payload_bytes = _b64url_decode(payload_part)
    provided = _b64url_decode(signature_part)
    expected = hmac.new(QR_SIGNING_SECRET.encode("utf-8"), payload_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=400, detail="Invalid QR signature")
    data = json.loads(payload_bytes.decode("utf-8"))
    if not isinstance(data, dict) or "card_id" not in data:
        raise HTTPException(status_code=400, detail="Invalid QR payload")
    return data


def create_incident_once(incident_type: str, severity: str, message: str, snapshot_data_url: str = "", details: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if storage.get_active_incident(incident_type) is not None:
        return None
    incident = storage.create_incident(incident_type=incident_type, severity=severity, message=message, snapshot_data_url=snapshot_data_url, details=details)
    publish_incident_state(incident, active=True)
    return incident


def close_incident(incident_type: str) -> None:
    incident = storage.get_active_incident(incident_type)
    if incident is not None:
        storage.deactivate_active_incident_type(incident_type)
        publish_incident_state(incident, active=False)


def close_all_active_incidents() -> None:
    seen_types: set[str] = set()
    for incident in storage.list_active_incidents():
        incident_type = str(incident.get("incident_type") or "")
        if incident_type and incident_type not in seen_types:
            close_incident(incident_type)
            seen_types.add(incident_type)


def create_incident(
    incident_type: str,
    severity: str,
    message: str,
    snapshot_data_url: str = "",
    details: dict[str, Any] | None = None,
    *,
    is_active: bool = True,
) -> dict[str, Any]:
    incident = storage.create_incident(
        incident_type=incident_type,
        severity=severity,
        message=message,
        snapshot_data_url=snapshot_data_url,
        details=details,
        is_active=is_active,
    )
    if is_active:
        publish_incident_state(incident, active=True)
    return incident


def _incident_details(incident: dict[str, Any]) -> dict[str, Any]:
    raw = incident.get("details_json")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def publish_incident_state(incident: dict[str, Any], active: bool) -> None:
    if not PERCO_ALARM_ENABLED or incident.get("incident_type") == "perco_alarm_sync_error":
        return
    payload = build_perco_alarm_payload(incident, active)
    payload_preview = {
        "alarm_id": payload["alarm_id"],
        "title": payload["title"],
        "category": payload["category"],
        "location": payload["location"],
        "state": payload["state"],
        "priority": payload["priority"],
        "incident_type": payload["incident_type"],
    }
    try:
        response = perco_client.push_alarm_state(payload)
        state = perco_status_state()
        state["alarm_enabled"] = True
        state["alarm_last_sync_at"] = utc_now()
        state["alarm_last_error"] = ""
        state["alarm_last_payload_preview"] = payload_preview
        state["alarm_last_response_preview"] = response if isinstance(response, dict) else {"value": str(response)}
        state["alarm_target"] = perco_client.alarm_target()
        storage.set_state("perco_api", state)
        if incident.get("incident_type") != "perco_sync_error":
            close_incident("perco_alarm_sync_error")
    except Exception as exc:
        state = perco_status_state()
        state["alarm_enabled"] = True
        state["alarm_last_error"] = str(exc)
        state["alarm_last_payload_preview"] = payload_preview
        try:
            state["alarm_target"] = perco_client.alarm_target()
        except Exception:
            state["alarm_target"] = ""
        storage.set_state("perco_api", state)
        if incident.get("incident_type") != "perco_alarm_sync_error":
            create_incident_once("perco_alarm_sync_error", "medium", f"PERCo alarm sync error: {exc}")


def list_inside_people() -> list[dict[str, Any]]:
    return [presence_payload(item) for item in storage.list_presence(inside_only=True)]


def system_status() -> dict[str, Any]:
    room = room_monitor_state()
    storage.expire_pending_attempts()
    inside_people = list_inside_people()
    active_incidents = storage.list_active_incidents()[:20]
    latest_event = storage.list_events(limit=1)
    latest_observation = storage.list_room_observations(limit=1)
    detector = yolo_status()
    employees = storage.list_employees()
    reference_count = sum(1 for employee in employees if employee.get("fingerprint_json"))
    weak_refs = weak_reference_employee_ids()
    return {
        "app_version": APP_VERSION,
        "system_label": "Тревога" if active_incidents else "Норма",
        "inside_people": inside_people,
        "skud_inside_count": len(inside_people),
        "room_people_count": int(room.get("people_count", 0)),
        "room_snapshot_data_url": room.get("snapshot_data_url", ""),
        "room_last_observed_at": room.get("last_observed_at", ""),
        "room_mismatch_streak": int(room.get("mismatch_streak", 0)),
        "room_low_count_streak": int(room.get("low_count_streak", 0)),
        "active_incidents": active_incidents,
        "latest_event": latest_event[0] if latest_event else None,
        "latest_room_observation": latest_observation[0] if latest_observation else None,
        "pending_attempt": pending_payload(storage.get_active_pending_attempt()),
        "perco_status": perco_status_state(),
        "perco_alarm_config": perco_alarm_config_payload(),
        "detector": detector,
        "reference_coverage": {"ready": reference_count, "total": len(employees)},
        "weak_reference_employee_ids": weak_refs,
        "room_face_config": room_face_config_payload(),
        "updated_at": utc_now(),
    }


def health_payload() -> dict[str, Any]:
    return {
        "status": "ok",
        "app_version": APP_VERSION,
        "features": {
            "server_qr_scan": True,
            "room_analyze_frame": True,
            "signed_qr": True,
            "perco_reference_sync": True,
        },
        "detector": yolo_status(),
        "perco": perco_status_state(),
        "perco_alarm_config": perco_alarm_config_payload(),
        "room_face_config": room_face_config_payload(),
    }


def resolve_employee(employee_id: int | None, card_id: str | None) -> dict[str, Any] | None:
    employee = storage.get_employee(employee_id) if employee_id else None
    if employee is None and card_id:
        employee = storage.get_employee_by_card(card_id)
    return employee


def first_identifier(values: Any) -> str | None:
    if not isinstance(values, list):
        return None
    for item in values:
        if isinstance(item, str) and item.strip():
            return item.strip()
        if isinstance(item, dict):
            for key in ("value", "code", "number", "identifier", "barcode", "uid", "id"):
                value = item.get(key)
                if value is not None and str(value).strip():
                    return str(value).strip()
    return None


def full_name_from_perco(detail: dict[str, Any], summary: dict[str, Any]) -> str:
    parts = [str(detail.get("last_name", "")).strip(), str(detail.get("first_name", "")).strip(), str(detail.get("middle_name", "")).strip()]
    name = " ".join(part for part in parts if part)
    return name or str(summary.get("name", f"PERCo staff {detail.get('id', 'unknown')}")).strip()


def canonical_card_id(detail: dict[str, Any], summary: dict[str, Any]) -> str:
    for key in ("identifier", "barcode"):
        value = first_identifier(detail.get(key))
        if value:
            return value
    return f"PERCO-STAFF-{detail.get('id') or summary.get('id')}"


def sync_perco_staff() -> dict[str, Any]:
    try:
        staff_items = perco_client.list_staff()
        synced = 0
        for summary in staff_items:
            staff_id = int(summary["id"])
            detail = perco_client.get_staff(staff_id)
            employee = storage.upsert_perco_employee(
                perco_staff_id=staff_id,
                name=full_name_from_perco(detail, summary),
                card_id=canonical_card_id(detail, summary),
                perco_payload=detail,
            )
            photo_path = str(detail.get("photo") or "").strip()
            if photo_path:
                if not photo_path.startswith("/"):
                    photo_path = f"/{photo_path}"
                try:
                    photo_bytes = perco_client.request_bytes(photo_path)
                    reference_quality = assess_reference_quality_from_image_bytes(photo_bytes)
                    if reference_quality["ok"]:
                        fingerprint = extract_primary_face_fingerprint_from_image_bytes(photo_bytes)
                        storage.set_employee_reference(employee["id"], fingerprint, f"{PERCO_BASE_URL}{photo_path}")
                        set_reference_diagnostic(employee["id"], is_weak=False)
                    else:
                        set_reference_diagnostic(
                            employee["id"],
                            is_weak=True,
                            reason=str(reference_quality.get("reason") or "low_quality"),
                            quality=float(reference_quality.get("quality") or 0.0),
                        )
                except Exception:
                    pass
            synced += 1
        try:
            device_count = len(perco_client.list_devices())
        except Exception:
            device_count = 0
        current = perco_status_state()
        state = {
            "base_url": PERCO_BASE_URL,
            "last_sync_at": utc_now(),
            "last_error": "",
            "staff_count": synced,
            "device_count": device_count,
            "auth_ok": True,
            "alarm_enabled": current.get("alarm_enabled", PERCO_ALARM_ENABLED),
            "alarm_last_sync_at": current.get("alarm_last_sync_at", ""),
            "alarm_last_error": current.get("alarm_last_error", ""),
        }
        storage.set_state("perco_api", state)
        close_incident("perco_sync_error")
        return state
    except Exception as exc:
        state = perco_status_state()
        state["last_error"] = str(exc)
        state["auth_ok"] = False
        storage.set_state("perco_api", state)
        create_incident_once("perco_sync_error", "medium", f"PERCo API sync error: {exc}")
        raise


def refresh_room_mismatch(context: str = "room_observation") -> None:
    room = room_monitor_state()
    inside_people = list_inside_people()
    skud_inside_count = len(inside_people)
    room_count = int(room.get("people_count", 0))
    mismatch_streak = int(room.get("mismatch_streak", 0))
    low_count_streak = int(room.get("low_count_streak", 0))
    if room_count > skud_inside_count:
        mismatch_streak += 1
    else:
        mismatch_streak = 0
    low_count_streak = 0
    room["mismatch_streak"] = mismatch_streak
    room["low_count_streak"] = low_count_streak
    room["mismatch_active"] = mismatch_streak >= ROOM_MISMATCH_STABILITY or low_count_streak >= ROOM_MISMATCH_STABILITY
    storage.set_state("room_monitor", room)
    if mismatch_streak >= ROOM_MISMATCH_STABILITY:
        incident_type = "person_left_inside" if skud_inside_count == 0 else "unexpected_person_inside"
        reason = "tailgating_suspected" if context.endswith("_entry") and skud_inside_count > 0 else "count_mismatch"
        create_incident_once(incident_type, "high", f"В помещении обнаружено {room_count} чел., а по СКУД должно быть {skud_inside_count}.", room.get("snapshot_data_url", ""), {"room_people_count": room_count, "skud_inside_count": skud_inside_count, "inside_people": inside_people, "reason": reason, "context": context})
    else:
        close_incident("unexpected_person_inside")
        close_incident("person_left_inside")
    close_incident("presence_mismatch_low_count")


def update_presence_from_event(event: dict[str, Any]) -> None:
    employee_id = event.get("employee_id")
    if not employee_id or event["decision"] != "confirmed":
        return
    existing = storage.get_presence(employee_id)
    if event["direction"] == "entry":
        if existing and existing["inside"]:
            create_incident_once("double_entry", "medium", f"Повторный вход без выхода для {event['employee_name']}.", event.get("snapshot_data_url", "") or "", {"employee_id": employee_id, "employee_name": event["employee_name"], "last_event_id": existing.get("last_event_id"), "new_event_id": event["id"]})
            return
        storage.set_presence(employee_id=employee_id, employee_name=event["employee_name"] or f"employee-{employee_id}", card_id=event.get("card_id"), inside=True, entered_at=event["timestamp"], last_event_id=event["id"], last_door_id=event.get("door_id"))
        close_incident("exit_without_entry")
        return
    if existing is None or not existing["inside"]:
        create_incident_once("exit_without_entry", "medium", f"Зафиксирован выход без активного входа для {event['employee_name']}.", event.get("snapshot_data_url", "") or "", {"employee_id": employee_id, "employee_name": event["employee_name"], "event_id": event["id"]})
        return
    storage.set_presence(employee_id=employee_id, employee_name=event["employee_name"] or existing["employee_name"], card_id=event.get("card_id"), inside=False, entered_at=None, last_event_id=event["id"], last_door_id=event.get("door_id"))
    close_incident("double_entry")


def process_access_event(payload: AccessVerify, source: str, raw_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload.direction not in {"entry", "exit"}:
        raise HTTPException(status_code=400, detail="direction must be entry or exit")
    if payload.access_result not in {"granted", "denied"}:
        raise HTTPException(status_code=400, detail="access_result must be granted or denied")
    employee = resolve_employee(payload.employee_id, payload.card_id)
    card_id = payload.card_id or (employee["card_id"] if employee else None)
    base_notes = payload.notes.strip()
    if employee is None:
        event = storage.create_event(external_event_id=payload.event_id, timestamp=payload.timestamp, direction=payload.direction, source=source, employee_id=None, employee_name=None, card_id=card_id, door_id=payload.door_id, access_result=payload.access_result, decision="rejected", face_status="unknown_card", face_score=None, confidence=None, snapshot_data_url=payload.snapshot_data_url, notes=base_notes or "Карта не найдена в локальном справочнике.", raw_payload=raw_payload)
        create_incident_once("unknown_card", "medium", f"Неизвестная карта {card_id or '<пусто>'}.", payload.snapshot_data_url, {"card_id": card_id, "source": source, "door_id": payload.door_id})
        return event
    if payload.access_result == "denied":
        return storage.create_event(external_event_id=payload.event_id, timestamp=payload.timestamp, direction=payload.direction, source=source, employee_id=employee["id"], employee_name=employee["name"], card_id=employee["card_id"], door_id=payload.door_id, access_result=payload.access_result, decision="rejected", face_status="access_denied", face_score=None, confidence=None, snapshot_data_url=payload.snapshot_data_url, notes=base_notes or "PERCo отклонил попытку доступа.", raw_payload=raw_payload)
    if payload.snapshot_data_url:
        if not employee.get("fingerprint_json"):
            event = storage.create_event(external_event_id=payload.event_id, timestamp=payload.timestamp, direction=payload.direction, source=source, employee_id=employee["id"], employee_name=employee["name"], card_id=employee["card_id"], door_id=payload.door_id, access_result=payload.access_result, decision="rejected", face_status="no_reference", face_score=None, confidence=None, snapshot_data_url=payload.snapshot_data_url, notes=base_notes or "Для сотрудника не сохранен эталон лица.", raw_payload=raw_payload)
            create_incident_once("no_reference", "medium", f"Для {employee['name']} не загружен эталон лица.", payload.snapshot_data_url, {"employee_id": employee["id"]})
            return event
        reference = validate_fingerprint(json.loads(employee["fingerprint_json"]))
        try:
            # Try normal extraction first
            probe = extract_primary_face_fingerprint_from_data_url(payload.snapshot_data_url)
        except ValueError:
            try:
                # Fallback: try more sensitive extraction if normal fails (smaller faces allowed)
                probe = extract_primary_face_fingerprint_from_data_url(payload.snapshot_data_url, min_size=24)
            except ValueError:
                event = storage.create_event(external_event_id=payload.event_id, timestamp=payload.timestamp, direction=payload.direction, source=source, employee_id=employee["id"], employee_name=employee["name"], card_id=employee["card_id"], door_id=payload.door_id, access_result=payload.access_result, decision="rejected", face_status="face_not_detected", face_score=None, confidence=None, snapshot_data_url=payload.snapshot_data_url, notes=base_notes or "Лицо в кадре не обнаружено.", raw_payload=raw_payload)
                create_incident_once("face_not_detected", "medium", f"Не удалось выделить лицо для {employee['name']} при проходе.", payload.snapshot_data_url, {"employee_id": employee["id"], "employee_name": employee["name"], "card_id": employee["card_id"], "source": source, "door_id": payload.door_id})
                return event
        score, confidence = compare_fingerprints(reference, probe)
        is_match = score <= FACE_MATCH_THRESHOLD
        event = storage.create_event(external_event_id=payload.event_id, timestamp=payload.timestamp, direction=payload.direction, source=source, employee_id=employee["id"], employee_name=employee["name"], card_id=employee["card_id"], door_id=payload.door_id, access_result=payload.access_result, decision="confirmed" if is_match else "rejected", face_status="match" if is_match else "mismatch", face_score=round(score, 2), confidence=confidence, snapshot_data_url=payload.snapshot_data_url, notes=base_notes or f"Face score={score:.2f}; threshold={FACE_MATCH_THRESHOLD:.2f}", raw_payload=raw_payload)
        if not is_match:
            create_incident("face_mismatch", "high", f"Карта {employee['card_id']} использована, но лицо не совпало с {employee['name']}.", payload.snapshot_data_url, {"employee_id": employee["id"], "employee_name": employee["name"], "card_id": employee["card_id"], "score": round(score, 2), "confidence": confidence, "source": source, "door_id": payload.door_id})
        else:
            close_incident("face_not_detected")
        update_presence_from_event(event)
        refresh_room_mismatch(context=f"{source}_{payload.direction}")
        return event
    event = storage.create_event(external_event_id=payload.event_id, timestamp=payload.timestamp, direction=payload.direction, source=source, employee_id=employee["id"], employee_name=employee["name"], card_id=employee["card_id"], door_id=payload.door_id, access_result=payload.access_result, decision="confirmed", face_status="not_checked", face_score=None, confidence=None, snapshot_data_url="", notes=base_notes or "Проход подтвержден по событию PERCo без кадра лица.", raw_payload=raw_payload)
    update_presence_from_event(event)
    refresh_room_mismatch(context=f"{source}_{payload.direction}")
    return event


def apply_room_observation(payload: RoomObservationIn) -> dict[str, Any]:
    observation = storage.create_room_observation(camera_id=payload.camera_id, observed_at=payload.observed_at, people_count=payload.people_count, track_count=payload.track_count, confidence=payload.confidence, snapshot_data_url=payload.snapshot_data_url, raw_payload=payload.source_payload)
    room = room_monitor_state()
    room["people_count"] = payload.people_count
    room["snapshot_data_url"] = payload.snapshot_data_url
    room["last_observed_at"] = payload.observed_at
    storage.set_state("room_monitor", room)
    refresh_room_mismatch(context="room_observation")
    return observation


def build_qr_png(payload: str) -> bytes:
    qr = qrcode.QRCode(box_size=8, border=2)
    qr.add_data(payload)
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Global buffer for temporal stability in room monitoring
_ROOM_OBSERVATION_HISTORY: list[dict[str, Any]] = []
ROOM_STABILITY_WINDOW = 5 # Analyze last 5 frames

def analyze_room_frame(payload: RoomAnalyzeIn) -> dict[str, Any]:
    image = data_url_to_rgb(payload.snapshot_data_url)
    people = detect_people_from_data_url(payload.snapshot_data_url)
    
    # Filter boxes by confidence to avoid ghost reflections
    backend = people.get("backend", "hog")
    # Relaxed HOG threshold
    min_conf = 0.55 if backend == "hog" else 0.45
    person_boxes = [list(map(int, b["box"])) for b in people["boxes"] if b.get("confidence", 1.0) >= min_conf]
    
    roi_boxes: list[list[int]] = []
    for x1, y1, x2, y2 in person_boxes:
        w = x2 - x1
        h = y2 - y1
        pad_x = int(w * 0.15)
        top = max(0, y1 - int(h * 0.12))
        bottom = min(image.shape[0], y1 + int(h * 0.75)) # More generous ROI for heads
        roi_boxes.append([max(0, x1 - pad_x), top, min(image.shape[1], x2 + pad_x), bottom])
        
    face_candidates = detect_face_candidates_from_rgb(image, min_size=ROOM_FACE_MIN_SIZE, roi_boxes=roi_boxes or None)
    expected_people = storage.list_presence(inside_only=True)
    expected_refs: list[tuple[dict[str, Any], list[int]]] = []
    for item in expected_people:
        employee = storage.get_employee(item["employee_id"])
        if employee and employee.get("fingerprint_json"):
            expected_refs.append((employee, validate_fingerprint(json.loads(employee["fingerprint_json"]))))

    match_candidates: list[dict[str, Any]] = []
    face_entries: list[dict[str, Any]] = []
    ignored_low_quality_faces = 0
    
    for face_index, candidate in enumerate(face_candidates):
        quality = float(candidate.get("quality", 0.0))
        entry = {
            "face_index": face_index,
            "box": candidate["box"],
            "quality": round(quality, 3),
            "quality_metrics": candidate.get("quality_metrics", {}),
            "person_box": candidate.get("roi_box"),
            "matched_employee_id": None,
            "score": None,
        }
        if quality < ROOM_FACE_MIN_QUALITY:
            ignored_low_quality_faces += 1
            face_entries.append(entry)
            continue
            
        fingerprint = validate_fingerprint(extract_face_fingerprint_from_crop(candidate["crop"]))
        best_score: float | None = None
        best_emp_id: int | None = None
        for employee, reference in expected_refs:
            score, _ = compare_fingerprints(reference, fingerprint)
            if best_score is None or score < best_score:
                best_score = score
                best_emp_id = int(employee["id"])
            if score <= ROOM_FACE_MATCH_THRESHOLD:
                match_candidates.append({
                    "face_index": face_index,
                    "employee_id": int(employee["id"]),
                    "score": round(score, 3),
                    "quality": round(quality, 3)
                })
        entry["score"] = round(best_score, 3) if best_score is not None else None
        face_entries.append(entry)

    # Resolve matches
    matched_face_ids = set()
    matched_employee_ids = set()
    for cand in sorted(match_candidates, key=lambda x: (x["score"], -x["quality"])):
        if cand["face_index"] not in matched_face_ids and cand["employee_id"] not in matched_employee_ids:
            matched_face_ids.add(cand["face_index"])
            matched_employee_ids.add(int(cand["employee_id"]))
            for e in face_entries:
                if e["face_index"] == cand["face_index"]:
                    e["matched_employee_id"] = int(cand["employee_id"])
                    e["score"] = float(cand["score"])

    # Unknown face validation
    unknown_faces_raw = 0
    for entry in face_entries:
        if entry["quality"] >= ROOM_FACE_MIN_QUALITY and entry["matched_employee_id"] is None:
            fx, fy = (entry["box"][0] + entry["box"][2])/2, (entry["box"][1] + entry["box"][3])/2
            is_on_body = False
            for px1, py1, px2, py2 in person_boxes:
                if px1 <= fx <= px2 and py1 <= fy <= py2:
                    is_on_body = True
                    break
            
            # Allow detection if it's on a body OR it's a very clear large face (head only in frame)
            if is_on_body or entry["quality"] > 0.6:
                unknown_faces_raw += 1

    # Temporal Smoothing with timeout
    now = time.time()
    # If last observation was more than 10s ago, clear history to be responsive
    if _ROOM_OBSERVATION_HISTORY and (now - _ROOM_OBSERVATION_HISTORY[-1]["ts"] > 10):
        _ROOM_OBSERVATION_HISTORY.clear()

    _ROOM_OBSERVATION_HISTORY.append({
        "people": len(person_boxes),
        "unknown": unknown_faces_raw,
        "ts": now
    })
    if len(_ROOM_OBSERVATION_HISTORY) > ROOM_STABILITY_WINDOW:
        _ROOM_OBSERVATION_HISTORY.pop(0)
    
    # If we only have 1-2 frames, take the latest (for instant UI feedback)
    # If we have more, use median (for stability against reflections)
    if len(_ROOM_OBSERVATION_HISTORY) <= 2:
        stable_people_count = _ROOM_OBSERVATION_HISTORY[-1]["people"]
        stable_unknown_count = _ROOM_OBSERVATION_HISTORY[-1]["unknown"]
    else:
        stable_people_count = int(np.median([h["people"] for h in _ROOM_OBSERVATION_HISTORY]))
        stable_unknown_count = int(np.median([h["unknown"] for h in _ROOM_OBSERVATION_HISTORY]))

    observation = apply_room_observation(
        RoomObservationIn(
            camera_id=payload.camera_id,
            observed_at=payload.observed_at,
            people_count=stable_people_count,
            track_count=len(person_boxes),
            confidence=max((float(b.get("confidence", 0)) for b in people["boxes"]), default=0.0),
            snapshot_data_url=payload.snapshot_data_url,
            source_payload={
                "source": "room_cv_v2",
                "stable_people": stable_people_count,
                "stable_unknown": stable_unknown_count,
                "face_matches": [e for e in face_entries if e["matched_employee_id"]],
            }
        )
    )

    if stable_unknown_count > 0:
        create_incident_once(
            "unknown_person_in_room",
            "high",
            f"В серверной обнаружен посторонний ({stable_unknown_count} чел).",
            payload.snapshot_data_url,
            {"matched": list(matched_employee_ids), "unknown": stable_unknown_count}
        )
    else:
        close_incident("unknown_person_in_room")

    weak_refs = weak_reference_employee_ids()
    return {
        "observation": observation,
        "people_count": stable_people_count,
        "person_boxes": people["boxes"],
        "detector_backend": people["backend"],
        "detector_device": people["device"],
        "detector_model": people["model"],
        "detector_fallback_reason": people.get("fallback_reason", ""),
        "detected_faces": len(face_candidates),
        "matched_employee_ids": sorted(list(matched_employee_ids)),
        "face_matches": [e for e in face_entries if e["matched_employee_id"]],
        "face_entries": face_entries,
        "ignored_low_quality_faces": ignored_low_quality_faces,
        "unknown_faces": stable_unknown_count,
        "weak_reference_employee_ids": weak_refs,
        "room_face_threshold": ROOM_FACE_MATCH_THRESHOLD,
        "status": system_status(),
    }


def handle_polled_perco_event(item: dict[str, Any]) -> None:
    event_id = str(item.get("event_id") or item.get("id") or "").strip()
    if event_id and storage.has_external_event(event_id):
        return
    try:
        payload = AccessVerify(employee_id=item.get("employee_id"), card_id=item.get("card_id"), direction=str(item.get("direction", "entry")) or "entry", snapshot_data_url=str(item.get("snapshot_data_url", "")), timestamp=str(item.get("occurred_at") or item.get("timestamp") or utc_now()), notes=str(item.get("notes", "")), event_id=event_id or None, door_id=str(item.get("door_id", "")) or None, access_result=str(item.get("access_result", "granted")))
        process_access_event(payload, source="perco_poll", raw_payload=item)
        close_incident("perco_sync_error")
    except Exception as exc:
        create_incident_once("perco_sync_error", "medium", f"Ошибка polling PERCo: {exc}")


def handle_polled_perco_error(message: str) -> None:
    create_incident_once("perco_sync_error", "medium", f"PERCo polling error: {message}")


@app.on_event("startup")
async def startup_event() -> None:
    poller.start()
    try:
        sync_perco_staff()
    except Exception:
        pass


@app.on_event("shutdown")
async def shutdown_event() -> None:
    poller.stop()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "admin.html")


@app.get("/admin")
async def admin_page() -> FileResponse:
    return FileResponse(WEB_DIR / "admin.html")


@app.get("/door")
async def door_page() -> FileResponse:
    return FileResponse(WEB_DIR / "door.html")


@app.get("/api/bootstrap")
async def bootstrap() -> dict[str, Any]:
    return {
        "app_version": APP_VERSION,
        "health": health_payload(),
        "employees": [employee_payload(item) for item in storage.list_employees()],
        "status": system_status(),
        "presence": [presence_payload(item) for item in storage.list_presence()],
        "events": storage.list_events(limit=20),
        "incidents": storage.list_incidents(limit=20),
        "threshold": FACE_MATCH_THRESHOLD,
        "room_face_threshold": ROOM_FACE_MATCH_THRESHOLD,
    }


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return health_payload()


@app.get("/api/status")
async def status() -> dict[str, Any]:
    return system_status()


@app.get("/api/presence")
async def presence(inside_only: bool = True) -> dict[str, Any]:
    return {"items": [presence_payload(item) for item in storage.list_presence(inside_only=inside_only)]}


@app.get("/api/events")
async def events(limit: int = 20) -> dict[str, Any]:
    return {"items": storage.list_events(limit=min(max(limit, 1), 100))}


@app.get("/api/incidents")
async def incidents(limit: int = 20) -> dict[str, Any]:
    return {"items": storage.list_incidents(limit=min(max(limit, 1), 100))}


@app.get("/api/perco/status")
async def perco_status() -> dict[str, Any]:
    return perco_status_state()


@app.post("/api/perco/sync/staff")
async def sync_perco_staff_endpoint() -> dict[str, Any]:
    state = sync_perco_staff()
    return {"perco_status": state, "employees": [employee_payload(item) for item in storage.list_employees()]}


@app.get("/api/employees/{employee_id}/qr")
async def employee_qr(employee_id: int) -> Response:
    employee = storage.get_employee(employee_id)
    if employee is None:
        raise HTTPException(status_code=404, detail="Employee not found")
    return Response(content=build_qr_png(sign_qr_payload(employee)), media_type="image/png")


@app.post("/api/employees")
async def create_employee(payload: EmployeeCreate) -> dict[str, Any]:
    try:
        employee = storage.add_employee(payload.name, payload.card_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"employee": employee_payload(employee)}


@app.post("/api/employees/enroll")
async def enroll_employee(payload: EmployeeEnroll) -> dict[str, Any]:
    quality = assess_reference_quality_from_data_url(payload.snapshot_data_url)
    existing = storage.get_employee(payload.employee_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Employee not found")
    if not quality["ok"]:
        set_reference_diagnostic(
            payload.employee_id,
            is_weak=True,
            reason=str(quality.get("reason") or "low_quality"),
            quality=float(quality.get("quality") or 0.0),
        )
        return {
            "employee": employee_payload(existing),
            "reference_warning": {
                "reason": quality.get("reason") or "low_quality",
                "quality": quality.get("quality") or 0.0,
                "message": "Reference image is too weak and was not saved",
            },
        }
    try:
        fingerprint = extract_primary_face_fingerprint_from_data_url(payload.snapshot_data_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    employee = storage.update_employee_reference(payload.employee_id, fingerprint, payload.snapshot_data_url)
    set_reference_diagnostic(payload.employee_id, is_weak=False)
    return {"employee": employee_payload(employee)}


@app.post("/api/door/scan-qr-frame")
async def scan_qr_frame(payload: FrameScanIn) -> dict[str, Any]:
    if payload.direction not in {"entry", "exit"}:
        raise HTTPException(status_code=400, detail="direction must be entry or exit")
    token = decode_qr_from_data_url(payload.snapshot_data_url)
    if not token:
        return {"status": "not_found", "message": "QR not found"}
    try:
        qr_data = verify_qr_token(token)
    except HTTPException as exc:
        return {"status": "invalid_signature", "message": str(exc.detail)}
    card_id = str(qr_data["card_id"])
    employee = storage.get_employee_by_card(card_id)
    if employee is None and qr_data.get("employee_id"):
        employee = storage.get_employee(int(qr_data["employee_id"]))
    if employee is None:
        return {"status": "unknown_employee", "message": "Unknown QR employee"}
    storage.cancel_pending_attempts()
    attempt = storage.create_pending_attempt(
        employee_id=employee["id"],
        employee_name=employee["name"],
        card_id=employee["card_id"],
        direction=payload.direction,
        source=payload.source,
        reader_id=payload.reader_id,
        expires_at=iso_after(PENDING_FACE_TIMEOUT_SECONDS),
        notes="waiting_for_face",
    )
    return {"attempt": pending_payload(attempt), "employee": employee_payload(employee), "status": "found", "message": "waiting_for_face"}


@app.post("/api/access/present-card")
async def present_card(payload: CardPresented) -> dict[str, Any]:
    if payload.direction not in {"entry", "exit"}:
        raise HTTPException(status_code=400, detail="direction must be entry or exit")
    employee = storage.get_employee_by_card(payload.card_id)
    if employee is None:
        create_incident_once("unknown_card", "medium", f"Неизвестная карта {payload.card_id}.", details={"card_id": payload.card_id, "source": payload.source, "reader_id": payload.reader_id})
        raise HTTPException(status_code=404, detail="Unknown card")
    storage.cancel_pending_attempts()
    attempt = storage.create_pending_attempt(employee_id=employee["id"], employee_name=employee["name"], card_id=employee["card_id"], direction=payload.direction, source=payload.source, reader_id=payload.reader_id, expires_at=iso_after(PENDING_FACE_TIMEOUT_SECONDS), notes="waiting_for_face")
    return {"attempt": pending_payload(attempt), "employee": employee_payload(employee), "status": "waiting_for_face"}


@app.post("/api/access/verify-pending")
async def verify_pending_access(payload: PendingFaceVerify) -> dict[str, Any]:
    attempt = storage.get_pending_attempt(payload.attempt_id) if payload.attempt_id else storage.get_active_pending_attempt()
    if attempt is None:
        raise HTTPException(status_code=400, detail="No pending access attempt")
    if attempt["status"] != "pending":
        raise HTTPException(status_code=400, detail="Pending access attempt is no longer active")
    event = process_access_event(AccessVerify(employee_id=attempt["employee_id"], card_id=attempt["card_id"], direction=attempt["direction"], snapshot_data_url=payload.snapshot_data_url, timestamp=payload.timestamp, notes=f"Face confirmation for pending attempt {attempt['id']}", door_id=attempt["reader_id"], access_result="granted"), source=attempt["source"], raw_payload={"pending_attempt_id": attempt["id"]})
    final_status = "confirmed" if event["decision"] == "confirmed" else event["face_status"]
    storage.complete_pending_attempt(attempt["id"], status=final_status, snapshot_data_url=payload.snapshot_data_url, notes=f"event_id={event['id']}")
    return {"attempt": pending_payload(storage.get_pending_attempt(attempt["id"])), "event": event, "status": system_status()}


@app.post("/api/access/verify")
async def verify_access(payload: AccessVerify) -> dict[str, Any]:
    event = process_access_event(payload, source="demo_ui")
    return {"event": event, "status": system_status()}


@app.post("/api/room/update")
async def update_room(payload: RoomUpdate) -> dict[str, Any]:
    observation = apply_room_observation(RoomObservationIn(camera_id="room-manual", observed_at=utc_now(), people_count=payload.people_count, track_count=payload.people_count, confidence=None, snapshot_data_url=payload.snapshot_data_url, source_payload={"source": "manual_demo"}))
    return {"observation": observation, "status": system_status()}


@app.post("/api/cv/room-observation")
async def room_observation(payload: RoomObservationIn) -> dict[str, Any]:
    observation = apply_room_observation(payload)
    return {"observation": observation, "status": system_status()}


@app.post("/api/room/analyze-frame")
async def room_analyze_frame(payload: RoomAnalyzeIn) -> dict[str, Any]:
    return analyze_room_frame(payload)


@app.post("/api/scenarios/reset")
async def reset_demo() -> dict[str, Any]:
    storage.set_state("room_monitor", {"people_count": 0, "snapshot_data_url": "", "mismatch_active": False, "mismatch_streak": 0, "low_count_streak": 0, "last_observed_at": ""})
    storage.cancel_pending_attempts(status="cancelled")
    close_all_active_incidents()
    return {"status": system_status()}


@app.post("/api/perco/events")
async def ingest_perco_event(payload: PercoEventIn) -> dict[str, Any]:
    if storage.has_external_event(payload.event_id):
        return {"status": "duplicate_ignored"}
    event = process_access_event(AccessVerify(employee_id=payload.employee_id, card_id=payload.card_id, direction=payload.direction, snapshot_data_url=payload.snapshot_data_url, timestamp=payload.occurred_at, notes=payload.notes, event_id=payload.event_id, door_id=payload.door_id, access_result=payload.access_result), source="perco_adapter", raw_payload=payload.source_payload)
    close_incident("perco_sync_error")
    return {"event": event, "status": system_status()}


@app.post("/api/perco/ingest")
async def ingest_perco(payload: AccessVerify) -> dict[str, Any]:
    if payload.event_id and storage.has_external_event(payload.event_id):
        return {"status": "duplicate_ignored"}
    event = process_access_event(payload, source="perco")
    return {"event": event, "status": system_status()}


def run() -> None:
    uvicorn.run(app, host=HOST, port=PORT)
