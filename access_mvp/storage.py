from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_serial(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


class Storage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS employees (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    card_id TEXT NOT NULL UNIQUE,
                    fingerprint_json TEXT,
                    reference_snapshot TEXT,
                    source TEXT NOT NULL DEFAULT 'local',
                    perco_staff_id INTEGER,
                    perco_payload_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS access_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    external_event_id TEXT,
                    timestamp TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    source TEXT NOT NULL,
                    employee_id INTEGER,
                    employee_name TEXT,
                    card_id TEXT,
                    door_id TEXT,
                    access_result TEXT NOT NULL DEFAULT 'granted',
                    decision TEXT NOT NULL,
                    face_status TEXT NOT NULL,
                    face_score REAL,
                    confidence REAL,
                    snapshot_data_url TEXT,
                    notes TEXT,
                    raw_payload_json TEXT,
                    FOREIGN KEY (employee_id) REFERENCES employees(id)
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    incident_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    snapshot_data_url TEXT,
                    details_json TEXT,
                    is_active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS system_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS presence_state (
                    employee_id INTEGER PRIMARY KEY,
                    employee_name TEXT NOT NULL,
                    card_id TEXT,
                    inside INTEGER NOT NULL DEFAULT 0,
                    entered_at TEXT,
                    last_event_id INTEGER,
                    last_door_id TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (employee_id) REFERENCES employees(id),
                    FOREIGN KEY (last_event_id) REFERENCES access_events(id)
                );

                CREATE TABLE IF NOT EXISTS room_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    people_count INTEGER NOT NULL,
                    track_count INTEGER,
                    confidence REAL,
                    snapshot_data_url TEXT,
                    raw_payload_json TEXT
                );

                CREATE TABLE IF NOT EXISTS pending_access_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id INTEGER,
                    employee_name TEXT,
                    card_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    source TEXT NOT NULL,
                    reader_id TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    completed_at TEXT,
                    snapshot_data_url TEXT,
                    notes TEXT,
                    FOREIGN KEY (employee_id) REFERENCES employees(id)
                );
                """
            )
            self._ensure_employee_columns(conn)
            self._ensure_access_event_columns(conn)

        self._seed_defaults()

    def _ensure_employee_columns(self, conn: sqlite3.Connection) -> None:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(employees)").fetchall()}
        migrations = {
            "source": "ALTER TABLE employees ADD COLUMN source TEXT NOT NULL DEFAULT 'local'",
            "perco_staff_id": "ALTER TABLE employees ADD COLUMN perco_staff_id INTEGER",
            "perco_payload_json": "ALTER TABLE employees ADD COLUMN perco_payload_json TEXT",
        }
        for column, sql in migrations.items():
            if column not in columns:
                conn.execute(sql)

    def _ensure_access_event_columns(self, conn: sqlite3.Connection) -> None:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(access_events)").fetchall()}
        migrations = {
            "door_id": "ALTER TABLE access_events ADD COLUMN door_id TEXT",
            "access_result": "ALTER TABLE access_events ADD COLUMN access_result TEXT NOT NULL DEFAULT 'granted'",
            "raw_payload_json": "ALTER TABLE access_events ADD COLUMN raw_payload_json TEXT",
        }
        for column, sql in migrations.items():
            if column not in columns:
                conn.execute(sql)

    def _seed_defaults(self) -> None:
        if self.list_employees():
            room = self.get_state("room_monitor")
            if room:
                return
        if not self.list_employees():
            self.add_employee("Иван Петров", "CARD-001")
            self.add_employee("Анна Смирнова", "CARD-002")
        self.set_state(
            "room_monitor",
            {
                "people_count": 0,
                "snapshot_data_url": "",
                "mismatch_active": False,
                "mismatch_streak": 0,
                "low_count_streak": 0,
                "last_observed_at": "",
            },
        )

    def set_state(self, key: str, value: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO system_state(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False, default=json_serial), utc_now()),
            )

    def get_state(self, key: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT value_json FROM system_state WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default or {}
        return json.loads(row["value_json"])

    def add_employee(
        self,
        name: str,
        card_id: str,
        *,
        source: str = "local",
        perco_staff_id: int | None = None,
        perco_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO employees(name, card_id, source, perco_staff_id, perco_payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    card_id.strip(),
                    source,
                    perco_staff_id,
                    json.dumps(perco_payload or {}, ensure_ascii=False),
                    utc_now(),
                ),
            )
            employee_id = cursor.lastrowid
        return self.get_employee(employee_id)

    def upsert_perco_employee(self, *, perco_staff_id: int, name: str, card_id: str, perco_payload: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM employees
                WHERE perco_staff_id = ? OR card_id = ?
                ORDER BY CASE WHEN perco_staff_id = ? THEN 0 ELSE 1 END
                LIMIT 1
                """,
                (perco_staff_id, card_id, perco_staff_id),
            ).fetchone()
            payload_json = json.dumps(perco_payload, ensure_ascii=False, default=json_serial)
            if row:
                conn.execute(
                    """
                    UPDATE employees
                    SET name = ?, card_id = ?, source = 'perco',
                        perco_staff_id = ?, perco_payload_json = ?
                    WHERE id = ?
                    """,
                    (name.strip(), card_id.strip(), perco_staff_id, payload_json, row["id"]),
                )
                employee_id = row["id"]
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO employees(name, card_id, source, perco_staff_id, perco_payload_json, created_at)
                    VALUES (?, ?, 'perco', ?, ?, ?)
                    """,
                    (name.strip(), card_id.strip(), perco_staff_id, payload_json, utc_now()),
                )
                employee_id = cursor.lastrowid
        return self.get_employee(employee_id)

    def get_employee(self, employee_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM employees WHERE id = ?", (employee_id,)).fetchone()
        return dict(row) if row else None

    def get_employee_by_card(self, card_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM employees WHERE card_id = ?", (card_id,)).fetchone()
        return dict(row) if row else None

    def get_employee_by_perco_staff_id(self, perco_staff_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM employees WHERE perco_staff_id = ?", (perco_staff_id,)).fetchone()
        return dict(row) if row else None

    def list_employees(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM employees ORDER BY name COLLATE NOCASE, id").fetchall()
        return [dict(row) for row in rows]

    def update_employee_reference(self, employee_id: int, fingerprint: list[int], snapshot_data_url: str) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE employees
                SET fingerprint_json = ?, reference_snapshot = ?
                WHERE id = ?
                """,
                (json.dumps(fingerprint, default=json_serial), snapshot_data_url, employee_id),
            )
        employee = self.get_employee(employee_id)
        if employee is None:
            raise ValueError("Employee not found")
        return employee

    def set_employee_reference(self, employee_id: int, fingerprint: list[int], reference_snapshot: str) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE employees
                SET fingerprint_json = ?, reference_snapshot = ?
                WHERE id = ?
                """,
                (json.dumps(fingerprint, default=json_serial), reference_snapshot, employee_id),
            )
        employee = self.get_employee(employee_id)
        if employee is None:
            raise ValueError("Employee not found")
        return employee

    def create_event(
        self,
        *,
        external_event_id: str | None,
        timestamp: str,
        direction: str,
        source: str,
        employee_id: int | None,
        employee_name: str | None,
        card_id: str | None,
        door_id: str | None,
        access_result: str,
        decision: str,
        face_status: str,
        face_score: float | None,
        confidence: float | None,
        snapshot_data_url: str,
        notes: str = "",
        raw_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO access_events(
                    external_event_id, timestamp, direction, source, employee_id,
                    employee_name, card_id, door_id, access_result, decision,
                    face_status, face_score, confidence, snapshot_data_url,
                    notes, raw_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    external_event_id,
                    timestamp,
                    direction,
                    source,
                    employee_id,
                    employee_name,
                    card_id,
                    door_id,
                    access_result,
                    decision,
                    face_status,
                    face_score,
                    confidence,
                    snapshot_data_url,
                    notes,
                    json.dumps(raw_payload or {}, ensure_ascii=False, default=json_serial),
                ),
            )
            event_id = cursor.lastrowid
        return self.get_event(event_id)

    def get_event(self, event_id: int) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM access_events WHERE id = ?", (event_id,)).fetchone()
        if row is None:
            raise ValueError("Event not found")
        return dict(row)

    def list_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM access_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def has_external_event(self, external_event_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM access_events WHERE external_event_id = ? LIMIT 1", (external_event_id,)).fetchone()
        return row is not None

    def set_presence(
        self,
        *,
        employee_id: int,
        employee_name: str,
        card_id: str | None,
        inside: bool,
        entered_at: str | None,
        last_event_id: int | None,
        last_door_id: str | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO presence_state(
                    employee_id, employee_name, card_id, inside, entered_at,
                    last_event_id, last_door_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(employee_id) DO UPDATE SET
                    employee_name = excluded.employee_name,
                    card_id = excluded.card_id,
                    inside = excluded.inside,
                    entered_at = excluded.entered_at,
                    last_event_id = excluded.last_event_id,
                    last_door_id = excluded.last_door_id,
                    updated_at = excluded.updated_at
                """,
                (
                    employee_id,
                    employee_name,
                    card_id,
                    1 if inside else 0,
                    entered_at,
                    last_event_id,
                    last_door_id,
                    utc_now(),
                ),
            )

    def get_presence(self, employee_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM presence_state WHERE employee_id = ?", (employee_id,)).fetchone()
        return dict(row) if row else None

    def list_presence(self, inside_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM presence_state"
        if inside_only:
            query += " WHERE inside = 1"
        query += " ORDER BY employee_name COLLATE NOCASE"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]

    def create_room_observation(
        self,
        *,
        camera_id: str,
        observed_at: str,
        people_count: int,
        track_count: int | None,
        confidence: float | None,
        snapshot_data_url: str,
        raw_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO room_observations(
                    camera_id, observed_at, people_count, track_count, confidence,
                    snapshot_data_url, raw_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    observed_at,
                    people_count,
                    track_count,
                    confidence,
                    snapshot_data_url,
                    json.dumps(raw_payload or {}, ensure_ascii=False, default=json_serial),
                ),
            )
            observation_id = cursor.lastrowid
        return self.get_room_observation(observation_id)

    def get_room_observation(self, observation_id: int) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM room_observations WHERE id = ?", (observation_id,)).fetchone()
        if row is None:
            raise ValueError("Room observation not found")
        return dict(row)

    def list_room_observations(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM room_observations ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def create_pending_attempt(
        self,
        *,
        employee_id: int | None,
        employee_name: str | None,
        card_id: str,
        direction: str,
        source: str,
        reader_id: str | None,
        expires_at: str,
        notes: str = "",
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO pending_access_attempts(
                    employee_id, employee_name, card_id, direction, source,
                    reader_id, status, created_at, expires_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    employee_id,
                    employee_name,
                    card_id,
                    direction,
                    source,
                    reader_id,
                    utc_now(),
                    expires_at,
                    notes,
                ),
            )
            attempt_id = cursor.lastrowid
        return self.get_pending_attempt(attempt_id)

    def get_pending_attempt(self, attempt_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pending_access_attempts WHERE id = ?", (attempt_id,)).fetchone()
        return dict(row) if row else None

    def list_pending_attempts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM pending_access_attempts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def expire_pending_attempts(self, now_iso: str | None = None) -> None:
        now_value = now_iso or utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_access_attempts
                SET status = 'timeout', completed_at = ?
                WHERE status = 'pending' AND expires_at < ?
                """,
                (now_value, now_value),
            )

    def cancel_pending_attempts(self, status: str = "replaced") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_access_attempts
                SET status = ?, completed_at = ?
                WHERE status = 'pending'
                """,
                (status, utc_now()),
            )

    def get_active_pending_attempt(self) -> dict[str, Any] | None:
        self.expire_pending_attempts()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM pending_access_attempts
                WHERE status = 'pending'
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
        return dict(row) if row else None

    def complete_pending_attempt(self, attempt_id: int, *, status: str, snapshot_data_url: str = "", notes: str = "") -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_access_attempts
                SET status = ?, completed_at = ?, snapshot_data_url = ?, notes = COALESCE(NULLIF(?, ''), notes)
                WHERE id = ?
                """,
                (status, utc_now(), snapshot_data_url, notes, attempt_id),
            )
        attempt = self.get_pending_attempt(attempt_id)
        if attempt is None:
            raise ValueError("Pending attempt not found")
        return attempt

    def create_incident(
        self,
        *,
        incident_type: str,
        severity: str,
        message: str,
        snapshot_data_url: str = "",
        details: dict[str, Any] | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO incidents(
                    timestamp, incident_type, severity, message,
                    snapshot_data_url, details_json, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    incident_type,
                    severity,
                    message,
                    snapshot_data_url,
                    json.dumps(details or {}, ensure_ascii=False, default=json_serial),
                    1 if is_active else 0,
                ),
            )
            incident_id = cursor.lastrowid
        return self.get_incident(incident_id)

    def get_incident(self, incident_id: int) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        if row is None:
            raise ValueError("Incident not found")
        return dict(row)

    def list_incidents(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def list_active_incidents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM incidents WHERE is_active = 1 ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]

    def deactivate_active_incident_type(self, incident_type: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE incidents SET is_active = 0 WHERE incident_type = ? AND is_active = 1", (incident_type,))

    def get_active_incident(self, incident_type: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM incidents
                WHERE incident_type = ? AND is_active = 1
                ORDER BY id DESC LIMIT 1
                """,
                (incident_type,),
            ).fetchone()
        return dict(row) if row else None
