from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from access_mvp.config import PERCO_ALARM_PATH, PERCO_ALARM_URL, PERCO_BASE_URL, PERCO_LOGIN, PERCO_PASSWORD
from access_mvp.storage import json_serial


class PercoApiClient:
    def __init__(self) -> None:
        self.base_url = PERCO_BASE_URL
        self.login = PERCO_LOGIN
        self.password = PERCO_PASSWORD
        self._token: str | None = None

    def auth_payload(self) -> dict[str, str]:
        return {"login": self.login, "password": self.password}

    def authenticate(self) -> str:
        payload = json.dumps(self.auth_payload()).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/system/auth",
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))
        token = str(data.get("token", "")).strip()
        if not token:
            raise RuntimeError("PERCo auth succeeded without token")
        self._token = token
        return token

    def request_json(self, path: str) -> Any:
        if not self._token:
            self.authenticate()
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            headers={"Authorization": f"Bearer {self._token}", "Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                self.authenticate()
                retry_request = urllib.request.Request(
                    f"{self.base_url}{path}",
                    headers={"Authorization": f"Bearer {self._token}", "Accept": "application/json"},
                    method="GET",
                )
                with urllib.request.urlopen(retry_request, timeout=8) as response:
                    return json.loads(response.read().decode("utf-8"))
            raise

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        if not self._token:
            self.authenticate()
        body = json.dumps(payload, ensure_ascii=False, default=json_serial).encode("utf-8")
        request = urllib.request.Request(
            path if path.startswith("http://") or path.startswith("https://") else f"{self.base_url}{path}",
            data=body,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                raw = response.read().decode("utf-8").strip()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                self.authenticate()
                retry_request = urllib.request.Request(
                    path if path.startswith("http://") or path.startswith("https://") else f"{self.base_url}{path}",
                    data=body,
                    headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json", "Accept": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(retry_request, timeout=8) as response:
                    raw = response.read().decode("utf-8").strip()
                    return json.loads(raw) if raw else {}
            raise

    def request_bytes(self, path: str) -> bytes:
        if not self._token:
            self.authenticate()
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            headers={"Authorization": f"Bearer {self._token}", "Accept": "*/*"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                self.authenticate()
                retry_request = urllib.request.Request(
                    f"{self.base_url}{path}",
                    headers={"Authorization": f"Bearer {self._token}", "Accept": "*/*"},
                    method="GET",
                )
                with urllib.request.urlopen(retry_request, timeout=8) as response:
                    return response.read()
            raise

    def list_staff(self) -> list[dict[str, Any]]:
        data = self.request_json("/api/users/staff/list")
        if not isinstance(data, list):
            raise RuntimeError("PERCo staff list returned unexpected payload")
        return [item for item in data if isinstance(item, dict)]

    def get_staff(self, staff_id: int) -> dict[str, Any]:
        data = self.request_json(f"/api/users/staff/{staff_id}")
        if not isinstance(data, dict):
            raise RuntimeError(f"PERCo staff {staff_id} returned unexpected payload")
        return data

    def list_devices(self) -> list[dict[str, Any]]:
        data = self.request_json("/api/devices")
        if not isinstance(data, list):
            raise RuntimeError("PERCo devices returned unexpected payload")
        return [item for item in data if isinstance(item, dict)]

    def push_alarm_state(self, payload: dict[str, Any]) -> Any:
        target = PERCO_ALARM_URL or PERCO_ALARM_PATH
        if not target:
            raise RuntimeError("PERCo alarm target is not configured")
        return self.post_json(target, payload)

    def alarm_target(self) -> str:
        target = PERCO_ALARM_URL or PERCO_ALARM_PATH
        if not target:
            raise RuntimeError("PERCo alarm target is not configured")
        return target if target.startswith("http://") or target.startswith("https://") else f"{self.base_url}{target}"
