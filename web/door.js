const state = { bootstrap: null, health: null, doorStream: null, qrScanActive: false, qrScanTimer: null };

const elements = {
  systemLabel: document.getElementById("systemLabel"),
  statusMeta: document.getElementById("statusMeta"),
  doorCameraSelect: document.getElementById("doorCameraSelect"),
  startDoorCameraButton: document.getElementById("startDoorCameraButton"),
  directionSelect: document.getElementById("directionSelect"),
  scanQrButton: document.getElementById("scanQrButton"),
  confirmPendingButton: document.getElementById("confirmPendingButton"),
  qrScanMeta: document.getElementById("qrScanMeta"),
  doorVideo: document.getElementById("doorVideo"),
  pendingAttempt: document.getElementById("pendingAttempt"),
  incidentsList: document.getElementById("incidentsList"),
  eventsList: document.getElementById("eventsList"),
  captureCanvas: document.getElementById("captureCanvas"),
};

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || data.error || `HTTP ${response.status}`);
  return data;
}

async function loadHealth() {
  const health = await api("/api/health");
  state.health = health;
  return health;
}

function renderStatus(status) {
  const detector = status.detector || {};
  elements.systemLabel.textContent = status.system_label;
  elements.systemLabel.className = status.active_incidents.length ? "alarm" : "normal";
  elements.statusMeta.textContent = `v${status.app_version || "?"} · ${detector.backend || "n/a"} / ${detector.device || "n/a"} · ${new Date(status.updated_at).toLocaleString()}`;
  elements.pendingAttempt.innerHTML = status.pending_attempt
    ? `<div class="log-item"><strong>${status.pending_attempt.employee_name || status.pending_attempt.card_id}</strong><span>${status.pending_attempt.card_id} / ${status.pending_attempt.direction}</span><small>До ${new Date(status.pending_attempt.expires_at).toLocaleTimeString()}</small></div>`
    : '<div class="log-item muted">Нет активного ожидания лица</div>';
  elements.incidentsList.innerHTML = status.active_incidents.length
    ? status.active_incidents.map((item) => `<div class="log-item incident"><strong>${item.incident_type}</strong><span>${item.message}</span><small>${new Date(item.timestamp).toLocaleTimeString()}</small></div>`).join("")
    : '<div class="log-item muted">Активных тревог нет</div>';
}

function renderEvents(events) {
  elements.eventsList.innerHTML = events.length
    ? events.map((event) => `<div class="log-item ${event.decision === "rejected" ? "incident" : ""}"><strong>${event.employee_name || event.card_id || "Неизвестная карта"}</strong><span>${event.direction} / ${event.decision} / ${event.face_status}</span><small>${new Date(event.timestamp).toLocaleTimeString()}</small></div>`).join("")
    : '<div class="log-item muted">Событий пока нет</div>';
}

async function refresh() {
  const data = await api("/api/bootstrap");
  state.bootstrap = data;
  renderStatus(data.status);
  renderEvents(data.events);
}

async function loadCameras() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter((device) => device.kind === "videoinput");
  elements.doorCameraSelect.innerHTML = "";
  cameras.forEach((camera, index) => {
    const option = document.createElement("option");
    option.value = camera.deviceId;
    option.textContent = camera.label || `Камера ${index + 1}`;
    if (index === 0) option.selected = true;
    elements.doorCameraSelect.append(option);
  });
}

async function startDoorCamera() {
  if (state.doorStream) state.doorStream.getTracks().forEach((track) => track.stop());
  const stream = await navigator.mediaDevices.getUserMedia({
    video: elements.doorCameraSelect.value ? { deviceId: { exact: elements.doorCameraSelect.value } } : true,
    audio: false,
  });
  state.doorStream = stream;
  elements.doorVideo.srcObject = stream;
}

function captureDataUrl() {
  const video = elements.doorVideo;
  if (!video.videoWidth) throw new Error("Камера еще не готова");
  const canvas = elements.captureCanvas;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const targetWidth = 960;
  const targetHeight = Math.max(540, Math.round((video.videoHeight / Math.max(video.videoWidth, 1)) * targetWidth));
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9);
}

async function startQrScan() {
  if (state.qrScanActive) return;
  if (!state.doorStream) throw new Error("Сначала включите дверную камеру.");
  state.qrScanActive = true;
  elements.qrScanMeta.textContent = `Ищу QR для операции "${elements.directionSelect.value === "entry" ? "вход" : "выход"}"...`;
  const loop = async () => {
    if (!state.qrScanActive) return;
    try {
      const result = await api("/api/door/scan-qr-frame", {
        method: "POST",
        body: JSON.stringify({
          snapshot_data_url: captureDataUrl(),
          direction: elements.directionSelect.value,
          reader_id: "door-camera-1",
          source: "door_qr_demo",
          timestamp: new Date().toISOString(),
        }),
      });
      if (result.status === "not_found") {
        state.qrScanTimer = setTimeout(loop, 350);
        return;
      }
      if (result.status !== "found") {
        state.qrScanActive = false;
        elements.qrScanMeta.textContent = `Ошибка QR-сканирования: ${result.message || result.status}`;
        return;
      }
      state.qrScanActive = false;
      elements.qrScanMeta.textContent = `QR считан: ${result.employee.name} (${result.employee.card_id}) · ${elements.directionSelect.value === "entry" ? "вход" : "выход"}. Теперь подтвердите лицо.`;
      await refresh();
    } catch (error) {
      state.qrScanActive = false;
      elements.qrScanMeta.textContent = `Ошибка QR-сканирования: ${error.message}`;
    }
  };
  await loop();
}

async function confirmPendingFace() {
  const snapshot = captureDataUrl();
  await api("/api/access/verify-pending", { method: "POST", body: JSON.stringify({ snapshot_data_url: snapshot, timestamp: new Date().toISOString() }) });
  elements.qrScanMeta.textContent = `Операция "${elements.directionSelect.value === "entry" ? "вход" : "выход"}" завершена. Проверьте журнал.`;
  await refresh();
}

elements.startDoorCameraButton.addEventListener("click", () => startDoorCamera().catch((error) => alert(error.message)));
elements.scanQrButton.addEventListener("click", () => startQrScan().catch((error) => alert(error.message)));
elements.confirmPendingButton.addEventListener("click", () => confirmPendingFace().catch((error) => alert(error.message)));

window.addEventListener("load", async () => {
  try {
    const health = await loadHealth();
    if (!health.features?.server_qr_scan) {
      throw new Error("Запущен устаревший backend: нет server_qr_scan");
    }
    await navigator.mediaDevices.getUserMedia({ video: true, audio: false }).then((stream) => stream.getTracks().forEach((track) => track.stop()));
    await loadCameras();
    await refresh();
    setInterval(() => refresh().catch(() => {}), 3000);
  } catch (error) {
    alert(`Не удалось запустить door app: ${error.message}`);
  }
});
