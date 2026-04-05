const state = { bootstrap: null, health: null, roomStream: null };

const elements = {
  percoStatusLabel: document.getElementById("percoStatusLabel"),
  percoStatusMeta: document.getElementById("percoStatusMeta"),
  syncPercoButton: document.getElementById("syncPercoButton"),
  employeesList: document.getElementById("employeesList"),
  employeeForm: document.getElementById("employeeForm"),
  employeeName: document.getElementById("employeeName"),
  employeeCard: document.getElementById("employeeCard"),
  roomCameraSelect: document.getElementById("roomCameraSelect"),
  startRoomCameraButton: document.getElementById("startRoomCameraButton"),
  analyzeRoomButton: document.getElementById("analyzeRoomButton"),
  roomAnalyzeMeta: document.getElementById("roomAnalyzeMeta"),
  roomVideo: document.getElementById("roomVideo"),
  skudCount: document.getElementById("skudCount"),
  roomCount: document.getElementById("roomCount"),
  insideList: document.getElementById("insideList"),
  incidentsList: document.getElementById("incidentsList"),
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

function renderPerco(status) {
  const perco = status.perco_status || {};
  const detector = status.detector || {};
  const references = status.reference_coverage || {};
  elements.percoStatusLabel.textContent = perco.auth_ok ? "Подключен" : "Нет связи";
  elements.percoStatusLabel.className = perco.auth_ok ? "normal" : "alarm";
  elements.percoStatusMeta.textContent = perco.last_sync_at
    ? `v${status.app_version || "?"} · sync: ${new Date(perco.last_sync_at).toLocaleString()} · staff: ${perco.staff_count} · refs: ${references.ready || 0}/${references.total || 0} · detector: ${detector.backend || "n/a"} / ${detector.device || "n/a"}`
    : (perco.last_error || "Синхронизация еще не выполнялась");
}

function renderEmployees(employees) {
  elements.employeesList.innerHTML = "";
  employees.forEach((employee) => {
    const card = document.createElement("article");
    card.className = "employee-card";
    const meta = document.createElement("div");
    const percoRef = employee.has_reference ? `PERCo: ${employee.reference_source}` : "Нет в PERCo";
    const localRef = employee.has_local_fingerprint ? ` · Локальный отпечаток (v${employee.fingerprint_version || "?"})` : " · Нет локального отпечатка";
    const weakRef = employee.reference_is_weak ? " · weak ref" : "";
    meta.innerHTML = `<strong>${employee.name}</strong><span>${employee.card_id}</span><small>${employee.source === "perco" ? "PERCo" : "Локально"} · ${percoRef}${localRef}${weakRef}</small>`;
    
    const actions = document.createElement("div");
    actions.className = "employee-actions";
    const enrollBtn = document.createElement("button");
    enrollBtn.type = "button";
    enrollBtn.className = "ghost-button small";
    enrollBtn.textContent = "Обновить эталон (Enroll)";
    enrollBtn.onclick = () => enrollEmployee(employee.id).catch(err => alert(err.message));
    actions.append(enrollBtn);

    const media = document.createElement("div");
    media.className = "employee-media";
    const photo = document.createElement("img");
    photo.alt = employee.name;
    photo.src = employee.photo_url || employee.reference_snapshot || "";
    if (!photo.src) photo.className = "preview-empty";
    const qr = document.createElement("img");
    qr.alt = `QR ${employee.card_id}`;
    qr.src = employee.qr_url;
    qr.className = "qr-preview";
    media.append(photo, qr);
    card.append(meta, actions, media);
    elements.employeesList.append(card);
  });
}

async function enrollEmployee(employeeId) {
  if (!elements.roomVideo.srcObject) {
    throw new Error("Сначала включите камеру в секции 'Анализ кадра'");
  }
  const snapshot = captureDataUrl(elements.roomVideo);
  await api("/api/employees/enroll", {
    method: "POST",
    body: JSON.stringify({ employee_id: employeeId, snapshot_data_url: snapshot }),
  });
  await refresh();
}

function renderStatus(status) {
  renderPerco(status);
  elements.skudCount.textContent = String(status.skud_inside_count);
  elements.roomCount.textContent = String(status.room_people_count);
  elements.insideList.innerHTML = status.inside_people.length
    ? status.inside_people.map((item) => `<div class="log-item"><strong>${item.employee_name}</strong><span>${item.card_id}</span><small>С ${new Date(item.entered_at).toLocaleTimeString()}</small></div>`).join("")
    : '<div class="log-item muted">Никого нет внутри</div>';
  elements.incidentsList.innerHTML = status.active_incidents.length
    ? status.active_incidents.map((item) => `<div class="log-item incident"><strong>${item.incident_type}</strong><span>${item.message}</span><small>${new Date(item.timestamp).toLocaleTimeString()}</small></div>`).join("")
    : '<div class="log-item muted">Активных тревог нет</div>';
}

async function refresh() {
  const data = await api("/api/bootstrap");
  state.bootstrap = data;
  renderEmployees(data.employees);
  renderStatus(data.status);
}

async function loadCameras() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter((device) => device.kind === "videoinput");
  elements.roomCameraSelect.innerHTML = "";
  cameras.forEach((camera, index) => {
    const option = document.createElement("option");
    option.value = camera.deviceId;
    option.textContent = camera.label || `Камера ${index + 1}`;
    if (index === 0) option.selected = true;
    elements.roomCameraSelect.append(option);
  });
}

async function startRoomCamera() {
  if (state.roomStream) state.roomStream.getTracks().forEach((track) => track.stop());
  const stream = await navigator.mediaDevices.getUserMedia({
    video: elements.roomCameraSelect.value ? { deviceId: { exact: elements.roomCameraSelect.value } } : true,
    audio: false,
  });
  state.roomStream = stream;
  elements.roomVideo.srcObject = stream;
}

function captureDataUrl(video) {
  if (!video.videoWidth) throw new Error("Камера еще не готова");
  const canvas = elements.captureCanvas;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const targetWidth = 1280;
  const targetHeight = Math.max(720, Math.round((video.videoHeight / Math.max(video.videoWidth, 1)) * targetWidth));
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9);
}

async function syncPerco() {
  elements.percoStatusMeta.textContent = "Синхронизация...";
  await api("/api/perco/sync/staff", { method: "POST", body: JSON.stringify({}) });
  await refresh();
}

async function analyzeRoom() {
  const snapshot = captureDataUrl(elements.roomVideo);
  const result = await api("/api/room/analyze-frame", {
    method: "POST",
    body: JSON.stringify({ camera_id: "room-main", snapshot_data_url: snapshot, observed_at: new Date().toISOString() }),
  });
  const fallback = result.detector_fallback_reason ? ` · fallback: ${result.detector_fallback_reason}` : "";
  const ignored = result.ignored_low_quality_faces ? ` · weak faces: ${result.ignored_low_quality_faces}` : "";
  const weakRefs = result.weak_reference_employee_ids?.length ? ` · weak refs: ${result.weak_reference_employee_ids.length}` : "";
  elements.roomAnalyzeMeta.textContent = `Людей: ${result.people_count}, лиц: ${result.detected_faces}, неизвестных: ${result.unknown_faces}${ignored}${weakRefs} · ${result.detector_backend}/${result.detector_device}${fallback}`;
  await refresh();
}

async function addEmployee(event) {
  event.preventDefault();
  await api("/api/employees", { method: "POST", body: JSON.stringify({ name: elements.employeeName.value.trim(), card_id: elements.employeeCard.value.trim() }) });
  elements.employeeForm.reset();
  await refresh();
}

elements.employeeForm.addEventListener("submit", addEmployee);
elements.syncPercoButton.addEventListener("click", () => syncPerco().catch((error) => alert(error.message)));
elements.startRoomCameraButton.addEventListener("click", () => startRoomCamera().catch((error) => alert(error.message)));
elements.analyzeRoomButton.addEventListener("click", () => analyzeRoom().catch((error) => alert(error.message)));

window.addEventListener("load", async () => {
  try {
    const health = await loadHealth();
    if (!health.features?.room_analyze_frame) {
      throw new Error("Запущен устаревший backend: нет room_analyze_frame");
    }
    await navigator.mediaDevices.getUserMedia({ video: true, audio: false }).then((stream) => stream.getTracks().forEach((track) => track.stop()));
    await loadCameras();
    await refresh();
  } catch (error) {
    alert(`Не удалось запустить admin app: ${error.message}`);
  }
});
