const cameraBox = document.getElementById("cameraBox");
const cameraToggle = document.getElementById("cameraToggle");
const captureButton = document.getElementById("capture");
const liveBox = document.getElementById("live");
const liveFrame = document.getElementById("liveFrame");
const liveIdle = document.getElementById("liveIdle");
const liveBadge = document.getElementById("liveBadge");
const liveMeta = document.getElementById("liveMeta");
const liveTotal = document.getElementById("liveTotal");
const liveCounts = document.getElementById("liveCounts");
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const overlayCtx = overlay.getContext("2d");
const grabCanvas = document.createElement("canvas");
const grabCtx = grabCanvas.getContext("2d");

const CAMERA_ERRORS = {
  NotAllowedError: "Trình duyệt chưa được cấp quyền dùng camera. Hãy bấm biểu tượng camera trên thanh địa chỉ để cho phép rồi thử lại.",
  NotFoundError: "Không tìm thấy camera trên máy này.",
  NotReadableError: "Camera đang được ứng dụng khác sử dụng. Hãy tắt ứng dụng đó rồi thử lại.",
};

let stream = null;
let liveSession = "";
let liveRunning = false;
let frameRate = 0;

function renderLiveCounts(counts) {
  liveCounts.innerHTML = TYPES.map((t) => {
    const count = counts ? counts[t.key] ?? 0 : 0;
    return `<li class="${count ? "" : "zero"}">
      <span class="swatch" style="border-color:${colorOf(t.key)};background:${colorOf(t.key)}22"></span>
      <span>${t.label}</span><span class="count">${count}</span></li>`;
  }).join("");
}

function setSource(source) {
  const camera = source === "camera";
  form.source.value = source;
  cameraBox.hidden = !camera;
  captureButton.hidden = !camera;
  drop.hidden = camera;
  submit.hidden = camera;
  liveBox.hidden = !camera;
  showError("");
  if (camera) {
    document.getElementById("empty").hidden = true;
    document.getElementById("viewer").hidden = true;
    document.getElementById("results").hidden = true;
    return;
  }
  stopCamera();
  document.getElementById("empty").hidden = Boolean(picture);
  document.getElementById("viewer").hidden = !picture;
  document.getElementById("results").hidden = !result;
}

function grabFrame() {
  grabCanvas.width = video.videoWidth;
  grabCanvas.height = video.videoHeight;
  grabCtx.drawImage(video, 0, 0);
  return new Promise((resolve) => grabCanvas.toBlob(resolve, "image/jpeg", 0.9));
}

function drawLive(body) {
  overlay.width = body.image_size[0];
  overlay.height = body.image_size[1];
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  const stroke = Math.max(2, Math.round(Math.max(overlay.width, overlay.height) / 450));
  const pad = stroke * 1.5;
  overlayCtx.lineWidth = stroke;
  for (const lesion of body.lesions) {
    const [x1, y1, x2, y2] = lesion.box;
    overlayCtx.strokeStyle = colorOf(lesion.type);
    overlayCtx.beginPath();
    overlayCtx.roundRect(x1 - pad, y1 - pad, x2 - x1 + pad * 2, y2 - y1 + pad * 2, stroke * 2);
    overlayCtx.stroke();
  }
}

function renderLive(body, loopMs) {
  drawLive(body);
  renderLiveCounts(body.counts);
  const marks = body.counts.dark_spot ?? 0;
  liveTotal.textContent = `${body.total_lesions} nốt mụn` + (marks ? ` · ${marks} vết thâm` : "");
  frameRate = frameRate ? frameRate * 0.8 + (1000 / loopMs) * 0.2 : 1000 / loopMs;
  liveMeta.textContent =
    `${body.image_size[0]} × ${body.image_size[1]} px · khoảng ${frameRate.toFixed(1)} khung hình/giây · máy chủ xử lý ${Math.round(body.elapsed_ms)} ms mỗi khung`;
  liveBox.dataset.frames = String(Number(liveBox.dataset.frames || 0) + 1);
}

async function liveLoop(session) {
  liveRunning = true;
  let failures = 0;
  while (stream && liveSession === session) {
    if (document.hidden || !video.videoWidth) {
      await new Promise((resolve) => setTimeout(resolve, 200));
      continue;
    }
    const started = performance.now();
    try {
      const data = new FormData();
      data.set("image", await grabFrame(), "khung.jpg");
      data.set("session", session);
      const response = await fetch("/api/realtime", { method: "POST", body: data });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Máy chủ không xử lý được khung hình.");
      if (!stream || liveSession !== session) break;
      renderLive(body, performance.now() - started);
      failures = 0;
      showError("");
    } catch (error) {
      failures += 1;
      showError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ. Kiểm tra server đang chạy." : error.message);
      if (failures >= 5) {
        stopCamera();
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
  }
  liveRunning = false;
}

async function startCamera() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Trình duyệt không cho dùng camera ở địa chỉ này. Hãy mở web bằng http://127.0.0.1:8010 trên chính máy đang chạy server.");
    return;
  }
  cameraToggle.disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 } },
    });
  } catch (error) {
    showError(CAMERA_ERRORS[error.name] || `Không bật được camera: ${error.message}`);
    cameraToggle.disabled = false;
    return;
  }
  const facing = stream.getVideoTracks()[0].getSettings().facingMode;
  liveFrame.classList.toggle("mirror", facing !== "environment");
  video.srcObject = stream;
  await video.play().catch(() => {});
  liveSession = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  frameRate = 0;
  liveBox.dataset.frames = "0";
  liveFrame.hidden = false;
  liveIdle.hidden = true;
  liveBadge.hidden = false;
  cameraToggle.textContent = "Tắt camera";
  cameraToggle.disabled = false;
  captureButton.disabled = false;
  liveLoop(liveSession);
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  liveSession = "";
  video.srcObject = null;
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  liveFrame.hidden = true;
  liveIdle.hidden = false;
  liveBadge.hidden = true;
  liveMeta.textContent = "";
  liveTotal.textContent = "Chưa có khung hình";
  renderLiveCounts(null);
  cameraToggle.textContent = "Bật camera";
  captureButton.disabled = true;
}

async function captureAndAnalyze() {
  if (!stream || !video.videoWidth) return;
  captureButton.disabled = true;
  const blob = await grabFrame();
  const stamp = new Date().toTimeString().slice(0, 8).replaceAll(":", "");
  const file = new File([blob], `camera_${stamp}.jpg`, { type: "image/jpeg" });
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  setSource("upload");
  loadFile(file, () => form.requestSubmit());
}

form.addEventListener("change", (event) => {
  if (event.target.name === "source") setSource(event.target.value);
});
cameraToggle.addEventListener("click", () => (stream ? stopCamera() : startCamera()));
captureButton.addEventListener("click", captureAndAnalyze);
window.addEventListener("pagehide", stopCamera);
renderLiveCounts(null);
