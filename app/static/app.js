const TYPES = [
  { key: "blackhead", label: "Mụn đầu đen" },
  { key: "whitehead", label: "Mụn đầu trắng" },
  { key: "papule", label: "Mụn sẩn (viêm đỏ)" },
  { key: "pustule", label: "Mụn mủ" },
  { key: "nodule", label: "Mụn bọc / nang" },
  { key: "dark_spot", label: "Thâm sau mụn" },
];
const css = getComputedStyle(document.documentElement);
const colorOf = (key) => css.getPropertyValue(`--${key}`).trim();

const form = document.getElementById("form");
const fileInput = document.getElementById("file");
const drop = document.getElementById("drop");
const dropText = document.getElementById("dropText");
const submit = document.getElementById("submit");
const errorBox = document.getElementById("error");
const pregnantRow = document.getElementById("pregnantRow");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let picture = null;
let result = null;
const hidden = new Set();

document.getElementById("legendPreview").innerHTML = TYPES.map(
  (t) => `<li><span class="swatch" style="border-color:${colorOf(t.key)}"></span>${t.label}</li>`
).join("");

const MODE_HINTS = {
  0: "Chỉ khoanh nốt mô hình khá chắc chắn. Ít khoanh nhầm, nhưng có thể bỏ sót nốt mờ.",
  1: "Khoanh cả vùng nghi ngờ để ít bỏ sót nốt (tìm được khoảng 82% số nốt), đổi lại nhiều khung khoanh nhầm hơn.",
};

form.addEventListener("change", (event) => {
  if (event.target.name === "screening") {
    document.getElementById("modeHint").textContent = MODE_HINTS[event.target.value];
  }
  if (event.target.name === "is_female") {
    pregnantRow.hidden = event.target.value !== "1";
    if (pregnantRow.hidden) pregnantRow.querySelector("input").checked = false;
  }
});

fileInput.addEventListener("change", () => fileInput.files[0] && loadFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((name) =>
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("over");
  })
);
["dragleave", "drop"].forEach((name) =>
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("over");
  })
);
drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  loadFile(file);
});

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function loadFile(file, afterLoad) {
  showError("");
  if (!file.type.startsWith("image/")) {
    showError("Tệp đã chọn không phải ảnh. Hãy chọn ảnh JPG hoặc PNG.");
    return;
  }
  const image = new Image();
  image.onload = () => {
    picture = image;
    result = null;
    markActiveHistory("");
    dropText.textContent = file.name;
    submit.disabled = false;
    document.getElementById("empty").hidden = true;
    document.getElementById("viewer").hidden = false;
    document.getElementById("results").hidden = true;
    document.getElementById("lowRes").hidden = true;
    document.getElementById("meta").textContent = `${image.naturalWidth} × ${image.naturalHeight} px`;
    draw();
    if (afterLoad) afterLoad();
  };
  image.src = URL.createObjectURL(file);
}

function draw() {
  if (!picture) return;
  canvas.width = picture.naturalWidth;
  canvas.height = picture.naturalHeight;
  ctx.drawImage(picture, 0, 0);
  if (!result) return;
  const sx = picture.naturalWidth / result.image_size[0];
  const sy = picture.naturalHeight / result.image_size[1];
  const stroke = Math.max(2, Math.round(Math.max(canvas.width, canvas.height) / 450));
  ctx.lineWidth = stroke;
  for (const lesion of result.lesions) {
    if (hidden.has(lesion.type)) continue;
    const [x1, y1, x2, y2] = lesion.box;
    const pad = stroke * 1.5;
    ctx.lineWidth = lesion.suspect ? Math.max(1, stroke * 0.6) : stroke;
    ctx.globalAlpha = lesion.suspect ? 0.6 : 1;
    ctx.strokeStyle = colorOf(lesion.type);
    ctx.setLineDash(lesion.type_confident === false ? [stroke * 2.5, stroke * 1.8] : []);
    ctx.beginPath();
    ctx.roundRect(x1 * sx - pad, y1 * sy - pad, (x2 - x1) * sx + pad * 2, (y2 - y1) * sy + pad * 2, stroke * 2);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
  ctx.lineWidth = stroke;
}

function renderLedger() {
  const ledger = document.getElementById("ledger");
  ledger.innerHTML = TYPES.map((t) => {
    const count = result.counts[t.key] ?? 0;
    return `<li><button type="button" data-key="${t.key}" aria-pressed="${!hidden.has(t.key)}">
      <span class="swatch" style="border-color:${colorOf(t.key)};background:${colorOf(t.key)}22"></span>
      <span>${t.label}</span><span class="count">${count}</span></button></li>`;
  }).join("");
  ledger.querySelectorAll("button").forEach((button) =>
    button.addEventListener("click", () => {
      const key = button.dataset.key;
      hidden.has(key) ? hidden.delete(key) : hidden.add(key);
      button.setAttribute("aria-pressed", String(!hidden.has(key)));
      draw();
    })
  );
  const marks = result.counts.dark_spot ?? 0;
  document.getElementById("totalLine").textContent =
    `${result.total_lesions} nốt mụn` + (marks ? ` · ${marks} vết thâm` : "");
  const uncertain = result.uncertain_lesions ?? 0;
  const note = document.getElementById("uncertainNote");
  note.hidden = !uncertain;
  note.textContent = `${uncertain} nốt viền nét đứt: mô hình chưa chắc chắn về loại, nên xem kỹ hoặc hỏi bác sĩ.`;
  const screeningNote = document.getElementById("screeningNote");
  screeningNote.hidden = result.mode !== "screening";
  if (result.mode === "screening") {
    screeningNote.textContent =
      `Chế độ sàng lọc: khoanh ${result.lesions.length} vùng, trong đó ${result.suspect_lesions} vùng nghi ngờ viền mảnh, mờ. ` +
      "Số đếm, mức độ và phác đồ vẫn tính theo chế độ chính xác.";
  }
}

function escapeHtml(text) {
  return text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function renderRegimen() {
  const t = result.treatment;
  const items = [...t.steps, ...t.extra].map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  document.getElementById("regimen").innerHTML = `
    <span class="code">Phác đồ gợi ý · ${t.code} · độ tin cậy ${Math.round(t.confidence * 100)}%</span>
    <h3>${escapeHtml(t.name)}</h3>
    <p>${escapeHtml(t.summary)}</p>
    <ul>${items}</ul>
    ${t.refer ? '<p class="refer">Nên đi khám bác sĩ da liễu để được kê đơn và theo dõi.</p>' : ""}
    <p class="disclaimer">${escapeHtml(t.disclaimer)}</p>`;
}

function renderSeverity() {
  document.querySelectorAll("#scale li").forEach((li, index) => li.classList.toggle("on", index === result.severity));
  document.getElementById("sevName").textContent = result.severity_vi;
}

const assistantBox = document.getElementById("assistant");
const chatLog = document.getElementById("chatLog");
const askForm = document.getElementById("askForm");
const askInput = document.getElementById("askInput");
let assistantEnabled = false;
let chatHistory = [];
let asking = false;

fetch("/api/health")
  .then((response) => response.json())
  .then((health) => {
    assistantEnabled = Boolean(health.assistant);
  })
  .catch(() => {});

function renderAnswer(text) {
  const inline = (line) =>
    escapeHtml(line)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<em>$2</em>");
  const html = [];
  let list = [];
  const flush = () => {
    if (list.length) html.push(`<ul>${list.join("")}</ul>`);
    list = [];
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (/^[-•*]\s+/.test(line)) {
      list.push(`<li>${inline(line.replace(/^[-•*]\s+/, ""))}</li>`);
      continue;
    }
    flush();
    if (line) html.push(`<p>${inline(line.replace(/^#+\s*/, ""))}</p>`);
  }
  flush();
  return html.join("");
}

function addBubble(kind, html) {
  const bubble = document.createElement("div");
  bubble.className = `bubble ${kind}`;
  bubble.innerHTML = html;
  chatLog.appendChild(bubble);
  chatLog.scrollTop = chatLog.scrollHeight;
  return bubble;
}

function setAsking(value) {
  asking = value;
  document.getElementById("askButton").disabled = value;
  document.querySelectorAll("#chips button").forEach((button) => (button.disabled = value));
}

function resetAssistant() {
  chatHistory = [];
  chatLog.innerHTML = "";
  askInput.value = "";
  assistantBox.hidden = !assistantEnabled;
}

async function ask(question) {
  question = question.trim();
  if (!question || asking || !result) return;
  setAsking(true);
  addBubble("user", escapeHtml(question));
  const waiting = addBubble("bot wait", "Trợ lý đang soạn câu trả lời…");
  try {
    const response = await fetch("/api/assistant", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ result, question, history: chatHistory }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || "Trợ lý chưa trả lời được, hãy thử lại.");
    waiting.className = "bubble bot";
    waiting.innerHTML = renderAnswer(body.answer);
    chatHistory.push({ role: "user", content: question }, { role: "assistant", content: body.answer });
  } catch (error) {
    waiting.className = "bubble bot fail";
    waiting.textContent = error.message === "Failed to fetch" ? "Không kết nối được máy chủ." : error.message;
  } finally {
    setAsking(false);
    chatLog.scrollTop = chatLog.scrollHeight;
  }
}

document.getElementById("chips").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-q]");
  if (button) ask(button.dataset.q);
});
askForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = askInput.value;
  askInput.value = "";
  ask(question);
});

function showResult(body) {
  result = body;
  hidden.clear();
  draw();
  renderLedger();
  renderSeverity();
  renderRegimen();
  resetAssistant();
  document.getElementById("results").hidden = false;
  document.getElementById("lowRes").hidden = !body.low_resolution;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files[0]) {
    showError("Hãy chọn ảnh trước khi phân tích.");
    return;
  }
  showError("");
  submit.disabled = true;
  submit.textContent = "Đang phân tích…";
  document.getElementById("loading").hidden = false;
  try {
    const data = new FormData(form);
    data.delete("source");
    data.set("image", fileInput.files[0]);
    data.set("pregnant", form.pregnant.checked ? "1" : "0");
    data.set("sensitive_skin", form.sensitive_skin.checked ? "1" : "0");
    data.set("screening", form.screening.value);
    data.set("save_history", form.save_history.checked ? "1" : "0");
    const response = await fetch("/api/analyze", { method: "POST", body: data });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || "Máy chủ không xử lý được ảnh.");
    showResult(body);
    document.getElementById("meta").textContent =
      `${picture.naturalWidth} × ${picture.naturalHeight} px · xử lý trong ${(body.elapsed_ms / 1000).toFixed(1)} giây`;
    if (body.history_id) refreshHistory(body.history_id);
  } catch (error) {
    showError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ. Kiểm tra server đang chạy." : error.message);
  } finally {
    document.getElementById("loading").hidden = true;
    submit.disabled = false;
    submit.textContent = "Phân tích ảnh";
  }
});
