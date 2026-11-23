const HISTORY_PAGE = 8;
const AGE_LABELS = ["dưới 12 tuổi", "12 – 17 tuổi", "18 – 30 tuổi", "trên 30 tuổi"];
const DROP_PROMPT = dropText.innerHTML;
const historyList = document.getElementById("historyList");
const historyEmpty = document.getElementById("historyEmpty");
const historyTotal = document.getElementById("historyTotal");
const historyMore = document.getElementById("historyMore");
const historyClear = document.getElementById("historyClear");
const historyError = document.getElementById("historyError");

let historyItems = [];
let historyCount = 0;
let activeHistory = "";
let clearArmed = null;

function showHistoryError(message) {
  historyError.textContent = message;
  historyError.hidden = !message;
}

function formatTime(iso) {
  return new Date(iso).toLocaleString("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function describeProfile(profile) {
  if (!profile) return "";
  const parts = [profile.is_female ? "nữ" : "nam", AGE_LABELS[profile.age_group] ?? ""];
  if (profile.pregnant) parts.push("mang thai hoặc cho con bú");
  if (profile.sensitive_skin) parts.push("da nhạy cảm");
  return parts.filter(Boolean).join(", ");
}

function historyCard(item) {
  const time = formatTime(item.created_at);
  const types = TYPES.filter((t) => item.counts[t.key])
    .map(
      (t) => `<span class="history-type" title="${t.label}">
        <span class="swatch" style="border-color:${colorOf(t.key)};background:${colorOf(t.key)}22"></span>${item.counts[t.key]}</span>`
    )
    .join("");
  const mode = item.mode === "screening" ? " · sàng lọc" : "";
  return `<li class="history-item${item.id === activeHistory ? " active" : ""}" data-id="${item.id}">
    <button type="button" class="history-open" aria-label="Xem lại lần phân tích lúc ${time}">
      <img src="/api/history/${item.id}/thumbnail" alt="" loading="lazy">
      <span class="history-info">
        <span class="history-time">${time}</span>
        <span class="history-main">${escapeHtml(item.severity_vi)} · ${item.total_lesions} nốt mụn</span>
        <span class="history-sub">Phác đồ ${escapeHtml(item.treatment_code)}${mode} · ${escapeHtml(item.file_name)}</span>
        <span class="history-types">${types}</span>
      </span>
    </button>
    <button type="button" class="history-delete" aria-label="Xóa lần phân tích lúc ${time}">Xóa</button>
  </li>`;
}

function renderHistory() {
  historyList.innerHTML = historyItems.map(historyCard).join("");
  historyEmpty.hidden = historyCount > 0;
  historyTotal.textContent = historyCount ? `${historyCount} lần phân tích` : "";
  historyMore.hidden = historyItems.length >= historyCount;
  historyClear.hidden = historyCount === 0;
}

function markActiveHistory(id) {
  activeHistory = id;
  historyList.querySelectorAll(".history-item").forEach((li) => li.classList.toggle("active", li.dataset.id === id));
}

async function fetchHistory(limit, offset) {
  const response = await fetch(`/api/history?limit=${limit}&offset=${offset}`);
  if (!response.ok) throw new Error("Không tải được lịch sử phân tích.");
  return response.json();
}

async function refreshHistory(activeId) {
  if (activeId !== undefined) activeHistory = activeId;
  try {
    const body = await fetchHistory(Math.min(50, Math.max(HISTORY_PAGE, historyItems.length)), 0);
    historyItems = body.items;
    historyCount = body.total;
    showHistoryError("");
  } catch (error) {
    showHistoryError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ để tải lịch sử." : error.message);
  }
  renderHistory();
}

async function loadMoreHistory() {
  historyMore.disabled = true;
  try {
    const body = await fetchHistory(HISTORY_PAGE, historyItems.length);
    const known = new Set(historyItems.map((item) => item.id));
    historyItems = historyItems.concat(body.items.filter((item) => !known.has(item.id)));
    historyCount = body.total;
    showHistoryError("");
  } catch (error) {
    showHistoryError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ để tải lịch sử." : error.message);
  }
  historyMore.disabled = false;
  renderHistory();
}

function loadPicture(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Không tải được ảnh đã lưu của lần phân tích này."));
    image.src = url;
  });
}

async function openHistory(id) {
  showHistoryError("");
  try {
    const response = await fetch(`/api/history/${id}`);
    const entry = await response.json();
    if (!response.ok) throw new Error(entry.detail || "Không mở được lần phân tích này.");
    const image = await loadPicture(`/api/history/${id}/image`);
    if (form.source.value === "camera") setSource("upload");
    showError("");
    picture = image;
    fileInput.value = "";
    dropText.innerHTML = DROP_PROMPT;
    submit.disabled = true;
    document.getElementById("empty").hidden = true;
    document.getElementById("viewer").hidden = false;
    showResult(entry.result);
    const profile = describeProfile(entry.result.profile);
    document.getElementById("meta").textContent =
      `Xem lại lần phân tích lúc ${formatTime(entry.created_at)} · ${entry.file_name}` + (profile ? ` · hồ sơ: ${profile}` : "");
    markActiveHistory(id);
    document.getElementById("viewer").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showHistoryError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ." : error.message);
    refreshHistory();
  }
}

function leaveHistoryView() {
  picture = null;
  result = null;
  activeHistory = "";
  document.getElementById("viewer").hidden = true;
  document.getElementById("results").hidden = true;
  document.getElementById("empty").hidden = form.source.value === "camera";
}

async function deleteHistory(id) {
  showHistoryError("");
  try {
    const response = await fetch(`/api/history/${id}`, { method: "DELETE" });
    if (!response.ok && response.status !== 404) throw new Error("Không xóa được lần phân tích này.");
    historyItems = historyItems.filter((item) => item.id !== id);
    if (activeHistory === id) leaveHistoryView();
    await refreshHistory();
  } catch (error) {
    showHistoryError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ." : error.message);
  }
}

function disarmClear() {
  clearTimeout(clearArmed);
  clearArmed = null;
  historyClear.textContent = "Xóa toàn bộ lịch sử";
  historyClear.classList.remove("armed");
}

async function clearHistory() {
  if (!clearArmed) {
    historyClear.textContent = "Bấm lần nữa để xóa hết, không khôi phục được";
    historyClear.classList.add("armed");
    clearArmed = setTimeout(disarmClear, 5000);
    return;
  }
  disarmClear();
  showHistoryError("");
  try {
    const response = await fetch("/api/history", { method: "DELETE" });
    if (!response.ok) throw new Error("Không xóa được lịch sử.");
    historyItems = [];
    if (activeHistory) leaveHistoryView();
    await refreshHistory();
  } catch (error) {
    showHistoryError(error.message === "Failed to fetch" ? "Không kết nối được máy chủ." : error.message);
  }
}

historyList.addEventListener("click", (event) => {
  const item = event.target.closest(".history-item");
  if (!item) return;
  if (event.target.closest(".history-delete")) deleteHistory(item.dataset.id);
  else if (event.target.closest(".history-open")) openHistory(item.dataset.id);
});
historyMore.addEventListener("click", loadMoreHistory);
historyClear.addEventListener("click", clearHistory);
refreshHistory();
