/* ═══════════════════════════════════════════════
   InfraVision — app.js  (dual-panel edition)
   Two completely independent upload + detect flows:
     • Road panel  → POST /predict/road
     • Rail panel  → POST /predict/rail
═══════════════════════════════════════════════ */

// ── Panel factory ────────────────────────────────────────────────
// Builds a self-contained controller for one domain panel.

function createPanel({ domain, fileInputId, browseId, changeId, zoneId,
                        idleId, previewId, previewImgId,
                        analyseId, loadingId,
                        resultsId, badgeId, resultImgId,
                        listId, emptyId,
                        resetId, errorBoxId, errorMsgId,
                        fillClass, valueClass, tagClass }) {

  const fileInput  = document.getElementById(fileInputId);
  const browseBtn  = document.getElementById(browseId);
  const changeBtn  = document.getElementById(changeId);
  const zone       = document.getElementById(zoneId);
  const idle       = document.getElementById(idleId);
  const preview    = document.getElementById(previewId);
  const previewImg = document.getElementById(previewImgId);
  const analyseBtn = document.getElementById(analyseId);
  const loading    = document.getElementById(loadingId);
  const results    = document.getElementById(resultsId);
  const badge      = document.getElementById(badgeId);
  const resultImg  = document.getElementById(resultImgId);
  const list       = document.getElementById(listId);
  const empty      = document.getElementById(emptyId);
  const resetBtn   = document.getElementById(resetId);
  const errorBox   = document.getElementById(errorBoxId);
  const errorMsg   = document.getElementById(errorMsgId);

  let selectedFile = null;

  // ── File triggers ──────────────────────────
  browseBtn.addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
  changeBtn.addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
  zone.addEventListener("click", () => { if (!selectedFile) fileInput.click(); });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) loadPreview(fileInput.files[0]);
  });

  // ── Drag & drop ────────────────────────────
  zone.addEventListener("dragover",  (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", ()  => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault(); zone.classList.remove("dragover");
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith("image/")) loadPreview(f);
  });

  // ── Load preview ───────────────────────────
  function loadPreview(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (ev) => {
      previewImg.src = ev.target.result;
      idle.classList.add("hidden");
      preview.classList.remove("hidden");
      analyseBtn.disabled = false;
      hideError(); hideResults();
    };
    reader.readAsDataURL(file);
  }

  // ── Analyse ────────────────────────────────
  analyseBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    showLoading(); hideResults(); hideError();

    const form = new FormData();
    form.append("image", selectedFile);

    try {
      const resp = await fetch(`/predict/${domain}`, { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok || data.error) { showError(data.error || "Server error."); return; }
      renderResults(data);
    } catch (err) {
      showError("Network error: " + err.message);
    } finally {
      hideLoading();
    }
  });

  // ── Render results ─────────────────────────
  function renderResults({ result_image, detections, count }) {
    resultImg.src = `data:image/jpeg;base64,${result_image}`;
    badge.textContent = `${count} object${count !== 1 ? "s" : ""} detected`;
    list.innerHTML = "";

    if (!detections || detections.length === 0) {
      empty.classList.remove("hidden");
    } else {
      empty.classList.add("hidden");
      detections.forEach(({ label, confidence, domain: dom }, i) => {
        const li = document.createElement("li");
        li.className = "detection-item";
        li.style.animationDelay = `${i * 60}ms`;
        li.innerHTML = `
          <div class="detection-top">
            <span class="detection-label">${esc(label)}</span>
            <span class="domain-tag ${tagClass}">${esc(dom)}</span>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar">
              <div class="${fillClass}" style="width:0%" data-conf="${confidence}"></div>
            </div>
            <span class="conf-value ${valueClass}">${confidence}%</span>
          </div>`;
        list.appendChild(li);
      });
      requestAnimationFrame(() => {
        document.querySelectorAll(`.${fillClass}`).forEach(el => {
          el.style.width = el.dataset.conf + "%";
        });
      });
    }
    results.classList.remove("hidden");
    results.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ── Reset ──────────────────────────────────
  resetBtn.addEventListener("click", reset);
  function reset() {
    selectedFile = null;
    fileInput.value = "";
    previewImg.src = "";
    resultImg.src  = "";
    list.innerHTML = "";
    preview.classList.add("hidden");
    idle.classList.remove("hidden");
    analyseBtn.disabled = true;
    hideResults(); hideError();
  }

  // ── UI helpers ─────────────────────────────
  function showLoading()  { loading.classList.remove("hidden"); analyseBtn.disabled = true; }
  function hideLoading()  { loading.classList.add("hidden");    analyseBtn.disabled = false; }
  function hideResults()  { results.classList.add("hidden"); }
  function showError(msg) { errorMsg.textContent = msg; errorBox.classList.remove("hidden"); }
  function hideError()    { errorBox.classList.add("hidden"); }
}

function esc(str) {
  const d = document.createElement("div");
  d.appendChild(document.createTextNode(str));
  return d.innerHTML;
}

// ── Initialise both panels ───────────────────────────────────────

createPanel({
  domain:      "road",
  fileInputId: "roadFileInput",
  browseId:    "roadBrowseBtn",
  changeId:    "roadChangeBtn",
  zoneId:      "roadUploadZone",
  idleId:      "roadIdle",
  previewId:   "roadPreview",
  previewImgId:"roadPreviewImg",
  analyseId:   "roadAnalyseBtn",
  loadingId:   "roadLoading",
  resultsId:   "roadResults",
  badgeId:     "roadBadge",
  resultImgId: "roadResultImg",
  listId:      "roadDetectionsList",
  emptyId:     "roadEmpty",
  resetId:     "roadResetBtn",
  errorBoxId:  "roadError",
  errorMsgId:  "roadErrorMsg",
  fillClass:   "road-fill",
  valueClass:  "road-value",
  tagClass:    "tag-road",
});

createPanel({
  domain:      "rail",
  fileInputId: "railFileInput",
  browseId:    "railBrowseBtn",
  changeId:    "railChangeBtn",
  zoneId:      "railUploadZone",
  idleId:      "railIdle",
  previewId:   "railPreview",
  previewImgId:"railPreviewImg",
  analyseId:   "railAnalyseBtn",
  loadingId:   "railLoading",
  resultsId:   "railResults",
  badgeId:     "railBadge",
  resultImgId: "railResultImg",
  listId:      "railDetectionsList",
  emptyId:     "railEmpty",
  resetId:     "railResetBtn",
  errorBoxId:  "railError",
  errorMsgId:  "railErrorMsg",
  fillClass:   "rail-fill",
  valueClass:  "rail-value",
  tagClass:    "tag-rail",
});
