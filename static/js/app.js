/* VisionSuite — Frontend */
const socket = io({ transports: ["websocket", "polling"] });

const uploadZone    = document.getElementById("upload-zone");
const fileInput     = document.getElementById("file-input");
const filePreview   = document.getElementById("file-preview");
const fpIcon        = document.getElementById("fp-icon");
const fpName        = document.getElementById("fp-name");
const fpSize        = document.getElementById("fp-size");
const fpClear       = document.getElementById("fp-clear");
const processBtn    = document.getElementById("process-btn");
const processBtnTx  = document.getElementById("process-btn-text");
const progressWrap  = document.getElementById("progress-wrap");
const progressFill  = document.getElementById("progress-bar-fill");
const progressPct   = document.getElementById("progress-pct");
const progressLbl   = document.getElementById("progress-label");
const results       = document.getElementById("results");
const resetBtn      = document.getElementById("reset-btn");
const refToggle     = document.getElementById("ref-toggle");
const refToggleIcon = document.getElementById("ref-toggle-icon");
const refBody       = document.getElementById("ref-body");
const refInput      = document.getElementById("ref-input");
const refPreview    = document.getElementById("ref-preview");
const refPlaceholder= document.getElementById("ref-placeholder");
const refImgPreview = document.getElementById("ref-img-preview");
const refClearBtn   = document.getElementById("ref-clear-btn");

let selectedFile = null;
let refFile      = null;

const isVideo = f => f.type.startsWith("video/");
const fmtSize = b => b > 1e6 ? `${(b/1e6).toFixed(1)} MB` : `${(b/1e3).toFixed(0)} KB`;

// ── Main upload ────────────────────────────────────────────────────────────
uploadZone.addEventListener("dragover",  e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragleave", ()  => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault(); uploadZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0]; if (f) setFile(f);
});
uploadZone.addEventListener("click", e => {
  if (e.target === uploadZone || ["uz-icon","uz-title","uz-sub"].some(c => e.target.classList.contains(c)))
    fileInput.click();
});
fileInput.addEventListener("change", () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });
fpClear.addEventListener("click", e => { e.stopPropagation(); clearFile(); });

function setFile(f) {
  selectedFile = f;
  fpIcon.textContent = isVideo(f) ? "🎬" : "🖼️";
  fpName.textContent = f.name;
  fpSize.textContent = fmtSize(f.size);
  uploadZone.classList.add("hidden");
  filePreview.classList.remove("hidden");
}
function clearFile() {
  selectedFile = null; fileInput.value = "";
  filePreview.classList.add("hidden");
  uploadZone.classList.remove("hidden");
  clearRef();
}

// ── Reference image ────────────────────────────────────────────────────────
refToggle.addEventListener("click", () => {
  const open = !refBody.classList.contains("hidden");
  refBody.classList.toggle("hidden", open);
  refToggleIcon.classList.toggle("open", !open);
});
refInput.addEventListener("change", () => { if (refInput.files[0]) setRef(refInput.files[0]); });
refClearBtn.addEventListener("click", e => { e.stopPropagation(); clearRef(); });

function setRef(f) {
  refFile = f;
  refImgPreview.src = URL.createObjectURL(f);
  refPreview.classList.remove("hidden");
  refPlaceholder.classList.add("hidden");
  processBtnTx.textContent = "🔍 Search Person";
}
function clearRef() {
  refFile = null; refInput.value = "";
  refPreview.classList.add("hidden");
  refPlaceholder.classList.remove("hidden");
  processBtnTx.textContent = "⚡ Run Analysis";
}

// ── Process ────────────────────────────────────────────────────────────────
processBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  processBtn.disabled = true;
  processBtnTx.textContent = "⏳ Uploading...";

  const fd = new FormData();
  fd.append("file", selectedFile);
  if (refFile) fd.append("ref", refFile);

  if (isVideo(selectedFile)) {
    fd.append("sid", socket.id);
    progressWrap.classList.remove("hidden");
    progressFill.style.width = "0%";
    progressPct.textContent  = "0%";
    progressLbl.textContent  = refFile ? "Searching for person in video..." : "Processing video frames...";
    try {
      const res = await fetch("/api/process-video-async", { method: "POST", body: fd });
      const d   = await res.json();
      if (d.error) throw new Error(d.error);
      processBtnTx.textContent = "⏳ Processing...";
    } catch (err) { alert("Error: " + err.message); resetUI(); }
  } else {
    processBtnTx.textContent = refFile ? "🔍 Searching..." : "⏳ Analyzing...";
    try {
      const res  = await fetch("/api/process", { method: "POST", body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      showResults(data);
    } catch (err) { alert("Error: " + err.message); resetUI(); }
  }
});

// ── Socket ─────────────────────────────────────────────────────────────────
socket.on("video_progress", d => {
  progressFill.style.width = d.pct + "%";
  progressPct.textContent  = d.pct + "%";
});
socket.on("video_done",  data => { progressWrap.classList.add("hidden"); showResults(data); });
socket.on("video_error", d    => { alert("Video error: " + d.error); resetUI(); });

// ── Show results ───────────────────────────────────────────────────────────
function showResults(data) {
  document.getElementById("upload-panel").classList.add("hidden");
  progressWrap.classList.add("hidden");
  results.classList.remove("hidden");

  document.getElementById("sum-persons").textContent = data.person_count;

  const matchCard = document.getElementById("sum-match-card");
  if (data.search_mode) {
    matchCard.style.display = "";
    document.getElementById("sum-matches").textContent = data.match_count;
  } else {
    matchCard.style.display = "none";
  }

  if (data.type === "image") {
    document.getElementById("sum-enhanced").textContent = data.was_enhanced ? "Applied ✓" : "Not needed";
    document.getElementById("sum-blur").textContent     = data.blur_score;
    document.getElementById("sum-frames-card").style.display = "none";
  } else {
    document.getElementById("sum-enhanced").textContent = "—";
    document.getElementById("sum-blur").textContent     = "—";
    document.getElementById("sum-frames-card").style.display = "";
    document.getElementById("sum-frames").textContent = `${data.frames_sampled} / ${data.total_frames}`;
  }

  const imgSection = document.getElementById("img-section");
  if (data.annotated) {
    document.getElementById("img-annotated").src = "data:image/jpeg;base64," + data.annotated;
    imgSection.classList.remove("hidden");
  } else { imgSection.classList.add("hidden"); }

  if (data.enhanced) {
    document.getElementById("img-enhanced").src = "data:image/jpeg;base64," + data.enhanced;
    document.getElementById("tab-enhanced-btn").style.display = "";
  } else { document.getElementById("tab-enhanced-btn").style.display = "none"; }

  if (data.original)
    document.getElementById("img-original").src = "data:image/jpeg;base64," + data.original;

  const grid       = document.getElementById("crops-grid");
  const noPers     = document.getElementById("no-persons");
  const cropsCount = document.getElementById("crops-count");
  grid.innerHTML   = "";

  cropsCount.textContent = data.search_mode
    ? `${data.match_count} match${data.match_count !== 1 ? "es" : ""} of ${data.crops.length} persons`
    : `${data.crops.length} found`;

  if (data.crops.length === 0) {
    noPers.classList.remove("hidden");
  } else {
    noPers.classList.add("hidden");
    const sorted = data.search_mode
      ? [...data.crops].sort((a,b) => (b.match?1:0)-(a.match?1:0) || b.similarity-a.similarity)
      : data.crops;

    sorted.forEach(c => {
      const card = document.createElement("div");
      card.className   = "crop-card";
      card.style.position = "relative";
      if (data.search_mode) card.classList.add(c.match ? "match" : "no-match");

      const badge   = data.search_mode && c.match ? `<div class="match-badge">✓ MATCH</div>` : "";
      const simLine = data.search_mode
        ? `<span class="crop-sim">Similarity: ${(c.similarity*100).toFixed(0)}%</span>` : "";

      card.innerHTML = `
        ${badge}
        <img src="data:image/jpeg;base64,${c.image}" alt="Person ${c.id}" loading="lazy"/>
        <div class="crop-meta">
          <span class="crop-id">Person ${c.id}</span>
          <span class="crop-conf">${(c.confidence*100).toFixed(0)}%</span>
        </div>${simLine}`;
      grid.appendChild(card);
    });
  }

  resetBtn.style.display   = "block";
  processBtn.disabled      = false;
  processBtnTx.textContent = refFile ? "🔍 Search Person" : "⚡ Run Analysis";
}

// ── Tabs ───────────────────────────────────────────────────────────────────
document.querySelectorAll(".img-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".img-tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".img-panel").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(tab.dataset.target).classList.add("active");
  });
});

// ── Reset ──────────────────────────────────────────────────────────────────
resetBtn.addEventListener("click", () => {
  results.classList.add("hidden");
  document.getElementById("upload-panel").classList.remove("hidden");
  clearFile(); resetUI();
});
function resetUI() {
  processBtn.disabled      = false;
  processBtnTx.textContent = refFile ? "🔍 Search Person" : "⚡ Run Analysis";
  progressWrap.classList.add("hidden");
}
