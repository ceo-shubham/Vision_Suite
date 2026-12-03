/* ZENSTRO PhotoFinder (zenstro.in) Frontend */
const socket = typeof io === "function" ? io({ transports: ["websocket", "polling"] }) : null;

const IMAGE_EXT_RE = /\.(jpe?g|png|bmp|webp|tiff?)$/i;
const ZIP_EXT_RE   = /\.zip$/i;
const fmtSize      = b => b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`;

// Mode Switcher
const modeTabs   = document.querySelectorAll(".mode-tab");
const modePanels = document.querySelectorAll(".mode-panel");

modeTabs.forEach(btn => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    modeTabs.forEach(t => {
      const active = t === btn;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    });
    modePanels.forEach(p => p.classList.toggle("active", p.id === `mode-${mode}`));
  });
});

// MODE 1: EVENT ALBUM FINDER
const evDropZone       = document.getElementById("event-drop-zone");
const evFilesInput     = document.getElementById("event-files-input");
const evFolderInput    = document.getElementById("event-folder-input");
const evZipInput       = document.getElementById("event-zip-input");
const evQueueBox       = document.getElementById("event-queue-box");
const evQueueTitle     = document.getElementById("event-queue-title");
const evQueueSize      = document.getElementById("event-queue-size");
const evQueueClear     = document.getElementById("event-queue-clear");
const evPreRefToggle   = document.getElementById("event-pre-ref-toggle");
const evPreRefIcon     = document.getElementById("event-pre-ref-icon");
const evPreRefBody     = document.getElementById("event-pre-ref-body");
const evPreRefInput    = document.getElementById("event-pre-ref-input");
const evPreRefPreview  = document.getElementById("event-pre-ref-preview");
const evPreRefImg      = document.getElementById("event-pre-ref-img");
const evPreRefHolder   = document.getElementById("event-pre-ref-placeholder");
const evPreRefClear    = document.getElementById("event-pre-ref-clear");
const evStartBtn       = document.getElementById("event-start-btn");
const evProgressWrap   = document.getElementById("event-progress-wrap");
const evProgressLabel  = document.getElementById("event-progress-label");
const evProgressPct    = document.getElementById("event-progress-pct");
const evProgressFill   = document.getElementById("event-progress-fill");
const evProgressStats  = document.getElementById("event-progress-stats");
const evUploadPanel    = document.getElementById("event-upload-panel");
const evDashboard      = document.getElementById("event-dashboard");

const evSumPhotos      = document.getElementById("ev-sum-photos");
const evSumHeadcount   = document.getElementById("ev-sum-headcount");
const evSumFaces       = document.getElementById("ev-sum-faces");
const evSumMatches     = document.getElementById("ev-sum-matches");

const evRefInput       = document.getElementById("ev-ref-input");
const evRefImg         = document.getElementById("ev-ref-img");
const evRefEmpty       = document.getElementById("ev-ref-empty");
const evSearchBtn      = document.getElementById("ev-search-btn");
const evClearSearchBtn = document.getElementById("ev-clear-search-btn");
const evSearchStatus   = document.getElementById("ev-search-status");
const evThreshold      = document.getElementById("ev-threshold");
const evThresholdVal   = document.getElementById("ev-threshold-val");
const evDownloadZipBtn = document.getElementById("ev-download-zip-btn");
const evAddMoreBtn     = document.getElementById("ev-add-more-btn");
const evResetBtn       = document.getElementById("ev-reset-btn");

const evFacesWrap      = document.getElementById("ev-faces-wrap");
const evFacesStrip     = document.getElementById("ev-faces-strip");
const evFacesBadge     = document.getElementById("ev-faces-badge");
const evTabMatched     = document.getElementById("ev-tab-matched");
const evTabAll         = document.getElementById("ev-tab-all");
const evTabMatchedCnt  = document.getElementById("ev-tab-matched-count");
const evTabAllCnt      = document.getElementById("ev-tab-all-count");
const evMatchedGrid    = document.getElementById("ev-matched-grid");
const evMatchedEmpty   = document.getElementById("ev-matched-empty");
const evMatchedMsg     = document.getElementById("ev-matched-empty-msg");
const evAllGrid        = document.getElementById("ev-all-grid");

let queuedEventFiles = [];
let evPreRefFile     = null;
let evSessionId      = null;
let evActiveRefFile  = null;
let evActiveFaceId   = null;
let evLastMatchedIds = [];

function queueEventFiles(fileList) {
  const valid = Array.from(fileList).filter(f => IMAGE_EXT_RE.test(f.name) || ZIP_EXT_RE.test(f.name));
  if (!valid.length) {
    alert("Please select valid image files (JPG, PNG, WEBP) or a .zip archive.");
    return;
  }
  queuedEventFiles = queuedEventFiles.concat(valid);
  const totalBytes = queuedEventFiles.reduce((a, f) => a + f.size, 0);
  const zipCount   = queuedEventFiles.filter(f => ZIP_EXT_RE.test(f.name)).length;
  const imgCount   = queuedEventFiles.length - zipCount;

  const parts = [];
  if (imgCount) parts.push(`${imgCount} photo${imgCount !== 1 ? "s" : ""}`);
  if (zipCount) parts.push(`${zipCount} ZIP archive${zipCount !== 1 ? "s" : ""}`);

  evQueueTitle.textContent = `${parts.join(" + ")} ready to index`;
  evQueueSize.textContent  = `${fmtSize(totalBytes)} total`;
  evDropZone.classList.add("hidden");
  evQueueBox.classList.remove("hidden");
}

function clearEventQueue() {
  queuedEventFiles = [];
  evFilesInput.value  = "";
  evFolderInput.value = "";
  evZipInput.value    = "";
  evQueueBox.classList.add("hidden");
  evDropZone.classList.remove("hidden");
}

evDropZone.addEventListener("dragover", e => { e.preventDefault(); evDropZone.classList.add("drag-over"); });
evDropZone.addEventListener("dragleave", () => evDropZone.classList.remove("drag-over"));
evDropZone.addEventListener("drop", e => {
  e.preventDefault();
  evDropZone.classList.remove("drag-over");
  if (e.dataTransfer.files?.length) queueEventFiles(e.dataTransfer.files);
});
evDropZone.addEventListener("click", e => {
  if (e.target === evDropZone || ["uz-icon-box","uz-title","uz-sub"].some(c => e.target.classList.contains(c))) {
    evFilesInput.click();
  }
});

evFilesInput.addEventListener("change", () => { if (evFilesInput.files.length) queueEventFiles(evFilesInput.files); });
evFolderInput.addEventListener("change", () => { if (evFolderInput.files.length) queueEventFiles(evFolderInput.files); });
evZipInput.addEventListener("change", () => { if (evZipInput.files.length) queueEventFiles(evZipInput.files); });
evQueueClear.addEventListener("click", clearEventQueue);

evPreRefToggle.addEventListener("click", () => {
  const open = !evPreRefBody.classList.contains("hidden");
  evPreRefBody.classList.toggle("hidden", open);
  evPreRefIcon.textContent = open ? "+" : "-";
});
evPreRefInput.addEventListener("change", () => {
  const f = evPreRefInput.files[0];
  if (!f) return;
  evPreRefFile = f;
  evPreRefImg.src = URL.createObjectURL(f);
  evPreRefPreview.classList.remove("hidden");
  evPreRefHolder.classList.add("hidden");
});
evPreRefClear.addEventListener("click", () => {
  evPreRefFile = null;
  evPreRefInput.value = "";
  evPreRefPreview.classList.add("hidden");
  evPreRefHolder.classList.remove("hidden");
});

evStartBtn.addEventListener("click", async () => {
  if (!queuedEventFiles.length) return;
  evStartBtn.disabled = true;

  try {
    if (!evSessionId) {
      const sRes  = await fetch("/api/session/create", { method: "POST" });
      const sData = await sRes.json();
      if (sData.error) throw new Error(sData.error);
      evSessionId = sData.session_id;
    }

    const detectMode = document.querySelector('input[name="event-detect-mode"]:checked')?.value || "fast";
    evUploadPanel.classList.add("hidden");
    evDashboard.classList.add("hidden");
    evProgressWrap.classList.remove("hidden");

    const files = [...queuedEventFiles];
    const CHUNK_SIZE = 8;
    const total = files.length;
    let processed = 0;

    for (let i = 0; i < total; i += CHUNK_SIZE) {
      const chunk = files.slice(i, i + CHUNK_SIZE);
      const fd = new FormData();
      fd.append("detect_mode", detectMode);
      chunk.forEach(f => fd.append("files", f));

      evProgressLabel.textContent = `Indexing batch ${Math.min(i + chunk.length, total)} of ${total} items...`;
      const res  = await fetch(`/api/session/${evSessionId}/add`, { method: "POST", body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);

      processed += chunk.length;
      const pct = Math.round((processed / total) * 100);
      evProgressFill.style.width = `${pct}%`;
      evProgressPct.textContent  = `${pct}%`;
      evProgressStats.textContent =
        `${data.summary.total_photos} photos indexed, ${data.summary.total_headcount} total headcount, ${data.summary.total_faces} faces indexed`;
    }

    if (evPreRefFile) {
      evActiveRefFile = evPreRefFile;
      evActiveFaceId  = null;
      evRefImg.src = URL.createObjectURL(evPreRefFile);
      evRefImg.classList.remove("hidden");
      evRefEmpty.classList.add("hidden");
    }

    clearEventQueue();
    await loadEventDashboard();

    if (evActiveRefFile) {
      await runEventSearch();
    }
  } catch (err) {
    alert("Indexing error: " + err.message);
    evUploadPanel.classList.remove("hidden");
  } finally {
    evProgressWrap.classList.add("hidden");
    evStartBtn.disabled = false;
  }
});

async function loadEventDashboard() {
  if (!evSessionId) return;
  const res  = await fetch(`/api/session/${evSessionId}`);
  const data = await res.json();
  if (data.error) throw new Error(data.error);

  evUploadPanel.classList.add("hidden");
  evDashboard.classList.remove("hidden");

  evSumPhotos.textContent    = data.total_photos;
  evSumHeadcount.textContent = data.total_headcount;
  evSumFaces.textContent     = data.total_faces;
  evTabAllCnt.textContent    = data.total_photos;

  renderEventFacesStrip(data.faces || []);
  renderAllEventPhotos(data.photos || []);

  if (!evActiveRefFile && !evActiveFaceId) {
    evSumMatches.textContent    = "0";
    evTabMatchedCnt.textContent = "0";
    evMatchedGrid.innerHTML     = "";
    evMatchedEmpty.classList.remove("hidden");
    evDownloadZipBtn.classList.add("hidden");
    switchEventGalleryTab("all");
  }
}

function renderEventFacesStrip(faces) {
  evFacesStrip.innerHTML = "";
  if (!faces.length) {
    evFacesWrap.classList.add("hidden");
    return;
  }
  evFacesWrap.classList.remove("hidden");
  evFacesBadge.textContent = `${faces.length} faces shown`;

  faces.forEach(f => {
    const btn = document.createElement("button");
    btn.type      = "button";
    btn.className = "face-chip" + (evActiveFaceId === f.face_id ? " selected" : "");
    btn.title     = "Click to find all photos of this person";
    btn.innerHTML = `<img src="/api/session/${evSessionId}/face/${f.face_id}" alt="Detected face" loading="lazy"/>`;
    btn.addEventListener("click", () => {
      evActiveFaceId  = f.face_id;
      evActiveRefFile = null;
      evRefImg.src    = `/api/session/${evSessionId}/face/${f.face_id}`;
      evRefImg.classList.remove("hidden");
      evRefEmpty.classList.add("hidden");
      document.querySelectorAll(".face-chip").forEach(c => c.classList.remove("selected"));
      btn.classList.add("selected");
      runEventSearch();
    });
    evFacesStrip.appendChild(btn);
  });
}

function renderAllEventPhotos(photos) {
  evAllGrid.innerHTML = "";
  photos.forEach(p => {
    const card = document.createElement("div");
    card.className = "ev-card";
    card.innerHTML = `
      <div class="ev-thumb-wrap">
        <img src="/api/session/${evSessionId}/thumb/${p.photo_id}" alt="${escapeHtml(p.filename)}" loading="lazy"/>
        <span class="ev-badge-tr">${p.headcount} head${p.headcount !== 1 ? "s" : ""}</span>
      </div>
      <div class="ev-card-foot">
        <span class="ev-fname" title="${escapeHtml(p.filename)}">${escapeHtml(p.filename)}</span>
        <a class="ev-dl-link" href="/api/session/${evSessionId}/photo/${p.photo_id}?download=1">Save</a>
      </div>`;
    card.querySelector(".ev-thumb-wrap").addEventListener("click", () => {
      openPhotoModal(p.photo_id, p.filename, `Headcount: ${p.headcount}, Faces: ${p.face_count}`, "", true);
    });
    evAllGrid.appendChild(card);
  });
}

evRefInput.addEventListener("change", () => {
  const f = evRefInput.files[0];
  if (!f) return;
  evActiveRefFile = f;
  evActiveFaceId  = null;
  document.querySelectorAll(".face-chip").forEach(c => c.classList.remove("selected"));
  evRefImg.src = URL.createObjectURL(f);
  evRefImg.classList.remove("hidden");
  evRefEmpty.classList.add("hidden");
  runEventSearch();
});

evThreshold.addEventListener("input", () => {
  const v = parseFloat(evThreshold.value);
  const label = v >= 0.42 ? "Strict" : v <= 0.30 ? "Broad" : "Balanced";
  evThresholdVal.textContent = `${label} (${Math.round(v * 100)}%)`;
});
evThreshold.addEventListener("change", () => {
  if (evActiveRefFile || evActiveFaceId) runEventSearch();
});

evSearchBtn.addEventListener("click", () => {
  if (!evActiveRefFile && !evActiveFaceId) {
    evRefInput.click();
    return;
  }
  runEventSearch();
});

evClearSearchBtn.addEventListener("click", () => {
  evActiveRefFile = null;
  evActiveFaceId  = null;
  evRefInput.value = "";
  evRefImg.classList.add("hidden");
  evRefEmpty.classList.remove("hidden");
  document.querySelectorAll(".face-chip").forEach(c => c.classList.remove("selected"));
  evClearSearchBtn.classList.add("hidden");
  evDownloadZipBtn.classList.add("hidden");
  evSumMatches.textContent = "0";
  evTabMatchedCnt.textContent = "0";
  evMatchedGrid.innerHTML = "";
  evMatchedEmpty.classList.remove("hidden");
  evSearchStatus.textContent = "Upload a reference photo or click any detected face below to retrieve all matching photos.";
  switchEventGalleryTab("all");
});

async function runEventSearch() {
  if (!evSessionId || (!evActiveRefFile && !evActiveFaceId)) return;
  evSearchBtn.disabled = true;
  evSearchBtn.textContent = "Searching...";

  try {
    const fd = new FormData();
    fd.append("threshold", evThreshold.value);
    if (evActiveFaceId) {
      fd.append("face_id", evActiveFaceId);
    } else if (evActiveRefFile) {
      fd.append("ref", evActiveRefFile);
    }

    const res  = await fetch(`/api/session/${evSessionId}/search`, { method: "POST", body: fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    evLastMatchedIds = data.matched_photos.map(m => m.photo_id);
    evSumMatches.textContent    = data.matched_photo_count;
    evTabMatchedCnt.textContent = data.matched_photo_count;
    evClearSearchBtn.classList.remove("hidden");

    evSearchStatus.textContent =
      `Found ${data.matched_photo_count} photo${data.matched_photo_count !== 1 ? "s" : ""} across ${data.total_photos} event photos in ${data.search_time_ms} ms.`;

    renderMatchedPhotos(data.matched_photos);
    switchEventGalleryTab("matched");
  } catch (err) {
    alert(err.message);
  } finally {
    evSearchBtn.disabled = false;
    evSearchBtn.textContent = "Find Photos in 1 Click";
  }
}

function renderMatchedPhotos(matched) {
  evMatchedGrid.innerHTML = "";
  if (!matched.length) {
    evMatchedEmpty.classList.remove("hidden");
    evMatchedMsg.textContent = "No matching photos found at this strictness level. Try setting Match Strictness to Broad.";
    evDownloadZipBtn.classList.add("hidden");
    return;
  }

  evMatchedEmpty.classList.add("hidden");
  evDownloadZipBtn.classList.remove("hidden");

  matched.forEach(m => {
    const faceIds = m.matched_faces.map(f => f.face_id).join(",");
    const simPct  = Math.round(m.best_similarity * 100);
    const card    = document.createElement("div");
    card.className = "ev-card matched";
    card.innerHTML = `
      <div class="ev-thumb-wrap">
        <img src="/api/session/${evSessionId}/thumb/${m.photo_id}" alt="${escapeHtml(m.filename)}" loading="lazy"/>
        <span class="ev-badge-tl">Match ${simPct}%</span>
        <span class="ev-badge-tr">${m.headcount} heads</span>
      </div>
      <div class="ev-card-foot">
        <span class="ev-fname" title="${escapeHtml(m.filename)}">${escapeHtml(m.filename)}</span>
        <a class="ev-dl-link" href="/api/session/${evSessionId}/photo/${m.photo_id}?download=1">Save</a>
      </div>`;
    card.querySelector(".ev-thumb-wrap").addEventListener("click", () => {
      openPhotoModal(m.photo_id, m.filename, `Match: ${simPct}%, Photo Headcount: ${m.headcount}`, faceIds, false);
    });
    evMatchedGrid.appendChild(card);
  });
}

function switchEventGalleryTab(which) {
  evTabMatched.classList.toggle("active", which === "matched");
  evTabAll.classList.toggle("active", which === "all");
  if (which === "matched") {
    evMatchedGrid.classList.remove("hidden");
    evAllGrid.classList.add("hidden");
    evMatchedEmpty.classList.toggle("hidden", evMatchedGrid.children.length > 0);
  } else {
    evMatchedGrid.classList.add("hidden");
    evMatchedEmpty.classList.add("hidden");
    evAllGrid.classList.remove("hidden");
  }
}

evTabMatched.addEventListener("click", () => switchEventGalleryTab("matched"));
evTabAll.addEventListener("click", () => switchEventGalleryTab("all"));

evDownloadZipBtn.addEventListener("click", async () => {
  if (!evSessionId || !evLastMatchedIds.length) return;
  evDownloadZipBtn.disabled = true;
  evDownloadZipBtn.textContent = "Building ZIP...";
  try {
    const res = await fetch(`/api/session/${evSessionId}/download-zip`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ photo_ids: evLastMatchedIds }),
    });
    if (!res.ok) throw new Error("Failed to generate ZIP");
    const blob = await res.blob();
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a");
    a.href     = url;
    a.download = "ZENSTRO_Matched_Photos.zip";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    alert(err.message);
  } finally {
    evDownloadZipBtn.disabled = false;
    evDownloadZipBtn.textContent = "Download Matched ZIP";
  }
});

evAddMoreBtn.addEventListener("click", () => {
  evDashboard.classList.add("hidden");
  evUploadPanel.classList.remove("hidden");
  clearEventQueue();
});

evResetBtn.addEventListener("click", async () => {
  if (evSessionId) {
    fetch(`/api/session/${evSessionId}`, { method: "DELETE" }).catch(() => {});
  }
  evSessionId      = null;
  evActiveRefFile  = null;
  evActiveFaceId   = null;
  evLastMatchedIds = [];
  evDashboard.classList.add("hidden");
  evUploadPanel.classList.remove("hidden");
  clearEventQueue();
});

// Photo Lightbox Modal
const photoModal       = document.getElementById("photo-modal");
const modalBackdrop    = document.getElementById("modal-backdrop");
const modalTitle       = document.getElementById("modal-title");
const modalMeta        = document.getElementById("modal-meta");
const modalAnnotToggle = document.getElementById("modal-annot-toggle");
const modalDownload    = document.getElementById("modal-download");
const modalClose       = document.getElementById("modal-close");
const modalImg         = document.getElementById("modal-img");

let modalState = { photoId: null, faceIds: "", showAll: false };

function openPhotoModal(photoId, filename, metaText, faceIds, showAll) {
  modalState = { photoId, faceIds: faceIds || "", showAll: !!showAll };
  modalTitle.textContent = filename;
  modalMeta.textContent  = metaText;
  modalDownload.href     = `/api/session/${evSessionId}/photo/${photoId}?download=1`;
  modalAnnotToggle.checked = true;
  refreshModalImg();
  photoModal.classList.remove("hidden");
}

function refreshModalImg() {
  if (!modalState.photoId || !evSessionId) return;
  const annot = modalAnnotToggle.checked ? "1" : "0";
  const all   = modalState.showAll ? "1" : "0";
  const faces = encodeURIComponent(modalState.faceIds);
  modalImg.src = `/api/session/${evSessionId}/photo/${modalState.photoId}?annotated=${annot}&all=${all}&faces=${faces}&t=${Date.now()}`;
}

modalAnnotToggle.addEventListener("change", refreshModalImg);
modalClose.addEventListener("click", () => photoModal.classList.add("hidden"));
modalBackdrop.addEventListener("click", () => photoModal.classList.add("hidden"));

// MODE 2: SINGLE CROWD PHOTO ANALYSIS
const uploadZone     = document.getElementById("upload-zone");
const fileInput      = document.getElementById("file-input");
const filePreview    = document.getElementById("file-preview");
const fpName         = document.getElementById("fp-name");
const fpSize         = document.getElementById("fp-size");
const fpClear        = document.getElementById("fp-clear");
const processBtn     = document.getElementById("process-btn");
const processBtnTx   = document.getElementById("process-btn-text");
const results        = document.getElementById("results");
const resetBtn       = document.getElementById("reset-btn");
const refToggle      = document.getElementById("ref-toggle");
const refToggleIcon  = document.getElementById("ref-toggle-icon");
const refBody        = document.getElementById("ref-body");
const refInput       = document.getElementById("ref-input");
const refPreview     = document.getElementById("ref-preview");
const refPlaceholder = document.getElementById("ref-placeholder");
const refImgPreview  = document.getElementById("ref-img-preview");
const refClearBtn    = document.getElementById("ref-clear-btn");

let selectedFile = null;
let refFile      = null;

uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault(); uploadZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0]; if (f) setFile(f);
});
uploadZone.addEventListener("click", e => {
  if (e.target === uploadZone || ["uz-icon-box","uz-title","uz-sub"].some(c => e.target.classList.contains(c)))
    fileInput.click();
});
fileInput.addEventListener("change", () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });
fpClear.addEventListener("click", e => { e.stopPropagation(); clearFile(); });

function setFile(f) {
  selectedFile = f;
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

refToggle.addEventListener("click", () => {
  const open = !refBody.classList.contains("hidden");
  refBody.classList.toggle("hidden", open);
  refToggleIcon.textContent = open ? "+" : "-";
});
refInput.addEventListener("change", () => { if (refInput.files[0]) setRef(refInput.files[0]); });
refClearBtn.addEventListener("click", e => { e.stopPropagation(); clearRef(); });

function setRef(f) {
  refFile = f;
  refImgPreview.src = URL.createObjectURL(f);
  refPreview.classList.remove("hidden");
  refPlaceholder.classList.add("hidden");
  processBtnTx.textContent = "Count Crowd and Find Person";
}
function clearRef() {
  refFile = null; refInput.value = "";
  refPreview.classList.add("hidden");
  refPlaceholder.classList.remove("hidden");
  processBtnTx.textContent = "Count Heads and Analyze Crowd";
}

processBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  processBtn.disabled = true;
  processBtnTx.textContent = refFile ? "Scanning Crowd..." : "Counting Crowd...";

  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("mode", "crowd");
  if (refFile) fd.append("ref", refFile);

  try {
    const res  = await fetch("/api/process", { method: "POST", body: fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    document.getElementById("mode-single").appendChild(results);
    showResults(data, "single");
  } catch (err) {
    alert("Error: " + err.message);
    resetSingleUI();
  }
});

// MODE 3: VIDEO PERSON FINDER
const videoDropZone     = document.getElementById("video-drop-zone");
const videoFileInput    = document.getElementById("video-file-input");
const videoFilePreview  = document.getElementById("video-file-preview");
const videoFpName       = document.getElementById("video-fp-name");
const videoFpSize       = document.getElementById("video-fp-size");
const videoFpClear      = document.getElementById("video-fp-clear");
const videoRefToggle    = document.getElementById("video-ref-toggle");
const videoRefIcon      = document.getElementById("video-ref-toggle-icon");
const videoRefBody      = document.getElementById("video-ref-body");
const videoRefInput     = document.getElementById("video-ref-input");
const videoRefPreview   = document.getElementById("video-ref-preview");
const videoRefImg       = document.getElementById("video-ref-img");
const videoRefHolder    = document.getElementById("video-ref-placeholder");
const videoRefClear     = document.getElementById("video-ref-clear");
const videoProcessBtn   = document.getElementById("video-process-btn");
const videoProcessTx    = document.getElementById("video-process-text");
const progressWrap      = document.getElementById("progress-wrap");
const progressFill      = document.getElementById("progress-bar-fill");
const progressPct       = document.getElementById("progress-pct");
const progressLbl       = document.getElementById("progress-label");

let selectedVideo = null;
let videoRefFile  = null;

videoDropZone.addEventListener("dragover", e => { e.preventDefault(); videoDropZone.classList.add("drag-over"); });
videoDropZone.addEventListener("dragleave", () => videoDropZone.classList.remove("drag-over"));
videoDropZone.addEventListener("drop", e => {
  e.preventDefault(); videoDropZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0]; if (f) setVideoFile(f);
});
videoDropZone.addEventListener("click", e => {
  if (e.target === videoDropZone || ["uz-icon-box","uz-title","uz-sub"].some(c => e.target.classList.contains(c)))
    videoFileInput.click();
});
videoFileInput.addEventListener("change", () => { if (videoFileInput.files[0]) setVideoFile(videoFileInput.files[0]); });
videoFpClear.addEventListener("click", clearVideoFile);

function setVideoFile(f) {
  selectedVideo = f;
  videoFpName.textContent = f.name;
  videoFpSize.textContent = fmtSize(f.size);
  videoDropZone.classList.add("hidden");
  videoFilePreview.classList.remove("hidden");
}
function clearVideoFile() {
  selectedVideo = null; videoFileInput.value = "";
  videoFilePreview.classList.add("hidden");
  videoDropZone.classList.remove("hidden");
  videoRefFile = null; videoRefInput.value = "";
  videoRefPreview.classList.add("hidden");
  videoRefHolder.classList.remove("hidden");
}

videoRefToggle.addEventListener("click", () => {
  const open = !videoRefBody.classList.contains("hidden");
  videoRefBody.classList.toggle("hidden", open);
  videoRefIcon.textContent = open ? "+" : "-";
});
videoRefInput.addEventListener("change", () => {
  const f = videoRefInput.files[0];
  if (!f) return;
  videoRefFile = f;
  videoRefImg.src = URL.createObjectURL(f);
  videoRefPreview.classList.remove("hidden");
  videoRefHolder.classList.add("hidden");
  videoProcessTx.textContent = "Search Person in Video";
});
videoRefClear.addEventListener("click", () => {
  videoRefFile = null; videoRefInput.value = "";
  videoRefPreview.classList.add("hidden");
  videoRefHolder.classList.remove("hidden");
  videoProcessTx.textContent = "Analyze Video";
});

videoProcessBtn.addEventListener("click", async () => {
  if (!selectedVideo) return;
  videoProcessBtn.disabled = true;
  videoProcessTx.textContent = "Uploading...";

  const fd = new FormData();
  fd.append("file", selectedVideo);
  fd.append("sid", socket && socket.id ? socket.id : "");
  if (videoRefFile) fd.append("ref", videoRefFile);

  progressWrap.classList.remove("hidden");
  progressFill.style.width = "0%";
  progressPct.textContent  = "0%";
  progressLbl.textContent  = videoRefFile ? "Searching for person in video..." : "Counting persons in video frames...";

  try {
    const res = await fetch("/api/process-video-async", { method: "POST", body: fd });
    const d   = await res.json();
    if (d.error) throw new Error(d.error);
    videoProcessTx.textContent = "Processing...";
  } catch (err) {
    alert("Error: " + err.message);
    videoProcessBtn.disabled = false;
    videoProcessTx.textContent = "Analyze Video";
    progressWrap.classList.add("hidden");
  }
});

if (socket) {
  socket.on("video_progress", d => {
    progressFill.style.width = d.pct + "%";
    progressPct.textContent  = d.pct + "%";
  });
  socket.on("video_done", data => {
    progressWrap.classList.add("hidden");
    videoProcessBtn.disabled = false;
    videoProcessTx.textContent = videoRefFile ? "Search Person in Video" : "Analyze Video";
    document.getElementById("video-results-anchor").appendChild(results);
    showResults(data, "video");
  });
  socket.on("video_error", d => {
    alert("Video error: " + d.error);
    videoProcessBtn.disabled = false;
    videoProcessTx.textContent = "Analyze Video";
    progressWrap.classList.add("hidden");
  });
}

// Shared Single / Video Results Renderer
function showResults(data, sourceMode) {
  if (sourceMode === "single") {
    document.getElementById("single-upload-panel").classList.add("hidden");
  } else {
    document.getElementById("video-upload-panel").classList.add("hidden");
  }
  results.classList.remove("hidden");

  document.getElementById("sum-persons").textContent = data.person_count;
  document.getElementById("sum-faces").textContent   = data.face_count ?? data.crops.filter(c => c.has_face).length;

  const matchCard = document.getElementById("sum-match-card");
  if (data.search_mode) {
    matchCard.style.display = "";
    document.getElementById("sum-matches").textContent = data.match_count;
  } else {
    matchCard.style.display = "none";
  }

  if (data.type === "image") {
    document.getElementById("sum-enhanced").textContent = data.was_enhanced ? "Applied" : "Not Needed";
    document.getElementById("sum-blur").textContent     = data.blur_score;
    document.getElementById("sum-frames-card").style.display = "none";
  } else {
    document.getElementById("sum-enhanced").textContent = "Auto";
    document.getElementById("sum-blur").textContent     = "N/A";
    document.getElementById("sum-frames-card").style.display = "";
    document.getElementById("sum-frames").textContent = `${data.frames_sampled} / ${data.total_frames}`;
  }

  const imgSection = document.getElementById("img-section");
  const dlAnnot    = document.getElementById("download-annotated-btn");
  if (data.annotated) {
    const src = "data:image/jpeg;base64," + data.annotated;
    document.getElementById("img-annotated").src = src;
    dlAnnot.href = src;
    imgSection.classList.remove("hidden");
  } else {
    imgSection.classList.add("hidden");
  }

  if (data.enhanced) {
    document.getElementById("img-enhanced").src = "data:image/jpeg;base64," + data.enhanced;
    document.getElementById("tab-enhanced-btn").style.display = "";
  } else {
    document.getElementById("tab-enhanced-btn").style.display = "none";
  }

  if (data.original) {
    document.getElementById("img-original").src = "data:image/jpeg;base64," + data.original;
  }

  const grid       = document.getElementById("crops-grid");
  const noPers     = document.getElementById("no-persons");
  const cropsCount = document.getElementById("crops-count");
  grid.innerHTML   = "";

  cropsCount.textContent = data.search_mode
    ? `${data.match_count} match${data.match_count !== 1 ? "es" : ""} of ${data.crops.length} detected`
    : `${data.crops.length} detected`;

  if (data.crops.length === 0) {
    noPers.classList.remove("hidden");
  } else {
    noPers.classList.add("hidden");
    const sorted = data.search_mode
      ? [...data.crops].sort((a, b) => (b.match ? 1 : 0) - (a.match ? 1 : 0) || b.similarity - a.similarity)
      : data.crops;

    sorted.forEach(c => {
      const card = document.createElement("div");
      card.className = "crop-card";
      card.style.position = "relative";
      if (data.search_mode) card.classList.add(c.match ? "match" : "no-match");

      const badge   = data.search_mode && c.match ? `<div class="match-badge">MATCH</div>` : "";
      const simLine = data.search_mode
        ? `<span class="crop-sim">Face Match: ${(c.similarity * 100).toFixed(0)}%</span>` : "";

      card.innerHTML = `
        ${badge}
        <img src="data:image/jpeg;base64,${c.image}" alt="Person ${c.id}" loading="lazy"/>
        <div class="crop-meta">
          <span class="crop-id">#${c.id}</span>
          <span class="crop-conf">${(c.confidence * 100).toFixed(0)}%</span>
        </div>${simLine}`;
      grid.appendChild(card);
    });
  }

  resetSingleUI();
}

document.querySelectorAll(".img-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".img-tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".img-panel").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(tab.dataset.target).classList.add("active");
  });
});

resetBtn.addEventListener("click", () => {
  results.classList.add("hidden");
  document.getElementById("single-upload-panel").classList.remove("hidden");
  document.getElementById("video-upload-panel").classList.remove("hidden");
  clearFile();
  clearVideoFile();
  resetSingleUI();
});

function resetSingleUI() {
  processBtn.disabled = false;
  processBtnTx.textContent = refFile ? "Count Crowd and Find Person" : "Count Heads and Analyze Crowd";
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, s => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[s]));
}
