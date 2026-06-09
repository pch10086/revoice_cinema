const DEFAULT_ROLES = [
  "Sun Wukong",
  "Tang Sanzang",
  "Zhu Bajie",
  "Sha Wujing",
  "Nezha",
  "Erlang Shen",
];

const COLORS = ["#d99a2b", "#38a99b", "#d6634a", "#8faa4f", "#b989d6", "#c77f40"];

const state = {
  analysis: null,
};

const el = {
  videoInput: document.querySelector("#videoInput"),
  videoName: document.querySelector("#videoName"),
  sourcePreview: document.querySelector("#sourcePreview"),
  numSpeakers: document.querySelector("#numSpeakers"),
  minSpeakers: document.querySelector("#minSpeakers"),
  maxSpeakers: document.querySelector("#maxSpeakers"),
  analyzeBtn: document.querySelector("#analyzeBtn"),
  statsGrid: document.querySelector("#statsGrid"),
  timeline: document.querySelector("#timeline"),
  segmentBody: document.querySelector("#segmentBody"),
  addSegmentBtn: document.querySelector("#addSegmentBtn"),
  applyCorrectionsBtn: document.querySelector("#applyCorrectionsBtn"),
  roleList: document.querySelector("#roleList"),
  mappingList: document.querySelector("#mappingList"),
  generateBtn: document.querySelector("#generateBtn"),
  statusText: document.querySelector("#statusText"),
  jobPill: document.querySelector("#jobPill"),
  finalVideo: document.querySelector("#finalVideo"),
  dubbedAudio: document.querySelector("#dubbedAudio"),
  downloadLink: document.querySelector("#downloadLink"),
  metricCards: document.querySelector("#metricCards"),
  voiceBars: document.querySelector("#voiceBars"),
  similarityMatrix: document.querySelector("#similarityMatrix"),
  segmentQuality: document.querySelector("#segmentQuality"),
  toast: document.querySelector("#toast"),
};

init();

function init() {
  renderRoles();
  bindEvents();
}

function bindEvents() {
  el.videoInput.addEventListener("change", () => {
    const file = el.videoInput.files[0];
    el.videoName.textContent = file ? file.name : "Select mp4 or mov";
    if (file) {
      el.sourcePreview.src = URL.createObjectURL(file);
    }
  });

  el.analyzeBtn.addEventListener("click", analyzeVideo);
  el.applyCorrectionsBtn.addEventListener("click", applyCorrections);
  el.generateBtn.addEventListener("click", generateVideo);
  el.addSegmentBtn.addEventListener("click", addSegmentRow);

  el.segmentBody.addEventListener("click", (event) => {
    const button = event.target.closest("[data-remove-row]");
    if (!button) {
      return;
    }
    button.closest("tr").remove();
  });

  el.roleList.addEventListener("input", (event) => {
    if (event.target.matches("[data-role-name]")) {
      refreshMappingOptions();
    }
  });
}

function renderRoles() {
  el.roleList.innerHTML = DEFAULT_ROLES.map((role, index) => `
    <div class="role-row">
      <span class="role-number">${index + 1}</span>
      <div class="role-fields">
        <input data-role-name="${index}" type="text" value="${escapeAttr(role)}" />
        <input data-role-file="${index}" type="file" accept=".wav,.mp3,.flac,.m4a,audio/*" />
      </div>
    </div>
  `).join("");
}

async function analyzeVideo() {
  const file = el.videoInput.files[0];
  if (!file) {
    showToast("Upload a video first.");
    return;
  }

  const formData = new FormData();
  formData.append("video", file);
  formData.append("num_speakers", el.numSpeakers.value || "0");
  formData.append("min_speakers", el.minSpeakers.value || "0");
  formData.append("max_speakers", el.maxSpeakers.value || "0");

  await withBusy("Analyzing speakers", async () => {
    const data = await apiFetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    renderAnalysis(data);
    const preprocess = data.preprocessing?.enabled ? "Demucs enabled" : "preprocess fallback";
    setStatus(
      `Detected ${data.speakers.length} speaker(s), ${data.segments.length} segment(s). ${preprocess}.`
    );
  });
}

async function applyCorrections() {
  if (!state.analysis) {
    showToast("Run analysis first.");
    return;
  }

  let segments;
  try {
    segments = collectSegments();
  } catch (error) {
    showToast(error.message || String(error));
    return;
  }

  await withBusy("Applying corrections", async () => {
    const data = await apiFetch("/api/corrections", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        job_id: state.analysis.job_id,
        segments,
      }),
    });
    renderAnalysis(data);
    setStatus(`Corrections applied to ${data.segments.length} segment(s).`);
  });
}

async function generateVideo() {
  if (!state.analysis) {
    showToast("Run analysis first.");
    return;
  }

  const roleNames = getRoleNames();
  const assignments = getAssignments();
  const usedRoles = new Set(Object.values(assignments).map((value) => Number(value)));

  for (const index of usedRoles) {
    const fileInput = document.querySelector(`[data-role-file="${index}"]`);
    if (!fileInput || !fileInput.files[0]) {
      showToast(`Upload reference audio for role ${index + 1}.`);
      return;
    }
  }

  const formData = new FormData();
  formData.append("job_id", state.analysis.job_id);
  formData.append("role_names", JSON.stringify(roleNames));
  formData.append("assignments", JSON.stringify(assignments));
  formData.append("render_mode", getRenderMode());
  for (const index of usedRoles) {
    const fileInput = document.querySelector(`[data-role-file="${index}"]`);
    formData.append(`reference_${index}`, fileInput.files[0]);
  }

  await withBusy("Generating final video", async () => {
    const data = await apiFetch("/api/generate", {
      method: "POST",
      body: formData,
    });
    const stamp = `?t=${Date.now()}`;
    el.finalVideo.src = data.final_video + stamp;
    el.dubbedAudio.src = data.dubbed_audio + stamp;
    el.downloadLink.href = data.download;
    el.downloadLink.hidden = false;
    const modeLabel = data.render_mode === "performance" ? "performance" : "timbre";
    renderMetrics(data.metrics);
    setStatus(`Final video ready (${modeLabel}).`);
  });
}

function renderAnalysis(data) {
  state.analysis = data;
  el.jobPill.textContent = data.job_id;
  if (data.preprocessing?.message) {
    showToast(data.preprocessing.message);
  }
  renderStats(data.stats);
  renderTimeline(data);
  renderSegments(data.segments);
  renderMappings(data.speakers);
  clearMetrics();
  if (data.source_video) {
    el.sourcePreview.src = data.source_video;
  }
}

function renderMetrics(metrics) {
  if (!metrics || !metrics.summary) {
    clearMetrics();
    return;
  }
  renderMetricCards(metrics.summary);
  renderVoiceBars(metrics.speakers || []);
  renderSimilarityMatrix(metrics.similarity_matrix || {});
  renderSegmentQuality(metrics.segments || []);
}

function clearMetrics() {
  el.metricCards.className = "metric-cards empty-state";
  el.metricCards.innerHTML = "<span>Quantitative analysis appears after generation.</span>";
  el.voiceBars.className = "voice-bars empty-state";
  el.voiceBars.innerHTML = "<span>No voice metrics yet.</span>";
  el.similarityMatrix.className = "similarity-matrix empty-state";
  el.similarityMatrix.innerHTML = "<span>No matrix yet.</span>";
  el.segmentQuality.className = "segment-quality empty-state";
  el.segmentQuality.innerHTML = "<span>No segment metrics yet.</span>";
}

function renderMetricCards(summary) {
  const cards = [
    ["Voice Match", formatScore(summary.voice_match), "converted vs target"],
    ["Similarity Gain", formatSignedScore(summary.similarity_gain), "after - before"],
    ["Prosody", formatScore(summary.prosody_retention), "source rhythm retained"],
    ["Timeline Sync", formatScore(summary.timeline_sync), `${Number(summary.mean_duration_error_ms || 0).toFixed(1)} ms mean error`],
  ];
  el.metricCards.className = "metric-cards";
  el.metricCards.innerHTML = cards.map(([label, value, sub]) => `
    <div class="metric-card">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(value)}</strong>
      <small>${escapeHtml(sub)}</small>
    </div>
  `).join("");
}

function renderVoiceBars(speakers) {
  if (!speakers.length) {
    el.voiceBars.className = "voice-bars empty-state";
    el.voiceBars.innerHTML = "<span>No voice metrics yet.</span>";
    return;
  }
  el.voiceBars.className = "voice-bars";
  el.voiceBars.innerHTML = speakers.map((item) => {
    const before = clamp(Number(item.before_similarity || 0) * 100, 0, 100);
    const after = clamp(Number(item.after_similarity || 0) * 100, 0, 100);
    return `
      <div class="voice-row">
        <div class="voice-label">
          <strong>${escapeHtml(item.speaker)}</strong>
          <span>${escapeHtml(item.role)}</span>
        </div>
        <div class="voice-meter">
          <span class="meter-caption">Before ${formatScore(item.before_similarity)}</span>
          <div class="meter-track"><i style="width:${before.toFixed(1)}%"></i></div>
          <span class="meter-caption">After ${formatScore(item.after_similarity)}</span>
          <div class="meter-track after"><i style="width:${after.toFixed(1)}%"></i></div>
        </div>
        <div class="gain-pill">${escapeHtml(formatSignedScore(item.similarity_gain))}</div>
      </div>
    `;
  }).join("");
}

function renderSimilarityMatrix(matrix) {
  const speakers = Object.keys(matrix);
  const roles = [...new Set(speakers.flatMap((speaker) => Object.keys(matrix[speaker] || {})))];
  if (!speakers.length || !roles.length) {
    el.similarityMatrix.className = "similarity-matrix empty-state";
    el.similarityMatrix.innerHTML = "<span>No matrix yet.</span>";
    return;
  }
  el.similarityMatrix.className = "similarity-matrix";
  const header = `<div class="matrix-cell matrix-head"></div>${roles.map((role) => `
    <div class="matrix-cell matrix-head">${escapeHtml(role)}</div>
  `).join("")}`;
  const rows = speakers.map((speaker) => `
    <div class="matrix-cell matrix-head speaker-head">${escapeHtml(speaker)}</div>
    ${roles.map((role) => matrixCell(Number(matrix[speaker]?.[role] || 0))).join("")}
  `).join("");
  el.similarityMatrix.style.setProperty("--matrix-cols", roles.length + 1);
  el.similarityMatrix.innerHTML = header + rows;
}

function matrixCell(value) {
  const score = clamp(value, 0, 1);
  const alpha = 0.18 + score * 0.72;
  return `
    <div class="matrix-cell heat" style="--heat:${alpha.toFixed(3)}">
      ${formatScore(score)}
    </div>
  `;
}

function renderSegmentQuality(segments) {
  if (!segments.length) {
    el.segmentQuality.className = "segment-quality empty-state";
    el.segmentQuality.innerHTML = "<span>No segment metrics yet.</span>";
    return;
  }
  el.segmentQuality.className = "segment-quality";
  const rows = segments.slice(0, 18).map((segment) => {
    const voice = Number(segment.voice_similarity || 0);
    const prosody = Number(segment.prosody_retention || 0);
    const sync = clamp(1 - Number(segment.duration_error_ms || 0) / 250, 0, 1);
    const quality = (voice * 0.45 + prosody * 0.35 + sync * 0.2);
    return `
      <tr>
        <td>${escapeHtml(segment.segment_id)}</td>
        <td>${escapeHtml(segment.speaker)}</td>
        <td>${escapeHtml(segment.role)}</td>
        <td>${formatScore(voice)}</td>
        <td>${formatScore(prosody)}</td>
        <td>${Number(segment.duration_error_ms || 0).toFixed(1)} ms</td>
        <td>
          <div class="quality-track"><i style="width:${(quality * 100).toFixed(1)}%"></i></div>
        </td>
      </tr>
    `;
  }).join("");
  const more = segments.length > 18 ? `<p class="metric-note">Showing 18 of ${segments.length} segments.</p>` : "";
  el.segmentQuality.innerHTML = `
    <div class="quality-table-wrap">
      <table>
        <thead>
          <tr>
            <th>Segment</th>
            <th>Speaker</th>
            <th>Role</th>
            <th>Voice</th>
            <th>Prosody</th>
            <th>Sync</th>
            <th>Quality</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    ${more}
  `;
}

function renderStats(stats) {
  if (!stats.length) {
    el.statsGrid.className = "stats-grid empty-state";
    el.statsGrid.innerHTML = "<span>No speakers detected.</span>";
    return;
  }
  el.statsGrid.className = "stats-grid";
  el.statsGrid.innerHTML = stats.map((stat) => `
    <div class="stat-tile">
      <strong>${escapeHtml(stat.speaker)}</strong>
      <span>${Number(stat.duration).toFixed(2)}s / ${stat.segments} segment(s)</span>
    </div>
  `).join("");
}

function renderTimeline(data) {
  if (!data.segments.length || !data.duration) {
    el.timeline.className = "timeline empty-state";
    el.timeline.innerHTML = "<span>No timeline data.</span>";
    return;
  }

  const colorBySpeaker = {};
  data.speakers.forEach((speaker, index) => {
    colorBySpeaker[speaker] = COLORS[index % COLORS.length];
  });

  const scale = [0, 25, 50, 75, 100].map((position) => `
    <span style="left:${position}%">${(data.duration * position / 100).toFixed(1)}s</span>
  `).join("");

  const lanes = data.speakers.map((speaker) => {
    const bars = data.segments
      .filter((segment) => segment.speaker === speaker)
      .map((segment) => {
        const left = clamp(segment.start / data.duration * 100, 0, 100);
        const width = clamp(segment.duration / data.duration * 100, 0.35, 100 - left);
        const title = `${speaker} ${segment.start}s-${segment.end}s`;
        return `
          <div class="timeline-bar"
            title="${escapeAttr(title)}"
            style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%;background:${colorBySpeaker[speaker]}">
          </div>
        `;
      }).join("");

    return `
      <div class="timeline-lane">
        <div class="timeline-label">${escapeHtml(speaker)}</div>
        <div class="timeline-track">${bars}</div>
      </div>
    `;
  }).join("");

  el.timeline.className = "timeline";
  el.timeline.innerHTML = `<div class="timeline-scale">${scale}</div>${lanes}`;
}

function renderSegments(segments) {
  if (!segments.length) {
    el.segmentBody.innerHTML = `<tr><td colspan="6" class="table-empty">No segments yet.</td></tr>`;
    return;
  }
  el.segmentBody.innerHTML = segments.map((segment) => segmentRow(segment)).join("");
}

function segmentRow(segment) {
  return `
    <tr data-segment-row>
      <td><input class="segment-input" data-field="segment_id" value="${escapeAttr(segment.segment_id)}" /></td>
      <td><input class="segment-input" data-field="speaker" value="${escapeAttr(segment.speaker)}" /></td>
      <td><input class="segment-input" data-field="start" type="number" step="0.001" min="0" value="${segment.start}" /></td>
      <td><input class="segment-input" data-field="end" type="number" step="0.001" min="0" value="${segment.end}" /></td>
      <td>${Number(segment.duration || 0).toFixed(3)}</td>
      <td><button class="remove-row" data-remove-row type="button">&times;</button></td>
    </tr>
  `;
}

function addSegmentRow() {
  if (!state.analysis) {
    showToast("Run analysis first.");
    return;
  }
  const rows = collectSegments(false);
  const lastEnd = rows.length ? Math.max(...rows.map((row) => Number(row.end) || 0)) : 0;
  let start = clamp(lastEnd, 0, state.analysis.duration);
  let end = clamp(start + 1, start, state.analysis.duration);
  if (end <= start && state.analysis.duration > 0) {
    end = state.analysis.duration;
    start = Math.max(0, end - 1);
  }
  const segment = {
    segment_id: `segment_${String(rows.length + 1).padStart(4, "0")}`,
    speaker: state.analysis.speakers[0] || "Speaker A",
    start: Number(start.toFixed(3)),
    end: Number(end.toFixed(3)),
    duration: Number((end - start).toFixed(3)),
  };
  if (el.segmentBody.querySelector(".table-empty")) {
    el.segmentBody.innerHTML = "";
  }
  el.segmentBody.insertAdjacentHTML("beforeend", segmentRow(segment));
}

function renderMappings(speakers) {
  if (!speakers.length) {
    el.mappingList.className = "mapping-list empty-state";
    el.mappingList.innerHTML = "<span>No speakers detected.</span>";
    return;
  }
  el.mappingList.className = "mapping-list";
  el.mappingList.innerHTML = speakers.map((speaker, index) => mappingRow(speaker, index)).join("");
}

function mappingRow(speaker, index) {
  const options = getRoleNames().map((name, roleIndex) => `
    <option value="${roleIndex}" ${roleIndex === index ? "selected" : ""}>
      Role ${roleIndex + 1}: ${escapeHtml(name)}
    </option>
  `).join("");
  return `
    <div class="mapping-row">
      <label>${escapeHtml(speaker)} maps to</label>
      <select data-speaker-map="${escapeAttr(speaker)}">${options}</select>
    </div>
  `;
}

function refreshMappingOptions() {
  if (!state.analysis) {
    return;
  }
  const existing = getAssignments();
  renderMappings(state.analysis.speakers);
  for (const [speaker, roleIndex] of Object.entries(existing)) {
    const select = [...document.querySelectorAll("[data-speaker-map]")]
      .find((item) => item.dataset.speakerMap === speaker);
    if (select) {
      select.value = roleIndex;
    }
  }
}

function collectSegments(validate = true) {
  const rows = [...el.segmentBody.querySelectorAll("[data-segment-row]")];
  const segments = rows.map((row, index) => {
    const get = (field) => row.querySelector(`[data-field="${field}"]`).value.trim();
    const start = Number(get("start"));
    const end = Number(get("end"));
    if (validate && (!Number.isFinite(start) || !Number.isFinite(end) || end <= start)) {
      throw new Error(`Segment row ${index + 1} has invalid time range.`);
    }
    return {
      segment_id: get("segment_id") || `segment_${String(index + 1).padStart(4, "0")}`,
      speaker: get("speaker") || "Speaker A",
      start,
      end,
    };
  });
  return segments;
}

function getRoleNames() {
  return [...document.querySelectorAll("[data-role-name]")]
    .map((input, index) => input.value.trim() || `Role ${index + 1}`);
}

function getAssignments() {
  const assignments = {};
  document.querySelectorAll("[data-speaker-map]").forEach((select) => {
    assignments[select.dataset.speakerMap] = Number(select.value);
  });
  return assignments;
}

function getRenderMode() {
  const selected = document.querySelector('input[name="renderMode"]:checked');
  return selected ? selected.value : "timbre";
}

async function apiFetch(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed: ${response.status}`);
  }
  return payload;
}

async function withBusy(message, task) {
  setStatus(message);
  setBusy(true);
  try {
    await task();
  } catch (error) {
    showToast(error.message || String(error));
    setStatus("Error");
  } finally {
    setBusy(false);
  }
}

function setBusy(isBusy) {
  document.body.classList.toggle("busy", isBusy);
  [el.analyzeBtn, el.applyCorrectionsBtn, el.generateBtn, el.addSegmentBtn].forEach((button) => {
    button.disabled = isBusy;
  });
}

function setStatus(message) {
  el.statusText.textContent = message;
}

function showToast(message) {
  el.toast.textContent = message;
  el.toast.hidden = false;
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => {
    el.toast.hidden = true;
  }, 5200);
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function formatScore(value) {
  const number = Number(value || 0);
  return number.toFixed(2);
}

function formatSignedScore(value) {
  const number = Number(value || 0);
  const sign = number >= 0 ? "+" : "";
  return `${sign}${number.toFixed(2)}`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttr(value) {
  return escapeHtml(value);
}
