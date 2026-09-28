(function () {
  "use strict";

  const STORAGE_LANG = "vs_lang";
  const STORAGE_THEME = "vs_theme";
  const DEFAULT_THRESHOLD = 0.37;

  const el = (id) => document.getElementById(id);

  const fileInput = el("file-input");
  const browseBtn = el("browse-btn");
  const viewport = el("viewport");
  const viewportIdle = el("viewport-idle");
  const videoPreview = el("video-preview");
  const scanSweep = el("scan-sweep");
  const viewportStatus = el("viewport-status");
  const statusText = el("status-text");
  const viewportActions = el("viewport-actions");
  const analyzeBtn = el("analyze-btn");
  const resetBtn = el("reset-btn");
  const errorLine = el("error-line");
  const resultsSection = el("results");
  const verdictWord = el("verdict-word");
  const verdictConfidence = el("verdict-confidence");
  const meterFill = el("meter-fill");
  const meterThreshold = el("meter-threshold");
  const thresholdSlider = el("threshold-slider");
  const thresholdValue = el("threshold-value");
  const detailModels = el("detail-models");
  const detailFrames = el("detail-frames");
  const detailFaces = el("detail-faces");
  const detailAggregation = el("detail-aggregation");
  const perModelPanel = el("per-model-panel");
  const perModelList = el("per-model-list");
  const downloadBtn = el("download-report-btn");
  const historyBody = el("history-body");
  const themeToggle = el("theme-toggle");
  const sparklineCanvas = el("sparkline");

  let currentFile = null;
  let currentObjectUrl = null;
  let lastResult = null;
  let currentLang = localStorage.getItem(STORAGE_LANG) || "fr";
  let currentProfile = "faceforensics";

  // ---------------------------------------------------------------------
  // Profile selector
  // ---------------------------------------------------------------------
  const profileButtons = document.querySelectorAll(".profile-btn");
  profileButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      profileButtons.forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      currentProfile = btn.dataset.profile;
    });
  });

  // ---------------------------------------------------------------------
  // i18n
  // ---------------------------------------------------------------------
  function applyLanguage(lang) {
    currentLang = lang;
    localStorage.setItem(STORAGE_LANG, lang);
    const dict = TRANSLATIONS[lang] || TRANSLATIONS.fr;
    document.documentElement.lang = lang;
    document.documentElement.dir = RTL_LANGS.includes(lang) ? "rtl" : "ltr";

    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.getAttribute("data-i18n");
      if (dict[key] !== undefined) {
        node.innerHTML = dict[key];
      }
    });
    document.title = dict.page_title;

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.lang === lang ? "true" : "false");
    });

    if (lastResult) renderResult(lastResult);
    renderHistory(lastHistoryData);
  }

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyLanguage(btn.dataset.lang));
  });

  function t(key) {
    const dict = TRANSLATIONS[currentLang] || TRANSLATIONS.fr;
    return dict[key] || key;
  }

  // ---------------------------------------------------------------------
  // Theme
  // ---------------------------------------------------------------------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(STORAGE_THEME, theme);
  }
  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });

  // ---------------------------------------------------------------------
  // Upload / drag & drop
  // ---------------------------------------------------------------------
  browseBtn.addEventListener("click", () => fileInput.click());
  viewportIdle.addEventListener("click", (e) => {
    if (e.target !== browseBtn) fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  ["dragover", "dragenter"].forEach((evt) =>
    viewport.addEventListener(evt, (e) => {
      e.preventDefault();
      viewport.style.borderColor = "var(--real)";
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    viewport.addEventListener(evt, (e) => {
      e.preventDefault();
      viewport.style.borderColor = "";
    })
  );
  viewport.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  const VIDEO_EXT_RE = /\.(mp4|m4v|mov|webm|mkv|avi|flv|wmv|mpeg|mpg|3gp|3g2|ogv)$/i;

  function handleFile(file) {
    const isVideoMime = !!file.type && file.type.startsWith("video/");
    const isVideoExt = VIDEO_EXT_RE.test(file.name || "");
    // Some browsers/OS report an empty or generic MIME type for certain
    // containers (.mov, .mkv, ...), which used to make this function
    // silently do nothing. Fall back to the file extension in that case.
    if (!isVideoMime && !isVideoExt) {
      showError(t("error_not_video"));
      return;
    }

    currentFile = file;
    hideError();
    resultsSection.hidden = true;

    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
    }
    currentObjectUrl = URL.createObjectURL(file);

    videoPreview.onerror = () => {
      // The file was accepted, but the browser itself can't decode/preview
      // this particular codec/container. Analysis can still proceed server-side.
      showError(t("error_preview_unsupported"));
    };
    videoPreview.src = currentObjectUrl;
    videoPreview.hidden = false;
    videoPreview.load();
    videoPreview.play().catch(() => {});

    viewportIdle.hidden = true;
    viewportActions.hidden = false;
  }

  resetBtn.addEventListener("click", resetViewport);

  function resetViewport() {
    currentFile = null;
    lastResult = null;
    videoPreview.onerror = null;
    videoPreview.pause();
    videoPreview.removeAttribute("src");
    videoPreview.load();
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
    videoPreview.hidden = true;
    viewportIdle.hidden = false;
    viewportActions.hidden = true;
    fileInput.value = "";
    hideError();
    resultsSection.hidden = true;
  }

  function showError(message) {
    errorLine.textContent = message;
    errorLine.hidden = false;
  }
  function hideError() {
    errorLine.hidden = true;
    errorLine.textContent = "";
  }

  // ---------------------------------------------------------------------
  // Analysis
  // ---------------------------------------------------------------------
  analyzeBtn.addEventListener("click", async () => {
    if (!currentFile) return;
    hideError();
    resultsSection.hidden = true;
    viewportActions.hidden = true;
    scanSweep.hidden = false;
    viewportStatus.hidden = false;
    statusText.textContent = t("status_analyzing");

    const formData = new FormData();
    formData.append("video", currentFile);
    formData.append("aggregation", "mean");
    formData.append("profile", currentProfile);

    try {
      const resp = await fetch("/api/analyze/", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(errorMessageFor(data));
      }
      lastResult = data;
      thresholdSlider.value = data.default_threshold;
      thresholdValue.textContent = data.default_threshold.toFixed(2);
      renderResult(data);
      resultsSection.hidden = false;
      resultsSection.classList.remove("is-entering");
      void resultsSection.offsetWidth; /* force reflow to replay animation */
      resultsSection.classList.add("is-entering");
      resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
      loadHistory();
    } catch (err) {
      showError(err.message || t("error_generic"));
    } finally {
      scanSweep.hidden = true;
      viewportStatus.hidden = true;
      // Whether the analysis succeeded or failed, the user must be able to
      // pick/analyze another video without reloading the page.
      viewportActions.hidden = false;
    }
  });

  function errorMessageFor(data) {
    if (!data || !data.error) return t("error_generic");
    const map = {
      analysis_failed: t("error_no_face"),
      file_too_large: t("error_too_large"),
      server_not_ready: t("error_not_ready"),
    };
    return map[data.error] || data.message || t("error_generic");
  }

  // ---------------------------------------------------------------------
  // Rendering results
  // ---------------------------------------------------------------------
  function renderResult(data) {
    const threshold = parseFloat(thresholdSlider.value);
    updateVerdict(data.ensemble_probability, threshold);

    detailModels.textContent = data.per_model.map((m) => m.name).join(" + ");
    detailFrames.textContent = data.n_frames_scanned;
    detailFaces.textContent = data.n_faces_detected;
    detailAggregation.textContent = data.aggregation;

    if (data.per_model.length > 1) {
      perModelPanel.hidden = false;
      perModelList.innerHTML = "";
      const threshold = parseFloat(thresholdSlider.value);
      data.per_model.forEach((m) => {
        const row = document.createElement("div");
        row.className = "per-model-row";
        row.innerHTML = `
          <span class="per-model-row__name">${m.name}</span>
          <div class="per-model-row__bar"><div class="per-model-row__bar-fill" style="width:0%"></div></div>
          <span>${(m.video_prob * 100).toFixed(1)}%</span>`;
        perModelList.appendChild(row);
        const fillEl = row.querySelector(".per-model-row__bar-fill");
        fillEl.style.background = m.video_prob >= threshold ? "var(--fake)" : "var(--real)";
        requestAnimationFrame(() => {
          fillEl.style.width = (m.video_prob * 100).toFixed(0) + "%";
        });
      });
    } else {
      perModelPanel.hidden = true;
    }

    drawSparkline(data.frame_probs_ensemble, threshold);
  }

  function updateVerdict(probability, threshold) {
    const isFake = probability >= threshold;
    verdictWord.textContent = isFake ? t("verdict_fake") : t("verdict_real");
    verdictWord.className = "verdict-word " + (isFake ? "is-fake" : "is-real");
    animateCount(probability * 100);
    meterFill.style.width = (probability * 100).toFixed(1) + "%";
    meterFill.style.background = isFake ? "var(--fake)" : "var(--real)";
    meterThreshold.style.insetInlineStart = (threshold * 100).toFixed(1) + "%";
  }

  let countAnimFrame = null;
  function animateCount(target) {
    if (countAnimFrame) cancelAnimationFrame(countAnimFrame);
    const duration = 700;
    const start = performance.now();
    function step(now) {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      verdictConfidence.textContent = (target * eased).toFixed(1) + "%";
      if (progress < 1) countAnimFrame = requestAnimationFrame(step);
    }
    countAnimFrame = requestAnimationFrame(step);
  }

  thresholdSlider.addEventListener("input", () => {
    thresholdValue.textContent = parseFloat(thresholdSlider.value).toFixed(2);
    if (lastResult) {
      const threshold = parseFloat(thresholdSlider.value);
      updateVerdict(lastResult.ensemble_probability, threshold);
      drawSparkline(lastResult.frame_probs_ensemble, threshold);
      document.querySelectorAll(".per-model-row").forEach((row, i) => {
        const m = lastResult.per_model[i];
        const fillEl = row.querySelector(".per-model-row__bar-fill");
        if (m && fillEl) fillEl.style.background = m.video_prob >= threshold ? "var(--fake)" : "var(--real)";
      });
    }
  });
  thresholdSlider.value = DEFAULT_THRESHOLD;
  thresholdValue.textContent = DEFAULT_THRESHOLD.toFixed(2);

  function drawSparkline(values, threshold) {
    const ctx = sparklineCanvas.getContext("2d");
    const w = sparklineCanvas.width;
    const h = sparklineCanvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!values || values.length === 0) return;

    const pad = 8;
    const stepX = (w - pad * 2) / Math.max(values.length - 1, 1);
    const yFor = (v) => h - pad - v * (h - pad * 2);

    // threshold line
    ctx.strokeStyle = "rgba(138,147,155,0.35)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad, yFor(threshold));
    ctx.lineTo(w - pad, yFor(threshold));
    ctx.stroke();
    ctx.setLineDash([]);

    // line
    const styles = getComputedStyle(document.documentElement);
    ctx.strokeStyle = styles.getPropertyValue("--real").trim() || "#35D48C";
    ctx.lineWidth = 2;
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = pad + i * stepX;
      const y = yFor(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // points colored by side of threshold
    values.forEach((v, i) => {
      const x = pad + i * stepX;
      const y = yFor(v);
      ctx.fillStyle = v >= threshold
        ? (styles.getPropertyValue("--fake").trim() || "#E15554")
        : (styles.getPropertyValue("--real").trim() || "#35D48C");
      ctx.beginPath();
      ctx.arc(x, y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // ---------------------------------------------------------------------
  // Report download
  // ---------------------------------------------------------------------
  downloadBtn.addEventListener("click", () => {
    if (!lastResult) return;
    const threshold = parseFloat(thresholdSlider.value);
    const report = {
      video_name: lastResult.video_name,
      verdict: lastResult.ensemble_probability >= threshold ? "fake" : "real",
      probability: lastResult.ensemble_probability,
      threshold_used: threshold,
      models_used: lastResult.per_model.map((m) => m.name),
      frames_scanned: lastResult.n_frames_scanned,
      faces_detected: lastResult.n_faces_detected,
      generated_at: new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "rapport-analyse-deepfake.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  // ---------------------------------------------------------------------
  // History
  // ---------------------------------------------------------------------
  let lastHistoryData = [];

  async function loadHistory() {
    try {
      const resp = await fetch("/api/history/");
      const data = await resp.json();
      lastHistoryData = data.results || [];
      renderHistory(lastHistoryData);
    } catch (e) {
      /* silencieux : l'historique n'est pas critique */
    }
  }

  function renderHistory(items) {
    if (!items || items.length === 0) {
      historyBody.innerHTML = `<tr class="history-empty"><td colspan="5">${t("history_empty")}</td></tr>`;
      return;
    }
    historyBody.innerHTML = items
      .map((r) => {
        const pillClass = r.verdict === "fake" ? "is-fake" : "is-real";
        const verdictLabel = r.verdict === "fake" ? t("verdict_fake") : t("verdict_real");
        const date = new Date(r.created_at);
        return `<tr>
          <td>${escapeHtml(r.video_name)}</td>
          <td><span class="verdict-pill ${pillClass}">${verdictLabel}</span></td>
          <td>${(r.ensemble_probability * 100).toFixed(1)}%</td>
          <td>${r.n_frames_scanned}</td>
          <td>${date.toLocaleString(currentLang)}</td>
        </tr>`;
      })
      .join("");
  }

  function escapeHtml(str) {
    const d = document.createElement("div");
    d.textContent = str;
    return d.innerHTML;
  }

  // ---------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------
  applyTheme(localStorage.getItem(STORAGE_THEME) || "dark");
  applyLanguage(currentLang);
  loadHistory();
})();