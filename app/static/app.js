const state = {
  selectedFile: null,
  batchResults: [],
  benchmarksLoaded: false,
};

const els = {
  statusPill: document.getElementById("statusPill"),
  statusText: document.getElementById("statusText"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  dropPrompt: document.getElementById("dropPrompt"),
  previewWrap: document.getElementById("previewWrap"),
  previewImg: document.getElementById("previewImg"),
  clearImgBtn: document.getElementById("clearImgBtn"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  analyzeSpinner: document.getElementById("analyzeSpinner"),
  analyzeBtnText: document.getElementById("analyzeBtnText"),
  optTta: document.getElementById("optTta"),
  optGradcam: document.getElementById("optGradcam"),
  optSam2: document.getElementById("optSam2"),
  samplesGrid: document.getElementById("samplesGrid"),
  emptyResult: document.getElementById("emptyResult"),
  filledResult: document.getElementById("filledResult"),
  severityBadge: document.getElementById("severityBadge"),
  ttaMetaPill: document.getElementById("ttaMetaPill"),
  latencyPill: document.getElementById("latencyPill"),
  predClass: document.getElementById("predClass"),
  fileMeta: document.getElementById("fileMeta"),
  predConf: document.getElementById("predConf"),
  guidanceSymptoms: document.getElementById("guidanceSymptoms"),
  guidanceAction: document.getElementById("guidanceAction"),
  probBars: document.getElementById("probBars"),
  submodelsSection: document.getElementById("submodelsSection"),
  submodelCards: document.getElementById("submodelCards"),
  visualsGrid: document.getElementById("visualsGrid"),
  batchInput: document.getElementById("batchInput"),
  batchUploadBtn: document.getElementById("batchUploadBtn"),
  batchTta: document.getElementById("batchTta"),
  batchStatus: document.getElementById("batchStatus"),
  batchTbody: document.getElementById("batchTbody"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  lightbox: document.getElementById("lightbox"),
  lightboxImg: document.getElementById("lightboxImg"),
  lightboxCaption: document.getElementById("lightboxCaption"),
  lightboxClose: document.getElementById("lightboxClose"),
};

// Tab navigation
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    document.getElementById(`tab-${target}`).classList.add("active");
    if (target === "research" && !state.benchmarksLoaded) {
      loadBenchmarks();
    }
  });
});

// Lightbox modal
function openLightbox(src, caption) {
  els.lightboxImg.src = src;
  els.lightboxCaption.textContent = caption || "";
  els.lightbox.classList.remove("hidden");
}
els.lightboxClose.addEventListener("click", () => els.lightbox.classList.add("hidden"));
els.lightbox.addEventListener("click", (e) => {
  if (e.target === els.lightbox) els.lightbox.classList.add("hidden");
});

// Health & sample initialization
async function initApp() {
  try {
    const res = await fetch("/api/health");
    const info = await res.json();
    els.statusPill.querySelector(".dot").classList.remove("loading");
    els.statusText.textContent = `${info.gpu_name} · ${info.total_params_millions}M Params Ready`;
    document.getElementById("kpiDevice").textContent = info.gpu_name.replace("NVIDIA GeForce ", "");
    document.getElementById("kpiBgwo").textContent = `${info.bgwo_selected_features} / ${info.bgwo_total_features}`;
  } catch (err) {
    els.statusPill.querySelector(".dot").classList.add("error");
    els.statusText.textContent = "Backend Error";
  }

  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    els.samplesGrid.innerHTML = "";
    data.samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-item";
      btn.innerHTML = `<img src="/api/sample-image/${s.sample_id}" alt="${s.class_name}" /><span>${s.class_name}</span>`;
      btn.addEventListener("click", () => loadSampleAndDiagnose(s));
      els.samplesGrid.appendChild(btn);
    });
  } catch (err) {
    els.samplesGrid.innerHTML = `<div class="muted">Samples unavailable.</div>`;
  }
}

async function loadSampleAndDiagnose(sample) {
  const resp = await fetch(`/api/sample-image/${sample.sample_id}`);
  const blob = await resp.blob();
  const file = new File([blob], sample.filename || `sample_${sample.sample_id}.png`, { type: "image/png" });
  setSelectedFile(file);
  await runDiagnosis();
}

function setSelectedFile(file) {
  state.selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    els.previewImg.src = e.target.result;
    els.dropPrompt.classList.add("hidden");
    els.previewWrap.classList.remove("hidden");
    els.analyzeBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

els.dropzone.addEventListener("click", (e) => {
  if (e.target === els.clearImgBtn) return;
  els.fileInput.click();
});
els.clearImgBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  state.selectedFile = null;
  els.fileInput.value = "";
  els.previewWrap.classList.add("hidden");
  els.dropPrompt.classList.remove("hidden");
  els.analyzeBtn.disabled = true;
});
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) setSelectedFile(e.target.files[0]);
});
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) setSelectedFile(e.dataTransfer.files[0]);
});

els.analyzeBtn.addEventListener("click", runDiagnosis);

async function runDiagnosis() {
  if (!state.selectedFile) return;
  els.analyzeBtn.disabled = true;
  els.analyzeSpinner.classList.remove("hidden");
  els.analyzeBtnText.textContent = "Analyzing...";

  try {
    const fd = new FormData();
    fd.append("file", state.selectedFile);
    fd.append("use_tta", els.optTta.checked);
    fd.append("use_gradcam_pp", els.optGradcam.checked);
    fd.append("use_sam2", els.optSam2.checked);

    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    renderDiagnosis(data);
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    els.analyzeBtn.disabled = false;
    els.analyzeSpinner.classList.add("hidden");
    els.analyzeBtnText.textContent = "⚡ Analyze Fish Image";
  }
}

function renderDiagnosis(data) {
  els.emptyResult.classList.add("hidden");
  els.filledResult.classList.remove("hidden");

  els.severityBadge.className = `severity-badge ${data.guidance.badge}`;
  els.severityBadge.textContent = data.guidance.severity;
  els.ttaMetaPill.textContent = data.tta_mode;
  els.latencyPill.textContent = `${data.inference_ms} ms`;
  els.predClass.textContent = data.predicted_class;
  els.fileMeta.textContent = `File: ${data.filename} · Original Resolution: ${data.original_size} → 224×224`;
  els.predConf.textContent = `${data.confidence.toFixed(1)}%`;

  els.guidanceSymptoms.textContent = data.guidance.symptoms;
  els.guidanceAction.textContent = data.guidance.action;

  els.probBars.innerHTML = "";
  data.probabilities.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span>${item.class_name}</span>
      <div class="prob-track"><div class="prob-fill ${idx === 0 ? "" : "dim"}" style="width:${item.percentage}%"></div></div>
      <span class="prob-pct">${item.percentage.toFixed(1)}%</span>
    `;
    els.probBars.appendChild(row);
  });

  if (data.submodels && data.submodels.length > 0) {
    els.submodelsSection.classList.remove("hidden");
    els.submodelCards.innerHTML = "";
    data.submodels.forEach((sm) => {
      const card = document.createElement("div");
      card.className = "sub-card";
      card.innerHTML = `
        <div class="sub-name">${sm.name} (w=${sm.weight})</div>
        <div class="sub-pred">${sm.pred_class}</div>
        <div class="sub-conf">${sm.confidence.toFixed(1)}% confidence</div>
      `;
      els.submodelCards.appendChild(card);
    });
  } else {
    els.submodelsSection.classList.add("hidden");
  }

  els.visualsGrid.innerHTML = "";
  const visualItems = [
    { src: data.images.input_224, label: "Preprocessed Input (224×224)" },
    { src: data.images.gradcam_heatmap, label: "Grad-CAM++ Heatmap" },
    { src: data.images.gradcam_overlay, label: "Grad-CAM++ Lesion Overlay" },
    { src: data.images.sam2_mask, label: `SAM2 Mask (FG ${data.images.fg_area_pct ?? "—"}%)` },
    { src: data.images.sam2_segmented, label: "SAM2 Segmented Fish" },
  ];
  visualItems.forEach((v) => {
    if (!v.src) return;
    const div = document.createElement("div");
    div.className = "vis-card";
    div.innerHTML = `<img src="${v.src}" alt="${v.label}" /><span>${v.label}</span>`;
    div.addEventListener("click", () => openLightbox(v.src, `${data.predicted_class} — ${v.label}`));
    els.visualsGrid.appendChild(div);
  });
}

// Batch screening
els.batchUploadBtn.addEventListener("click", () => els.batchInput.click());
els.batchInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  els.batchStatus.classList.remove("hidden");
  els.batchStatus.textContent = `Running ensemble inference on ${Math.min(files.length, 25)} images...`;

  const fd = new FormData();
  files.slice(0, 25).forEach((f) => fd.append("files", f));
  fd.append("use_tta", els.batchTta.checked);

  try {
    const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
    const data = await res.json();
    state.batchResults = data.results || [];
    els.batchStatus.textContent = `Completed screening for ${data.count} images.`;
    els.exportCsvBtn.classList.remove("hidden");
    els.batchTbody.innerHTML = "";
    state.batchResults.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r.thumbnail ? `<img class="thumb-sm" src="${r.thumbnail}" alt="${r.filename}" />` : "—"}</td>
        <td>${r.filename}</td>
        <td><strong>${r.predicted_class}</strong></td>
        <td><span class="severity-badge ${r.badge}">${r.severity}</span></td>
        <td class="mono-tag">${r.confidence.toFixed(1)}%</td>
        <td>${r.inference_ms} ms</td>
      `;
      els.batchTbody.appendChild(tr);
    });
  } catch (err) {
    els.batchStatus.textContent = "Batch screening failed: " + err.message;
  }
});

els.exportCsvBtn.addEventListener("click", () => {
  if (!state.batchResults.length) return;
  const header = "filename,predicted_class,severity,confidence_pct,inference_ms\n";
  const rows = state.batchResults
    .map((r) => `"${r.filename}","${r.predicted_class}","${r.severity}",${r.confidence},${r.inference_ms}`)
    .join("\n");
  const blob = new Blob([header + rows], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "fish_disease_batch_predictions.csv";
  a.click();
});

// Research & Benchmarks loader
function renderSimpleTable(tableEl, rows, cols) {
  const thead = `<thead><tr>${cols.map((c) => `<th>${c.label}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map(
      (r) =>
        `<tr>${cols
          .map((c) => {
            let val = r[c.key];
            if (typeof val === "number" && c.digits !== undefined) val = val.toFixed(c.digits);
            return `<td>${val ?? "—"}</td>`;
          })
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  tableEl.innerHTML = thead + tbody;
}

async function loadBenchmarks() {
  state.benchmarksLoaded = true;
  const res = await fetch("/api/benchmarks");
  const data = await res.json();

  renderSimpleTable(document.getElementById("summaryTable"), data.summary_table, [
    { key: "Model", label: "Model / Pipeline" },
    { key: "Features", label: "Features" },
    { key: "Test Accuracy", label: "Test Acc", digits: 4 },
    { key: "Macro Precision", label: "Precision", digits: 4 },
    { key: "Macro Recall", label: "Recall", digits: 4 },
    { key: "Macro-F1", label: "Macro-F1", digits: 4 },
    { key: "Macro ROC-AUC", label: "ROC-AUC", digits: 4 },
    { key: "Infer (ms/img)", label: "ms/img", digits: 2 },
  ]);

  renderSimpleTable(document.getElementById("perClassTable"), data.per_class, [
    { key: "class_name", label: "Class" },
    { key: "precision", label: "Precision", digits: 4 },
    { key: "recall", label: "Recall", digits: 4 },
    { key: "f1", label: "F1-Score", digits: 4 },
    { key: "roc_auc", label: "ROC-AUC", digits: 4 },
    { key: "support", label: "Support" },
  ]);

  renderSimpleTable(document.getElementById("ablationTable"), data.ablation_table, [
    { key: "Study", label: "Study" },
    { key: "Variant", label: "Variant" },
    { key: "Features", label: "Features" },
    { key: "Val Macro-F1", label: "Val Macro-F1" },
    { key: "Test Macro-F1", label: "Test Macro-F1" },
  ]);

  renderSimpleTable(document.getElementById("robustnessTable"), data.robustness_table, [
    { key: "Perturbation", label: "Perturbation" },
    { key: "Setting", label: "Setting" },
    { key: "Test Accuracy", label: "Test Acc", digits: 4 },
    { key: "Test Macro-F1", label: "Macro-F1", digits: 4 },
    { key: "Test ROC-AUC", label: "ROC-AUC", digits: 4 },
  ]);

  const plots = [
    { file: "gradcam_pp_all_7_classes.png", title: "Grad-CAM++ Explainability Across All 7 Classes" },
    { file: "final_test_evaluation.png", title: "Final Frozen Ensemble — Confusion Matrix & Per-Class F1" },
    { file: "robustness_charts.png", title: "Image Quality Robustness Curves (Blur, Brightness, Contrast, Noise)" },
    { file: "transformer_comparison.png", title: "ViT-B/16 vs Swin-Tiny vs DeiT-Small Comparison" },
    { file: "bgwo_convergence.png", title: "Binary Grey Wolf Optimization Convergence" },
    { file: "segmentation_inspection.png", title: "SAM2-Tiny Foreground Segmentation Inspection" },
  ];
  const gallery = document.getElementById("plotsGallery");
  gallery.innerHTML = "";
  plots.forEach((p) => {
    const div = document.createElement("div");
    div.className = "plot-card";
    div.innerHTML = `<img src="/plots/${p.file}" alt="${p.title}" /><span>${p.title}</span>`;
    div.addEventListener("click", () => openLightbox(`/plots/${p.file}`, p.title));
    gallery.appendChild(div);
  });
}

initApp();
