// script.js
// Two modes: (1) CLIP zero-shot via transformers.js, (2) Teachable Machine local model
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.14.0";

// ---------------- Config ----------------
const CANDIDATE_TEXTS = {
  anime: [
    "an anime style colored character illustration",
    "cel-shaded japanese anime artwork",
    "stylized anime character portrait vibrant colors",
  ],
  manga: [
    "black and white manga panel with screentones",
    "monochrome japanese manga drawing ink line art",
    "grayscale manga page without colors",
  ],
  real: [
    "a real life color photograph of a person or scene",
    "natural photographic image captured by a camera",
    "street photography real world photo",
  ],
};

// Use CDN + cache in browser for transformers
env.allowLocalModels = false;
env.useBrowserCache = true;

// UI refs
const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyze-btn");
const progress = document.getElementById("progress");
const bar = document.getElementById("bar");
const statusText = document.getElementById("status");
const results = document.getElementById("results");
const predictionEl = document.getElementById("prediction");
const probsEl = document.getElementById("probs");
const noteEl = document.getElementById("note");
const modeInputs = Array.from(document.querySelectorAll('input[name="mode"]'));

let clipClassifier = null;   // transformers pipeline
let tmModel = null;          // Teachable Machine model
let currentImageFile = null;

function currentMode() {
  const checked = modeInputs.find(i => i.checked);
  return checked ? checked.value : "clip";
}

// ---------- Helper: progress ----------
function setProgress(p, text) {
  progress.hidden = false;
  bar.style.width = `${Math.round(p * 100)}%`;
  statusText.textContent = text ?? "";
}
function resetProgress() {
  bar.style.width = "0%";
  statusText.textContent = "";
  progress.hidden = true;
}

// ---------- Load CLIP (lazy) ----------
async function loadCLIP() {
  if (clipClassifier) return clipClassifier;
  // Show download progress
  env.onnx.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.14.0/dist/wasm/";
  env.emit = (event, data) => {
    if (event === "download" && data?.status === "progress") {
      setProgress(data.progress, `กำลังโหลด CLIP… ${(data.progress * 100).toFixed(0)}%`);
    }
  };
  setProgress(0.02, "กำลังเตรียม CLIP…");
  clipClassifier = await pipeline("zero-shot-image-classification", "Xenova/clip-vit-base-patch32");
  setProgress(1, "โหลด CLIP เสร็จ");
  setTimeout(resetProgress, 400);
  return clipClassifier;
}

// ---------- Load Teachable Machine (lazy) ----------
async function loadTM() {
  if (tmModel) return tmModel;
  setProgress(0.02, "กำลังโหลด TM model…");
  // expects model.json, metadata.json, weights.bin in the same folder
  const URL = "./";
  const modelURL = URL + "model.json";
  const metadataURL = URL + "metadata.json";
  tmModel = await window.tmImage.load(modelURL, metadataURL);
  setProgress(1, "โหลด TM เสร็จ");
  setTimeout(resetProgress, 400);
  return tmModel;
}

// ---------- Image handling ----------
function setImage(src) {
  preview.src = src;
  preview.style.display = "block";
  analyzeBtn.disabled = false;
  results.hidden = true;
}
function readFile(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.readAsDataURL(file);
  });
}

// drag-drop
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", async (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  const file = e.dataTransfer.files?.[0];
  if (file) {
    const dataUrl = await readFile(file);
    currentImageFile = file;
    setImage(dataUrl);
  }
});
fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (file) {
    const dataUrl = await readFile(file);
    currentImageFile = file;
    setImage(dataUrl);
  }
});

// ---------- Render helpers ----------
function renderBars(probObj) {
  probsEl.innerHTML = "";
  const entries = Object.entries(probObj).sort((a, b) => b[1] - a[1]);
  for (const [label, p] of entries) {
    const row = document.createElement("div");
    row.className = "bar-row";
    const name = document.createElement("div");
    name.textContent = label.toUpperCase();
    const outer = document.createElement("div");
    outer.className = "bar-outer";
    const inner = document.createElement("div");
    inner.className = "bar-inner";
    inner.style.width = `${(p * 100).toFixed(1)}%`;
    outer.appendChild(inner);
    const pct = document.createElement("div");
    pct.className = "pct";
    pct.textContent = `${(p * 100).toFixed(1)}%`;
    row.appendChild(name);
    row.appendChild(outer);
    row.appendChild(pct);
    probsEl.appendChild(row);
  }
}

// ---------- Core: inference ----------
function flattenCandidates() {
  const labels = Object.keys(CANDIDATE_TEXTS);
  const texts = [];
  const owners = [];
  for (const label of labels) {
    for (const t of CANDIDATE_TEXTS[label]) {
      texts.push(t);
      owners.push(label);
    }
  }
  return { labels, texts, owners };
}
function aggregateScores(outputs, owners) {
  const sums = {};
  const counts = {};
  outputs.forEach((o, i) => {
    const owner = owners[i];
    sums[owner] = (sums[owner] ?? 0) + o.score;
    counts[owner] = (counts[owner] ?? 0) + 1;
  });
  const probs = {};
  let total = 0;
  for (const [k, v] of Object.entries(sums)) {
    const avg = v / counts[k];
    probs[k] = avg;
    total += avg;
  }
  for (const k of Object.keys(probs)) {
    probs[k] = probs[k] / total; // normalize to 1
  }
  return probs;
}

async function analyzeWithCLIP(fileOrUrl) {
  const pipe = await loadCLIP();
  const { texts, owners } = flattenCandidates();
  const out = await pipe(fileOrUrl, { candidate_labels: texts });
  const probs = aggregateScores(out, owners);
  return probs;
}

async function analyzeWithTM(imgEl) {
  const model = await loadTM();
  // Teachable Machine classes must be mapped to keys: manga / anime / real
  const preds = await model.predict(imgEl);
  const probs = {};
  // Convert labels to our keys consistently
  preds.forEach(p => {
    const key = p.className.toLowerCase().includes("manga") ? "manga"
              : p.className.toLowerCase().includes("anime") ? "anime"
              : "real";
    probs[key] = p.probability;
  });
  // Normalize if needed
  const sum = Object.values(probs).reduce((a,b)=>a+b,0) || 1;
  for (const k of Object.keys(probs)) probs[k] = probs[k] / sum;
  return probs;
}

analyzeBtn.addEventListener("click", async () => {
  if (!currentImageFile) return;

  analyzeBtn.disabled = true;
  results.hidden = true;
  noteEl.textContent = "";
  setProgress(0.05, "กำลังเตรียมโมเดล…");

  try {
    let probs;
    const mode = currentMode();

    if (mode === "clip") {
      setProgress(0.15, "กำลังวิเคราะห์ด้วย CLIP…");
      probs = await analyzeWithCLIP(currentImageFile);
      predictionEl.textContent = `โหมด: CLIP (zero-shot)`;
      noteEl.textContent = "หมายเหตุ: zero-shot ไม่ได้ฝึกเฉพาะทาง อาจสับสนภาพเส้นขอบ/สกรีนโทนบางแบบ";
    } else {
      setProgress(0.15, "กำลังวิเคราะห์ด้วย TM…");
      // Ensure preview <img> is loaded
      await new Promise(res => {
        if (preview.complete) return res();
        preview.onload = () => res();
        preview.onerror = () => res();
      });
      probs = await analyzeWithTM(preview);
      predictionEl.textContent = `โหมด: Teachable Machine`;
      noteEl.textContent = "หมายเหตุ: ใช้โมเดล TM ในไฟล์ model.json / weights.bin ของคุณเอง";
    }

    renderBars(probs);
    const top = Object.entries(probs).sort((a,b)=>b[1]-a[1])[0];
    predictionEl.textContent += ` • ทำนายว่า: ${top[0].toUpperCase()}`;
    results.hidden = false;
  } catch (err) {
    console.error(err);
    noteEl.textContent = "เกิดข้อผิดพลาด: " + (err?.message || err);
  } finally {
    resetProgress();
    analyzeBtn.disabled = false;
  }
});

// Improve UX: re-run if user switches mode after loaded
modeInputs.forEach(i => i.addEventListener("change", () => {
  if (currentImageFile) {
    results.hidden = true;
  }
}));
