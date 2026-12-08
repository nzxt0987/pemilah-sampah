(() => {
  'use strict';

  const MODEL_URL = 'ml/waste_classifier.onnx';
  const METRICS_URL = 'ml/model_metrics.json';
  const SAMPLES_URL = 'samples/manifest.json';
  const STORAGE_SCANS_KEY = 'ecosort_scans_v1';
  const STORAGE_SETTINGS_KEY = 'ecosort_settings_v1';
  const MAX_LOCAL_SCANS = 60;

  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const IMG_SIZE = 224;
  const PLANE_SIZE = IMG_SIZE * IMG_SIZE;

  const DEFAULT_SETTINGS = {
    auto_scan_interval_ms: 1500,
    confidence_threshold: 0.65,
    auto_save_webcam: 1,
    sound_enabled: 1,
    organik_capacity_max: 100,
    anorganik_capacity_max: 100,
  };

  const state = {
    session: null,
    modelReady: false,
    mode: 'camera',
    stream: null,
    autoScanTimer: null,
    isScanningFrame: false,
    lastAutoSaveTime: 0,
    lastAutoSaveLabel: null,
    settings: { ...DEFAULT_SETTINGS },
    historyPage: 1,
    datasetSamples: [],
    datasetCounts: null,
    evalMetrics: null,
    currentUploadFile: null,
    lastSavedScanId: null,
    lastMorphSource: null,
  };

  // Reused typed buffers to minimize GC overhead on mobile/low-end devices
  const buf1Crop = new Float32Array(3 * PLANE_SIZE);
  const buf5Crop = new Float32Array(5 * 3 * PLANE_SIZE);

  const prepCanvas = document.createElement('canvas');
  prepCanvas.width = IMG_SIZE;
  prepCanvas.height = IMG_SIZE;
  const prepCtx = prepCanvas.getContext('2d', { willReadFrequently: true });

  const morphWorkCanvas = document.createElement('canvas');
  morphWorkCanvas.width = 160;
  morphWorkCanvas.height = 120;
  const morphWorkCtx = morphWorkCanvas.getContext('2d', { willReadFrequently: true });

  const snapCanvas = document.createElement('canvas');
  const snapCtx = snapCanvas.getContext('2d');

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[m]));
  }

  function showToast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  function playTone(label) {
    if (!Number(state.settings.sound_enabled)) return;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      if (!state.audioCtx) state.audioCtx = new AudioCtx();
      const ctx = state.audioCtx;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(label === 'organik' ? 587.33 : 440.0, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(label === 'organik' ? 880.0 : 659.25, ctx.currentTime + 0.14);
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.22);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.24);
    } catch (_) {}
  }

  // LocalStorage helpers (no server/DB needed)
  function loadLocalScans() {
    try {
      const raw = localStorage.getItem(STORAGE_SCANS_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveLocalScans(scans) {
    const trimmed = scans.slice(0, MAX_LOCAL_SCANS);
    try {
      localStorage.setItem(STORAGE_SCANS_KEY, JSON.stringify(trimmed));
    } catch (_) {
      // If quota is tight, strip older thumbnails first
      const light = trimmed.map((item, idx) => (idx > 10 ? { ...item, image_path: null } : item));
      try {
        localStorage.setItem(STORAGE_SCANS_KEY, JSON.stringify(light));
      } catch (__) {
        localStorage.setItem(STORAGE_SCANS_KEY, JSON.stringify(light.slice(0, 20)));
      }
    }
  }

  function loadLocalSettings() {
    try {
      const raw = localStorage.getItem(STORAGE_SETTINGS_KEY);
      if (raw) state.settings = { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
    } catch (_) {}
  }

  function formatDateTime(d = new Date()) {
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  // Initialize ONNX Runtime Web
  async function initModel() {
    const pill = $('aiStatusPill');
    const txt = $('aiStatusText');
    try {
      if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web tidak termuat');
      ort.env.wasm.wasmPaths = new URL('assets/ort/', window.location.href).href;
      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = 'error';

      const t0 = performance.now();
      state.session = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ['wasm'],
      });
      const loadMs = Math.round(performance.now() - t0);
      state.modelReady = true;
      pill.classList.add('ok');
      pill.classList.remove('err');
      txt.textContent = `AI ONNX Siap (${loadMs} ms)`;
    } catch (err) {
      console.error('Gagal memuat model ONNX:', err);
      pill.classList.remove('ok');
      pill.classList.add('err');
      txt.textContent = 'Gagal Memuat Model AI';
      showToast('Gagal memuat model AI ONNX: ' + err.message);
    }
  }

  function writeCropToBuffer(el, sx, sy, sw, sh, floatData, batchIndex) {
    prepCtx.drawImage(el, sx, sy, sw, sh, 0, 0, IMG_SIZE, IMG_SIZE);
    const { data } = prepCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
    const base = batchIndex * 3 * PLANE_SIZE;
    for (let i = 0; i < PLANE_SIZE; i++) {
      const p = i * 4;
      floatData[base + i] = (data[p] / 255.0 - MEAN[0]) / STD[0];
      floatData[base + PLANE_SIZE + i] = (data[p + 1] / 255.0 - MEAN[1]) / STD[1];
      floatData[base + 2 * PLANE_SIZE + i] = (data[p + 2] / 255.0 - MEAN[2]) / STD[2];
    }
  }

  async function classifyElement(el) {
    const t0 = performance.now();
    const w = el.videoWidth || el.naturalWidth || IMG_SIZE;
    const h = el.videoHeight || el.naturalHeight || IMG_SIZE;
    if (!w || !h) throw new Error('Dimensi citra tidak valid');
    writeCropToBuffer(el, 0, 0, w, h, buf1Crop, 0);
    const tensor = new ort.Tensor('float32', buf1Crop, [1, 3, IMG_SIZE, IMG_SIZE]);
    const results = await state.session.run({ input: tensor });
    const probs = results.probabilities.data;
    const probOrg = Number(probs[0]);
    const probAnorg = Number(probs[1]);
    return {
      predicted_label: probOrg >= probAnorg ? 'organik' : 'anorganik',
      confidence: Math.max(probOrg, probAnorg),
      prob_organik: probOrg,
      prob_anorganik: probAnorg,
      inference_ms: Math.round(performance.now() - t0),
      inference_engine: 'onnx_web',
    };
  }

  async function classifyElementTTA(el) {
    const t0 = performance.now();
    const w = el.videoWidth || el.naturalWidth || IMG_SIZE;
    const h = el.videoHeight || el.naturalHeight || IMG_SIZE;
    if (!w || !h) throw new Error('Dimensi citra tidak valid');

    const crops = [
      [0, 0, w, h, 0.32],
      [w * 0.175, h * 0.175, w * 0.65, h * 0.65, 0.24],
      [w * 0.15, h * 0.28, w * 0.70, h * 0.66, 0.20],
      [0, h * 0.175, w * 0.65, h * 0.65, 0.12],
      [w * 0.35, h * 0.175, w * 0.65, h * 0.65, 0.12],
    ];
    crops.forEach(([sx, sy, sw, sh], idx) => {
      writeCropToBuffer(el, sx, sy, Math.max(1, sw), Math.max(1, sh), buf5Crop, idx);
    });

    const tensor = new ort.Tensor('float32', buf5Crop, [5, 3, IMG_SIZE, IMG_SIZE]);
    const results = await state.session.run({ input: tensor });
    const data = results.probabilities.data;

    let probOrg = 0;
    let probAnorg = 0;
    crops.forEach((c, idx) => {
      probOrg += Number(data[idx * 2]) * c[4];
      probAnorg += Number(data[idx * 2 + 1]) * c[4];
    });

    return {
      predicted_label: probOrg >= probAnorg ? 'organik' : 'anorganik',
      confidence: Math.max(probOrg, probAnorg),
      prob_organik: probOrg,
      prob_anorganik: probAnorg,
      inference_ms: Math.round(performance.now() - t0),
      inference_engine: 'onnx_web_tta5',
    };
  }

  function captureThumbDataUrl(sourceEl, maxW = 160) {
    const w = sourceEl.videoWidth || sourceEl.naturalWidth || 160;
    const h = sourceEl.videoHeight || sourceEl.naturalHeight || 120;
    const scale = Math.min(1, maxW / Math.max(w, 1));
    snapCanvas.width = Math.max(1, Math.round(w * scale));
    snapCanvas.height = Math.max(1, Math.round(h * scale));
    snapCtx.drawImage(sourceEl, 0, 0, snapCanvas.width, snapCanvas.height);
    return snapCanvas.toDataURL('image/jpeg', 0.65);
  }

  function renderPrediction(res, sourceLabel = '') {
    const isOrg = res.predicted_label === 'organik';
    const pct = (res.confidence * 100).toFixed(1);
    const orgPct = (res.prob_organik * 100).toFixed(1);
    const anorgPct = (res.prob_anorganik * 100).toFixed(1);

    const banner = $('resultBanner');
    banner.classList.remove('org', 'anorg');
    banner.classList.add(isOrg ? 'org' : 'anorg');

    $('resultTitle').textContent = isOrg ? 'SAMPAH ORGANIK' : 'SAMPAH ANORGANIK';
    $('resultSubtitle').textContent = isOrg
      ? 'Dapat terurai alami (sisa makanan, daun, buah, sayur) -> cocok untuk kompos / biopori.'
      : 'Tidak mudah terurai (plastik, kaleng, kaca, kardus/logam) -> cocok untuk daur ulang / bank sampah.';

    $('resultConfBadge').textContent = `${pct}% Yakin`;
    $('resultMeta').textContent = `${sourceLabel ? sourceLabel + ' • ' : ''}${res.inference_ms} ms (${res.inference_engine})`;

    $('barOrganik').style.width = `${orgPct}%`;
    $('pctOrganik').textContent = `${orgPct}%`;
    $('barAnorganik').style.width = `${anorgPct}%`;
    $('pctAnorganik').textContent = `${anorgPct}%`;

    $('binOrganik').classList.toggle('active-org', isOrg);
    $('binAnorganik').classList.toggle('active-anorg', !isOrg);
    $('binOrgStatus').textContent = isOrg ? 'TERBUKA OTOMATIS — Masukkan Sampah' : 'Siaga';
    $('binAnorgStatus').textContent = !isOrg ? 'TERBUKA OTOMATIS — Masukkan Sampah' : 'Siaga';

    const liveBadge = $('liveBadge');
    liveBadge.classList.remove('org', 'anorg');
    liveBadge.classList.add('show', isOrg ? 'org' : 'anorg');
    $('liveBadgeText').textContent = `${isOrg ? 'ORGANIK' : 'ANORGANIK'} (${pct}%)`;
  }

  // Operasi Morfologi Citra Biner
  function buildStructuringElement(shape, size) {
    const r = Math.floor(size / 2);
    const offsets = [];
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (shape === 'rect') offsets.push([dx, dy]);
        else if (shape === 'cross' && (dx === 0 || dy === 0)) offsets.push([dx, dy]);
        else if (shape === 'ellipse' && (dx * dx) / ((r + 0.5) * (r + 0.5)) + (dy * dy) / ((r + 0.5) * (r + 0.5)) <= 1.0) {
          offsets.push([dx, dy]);
        }
      }
    }
    return offsets;
  }

  function otsuThresholdMask(imgData, w, h, invert) {
    const data = imgData.data;
    const total = w * h;
    const gray = new Uint8Array(total);
    const hist = new Int32Array(256);
    for (let i = 0; i < total; i++) {
      const p = i * 4;
      const g = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
      gray[i] = g;
      hist[g]++;
    }
    let sum = 0;
    for (let t = 0; t < 256; t++) sum += t * hist[t];
    let sumB = 0;
    let wB = 0;
    let maxVar = -1;
    let thresh = 127;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const v = wB * wF * (mB - mF) * (mB - mF);
      if (v > maxVar) {
        maxVar = v;
        thresh = t;
      }
    }
    const mask = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      mask[i] = (invert ? gray[i] < thresh : gray[i] >= thresh) ? 1 : 0;
    }
    return { mask, thresh };
  }

  function erodeMask(src, w, h, kernel) {
    const dst = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let fit = 1;
        for (let k = 0; k < kernel.length; k++) {
          const nx = x + kernel[k][0];
          const ny = y + kernel[k][1];
          if (nx < 0 || nx >= w || ny < 0 || ny >= h || src[ny * w + nx] === 0) {
            fit = 0;
            break;
          }
        }
        dst[y * w + x] = fit;
      }
    }
    return dst;
  }

  function dilateMask(src, w, h, kernel) {
    const dst = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let hit = 0;
        for (let k = 0; k < kernel.length; k++) {
          const nx = x + kernel[k][0];
          const ny = y + kernel[k][1];
          if (nx >= 0 && nx < w && ny >= 0 && ny < h && src[ny * w + nx] === 1) {
            hit = 1;
            break;
          }
        }
        dst[y * w + x] = hit;
      }
    }
    return dst;
  }

  function applyMorphOp(src, w, h, kernel, opFn, iterations) {
    let cur = src;
    for (let i = 0; i < iterations; i++) cur = opFn(cur, w, h, kernel);
    return cur;
  }

  function drawBinaryMaskToCanvas(canvasId, statId, mask, w, h, prefix) {
    const canvas = $(canvasId);
    if (!canvas) return 0;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    let whiteCount = 0;
    for (let i = 0; i < mask.length; i++) {
      const v = mask[i] ? 255 : 0;
      if (mask[i]) whiteCount++;
      const p = i * 4;
      img.data[p] = v;
      img.data[p + 1] = v;
      img.data[p + 2] = v;
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    $(statId).textContent = `${prefix}: ${whiteCount.toLocaleString('id-ID')} px (${((whiteCount / mask.length) * 100).toFixed(1)}%)`;
    return whiteCount;
  }

  function runMorphologyVisualization(sourceEl) {
    if (!sourceEl) return;
    const sw = sourceEl.videoWidth || sourceEl.naturalWidth || 0;
    const sh = sourceEl.videoHeight || sourceEl.naturalHeight || 0;
    if (!sw || !sh) return;

    state.lastMorphSource = sourceEl;
    const w = morphWorkCanvas.width;
    const h = morphWorkCanvas.height;
    morphWorkCtx.drawImage(sourceEl, 0, 0, w, h);
    const imgData = morphWorkCtx.getImageData(0, 0, w, h);

    const shape = $('morphKernelShape').value;
    const size = Number($('morphKernelSize').value) || 5;
    const openIter = Number($('morphOpenIter').value) || 2;
    const closeIter = Number($('morphCloseIter').value) || 1;
    const invert = $('morphInvert').checked;

    const kernel = buildStructuringElement(shape, size);
    const { mask: rawMask, thresh } = otsuThresholdMask(imgData, w, h, invert);
    const eroded = erodeMask(rawMask, w, h, kernel);
    const dilated = dilateMask(rawMask, w, h, kernel);

    let opened = applyMorphOp(rawMask, w, h, kernel, erodeMask, openIter);
    opened = applyMorphOp(opened, w, h, kernel, dilateMask, openIter);

    let closed = applyMorphOp(opened, w, h, kernel, dilateMask, closeIter);
    closed = applyMorphOp(closed, w, h, kernel, erodeMask, closeIter);

    const closedEroded = erodeMask(closed, w, h, kernel);
    const boundary = new Uint8Array(w * h);
    for (let i = 0; i < boundary.length; i++) {
      boundary[i] = closed[i] && !closedEroded[i] ? 1 : 0;
    }

    const nRaw = drawBinaryMaskToCanvas('morphCanvasRaw', 'morphStatRaw', rawMask, w, h, 'Putih');
    drawBinaryMaskToCanvas('morphCanvasErode', 'morphStatErode', eroded, w, h, 'Putih');
    drawBinaryMaskToCanvas('morphCanvasDilate', 'morphStatDilate', dilated, w, h, 'Putih');
    const nOpen = drawBinaryMaskToCanvas('morphCanvasOpen', 'morphStatOpen', opened, w, h, 'Putih');
    const nClose = drawBinaryMaskToCanvas('morphCanvasClose', 'morphStatClose', closed, w, h, 'Putih');
    const nBound = drawBinaryMaskToCanvas('morphCanvasBoundary', 'morphStatBoundary', boundary, w, h, 'Tepi');

    $('morphSummaryNote').innerHTML =
      `<strong>Ambang Otsu:</strong> ${thresh} | <strong>Kernel:</strong> ${escapeHtml(shape.toUpperCase())} ${size}×${size} (${kernel.length} piksel) | ` +
      `<strong>Ringkasan Mask:</strong> Awal ${nRaw.toLocaleString('id-ID')} px → Opening (${openIter}x) ${nOpen.toLocaleString('id-ID')} px → ` +
      `Closing (${closeIter}x) ${nClose.toLocaleString('id-ID')} px → Batas ${nBound.toLocaleString('id-ID')} px.`;
  }

  function saveScanLocally(payload) {
    const scans = loadLocalScans();
    const id = scans.length ? Math.max(...scans.map((s) => Number(s.id) || 0)) + 1 : 1;
    const item = {
      id,
      image_name: payload.image_name,
      image_path: payload.image_path || null,
      predicted_label: payload.predicted_label,
      confidence: payload.confidence,
      prob_organik: payload.prob_organik,
      prob_anorganik: payload.prob_anorganik,
      source_type: payload.source_type,
      inference_engine: payload.inference_engine,
      inference_ms: payload.inference_ms,
      bin_action: payload.predicted_label === 'organik' ? 'Tempat Sampah Hijau (Organik)' : 'Tempat Sampah Kuning (Anorganik)',
      is_verified: payload.actual_label ? 1 : 0,
      actual_label: payload.actual_label || null,
      created_at: formatDateTime(),
    };
    scans.unshift(item);
    saveLocalScans(scans);
    state.lastSavedScanId = id;
    $('quickCorrectBar').style.display = 'flex';
    refreshStatsAndUi();
    return { ok: true, id };
  }

  // Camera controls
  async function populateCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === 'videoinput');
    const sel = $('cameraSelect');
    sel.innerHTML = '';
    cams.forEach((c, idx) => {
      const opt = document.createElement('option');
      opt.value = c.deviceId;
      opt.textContent = c.label || `Kamera ${idx + 1}`;
      sel.appendChild(opt);
    });
  }

  async function startCamera() {
    try {
      stopCamera();
      const deviceId = $('cameraSelect').value;
      const constraints = {
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
          : { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      };
      state.stream = await navigator.mediaDevices.getUserMedia(constraints);
      const video = $('webcamVideo');
      video.srcObject = state.stream;
      await video.play();
      await populateCameras();

      video.style.display = 'block';
      $('uploadPreviewImg').style.display = 'none';
      $('viewportPlaceholder').style.display = 'none';
      $('btnStartCam').disabled = true;
      $('btnStopCam').disabled = false;
      $('btnCaptureNow').disabled = false;

      if ($('chkAutoScan').checked) startAutoScanLoop();
      showToast('Kamera aktif. Deteksi otomatis berjalan.');
    } catch (err) {
      showToast('Kamera tidak dapat diakses: ' + err.message);
    }
  }

  function stopCamera() {
    stopAutoScanLoop();
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    const video = $('webcamVideo');
    video.srcObject = null;
    video.style.display = 'none';
    if (state.mode === 'camera') $('viewportPlaceholder').style.display = 'block';
    $('btnStartCam').disabled = false;
    $('btnStopCam').disabled = true;
    $('btnCaptureNow').disabled = true;
    $('viewportWrap').classList.remove('scanning');
  }

  function startAutoScanLoop() {
    stopAutoScanLoop();
    if (!state.stream) return;
    $('viewportWrap').classList.add('scanning');
    const intervalMs = Math.max(500, Number(state.settings.auto_scan_interval_ms) || 1500);
    state.autoScanTimer = setInterval(() => runWebcamDetection(false), intervalMs);
  }

  function stopAutoScanLoop() {
    if (state.autoScanTimer) {
      clearInterval(state.autoScanTimer);
      state.autoScanTimer = null;
    }
    $('viewportWrap').classList.remove('scanning');
  }

  async function runWebcamDetection(forceSave = false) {
    if (!state.stream) {
      if (forceSave) showToast('Aktifkan kamera terlebih dahulu.');
      return;
    }
    if (!state.modelReady) return;
    const video = $('webcamVideo');
    if (video.readyState < 2 || video.videoWidth === 0) return;
    if (!forceSave && state.isScanningFrame) return;

    const btnCap = $('btnCaptureNow');
    if (forceSave) {
      btnCap.disabled = true;
      btnCap.textContent = '⏳ Menyimpan...';
    } else {
      state.isScanningFrame = true;
    }

    try {
      const fileName = `webcam_${new Date().toISOString().replace(/[:.]/g, '-')}.jpg`;
      const res = forceSave ? await classifyElementTTA(video) : await classifyElement(video);
      renderPrediction(res, forceSave ? 'Capture Manual (TTA-5)' : 'Auto-Scan Kamera');
      if (forceSave) runMorphologyVisualization(video);

      const threshold = Number(state.settings.confidence_threshold) || 0.65;
      const now = Date.now();
      const cooldownPassed = now - state.lastAutoSaveTime > 5000;
      const labelChanged = state.lastAutoSaveLabel !== res.predicted_label;

      if (
        forceSave ||
        (Number(state.settings.auto_save_webcam) && res.confidence >= threshold && (labelChanged || cooldownPassed))
      ) {
        state.lastAutoSaveTime = now;
        state.lastAutoSaveLabel = res.predicted_label;
        playTone(res.predicted_label);
        const snap = captureThumbDataUrl(video);
        saveScanLocally({
          image_name: fileName,
          image_path: snap,
          predicted_label: res.predicted_label,
          confidence: res.confidence,
          prob_organik: res.prob_organik,
          prob_anorganik: res.prob_anorganik,
          source_type: forceSave ? 'webcam_manual' : 'webcam_auto',
          inference_engine: res.inference_engine,
          inference_ms: res.inference_ms,
        });
        if (forceSave) showToast(`Capture berhasil: ${res.predicted_label.toUpperCase()} tersimpan lokal.`);
      }
    } catch (err) {
      console.error('Webcam scan error:', err);
    } finally {
      if (forceSave) {
        btnCap.disabled = !state.stream;
        btnCap.textContent = '📸 Capture & Simpan';
      } else {
        state.isScanningFrame = false;
      }
    }
  }

  async function handleFileUpload(file) {
    if (!file || !file.type.startsWith('image/')) {
      showToast('Pilih file foto yang valid (JPG, PNG, WEBP).');
      return;
    }
    if (!state.modelReady) {
      showToast('Model AI masih dimuat, tunggu sebentar...');
      return;
    }

    state.currentUploadFile = file;
    $('btnDetectUploadNow').disabled = false;
    state.mode = 'upload';
    $('btnModeUpload').classList.add('active');
    $('btnModeCamera').classList.remove('active');
    $('cameraControls').style.display = 'none';
    $('uploadControls').style.display = 'block';
    stopCamera();

    const imgEl = $('uploadPreviewImg');
    const url = URL.createObjectURL(file);
    imgEl.onload = async () => {
      $('webcamVideo').style.display = 'none';
      $('viewportPlaceholder').style.display = 'none';
      imgEl.style.display = 'block';
      runMorphologyVisualization(imgEl);

      try {
        const res = await classifyElementTTA(imgEl);
        renderPrediction(res, file.name);
        playTone(res.predicted_label);
        const thumb = captureThumbDataUrl(imgEl);
        saveScanLocally({
          image_name: file.name,
          image_path: thumb,
          predicted_label: res.predicted_label,
          confidence: res.confidence,
          prob_organik: res.prob_organik,
          prob_anorganik: res.prob_anorganik,
          source_type: 'upload',
          inference_engine: res.inference_engine,
          inference_ms: res.inference_ms,
        });
        showToast(`Foto terdeteksi: ${res.predicted_label.toUpperCase()} (${(res.confidence * 100).toFixed(1)}%)`);
      } catch (err) {
        showToast('Gagal deteksi foto: ' + err.message);
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    imgEl.src = url;
  }

  function refreshStatsAndUi() {
    const scans = loadLocalScans();
    const todayPrefix = formatDateTime().slice(0, 10);
    const total = scans.length;
    const totalOrg = scans.filter((s) => s.predicted_label === 'organik').length;
    const totalAnorg = total - totalOrg;
    const todayScans = scans.filter((s) => String(s.created_at).startsWith(todayPrefix));
    const todayOrg = todayScans.filter((s) => s.predicted_label === 'organik').length;
    const todayAnorg = todayScans.length - todayOrg;
    const avgConf = total ? ((scans.reduce((a, b) => a + Number(b.confidence || 0), 0) / total) * 100).toFixed(1) : 0;
    const avgMs = total ? Math.round(scans.reduce((a, b) => a + Number(b.inference_ms || 0), 0) / total) : 0;

    $('kpiTotal').textContent = total.toLocaleString('id-ID');
    $('kpiTodaySub').textContent = `Hari ini: ${todayScans.length} scan`;
    $('kpiOrganik').textContent = totalOrg.toLocaleString('id-ID');
    $('kpiAnorganik').textContent = totalAnorg.toLocaleString('id-ID');
    $('kpiConf').textContent = `${avgConf}%`;
    $('kpiLatencySub').textContent = `Rata-rata inferensi: ${avgMs} ms`;
    $('kpiOrgPct').textContent = `${total ? Math.round((totalOrg / total) * 100) : 0}% dari total`;
    $('kpiAnorgPct').textContent = `${total ? Math.round((totalAnorg / total) * 100) : 0}% dari total`;

    const st = state.settings;
    $('setInterval').value = st.auto_scan_interval_ms;
    $('setThreshold').value = Math.round(Number(st.confidence_threshold) * 100);
    $('setAutoSave').checked = Boolean(Number(st.auto_save_webcam));
    $('setSound').checked = Boolean(Number(st.sound_enabled));
    $('setOrgMax').value = st.organik_capacity_max;
    $('setAnorgMax').value = st.anorganik_capacity_max;

    const orgCapPct = Math.min(100, Math.round((todayOrg / Math.max(1, st.organik_capacity_max)) * 100));
    const anorgCapPct = Math.min(100, Math.round((todayAnorg / Math.max(1, st.anorganik_capacity_max)) * 100));
    $('binOrgCap').textContent = `${todayOrg}/${st.organik_capacity_max} (${orgCapPct}%)`;
    $('binAnorgCap').textContent = `${todayAnorg}/${st.anorganik_capacity_max} (${anorgCapPct}%)`;

    renderRecentMini(scans.slice(0, 8));

    // Daily trend for last 7 days
    const dailyMap = {};
    for (let i = 6; i >= 0; i--) {
      const dt = new Date(Date.now() - i * 86400000);
      const key = formatDateTime(dt).slice(0, 10);
      dailyMap[key] = { scan_date: key, organik: 0, anorganik: 0 };
    }
    scans.forEach((s) => {
      const k = String(s.created_at).slice(0, 10);
      if (dailyMap[k]) {
        if (s.predicted_label === 'organik') dailyMap[k].organik++;
        else dailyMap[k].anorganik++;
      }
    });
    drawTrendChart(Object.values(dailyMap));
  }

  function renderRecentMini(rows) {
    const tbody = $('recentMiniBody');
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#6c8276;">Belum ada data deteksi.</td></tr>';
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const isOrg = r.predicted_label === 'organik';
        const badge = isOrg ? 'badge-org' : 'badge-anorg';
        const thumb = r.image_path ? `<img src="${escapeHtml(r.image_path)}" class="thumb" alt="">` : '-';
        return `
          <tr>
            <td>${thumb}</td>
            <td><strong>${escapeHtml(r.image_name)}</strong><br><small style="color:#6c8276">${escapeHtml(r.source_type)}</small></td>
            <td><span class="badge ${badge}">${escapeHtml(r.predicted_label).toUpperCase()}</span></td>
            <td>${(Number(r.confidence) * 100).toFixed(1)}%</td>
            <td><small>${escapeHtml(r.created_at)}</small></td>
            <td><button class="btn btn-danger" style="padding:3px 7px;font-size:0.72rem" title="Hapus log ini" onclick="window.__deleteScan(${Number(r.id)})">✕</button></td>
          </tr>`;
      })
      .join('');
  }

  async function loadEvalMetrics() {
    try {
      const resp = await fetch(METRICS_URL);
      const m = await resp.json();
      state.evalMetrics = m;
      renderModelInfo(m);
    } catch (_) {}
  }

  function renderModelInfo(m) {
    if (!m) return;
    $('modelInfoMeta').innerHTML = `
      <div><strong>Model:</strong> ${escapeHtml(m.model_name)}</div>
      <div><strong>Backbone:</strong> ${escapeHtml(m.backbone)}</div>
      <div><strong>Dataset:</strong> ${Number(m.total_organik).toLocaleString('id-ID')} Organik + ${Number(m.total_anorganik).toLocaleString('id-ID')} Anorganik (Total ${(Number(m.total_organik) + Number(m.total_anorganik)).toLocaleString('id-ID')})</div>
      <div><strong>Split Data:</strong> ${Number(m.train_samples).toLocaleString('id-ID')} Latih / ${Number(m.val_samples).toLocaleString('id-ID')} Validasi</div>
      <div><strong>Akurasi Validasi:</strong> <span class="badge badge-org">${(Number(m.accuracy) * 100).toFixed(2)}%</span> &nbsp; <strong>F1-Macro:</strong> <span class="badge badge-info">${(Number(m.f1_macro) * 100).toFixed(2)}%</span></div>
    `;

    const pct = (v) => (v !== undefined ? `${(Number(v) * 100).toFixed(2)}%` : '-');
    $('evalMetricsBody').innerHTML = `
      <tr><td><strong>Accuracy</strong></td><td colspan="2">-</td><td><strong>${pct(m.accuracy)}</strong></td></tr>
      <tr><td><strong>Precision</strong></td><td>${pct(m.precision_organik)}</td><td>${pct(m.precision_anorganik)}</td><td>${pct(m.precision_macro)}</td></tr>
      <tr><td><strong>Recall (Sensitivity)</strong></td><td>${pct(m.recall_organik)}</td><td>${pct(m.recall_anorganik)}</td><td>${pct(m.recall_macro)}</td></tr>
      <tr><td><strong>F1-Score</strong></td><td>${pct(m.f1_organik)}</td><td>${pct(m.f1_anorganik)}</td><td>${pct(m.f1_macro)}</td></tr>
      <tr><td><strong>Specificity</strong></td><td>${pct(m.specificity_organik)}</td><td>${pct(m.specificity_anorganik)}</td><td>-</td></tr>
      <tr><td><strong>ROC-AUC</strong></td><td colspan="2">-</td><td><strong>${pct(m.roc_auc)}</strong></td></tr>
      <tr><td><strong>MSE Probabilitas (Brier)</strong></td><td colspan="2">-</td><td>${Number(m.mse_prob).toFixed(4)}</td></tr>
    `;

    const cm = m.confusion_matrix || [[0, 0], [0, 0]];
    $('cmTableBody').innerHTML = `
      <tr><th>Aktual Organik</th><td><strong>${cm[0][0]}</strong></td><td>${cm[0][1]}</td></tr>
      <tr><th>Aktual Anorganik</th><td>${cm[1][0]}</td><td><strong>${cm[1][1]}</strong></td></tr>
    `;

    $('evalMethodNote').innerHTML =
      `<strong>Penjelasan Metode &amp; Metrik:</strong> Aplikasi ini menggunakan <em>Klasifikasi Citra Biner</em> (MobileNetV3-Large), sehingga metrik yang sesuai adalah Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC, MSE Probabilitas, dan Confusion Matrix (bukan PSNR/IoU).`;
  }

  function drawTrendChart(rows) {
    const canvas = $('trendCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = (canvas.width = canvas.clientWidth || 560);
    const h = (canvas.height = 220);
    ctx.clearRect(0, 0, w, h);

    const hasAny = rows.some((r) => r.organik > 0 || r.anorganik > 0);
    if (!hasAny) {
      ctx.fillStyle = '#6c8276';
      ctx.font = '13px Segoe UI';
      ctx.textAlign = 'center';
      ctx.fillText('Belum ada data 7 hari terakhir', w / 2, h / 2);
      return;
    }

    const padL = 36, padR = 16, padT = 20, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxVal = Math.max(5, ...rows.map((r) => Math.max(r.organik, r.anorganik)));

    ctx.strokeStyle = '#e5ece8';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = '#6c8276';
      ctx.font = '11px Segoe UI';
      ctx.textAlign = 'right';
      ctx.fillText(String(Math.round(maxVal * (1 - i / 4))), padL - 6, y + 4);
    }

    const groupW = plotW / rows.length;
    const barW = Math.min(24, Math.max(10, groupW * 0.28));
    rows.forEach((r, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const orgH = (r.organik / maxVal) * plotH;
      const anorgH = (r.anorganik / maxVal) * plotH;
      ctx.fillStyle = '#10b981';
      ctx.fillRect(cx - barW - 2, padT + plotH - orgH, barW, orgH);
      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(cx + 2, padT + plotH - anorgH, barW, anorgH);
      ctx.fillStyle = '#334e3f';
      ctx.font = '11px Segoe UI';
      ctx.textAlign = 'center';
      ctx.fillText(String(r.scan_date).slice(5), cx, h - 10);
    });
  }

  function loadHistory(page = 1) {
    state.historyPage = page;
    const q = $('histSearch').value.trim().toLowerCase();
    const lbl = $('histFilterLabel').value;
    const src = $('histFilterSource').value;
    let items = loadLocalScans();
    if (q) items = items.filter((r) => String(r.image_name).toLowerCase().includes(q) || String(r.bin_action).toLowerCase().includes(q));
    if (lbl) items = items.filter((r) => r.predicted_label === lbl);
    if (src) items = items.filter((r) => r.source_type === src);

    const limit = 15;
    const total = items.length;
    const totalPages = Math.max(1, Math.ceil(total / limit));
    const safePage = Math.min(Math.max(1, page), totalPages);
    state.historyPage = safePage;
    const pageItems = items.slice((safePage - 1) * limit, safePage * limit);

    $('histPageInfo').textContent = `Halaman ${safePage} dari ${totalPages} (Total ${total} data)`;
    $('btnHistPrev').disabled = safePage <= 1;
    $('btnHistNext').disabled = safePage >= totalPages;

    const tbody = $('historyTableBody');
    if (!pageItems.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:#6c8276;">Tidak ada riwayat sesuai filter.</td></tr>';
      return;
    }

    tbody.innerHTML = pageItems
      .map((r) => {
        const isOrg = r.predicted_label === 'organik';
        const badge = isOrg ? 'badge-org' : 'badge-anorg';
        const thumb = r.image_path ? `<img src="${escapeHtml(r.image_path)}" class="thumb" alt="">` : '-';
        const verifText = r.is_verified
          ? `<span class="badge badge-info">Aktual: ${escapeHtml((r.actual_label || '-').toUpperCase())}</span>`
          : `<button class="btn" style="padding:4px 8px;font-size:0.75rem" onclick="window.__verifyScan(${Number(r.id)}, 'organik')">Organik</button>
             <button class="btn" style="padding:4px 8px;font-size:0.75rem" onclick="window.__verifyScan(${Number(r.id)}, 'anorganik')">Anorganik</button>`;
        return `
          <tr>
            <td>${Number(r.id)}</td>
            <td>${thumb}</td>
            <td><strong>${escapeHtml(r.image_name)}</strong><br><small style="color:#6c8276">${escapeHtml(r.source_type)} • ${escapeHtml(r.inference_engine)}</small></td>
            <td><span class="badge ${badge}">${escapeHtml(r.predicted_label).toUpperCase()}</span></td>
            <td>${(Number(r.confidence) * 100).toFixed(1)}%<br><small style="color:#6c8276">${Number(r.inference_ms)} ms</small></td>
            <td><small>${escapeHtml(r.bin_action)}</small></td>
            <td>${verifText}</td>
            <td>
              <small>${escapeHtml(r.created_at)}</small><br>
              <button class="btn btn-danger" style="padding:3px 7px;font-size:0.72rem;margin-top:4px" onclick="window.__deleteScan(${Number(r.id)})">Hapus</button>
            </td>
          </tr>`;
      })
      .join('');
  }

  window.__verifyScan = (id, actual) => {
    const scans = loadLocalScans();
    const target = scans.find((s) => Number(s.id) === Number(id));
    if (target) {
      target.actual_label = actual;
      target.is_verified = 1;
      saveLocalScans(scans);
      showToast('Verifikasi label disimpan di browser.');
      loadHistory(state.historyPage);
    }
  };

  window.__deleteScan = (id) => {
    const scans = loadLocalScans().filter((s) => Number(s.id) !== Number(id));
    saveLocalScans(scans);
    showToast('Data dihapus.');
    loadHistory(state.historyPage);
    refreshStatsAndUi();
  };

  function exportCsvLocally() {
    const scans = loadLocalScans();
    if (!scans.length) {
      showToast('Belum ada data untuk diekspor.');
      return;
    }
    const safeCell = (v) => {
      let s = String(v ?? '').replace(/"/g, '""');
      if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
      return `"${s}"`;
    };
    const header = ['ID', 'Nama File', 'Prediksi', 'Keyakinan (%)', 'Prob Organik', 'Prob Anorganik', 'Sumber', 'Mesin AI', 'Waktu (ms)', 'Aksi Tempat Sampah', 'Label Aktual', 'Tanggal'];
    const lines = [header.map(safeCell).join(',')];
    scans.forEach((r) => {
      lines.push([
        r.id, r.image_name, r.predicted_label, (Number(r.confidence) * 100).toFixed(2),
        r.prob_organik, r.prob_anorganik, r.source_type, r.inference_engine,
        r.inference_ms, r.bin_action, r.actual_label || '-', r.created_at,
      ].map(safeCell).join(','));
    });
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `riwayat_pemilah_sampah_${formatDateTime().replace(/[: ]/g, '_')}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // Static sample dataset explorer
  async function loadDatasetSamples() {
    try {
      const resp = await fetch(SAMPLES_URL);
      const data = await resp.json();
      const cat = $('datasetCategory').value;
      const all = data.samples || [];
      state.datasetSamples = cat === 'all' ? all : all.filter((s) => s.true_label === cat);
      state.datasetCounts = data.counts;

      $('datasetSummaryBadge').textContent =
        `Dataset Latih Model: ${data.counts.organik.toLocaleString('id-ID')} Organik + ${data.counts.anorganik.toLocaleString('id-ID')} Anorganik (Menampilkan ${state.datasetSamples.length} sampel ringan)`;

      const grid = $('datasetGrid');
      grid.innerHTML = state.datasetSamples
        .map((s, idx) => {
          const badge = s.true_label === 'organik' ? 'badge-org' : 'badge-anorg';
          return `
            <div class="sample-card" id="dsCard_${idx}">
              <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.filename)}" loading="lazy">
              <div class="sample-body">
                <div><strong>${escapeHtml(s.filename)}</strong></div>
                <div>Label Asli: <span class="badge ${badge}">${escapeHtml(s.true_label).toUpperCase()}</span></div>
                <div id="dsPred_${idx}" style="min-height:20px;color:#5a7063">Belum diuji</div>
                <button class="btn btn-primary" style="justify-content:center;padding:6px" onclick="window.__testSingleDataset(${idx}, true)">Deteksi &amp; Simpan</button>
              </div>
            </div>`;
        })
        .join('');
    } catch (err) {
      $('datasetSummaryBadge').textContent = 'Sampel dataset belum tersedia.';
    }
  }

  window.__testSingleDataset = async (idx, save = true) => {
    const sample = state.datasetSamples[idx];
    if (!sample || !state.modelReady) return null;
    const card = $(`dsCard_${idx}`);
    const imgEl = card.querySelector('img');
    const predEl = $(`dsPred_${idx}`);
    if (!imgEl.complete || imgEl.naturalWidth === 0) return null;

    const res = await classifyElement(imgEl);
    const match = res.predicted_label === sample.true_label;
    const pct = (res.confidence * 100).toFixed(1);
    predEl.innerHTML = `AI: <strong>${escapeHtml(res.predicted_label).toUpperCase()}</strong> (${pct}%) ${match ? '✅' : '❌'}`;

    if (save) {
      saveScanLocally({
        image_name: sample.filename,
        image_path: sample.url,
        predicted_label: res.predicted_label,
        confidence: res.confidence,
        prob_organik: res.prob_organik,
        prob_anorganik: res.prob_anorganik,
        source_type: 'dataset_test',
        inference_engine: res.inference_engine,
        inference_ms: res.inference_ms,
        actual_label: sample.true_label,
      });
    }
    return match;
  };

  async function runBatchDatasetTest() {
    if (!state.datasetSamples.length || !state.modelReady) return;
    $('btnBatchTest').disabled = true;
    let correct = 0;
    const total = state.datasetSamples.length;
    for (let i = 0; i < total; i++) {
      const ok = await window.__testSingleDataset(i, false);
      if (ok) correct++;
    }
    const acc = ((correct / total) * 100).toFixed(1);
    $('batchResultBanner').textContent = `Hasil Uji Batch (${total} sampel): ${correct}/${total} tepat (${acc}%)`;
    $('btnBatchTest').disabled = false;
    showToast(`Uji batch selesai: akurasi ${acc}%`);
  }

  function bindEvents() {
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        $(btn.dataset.tab).classList.add('active');
        if (btn.dataset.tab === 'tabHistory') loadHistory(1);
        if (btn.dataset.tab === 'tabDataset' && !state.datasetSamples.length) loadDatasetSamples();
      });
    });

    $('btnModeCamera').addEventListener('click', () => {
      state.mode = 'camera';
      $('btnModeCamera').classList.add('active');
      $('btnModeUpload').classList.remove('active');
      $('cameraControls').style.display = 'flex';
      $('uploadControls').style.display = 'none';
      $('uploadPreviewImg').style.display = 'none';
      if (!state.stream) $('viewportPlaceholder').style.display = 'block';
    });

    $('btnModeUpload').addEventListener('click', () => {
      state.mode = 'upload';
      $('btnModeUpload').classList.add('active');
      $('btnModeCamera').classList.remove('active');
      $('cameraControls').style.display = 'none';
      $('uploadControls').style.display = 'block';
      stopCamera();
    });

    $('btnStartCam').addEventListener('click', startCamera);
    $('btnStopCam').addEventListener('click', stopCamera);
    $('btnCaptureNow').addEventListener('click', () => runWebcamDetection(true));
    $('chkAutoScan').addEventListener('change', (e) => {
      if (e.target.checked && state.stream) startAutoScanLoop();
      else stopAutoScanLoop();
    });

    const dz = $('dropZone');
    const fileInput = $('fileInput');
    dz.addEventListener('click', () => fileInput.click());
    $('btnPickGallery').addEventListener('click', () => fileInput.click());
    $('btnQuickGallery').addEventListener('click', () => fileInput.click());
    $('btnDetectUploadNow').addEventListener('click', () => {
      if (state.currentUploadFile) handleFileUpload(state.currentUploadFile);
      else showToast('Pilih foto dari galeri terlebih dahulu.');
    });

    const handleQuickCorrect = (actualLabel) => {
      if (!state.lastSavedScanId) return;
      window.__verifyScan(state.lastSavedScanId, actualLabel);
      showToast(`Dikoreksi & disimpan sebagai ${actualLabel.toUpperCase()}.`);
    };
    $('btnCorrectOrg').addEventListener('click', () => handleQuickCorrect('organik'));
    $('btnCorrectAnorg').addEventListener('click', () => handleQuickCorrect('anorganik'));

    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      dz.classList.remove('dragover');
      if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', (e) => {
      if (e.target.files.length) {
        handleFileUpload(e.target.files[0]);
        e.target.value = '';
      }
    });

    $('datasetCategory').addEventListener('change', loadDatasetSamples);
    $('btnBatchTest').addEventListener('click', runBatchDatasetTest);

    const triggerMorphFromActive = () => {
      const video = $('webcamVideo');
      const img = $('uploadPreviewImg');
      if (state.stream && video.videoWidth > 0) runMorphologyVisualization(video);
      else if (img && img.style.display !== 'none' && img.naturalWidth > 0) runMorphologyVisualization(img);
      else if (state.lastMorphSource) runMorphologyVisualization(state.lastMorphSource);
      else showToast('Aktifkan kamera atau unggah foto terlebih dahulu.');
    };
    $('btnRunMorph').addEventListener('click', triggerMorphFromActive);
    ['morphKernelShape', 'morphKernelSize', 'morphOpenIter', 'morphCloseIter', 'morphInvert'].forEach((id) => {
      $(id).addEventListener('change', () => {
        if (state.lastMorphSource || state.stream || ($('uploadPreviewImg') && $('uploadPreviewImg').naturalWidth > 0)) {
          triggerMorphFromActive();
        }
      });
    });

    $('btnHistFilter').addEventListener('click', () => loadHistory(1));
    $('btnHistPrev').addEventListener('click', () => loadHistory(state.historyPage - 1));
    $('btnHistNext').addEventListener('click', () => loadHistory(state.historyPage + 1));
    $('btnExportCsv').addEventListener('click', exportCsvLocally);
    const clearAllLocalLogs = () => {
      if (!confirm('Yakin ingin menghapus seluruh riwayat lokal browser?')) return;
      saveLocalScans([]);
      state.lastSavedScanId = null;
      $('quickCorrectBar').style.display = 'none';
      loadHistory(1);
      refreshStatsAndUi();
      showToast('Seluruh log deteksi berhasil dikosongkan.');
    };
    $('btnClearHistory').addEventListener('click', clearAllLocalLogs);
    $('btnClearMiniLog').addEventListener('click', clearAllLocalLogs);

    $('settingsForm').addEventListener('submit', (e) => {
      e.preventDefault();
      state.settings = {
        auto_scan_interval_ms: Math.max(500, Math.min(10000, Number($('setInterval').value) || 1500)),
        confidence_threshold: Math.max(0.5, Math.min(0.99, (Number($('setThreshold').value) || 65) / 100)),
        auto_save_webcam: $('setAutoSave').checked ? 1 : 0,
        sound_enabled: $('setSound').checked ? 1 : 0,
        organik_capacity_max: Math.max(10, Number($('setOrgMax').value) || 100),
        anorganik_capacity_max: Math.max(10, Number($('setAnorgMax').value) || 100),
      };
      localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify(state.settings));
      if (state.stream && $('chkAutoScan').checked) startAutoScanLoop();
      refreshStatsAndUi();
      showToast('Pengaturan disimpan di browser!');
    });

    window.addEventListener('pagehide', stopCamera);
  }

  document.addEventListener('DOMContentLoaded', async () => {
    loadLocalSettings();
    bindEvents();
    refreshStatsAndUi();
    await Promise.all([initModel(), loadEvalMetrics()]);
  });
})();
