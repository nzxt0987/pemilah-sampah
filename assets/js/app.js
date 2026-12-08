(() => {
  'use strict';

  const MODEL_URL = 'ml/waste_classifier.onnx';
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const IMG_SIZE = 224;
  const PLANE_SIZE = IMG_SIZE * IMG_SIZE;

  const state = {
    session: null,
    modelReady: false,
    mode: 'camera', // 'camera' | 'upload'
    stream: null,
    autoScanTimer: null,
    isScanningFrame: false,
    lastAutoSaveTime: 0,
    lastAutoSaveLabel: null,
    settings: {
      auto_scan_interval_ms: 1500,
      confidence_threshold: 0.65,
      auto_save_webcam: 1,
      sound_enabled: 1,
      organik_capacity_max: 100,
      anorganik_capacity_max: 100,
    },
    historyPage: 1,
    datasetSamples: [],
    currentUploadFile: null,
    lastSavedScanId: null,
    lastMorphSource: null,
  };

  // Hidden canvas for 224x224 preprocessing and snapshot capture
  const prepCanvas = document.createElement('canvas');
  prepCanvas.width = IMG_SIZE;
  prepCanvas.height = IMG_SIZE;
  const prepCtx = prepCanvas.getContext('2d', { willReadFrequently: true });

  const morphWorkCanvas = document.createElement('canvas');
  morphWorkCanvas.width = 192;
  morphWorkCanvas.height = 144;
  const morphWorkCtx = morphWorkCanvas.getContext('2d', { willReadFrequently: true });

  const snapCanvas = document.createElement('canvas');
  const snapCtx = snapCanvas.getContext('2d');

  // DOM helpers
  const $ = (id) => document.getElementById(id);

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
      osc.frequency.exponentialRampToValueAtTime(
        label === 'organik' ? 880.0 : 659.25,
        ctx.currentTime + 0.14
      );
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.22);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.24);
    } catch (_) {
      // Ignore audio autoplay blocks
    }
  }

  // Initialize ONNX Runtime Web
  async function initModel() {
    const pill = $('aiStatusPill');
    const txt = $('aiStatusText');
    try {
      if (typeof ort === 'undefined') {
        throw new Error('ONNX Runtime Web tidak termuat');
      }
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
      console.warn('ONNX Web fallback ke Python server:', err);
      pill.classList.remove('ok');
      pill.classList.add('err');
      txt.textContent = 'AI Server Fallback (Python ONNX)';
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

  function preprocessElement(el) {
    const w = el.videoWidth || el.naturalWidth || IMG_SIZE;
    const h = el.videoHeight || el.naturalHeight || IMG_SIZE;
    const floatData = new Float32Array(3 * PLANE_SIZE);
    writeCropToBuffer(el, 0, 0, w, h, floatData, 0);
    return new ort.Tensor('float32', floatData, [1, 3, IMG_SIZE, IMG_SIZE]);
  }

  async function classifyElement(el) {
    const t0 = performance.now();
    const tensor = preprocessElement(el);
    const results = await state.session.run({ input: tensor });
    const probs = results.probabilities.data;
    const probOrg = Number(probs[0]);
    const probAnorg = Number(probs[1]);
    const label = probOrg >= probAnorg ? 'organik' : 'anorganik';
    const confidence = Math.max(probOrg, probAnorg);
    const ms = Math.round(performance.now() - t0);
    return {
      predicted_label: label,
      confidence,
      prob_organik: probOrg,
      prob_anorganik: probAnorg,
      inference_ms: ms,
      inference_engine: 'onnx_web',
    };
  }

  async function classifyElementTTA(el) {
    const t0 = performance.now();
    const w = el.videoWidth || el.naturalWidth || IMG_SIZE;
    const h = el.videoHeight || el.naturalHeight || IMG_SIZE;
    const crops = [
      [0, 0, w, h, 0.32],
      [w * 0.175, h * 0.175, w * 0.65, h * 0.65, 0.24],
      [w * 0.15, h * 0.28, w * 0.70, h * 0.66, 0.20],
      [0, h * 0.175, w * 0.65, h * 0.65, 0.12],
      [w * 0.35, h * 0.175, w * 0.65, h * 0.65, 0.12],
    ];
    const floatData = new Float32Array(crops.length * 3 * PLANE_SIZE);
    crops.forEach(([sx, sy, sw, sh], idx) => {
      writeCropToBuffer(el, sx, sy, Math.max(1, sw), Math.max(1, sh), floatData, idx);
    });

    const tensor = new ort.Tensor('float32', floatData, [crops.length, 3, IMG_SIZE, IMG_SIZE]);
    const results = await state.session.run({ input: tensor });
    const data = results.probabilities.data;

    let probOrg = 0;
    let probAnorg = 0;
    crops.forEach((c, idx) => {
      const weight = c[4];
      probOrg += Number(data[idx * 2]) * weight;
      probAnorg += Number(data[idx * 2 + 1]) * weight;
    });

    const label = probOrg >= probAnorg ? 'organik' : 'anorganik';
    const confidence = Math.max(probOrg, probAnorg);
    const ms = Math.round(performance.now() - t0);
    return {
      predicted_label: label,
      confidence,
      prob_organik: probOrg,
      prob_anorganik: probAnorg,
      inference_ms: ms,
      inference_engine: 'onnx_web_tta5',
    };
  }

  function captureDataUrl(sourceEl, maxW = 480) {
    const w = sourceEl.videoWidth || sourceEl.naturalWidth || 320;
    const h = sourceEl.videoHeight || sourceEl.naturalHeight || 240;
    const scale = Math.min(1, maxW / Math.max(w, 1));
    snapCanvas.width = Math.round(w * scale);
    snapCanvas.height = Math.round(h * scale);
    snapCtx.drawImage(sourceEl, 0, 0, snapCanvas.width, snapCanvas.height);
    return snapCanvas.toDataURL('image/jpeg', 0.82);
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

    // Animate smart bins
    $('binOrganik').classList.toggle('active-org', isOrg);
    $('binAnorganik').classList.toggle('active-anorg', !isOrg);
    $('binOrgStatus').textContent = isOrg ? 'TERBUKA OTOMATIS — Masukkan Sampah' : 'Siaga';
    $('binAnorgStatus').textContent = !isOrg ? 'TERBUKA OTOMATIS — Masukkan Sampah' : 'Siaga';

    // Live badge on viewport
    const liveBadge = $('liveBadge');
    liveBadge.classList.remove('org', 'anorg');
    liveBadge.classList.add('show', isOrg ? 'org' : 'anorg');
    $('liveBadgeText').textContent = `${isOrg ? 'ORGANIK' : 'ANORGANIK'} (${pct}%)`;
  }

  // --- Operasi Morfologi Citra Biner (Erosion, Dilation, Opening, Closing, Boundary) ---
  function buildStructuringElement(shape, size) {
    const r = Math.floor(size / 2);
    const offsets = [];
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (shape === 'rect') {
          offsets.push([dx, dy]);
        } else if (shape === 'cross') {
          if (dx === 0 || dy === 0) offsets.push([dx, dy]);
        } else {
          // MORPH_ELLIPSE
          if ((dx * dx) / ((r + 0.5) * (r + 0.5)) + (dy * dy) / ((r + 0.5) * (r + 0.5)) <= 1.0) {
            offsets.push([dx, dy]);
          }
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
      const varBetween = wB * wF * (mB - mF) * (mB - mF);
      if (varBetween > maxVar) {
        maxVar = varBetween;
        thresh = t;
      }
    }
    const mask = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      const fg = invert ? gray[i] < thresh : gray[i] >= thresh;
      mask[i] = fg ? 1 : 0;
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

  function countWhitePixels(mask) {
    let c = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) c++;
    return c;
  }

  function drawBinaryMaskToCanvas(canvasId, statId, mask, w, h, labelPrefix) {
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
    const pct = ((whiteCount / mask.length) * 100).toFixed(1);
    $(statId).textContent = `${labelPrefix}: ${whiteCount.toLocaleString('id-ID')} px (${pct}%)`;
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

    // Opening = Erosi lalu Dilasi (membuang noise kecil di luar objek)
    let opened = applyMorphOp(rawMask, w, h, kernel, erodeMask, openIter);
    opened = applyMorphOp(opened, w, h, kernel, dilateMask, openIter);

    // Closing setelah Opening = Dilasi lalu Erosi (menutup lubang di dalam objek)
    let closed = applyMorphOp(opened, w, h, kernel, dilateMask, closeIter);
    closed = applyMorphOp(closed, w, h, kernel, erodeMask, closeIter);

    // Ekstraksi Batas = Mask Bersih - Erosi(Mask Bersih)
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
      `<strong>Ambang Otsu:</strong> ${thresh} | <strong>Kernel:</strong> ${shape.toUpperCase()} ${size}×${size} (${kernel.length} piksel aktif) | ` +
      `<strong>Ringkasan Mask:</strong> Awal ${nRaw.toLocaleString('id-ID')} px → Setelah Opening (${openIter}x) ${nOpen.toLocaleString('id-ID')} px (noise berkurang ${(nRaw - nOpen).toLocaleString('id-ID')} px) → ` +
      `Setelah Closing (${closeIter}x) ${nClose.toLocaleString('id-ID')} px → Ekstraksi Batas ${nBound.toLocaleString('id-ID')} px. ` +
      `<em>Klasifikasi akhir tetap menggunakan tensor RGB 224×224 pada MobileNetV3-Large agar fitur warna &amp; tekstur material tidak hilang.</em>`;
  }

  async function saveScanToDb(payload) {
    try {
      const resp = await fetch('api/save_scan.php', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (data.ok) {
        if (data.id) {
          state.lastSavedScanId = data.id;
          $('quickCorrectBar').style.display = 'flex';
        }
        loadStats();
      }
      return data;
    } catch (err) {
      console.error('Gagal menyimpan ke MySQL:', err);
      return { ok: false };
    }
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

      if ($('chkAutoScan').checked) {
        startAutoScanLoop();
      }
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
    if (state.mode === 'camera') {
      $('viewportPlaceholder').style.display = 'block';
    }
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

  function captureBlob(sourceEl, maxW = 640) {
    return new Promise((resolve, reject) => {
      const w = sourceEl.videoWidth || sourceEl.naturalWidth || 640;
      const h = sourceEl.videoHeight || sourceEl.naturalHeight || 480;
      const scale = Math.min(1, maxW / Math.max(w, 1));
      snapCanvas.width = Math.round(w * scale);
      snapCanvas.height = Math.round(h * scale);
      snapCtx.drawImage(sourceEl, 0, 0, snapCanvas.width, snapCanvas.height);
      snapCanvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error('Gagal mengambil frame kamera'))),
        'image/jpeg',
        0.88
      );
    });
  }

  async function predictViaServer(fileOrBlob, filename, sourceType, save = true) {
    const fd = new FormData();
    fd.append('image', fileOrBlob, filename);
    fd.append('source_type', sourceType);
    fd.append('save', save ? '1' : '0');
    const resp = await fetch('api/predict.php', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!data.ok) {
      throw new Error(data.error || 'Inferensi server gagal');
    }
    return data;
  }

  async function runWebcamDetection(forceSave = false) {
    if (!state.stream) {
      if (forceSave) showToast('Aktifkan kamera terlebih dahulu sebelum Capture & Simpan.');
      return;
    }
    const video = $('webcamVideo');
    if (video.readyState < 2 || video.videoWidth === 0) {
      if (forceSave) showToast('Kamera sedang bersiap, coba klik lagi sebentar...');
      return;
    }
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
      let res;

      if (state.modelReady) {
        res = forceSave ? await classifyElementTTA(video) : await classifyElement(video);
        renderPrediction(res, forceSave ? 'Capture Manual (TTA-5)' : 'Auto-Scan Kamera');
        if (forceSave) runMorphologyVisualization(video);

        const threshold = Number(state.settings.confidence_threshold) || 0.65;
        const now = Date.now();
        const cooldownPassed = now - state.lastAutoSaveTime > 5000;
        const labelChanged = state.lastAutoSaveLabel !== res.predicted_label;

        if (
          forceSave ||
          (Number(state.settings.auto_save_webcam) &&
            res.confidence >= threshold &&
            (labelChanged || cooldownPassed))
        ) {
          state.lastAutoSaveTime = now;
          state.lastAutoSaveLabel = res.predicted_label;
          playTone(res.predicted_label);
          const snap = captureDataUrl(video);
          const saved = await saveScanToDb({
            image_name: fileName,
            image_base64: snap,
            predicted_label: res.predicted_label,
            confidence: res.confidence,
            prob_organik: res.prob_organik,
            prob_anorganik: res.prob_anorganik,
            source_type: forceSave ? 'webcam_manual' : 'webcam_auto',
            inference_engine: res.inference_engine,
            inference_ms: res.inference_ms,
          });
          if (forceSave) {
            if (saved.ok) showToast(`Capture berhasil: ${res.predicted_label.toUpperCase()} tersimpan ke MySQL!`);
            else showToast('Gagal menyimpan ke MySQL: ' + (saved.error || 'cek koneksi DB'));
          }
        }
      } else {
        // Fallback ke Python ONNX di server (untuk Auto-Scan maupun Capture & Simpan)
        const now = Date.now();
        const shouldAutoSave = Number(state.settings.auto_save_webcam) && now - state.lastAutoSaveTime > 5000;
        const doSave = forceSave || shouldAutoSave;
        const blob = await captureBlob(video);
        res = await predictViaServer(
          blob,
          fileName,
          forceSave ? 'webcam_manual' : 'webcam_auto',
          doSave
        );
        renderPrediction(res, forceSave ? 'Capture Manual' : 'Auto-Scan Kamera');
        if (doSave) {
          state.lastAutoSaveTime = now;
          state.lastAutoSaveLabel = res.predicted_label;
          playTone(res.predicted_label);
          loadStats();
        }
        if (forceSave) {
          showToast(`Capture berhasil: ${res.predicted_label.toUpperCase()} tersimpan ke MySQL!`);
        }
      }
    } catch (err) {
      console.error('Webcam scan error:', err);
      if (forceSave) showToast('Gagal capture & simpan: ' + err.message);
    } finally {
      if (forceSave) {
        btnCap.disabled = !state.stream;
        btnCap.textContent = '📸 Capture & Simpan';
      } else {
        state.isScanningFrame = false;
      }
    }
  }

  // File Upload / Galeri Auto-Detection
  async function handleFileUpload(file) {
    if (!file || !file.type.startsWith('image/')) {
      showToast('Pilih file foto yang valid (JPG, PNG, WEBP).');
      return;
    }

    state.currentUploadFile = file;
    $('btnDetectUploadNow').disabled = false;

    // Pastikan tampilan beralih ke mode Foto / Galeri agar preview terlihat jelas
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
        if (state.modelReady) {
          const res = await classifyElementTTA(imgEl);
          renderPrediction(res, file.name);
          playTone(res.predicted_label);

          const fd = new FormData();
          fd.append('image', file);
          fd.append('image_name', file.name);
          fd.append('predicted_label', res.predicted_label);
          fd.append('confidence', String(res.confidence));
          fd.append('prob_organik', String(res.prob_organik));
          fd.append('prob_anorganik', String(res.prob_anorganik));
          fd.append('source_type', 'upload');
          fd.append('inference_engine', res.inference_engine);
          fd.append('inference_ms', String(res.inference_ms));
          const resp = await fetch('api/save_scan.php', { method: 'POST', body: fd });
          const saved = await resp.json();
          if (saved.ok && saved.id) {
            state.lastSavedScanId = saved.id;
            $('quickCorrectBar').style.display = 'flex';
          }
          loadStats();
          if (saved.ok) {
            showToast(`Foto galeri terdeteksi: ${res.predicted_label.toUpperCase()} & tersimpan ke MySQL`);
          } else {
            showToast(`Terdeteksi ${res.predicted_label.toUpperCase()}, gagal simpan DB.`);
          }
        } else {
          const data = await predictViaServer(file, file.name, 'upload', true);
          if (data.id) {
            state.lastSavedScanId = data.id;
            $('quickCorrectBar').style.display = 'flex';
          }
          renderPrediction(data, file.name);
          playTone(data.predicted_label);
          loadStats();
          showToast(`Foto galeri terdeteksi: ${data.predicted_label.toUpperCase()} & tersimpan ke MySQL`);
        }
      } catch (err) {
        showToast('Gagal deteksi foto: ' + err.message);
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    imgEl.src = url;
  }

  // Stats & Charts from MySQL
  async function loadStats() {
    try {
      const resp = await fetch('api/stats.php');
      const data = await resp.json();
      if (!data.ok) {
        $('dbStatusPill').classList.add('err');
        $('dbStatusText').textContent = 'MySQL Error';
        return;
      }

      $('dbStatusPill').classList.add('ok');
      $('dbStatusPill').classList.remove('err');
      $('dbStatusText').textContent = 'MySQL Terhubung';

      const s = data.summary;
      $('kpiTotal').textContent = s.total_scans.toLocaleString('id-ID');
      $('kpiTodaySub').textContent = `Hari ini: ${s.today_total} scan`;
      $('kpiOrganik').textContent = s.total_organik.toLocaleString('id-ID');
      $('kpiAnorganik').textContent = s.total_anorganik.toLocaleString('id-ID');
      $('kpiConf').textContent = `${s.avg_confidence_pct || 0}%`;
      $('kpiLatencySub').textContent = `Rata-rata inferensi: ${s.avg_inference_ms || 0} ms`;

      const orgPct = s.total_scans ? Math.round((s.total_organik / s.total_scans) * 100) : 0;
      const anorgPct = s.total_scans ? Math.round((s.total_anorganik / s.total_scans) * 100) : 0;
      $('kpiOrgPct').textContent = `${orgPct}% dari total`;
      $('kpiAnorgPct').textContent = `${anorgPct}% dari total`;

      if (data.settings) {
        state.settings = data.settings;
        $('setInterval').value = data.settings.auto_scan_interval_ms;
        $('setThreshold').value = Math.round(Number(data.settings.confidence_threshold) * 100);
        $('setAutoSave').checked = Boolean(Number(data.settings.auto_save_webcam));
        $('setSound').checked = Boolean(Number(data.settings.sound_enabled));
        $('setOrgMax').value = data.settings.organik_capacity_max;
        $('setAnorgMax').value = data.settings.anorganik_capacity_max;

        const orgCapPct = Math.min(100, Math.round((s.today_organik / Math.max(1, data.settings.organik_capacity_max)) * 100));
        const anorgCapPct = Math.min(100, Math.round((s.today_anorganik / Math.max(1, data.settings.anorganik_capacity_max)) * 100));
        $('binOrgCap').textContent = `${s.today_organik}/${data.settings.organik_capacity_max} (${orgCapPct}%)`;
        $('binAnorgCap').textContent = `${s.today_anorganik}/${data.settings.anorganik_capacity_max} (${anorgCapPct}%)`;
      }

      if (data.model_info || data.eval_metrics) {
        renderModelInfo(data.model_info, data.eval_metrics);
      }

      drawTrendChart(data.daily_trend || []);
      renderRecentMini(data.recent_scans || []);
    } catch (err) {
      $('dbStatusPill').classList.add('err');
      $('dbStatusText').textContent = 'MySQL Terputus';
    }
  }

  function renderModelInfo(m, em) {
    const src = em || m;
    if (!src) return;
    const pct = (v) => (v !== undefined && v !== null ? (Number(v) * 100).toFixed(2) + '%' : '-');

    $('modelInfoMeta').innerHTML = `
      <div><strong>Model:</strong> ${src.model_name} (${src.backbone})</div>
      <div><strong>Dataset Terlatih:</strong> ${Number(src.total_organik).toLocaleString('id-ID')} Organik + ${Number(src.total_anorganik).toLocaleString('id-ID')} Anorganik</div>
      <div><strong>Split Evaluasi:</strong> ${Number(src.train_samples).toLocaleString('id-ID')} latih (80%) / ${Number(src.val_samples).toLocaleString('id-ID')} validasi (20%)</div>
    `;

    const evalBody = $('evalMetricsBody');
    if (evalBody) {
      evalBody.innerHTML = `
        <tr><th>Accuracy</th><td>-</td><td>-</td><td><strong>${pct(src.accuracy)}</strong></td></tr>
        <tr><th>Precision</th><td>${pct(src.precision_organik)}</td><td>${pct(src.precision_anorganik)}</td><td><strong>${pct(em?.precision_macro)}</strong></td></tr>
        <tr><th>Recall (Sensitivity)</th><td>${pct(src.recall_organik)}</td><td>${pct(src.recall_anorganik)}</td><td><strong>${pct(em?.recall_macro)}</strong></td></tr>
        <tr><th>F1-Score</th><td>${pct(em?.f1_organik)}</td><td>${pct(em?.f1_anorganik)}</td><td><strong>${pct(src.f1_macro)}</strong></td></tr>
        <tr><th>Specificity</th><td>${pct(em?.specificity_organik)}</td><td>${pct(em?.specificity_anorganik)}</td><td>-</td></tr>
        <tr><th>ROC-AUC</th><td>-</td><td>-</td><td><strong>${em?.roc_auc !== undefined ? Number(em.roc_auc).toFixed(4) : '-'}</strong></td></tr>
        <tr><th>MSE Probabilitas (Brier)</th><td>-</td><td>-</td><td><strong>${em?.mse_prob !== undefined ? Number(em.mse_prob).toFixed(4) : '-'}</strong></td></tr>
      `;
    }

    const noteEl = $('evalMethodNote');
    if (noteEl) {
      noteEl.innerHTML = `
        <strong>Kesesuaian Metrik dengan Metode Penelitian (Klasifikasi Citra):</strong><br>
        • <strong>Sesuai &amp; Digunakan:</strong> Accuracy, Precision, Recall, F1-Score, Specificity, Confusion Matrix, ROC-AUC, dan MSE Probabilitas (Brier Score) untuk mengukur ketepatan klasifikasi biner Organik vs Anorganik.<br>
        • <strong>Tidak Digunakan:</strong> <em>PSNR</em> (hanya untuk kualitas rekonstruksi/kompresi piksel citra) dan <em>IoU</em> (khusus deteksi objek berbasis bounding box / segmentasi piksel).
      `;
    }

    try {
      const cm = em?.confusion_matrix || JSON.parse(m?.confusion_matrix_json || '[]');
      if (cm.length === 2) {
        $('cmTableBody').innerHTML = `
          <tr><th>Aktual Organik</th><td><strong>${cm[0][0]}</strong></td><td>${cm[0][1]}</td></tr>
          <tr><th>Aktual Anorganik</th><td>${cm[1][0]}</td><td><strong>${cm[1][1]}</strong></td></tr>
        `;
      }
    } catch (_) {}
  }

  function renderRecentMini(items) {
    const body = $('recentMiniBody');
    if (!items.length) {
      body.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#6c8276;">Belum ada data deteksi. Mulai kamera atau upload gambar sampah!</td></tr>';
      return;
    }
    body.innerHTML = items
      .slice(0, 6)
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

  function drawTrendChart(rows) {
    const canvas = $('trendCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = (canvas.width = canvas.clientWidth || 560);
    const h = (canvas.height = 220);
    ctx.clearRect(0, 0, w, h);

    if (!rows.length) {
      ctx.fillStyle = '#6c8276';
      ctx.font = '13px Segoe UI';
      ctx.textAlign = 'center';
      ctx.fillText('Belum ada data 7 hari terakhir', w / 2, h / 2);
      return;
    }

    const padL = 36, padR = 16, padT = 20, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxVal = Math.max(
      5,
      ...rows.map((r) => Math.max(Number(r.organik), Number(r.anorganik)))
    );

    ctx.strokeStyle = '#e5ece8';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      const val = Math.round(maxVal * (1 - i / 4));
      ctx.fillStyle = '#6c8276';
      ctx.font = '11px Segoe UI';
      ctx.textAlign = 'right';
      ctx.fillText(String(val), padL - 6, y + 4);
    }

    const groupW = plotW / rows.length;
    const barW = Math.min(24, Math.max(10, groupW * 0.28));

    rows.forEach((r, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const orgH = (Number(r.organik) / maxVal) * plotH;
      const anorgH = (Number(r.anorganik) / maxVal) * plotH;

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

  // History tab
  async function loadHistory(page = 1) {
    state.historyPage = page;
    const q = encodeURIComponent($('histSearch').value.trim());
    const lbl = encodeURIComponent($('histFilterLabel').value);
    const src = encodeURIComponent($('histFilterSource').value);
    const resp = await fetch(`api/history.php?page=${page}&limit=15&q=${q}&label=${lbl}&source=${src}`);
    const data = await resp.json();
    if (!data.ok) return;

    $('histPageInfo').textContent = `Halaman ${data.page} dari ${data.total_pages} (Total ${data.total} data)`;
    $('btnHistPrev').disabled = data.page <= 1;
    $('btnHistNext').disabled = data.page >= data.total_pages;

    const tbody = $('historyTableBody');
    if (!data.items.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:#6c8276;">Tidak ada riwayat sesuai filter.</td></tr>';
      return;
    }

    tbody.innerHTML = data.items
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

  window.__verifyScan = async (id, actual) => {
    const resp = await fetch('api/history.php', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'verify', id, actual_label: actual }),
    });
    const d = await resp.json();
    if (d.ok) {
      showToast('Verifikasi label disimpan ke MySQL.');
      loadHistory(state.historyPage);
    }
  };

  window.__deleteScan = async (id) => {
    const resp = await fetch('api/history.php', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'delete', id }),
    });
    const d = await resp.json();
    if (d.ok) {
      showToast('Data dihapus.');
      loadHistory(state.historyPage);
      loadStats();
    }
  };

  // Dataset Explorer & Batch Tester
  async function loadDatasetSamples() {
    const cat = $('datasetCategory').value;
    const resp = await fetch(`api/dataset.php?mode=random&category=${encodeURIComponent(cat)}&limit=12`);
    const data = await resp.json();
    if (!data.ok) return;

    state.datasetSamples = data.samples || [];
    $('datasetSummaryBadge').textContent =
      `Dataset Folder: ${data.counts.organik.toLocaleString('id-ID')} Organik + ${data.counts.anorganik.toLocaleString('id-ID')} Anorganik (${data.counts.total.toLocaleString('id-ID')} total)`;

    const grid = $('datasetGrid');
    grid.innerHTML = state.datasetSamples
      .map((s, idx) => {
        const badge = s.true_label === 'organik' ? 'badge-org' : 'badge-anorg';
        return `
          <div class="sample-card" id="dsCard_${idx}">
            <img src="${s.url}" alt="${escapeHtml(s.filename)}" crossorigin="anonymous" loading="lazy">
            <div class="sample-body">
              <div><strong>${escapeHtml(s.filename)}</strong></div>
              <div>Label Folder: <span class="badge ${badge}">${s.true_label.toUpperCase()}</span></div>
              <div id="dsPred_${idx}" style="min-height:20px;color:#5a7063">Belum diuji</div>
              <button class="btn btn-primary" style="justify-content:center;padding:6px" onclick="window.__testSingleDataset(${idx}, true)">Deteksi & Simpan</button>
            </div>
          </div>`;
      })
      .join('');
  }

  window.__testSingleDataset = async (idx, save = true) => {
    const sample = state.datasetSamples[idx];
    if (!sample) return null;
    const card = $(`dsCard_${idx}`);
    const imgEl = card.querySelector('img');
    const predEl = $(`dsPred_${idx}`);

    let res;
    if (state.modelReady && imgEl.complete && imgEl.naturalWidth > 0) {
      res = await classifyElement(imgEl);
    } else {
      const fd = new FormData();
      fd.append('dataset_rel_path', sample.rel_path);
      fd.append('source_type', 'dataset_test');
      fd.append('save', save ? '1' : '0');
      const r = await fetch('api/predict.php', { method: 'POST', body: fd });
      res = await r.json();
    }

    const match = res.predicted_label === sample.true_label;
    const pct = (res.confidence * 100).toFixed(1);
    predEl.innerHTML = `AI: <strong>${res.predicted_label.toUpperCase()}</strong> (${pct}%) ${match ? '✅' : '❌'}`;

    if (save && res.inference_engine === 'onnx_web') {
      await saveScanToDb({
        image_name: sample.filename,
        dataset_rel_path: sample.rel_path,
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
    if (!state.datasetSamples.length) return;
    $('btnBatchTest').disabled = true;
    let correct = 0;
    let total = state.datasetSamples.length;
    for (let i = 0; i < total; i++) {
      const ok = await window.__testSingleDataset(i, false);
      if (ok) correct++;
    }
    const acc = ((correct / total) * 100).toFixed(1);
    $('batchResultBanner').textContent = `Hasil Uji Batch (${total} gambar acak): ${correct}/${total} tepat (${acc}%)`;
    $('btnBatchTest').disabled = false;
    showToast(`Uji batch selesai: akurasi ${acc}%`);
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[m]));
  }

  // Bind Events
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
      if (state.currentUploadFile) {
        handleFileUpload(state.currentUploadFile);
      } else {
        showToast('Pilih foto dari galeri terlebih dahulu.');
      }
    });
    const handleQuickCorrect = async (actualLabel) => {
      if (!state.lastSavedScanId) return;
      const resp = await fetch('api/history.php', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'verify', id: state.lastSavedScanId, actual_label: actualLabel }),
      });
      const d = await resp.json();
      if (d.ok) {
        showToast(`Dikoreksi & disimpan sebagai ${actualLabel.toUpperCase()} di MySQL.`);
        loadStats();
      }
    };
    $('btnCorrectOrg').addEventListener('click', () => handleQuickCorrect('organik'));
    $('btnCorrectAnorg').addEventListener('click', () => handleQuickCorrect('anorganik'));
    dz.addEventListener('dragover', (e) => {
      e.preventDefault();
      dz.classList.add('dragover');
    });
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

    $('btnRefreshDataset').addEventListener('click', loadDatasetSamples);
    $('datasetCategory').addEventListener('change', loadDatasetSamples);
    $('btnBatchTest').addEventListener('click', runBatchDatasetTest);

    const triggerMorphFromActive = () => {
      const video = $('webcamVideo');
      const img = $('uploadPreviewImg');
      if (state.stream && video.videoWidth > 0) {
        runMorphologyVisualization(video);
      } else if (img && img.style.display !== 'none' && img.naturalWidth > 0) {
        runMorphologyVisualization(img);
      } else if (state.lastMorphSource) {
        runMorphologyVisualization(state.lastMorphSource);
      } else {
        showToast('Aktifkan kamera atau unggah foto terlebih dahulu untuk analisis morfologi.');
      }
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
    const clearAllDbLogs = async () => {
      if (!confirm('Yakin ingin menghapus seluruh riwayat scan di MySQL?')) return;
      await fetch('api/history.php', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'clear_all' }),
      });
      state.lastSavedScanId = null;
      $('quickCorrectBar').style.display = 'none';
      loadHistory(1);
      loadStats();
      showToast('Seluruh log deteksi berhasil dikosongkan.');
    };
    $('btnClearHistory').addEventListener('click', clearAllDbLogs);
    $('btnClearMiniLog').addEventListener('click', clearAllDbLogs);

    $('settingsForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const payload = {
        auto_scan_interval_ms: Number($('setInterval').value),
        confidence_threshold: Number($('setThreshold').value) / 100,
        auto_save_webcam: $('setAutoSave').checked ? 1 : 0,
        sound_enabled: $('setSound').checked ? 1 : 0,
        organik_capacity_max: Number($('setOrgMax').value),
        anorganik_capacity_max: Number($('setAnorgMax').value),
      };
      const resp = await fetch('api/settings.php', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const d = await resp.json();
      if (d.ok) {
        state.settings = d.settings;
        if (state.stream && $('chkAutoScan').checked) startAutoScanLoop();
        loadStats();
        showToast('Pengaturan disimpan ke MySQL!');
      }
    });
  }

  document.addEventListener('DOMContentLoaded', async () => {
    bindEvents();
    window.addEventListener('pagehide', stopCamera);
    await Promise.all([initModel(), loadStats()]);
  });
})();
