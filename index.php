<?php
declare(strict_types=1);
require_once __DIR__ . '/config/db.php';

$dbOk = false;
$dbError = '';
try {
    getDbConnection();
    $dbOk = true;
} catch (Throwable $e) {
    $dbError = $e->getMessage();
}
?>
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EcoSort AI — Pemilah Sampah Organik & Anorganik Otomatis</title>
  <link rel="stylesheet" href="assets/css/style.css">
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-icon">♻️</div>
      <div>
        <h1>EcoSort AI — Pemilah Sampah Otomatis</h1>
        <p>Deteksi Otomatis Sampah Organik &amp; Anorganik • XAMPP MySQL + MobileNetV3-Large ONNX</p>
      </div>
    </div>
    <div class="status-pills">
      <div class="pill <?= $dbOk ? 'ok' : 'err' ?>" id="dbStatusPill">
        <span class="dot"></span>
        <span id="dbStatusText"><?= $dbOk ? 'MySQL Terhubung (db_pemilah_sampah)' : 'MySQL Belum Aktif' ?></span>
      </div>
      <div class="pill" id="aiStatusPill">
        <span class="dot"></span>
        <span id="aiStatusText">Memuat Model AI...</span>
      </div>
    </div>
  </header>

  <?php if (!$dbOk): ?>
  <div style="background:#fef2f2;border-bottom:1px solid #fecaca;color:#991b1b;padding:12px 24px;font-size:0.88rem;">
    <strong>Perhatian Koneksi MySQL:</strong> Pastikan layanan <strong>MySQL</strong> di XAMPP Control Panel sudah dijalankan (Start). Detail: <?= htmlspecialchars($dbError) ?>
  </div>
  <?php endif; ?>

  <nav class="nav-tabs">
    <button class="tab-btn active" data-tab="tabDetect">📷 Deteksi Otomatis</button>
    <button class="tab-btn" data-tab="tabDataset">🗂️ Uji Dataset Sampah</button>
    <button class="tab-btn" data-tab="tabHistory">📊 Riwayat &amp; Statistik MySQL</button>
    <button class="tab-btn" data-tab="tabSettings">⚙️ Pengaturan Sistem</button>
  </nav>

  <main class="container">
    <!-- KPI Ringkasan -->
    <section class="kpi-grid">
      <div class="kpi-card">
        <span class="kpi-label">Total Sampah Terdeteksi</span>
        <span class="kpi-val" id="kpiTotal">0</span>
        <span class="kpi-sub" id="kpiTodaySub">Hari ini: 0 scan</span>
      </div>
      <div class="kpi-card org">
        <span class="kpi-label">Sampah Organik</span>
        <span class="kpi-val" id="kpiOrganik">0</span>
        <span class="kpi-sub" id="kpiOrgPct">0% dari total</span>
      </div>
      <div class="kpi-card anorg">
        <span class="kpi-label">Sampah Anorganik</span>
        <span class="kpi-val" id="kpiAnorganik">0</span>
        <span class="kpi-sub" id="kpiAnorgPct">0% dari total</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Rata-rata Keyakinan AI</span>
        <span class="kpi-val" id="kpiConf">0%</span>
        <span class="kpi-sub" id="kpiLatencySub">Rata-rata inferensi: 0 ms</span>
      </div>
    </section>

    <!-- TAB 1: DETEKSI OTOMATIS -->
    <section class="tab-panel active" id="tabDetect">
      <div class="detect-grid">
        <!-- Panel Kiri: Kamera / Upload -->
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Pemindai Sampah Otomatis</h2>
            <div class="mode-switch">
              <button class="mode-btn active" id="btnModeCamera">🎥 Kamera Live</button>
              <button class="mode-btn" id="btnModeUpload">🖼️ Foto / Galeri</button>
            </div>
          </div>

          <div class="viewport-wrap" id="viewportWrap">
            <video id="webcamVideo" autoplay playsinline muted style="display:none;"></video>
            <img id="uploadPreviewImg" alt="Preview Sampah" style="display:none;">
            <div class="viewport-placeholder" id="viewportPlaceholder">
              <div style="font-size:2.4rem;margin-bottom:8px;">📸</div>
              <p><strong>Aktifkan Kamera</strong> untuk deteksi otomatis real-time, atau klik <strong>Pilih Foto dari Galeri</strong>.</p>
            </div>
            <div class="scan-beam"></div>
            <div class="live-badge" id="liveBadge">
              <span id="liveBadgeText">ORGANIK (98%)</span>
            </div>
          </div>

          <!-- Kontrol Kamera -->
          <div class="controls-bar" id="cameraControls">
            <button class="btn btn-primary" id="btnStartCam">▶ Mulai Kamera</button>
            <button class="btn btn-danger" id="btnStopCam" disabled>⏹ Hentikan</button>
            <button class="btn btn-amber" id="btnCaptureNow" disabled>📸 Capture &amp; Simpan</button>
            <button class="btn" id="btnQuickGallery">📁 Pilih dari Galeri</button>
            <select id="cameraSelect" title="Pilih Kamera"></select>
            <label class="toggle-label">
              <input type="checkbox" id="chkAutoScan" checked>
              Auto-Scan Otomatis
            </label>
          </div>

          <!-- Kontrol Upload / Galeri -->
          <div id="uploadControls" style="display:none;">
            <div class="controls-bar">
              <button class="btn btn-primary" id="btnPickGallery">📁 Pilih Foto dari Galeri</button>
              <button class="btn btn-amber" id="btnDetectUploadNow" disabled>🔍 Deteksi Ulang &amp; Simpan</button>
            </div>
            <div class="dropzone" id="dropZone">
              <div style="font-size:1.8rem;margin-bottom:6px;">🖼️</div>
              <p><strong>Pilih foto dari galeri atau tarik &amp; lepas gambar sampah di sini</strong></p>
              <small style="color:#5a7063;">Mendukung JPG, PNG, WEBP — langsung terdeteksi otomatis &amp; tersimpan ke MySQL</small>
              <input type="file" id="fileInput" accept="image/*" hidden>
            </div>
          </div>
        </div>

        <!-- Panel Kanan: Hasil AI & Simulasi Tempat Sampah -->
        <div style="display:flex;flex-direction:column;gap:16px;">
          <div class="card">
            <div class="card-header">
              <h2 class="card-title">Hasil Klasifikasi AI</h2>
              <span class="badge badge-info" id="resultMeta">Menunggu input...</span>
            </div>

            <div class="result-banner" id="resultBanner">
              <div class="result-header">
                <div class="result-tag" id="resultTitle">SIAP MEMINDAI</div>
                <span class="badge badge-info" id="resultConfBadge">0%</span>
              </div>
              <p id="resultSubtitle" style="font-size:0.84rem;color:#4a6054;margin-top:6px;">
                Arahkan sampah ke kamera atau unggah foto untuk memilah otomatis antara Organik dan Anorganik.
              </p>

              <div class="prob-bars">
                <div class="prob-row">
                  <span>Organik</span>
                  <div class="bar-track"><div class="bar-fill org" id="barOrganik" style="width:0%"></div></div>
                  <span id="pctOrganik">0%</span>
                </div>
                <div class="prob-row">
                  <span>Anorganik</span>
                  <div class="bar-track"><div class="bar-fill anorg" id="barAnorganik" style="width:0%"></div></div>
                  <span id="pctAnorganik">0%</span>
                </div>
              </div>

              <div id="quickCorrectBar" style="display:none;margin-top:10px;padding-top:10px;border-top:1px dashed #cbd5e1;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:0.8rem;">
                <span style="color:#4a6054;">Koreksi label jika salah:</span>
                <div style="display:flex;gap:6px;">
                  <button class="btn" id="btnCorrectOrg" style="padding:4px 10px;font-size:0.76rem;">🌿 Ini Organik</button>
                  <button class="btn" id="btnCorrectAnorg" style="padding:4px 10px;font-size:0.76rem;">🧴 Ini Anorganik</button>
                </div>
              </div>
            </div>

            <div style="font-size:0.86rem;font-weight:700;margin-bottom:4px;">Status Pintu Tempat Sampah Otomatis</div>
            <div class="bins-grid">
              <div class="smart-bin" id="binOrganik">
                <div class="bin-icon">🌿🗑️</div>
                <div class="bin-title">Tong Hijau: Organik</div>
                <div class="bin-status" id="binOrgStatus">Siaga</div>
                <div class="bin-status">Kapasitas hari ini: <strong id="binOrgCap">0/100</strong></div>
              </div>
              <div class="smart-bin" id="binAnorganik">
                <div class="bin-icon">🧴🗑️</div>
                <div class="bin-title">Tong Kuning: Anorganik</div>
                <div class="bin-status" id="binAnorgStatus">Siaga</div>
                <div class="bin-status">Kapasitas hari ini: <strong id="binAnorgCap">0/100</strong></div>
              </div>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <h2 class="card-title">Log Deteksi Terbaru (MySQL)</h2>
              <button class="btn btn-danger" id="btnClearMiniLog" style="padding:4px 10px;font-size:0.76rem;">🗑️ Kosongkan Log</button>
            </div>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Foto</th>
                    <th>Sumber</th>
                    <th>Hasil</th>
                    <th>Yakin</th>
                    <th>Waktu</th>
                    <th>Aksi</th>
                  </tr>
                </thead>
                <tbody id="recentMiniBody">
                  <tr><td colspan="6" style="text-align:center;color:#6c8276;">Memuat data...</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <!-- Visualisasi Tahap Pengolahan Citra & Operasi Morfologi -->
      <div class="card morph-card" id="morphPanel" style="margin-top:18px;">
        <div class="card-header">
          <div>
            <h2 class="card-title">🔬 Tahap Pengolahan Citra &amp; Operasi Morfologi (Segmentasi Mask Biner)</h2>
            <small style="color:#5a7063;">Otsu Thresholding + Structuring Element: Erosion, Dilation, Opening (buang noise luar), Closing (tutup lubang dalam), &amp; Ekstraksi Batas</small>
          </div>
          <div class="controls-bar" style="margin-top:0;">
            <select id="morphKernelShape" title="Bentuk Structuring Element">
              <option value="ellipse" selected>Kernel: MORPH_ELLIPSE (Elips)</option>
              <option value="rect">Kernel: MORPH_RECT (Persegi)</option>
              <option value="cross">Kernel: MORPH_CROSS (Silang)</option>
            </select>
            <select id="morphKernelSize" title="Ukuran Kernel">
              <option value="3">3 × 3 px</option>
              <option value="5" selected>5 × 5 px</option>
              <option value="7">7 × 7 px</option>
            </select>
            <select id="morphOpenIter" title="Iterasi Opening">
              <option value="1">Opening: 1x</option>
              <option value="2" selected>Opening: 2x</option>
            </select>
            <select id="morphCloseIter" title="Iterasi Closing">
              <option value="1" selected>Closing: 1x</option>
              <option value="2">Closing: 2x</option>
            </select>
            <label class="toggle-label">
              <input type="checkbox" id="morphInvert" checked>
              Invert Mask (Latar Terang)
            </label>
            <button class="btn btn-primary" id="btnRunMorph">🔬 Analisis Morfologi</button>
          </div>
        </div>

        <div class="morph-grid">
          <div class="morph-step">
            <div class="morph-label">1. Mask Biner Awal (Otsu)</div>
            <canvas id="morphCanvasRaw" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatRaw">Menunggu citra...</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">2. Erosion (A ⊖ B)</div>
            <canvas id="morphCanvasErode" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatErode">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">3. Dilation (A ⊕ B)</div>
            <canvas id="morphCanvasDilate" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatDilate">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">4. Opening (Erosi → Dilasi)</div>
            <canvas id="morphCanvasOpen" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatOpen">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">5. Closing (Dilasi → Erosi)</div>
            <canvas id="morphCanvasClose" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatClose">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">6. Ekstraksi Batas (A − Erosi)</div>
            <canvas id="morphCanvasBoundary" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatBoundary">-</div>
          </div>
        </div>

        <div class="morph-footer" id="morphSummaryNote">
          Aktifkan kamera atau unggah foto sampah untuk melihat transformasi piksel putih (foreground) pada setiap tahap operasi morfologi secara real-time.
        </div>
      </div>
    </section>

    <!-- TAB 2: UJI DATASET -->
    <section class="tab-panel" id="tabDataset">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Eksplorasi &amp; Pengujian Dataset Sampah</h2>
            <span class="badge badge-info" id="datasetSummaryBadge">Memuat info folder dataset...</span>
          </div>
          <div class="controls-bar" style="margin-top:0;">
            <select id="datasetCategory">
              <option value="all">Semua Kategori</option>
              <option value="organik">Organik (O_*)</option>
              <option value="anorganik">Anorganik (R_*)</option>
            </select>
            <button class="btn" id="btnRefreshDataset">🎲 Acak 12 Sampel</button>
            <button class="btn btn-primary" id="btnBatchTest">⚡ Uji Otomatis 12 Sampel</button>
          </div>
        </div>
        <div id="batchResultBanner" style="font-size:0.88rem;font-weight:700;color:#047857;"></div>
        <div class="dataset-grid" id="datasetGrid"></div>
      </div>
    </section>

    <!-- TAB 3: RIWAYAT & STATISTIK MYSQL -->
    <section class="tab-panel" id="tabHistory">
      <div class="two-col">
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Tren Pemilahan 7 Hari Terakhir</h2>
            <small style="color:#5a7063;">Hijau: Organik • Kuning: Anorganik</small>
          </div>
          <canvas id="trendCanvas" style="width:100%;height:220px;"></canvas>
        </div>

        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Metrik Evaluasi Metode Penelitian</h2>
            <span class="badge badge-info">Klasifikasi Citra Biner</span>
          </div>
          <div id="modelInfoMeta" style="font-size:0.84rem;display:flex;flex-direction:column;gap:6px;">
            Memuat metrik model...
          </div>
          <table class="cm-table" style="max-width:100%;margin-top:10px;">
            <thead>
              <tr>
                <th>Metrik Evaluasi</th>
                <th>Organik</th>
                <th>Anorganik</th>
                <th>Macro / Total</th>
              </tr>
            </thead>
            <tbody id="evalMetricsBody"></tbody>
          </table>
          <table class="cm-table" style="margin-top:10px;">
            <thead>
              <tr>
                <th>Confusion Matrix</th>
                <th>Pred. Organik</th>
                <th>Pred. Anorganik</th>
              </tr>
            </thead>
            <tbody id="cmTableBody"></tbody>
          </table>
          <div id="evalMethodNote" style="margin-top:10px;padding:10px;border-radius:8px;background:#f8fbf9;border:1px solid #dfeae3;font-size:0.79rem;color:#334e3f;"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Riwayat Deteksi Tersimpan (MySQL)</h2>
          <div class="controls-bar" style="margin-top:0;">
            <input type="text" id="histSearch" placeholder="Cari nama file...">
            <select id="histFilterLabel">
              <option value="">Semua Label</option>
              <option value="organik">Organik</option>
              <option value="anorganik">Anorganik</option>
            </select>
            <select id="histFilterSource">
              <option value="">Semua Sumber</option>
              <option value="webcam_auto">Webcam Auto</option>
              <option value="webcam_manual">Webcam Manual</option>
              <option value="upload">Upload</option>
              <option value="dataset_test">Dataset Test</option>
            </select>
            <button class="btn btn-primary" id="btnHistFilter">🔍 Filter</button>
            <a class="btn" href="api/history.php?export=csv">📥 Export CSV</a>
            <button class="btn btn-danger" id="btnClearHistory">🗑️ Kosongkan</button>
          </div>
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Foto</th>
                <th>File / Sumber</th>
                <th>Prediksi</th>
                <th>Keyakinan</th>
                <th>Aksi Tong</th>
                <th>Verifikasi</th>
                <th>Waktu</th>
              </tr>
            </thead>
            <tbody id="historyTableBody"></tbody>
          </table>
        </div>

        <div class="controls-bar" style="justify-content:space-between;margin-top:14px;">
          <span id="histPageInfo" style="font-size:0.84rem;color:#5a7063;"></span>
          <div style="display:flex;gap:8px;">
            <button class="btn" id="btnHistPrev">⬅ Sebelumnya</button>
            <button class="btn" id="btnHistNext">Berikutnya ➡</button>
          </div>
        </div>
      </div>

      <!-- Visualisasi Tahap Pengolahan Citra & Operasi Morfologi -->
      <div class="card morph-card" id="morphPanel" style="margin-top:18px;">
        <div class="card-header">
          <div>
            <h2 class="card-title">🔬 Tahap Pengolahan Citra &amp; Operasi Morfologi (Segmentasi Mask Biner)</h2>
            <small style="color:#5a7063;">Otsu Thresholding + Structuring Element: Erosion, Dilation, Opening (buang noise luar), Closing (tutup lubang dalam), &amp; Ekstraksi Batas</small>
          </div>
          <div class="controls-bar" style="margin-top:0;">
            <select id="morphKernelShape" title="Bentuk Structuring Element">
              <option value="ellipse" selected>Kernel: MORPH_ELLIPSE (Elips)</option>
              <option value="rect">Kernel: MORPH_RECT (Persegi)</option>
              <option value="cross">Kernel: MORPH_CROSS (Silang)</option>
            </select>
            <select id="morphKernelSize" title="Ukuran Kernel">
              <option value="3">3 × 3 px</option>
              <option value="5" selected>5 × 5 px</option>
              <option value="7">7 × 7 px</option>
            </select>
            <select id="morphOpenIter" title="Iterasi Opening">
              <option value="1">Opening: 1x</option>
              <option value="2" selected>Opening: 2x</option>
            </select>
            <select id="morphCloseIter" title="Iterasi Closing">
              <option value="1" selected>Closing: 1x</option>
              <option value="2">Closing: 2x</option>
            </select>
            <label class="toggle-label">
              <input type="checkbox" id="morphInvert" checked>
              Invert Mask (Latar Terang)
            </label>
            <button class="btn btn-primary" id="btnRunMorph">🔬 Analisis Morfologi</button>
          </div>
        </div>

        <div class="morph-grid">
          <div class="morph-step">
            <div class="morph-label">1. Mask Biner Awal (Otsu)</div>
            <canvas id="morphCanvasRaw" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatRaw">Menunggu citra...</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">2. Erosion (A ⊖ B)</div>
            <canvas id="morphCanvasErode" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatErode">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">3. Dilation (A ⊕ B)</div>
            <canvas id="morphCanvasDilate" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatDilate">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">4. Opening (Erosi → Dilasi)</div>
            <canvas id="morphCanvasOpen" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatOpen">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">5. Closing (Dilasi → Erosi)</div>
            <canvas id="morphCanvasClose" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatClose">-</div>
          </div>
          <div class="morph-step">
            <div class="morph-label">6. Ekstraksi Batas (A − Erosi)</div>
            <canvas id="morphCanvasBoundary" width="192" height="144"></canvas>
            <div class="morph-stat" id="morphStatBoundary">-</div>
          </div>
        </div>

        <div class="morph-footer" id="morphSummaryNote">
          Aktifkan kamera atau unggah foto sampah untuk melihat transformasi piksel putih (foreground) pada setiap tahap operasi morfologi secara real-time.
        </div>
      </div>
    </section>

    <!-- TAB 4: PENGATURAN -->
    <section class="tab-panel" id="tabSettings">
      <div class="card" style="max-width:640px;">
        <div class="card-header">
          <h2 class="card-title">Pengaturan Deteksi &amp; Tempat Sampah (MySQL)</h2>
        </div>
        <form id="settingsForm" style="display:flex;flex-direction:column;gap:14px;">
          <div>
            <label style="display:block;font-weight:600;font-size:0.86rem;margin-bottom:4px;">Interval Auto-Scan Kamera (ms)</label>
            <input type="number" id="setInterval" min="500" max="10000" step="100" value="1500" style="width:100%;">
          </div>
          <div>
            <label style="display:block;font-weight:600;font-size:0.86rem;margin-bottom:4px;">Ambang Keyakinan Auto-Save (%)</label>
            <input type="number" id="setThreshold" min="50" max="99" value="65" style="width:100%;">
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
            <div>
              <label style="display:block;font-weight:600;font-size:0.86rem;margin-bottom:4px;">Kapasitas Maks. Tong Organik</label>
              <input type="number" id="setOrgMax" min="10" max="10000" value="100" style="width:100%;">
            </div>
            <div>
              <label style="display:block;font-weight:600;font-size:0.86rem;margin-bottom:4px;">Kapasitas Maks. Tong Anorganik</label>
              <input type="number" id="setAnorgMax" min="10" max="10000" value="100" style="width:100%;">
            </div>
          </div>
          <label class="toggle-label">
            <input type="checkbox" id="setAutoSave" checked>
            Simpan hasil Auto-Scan kamera otomatis ke MySQL
          </label>
          <label class="toggle-label">
            <input type="checkbox" id="setSound" checked>
            Aktifkan bunyi notifikasi saat sampah terdeteksi
          </label>
          <div>
            <button type="submit" class="btn btn-primary">💾 Simpan Pengaturan</button>
          </div>
        </form>
      </div>
    </section>
  </main>

  <div class="toast" id="toast"></div>

  <script src="assets/ort/ort.wasm.min.js"></script>
  <script src="assets/js/app.js"></script>
</body>
</html>
