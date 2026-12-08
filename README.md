# ♻️ EcoSort AI — Pemilah Sampah Organik & Anorganik Otomatis

Aplikasi web berbasis pengolahan citra digital dan *deep learning* (**Fine-Tuned MobileNetV3-Large**) untuk memilah sampah **Organik** dan **Anorganik** secara otomatis melalui **Kamera Real-Time**, **Unggah Foto**, dan **Uji Sampel Dataset**, dilengkapi visualisasi **Operasi Morfologi Citra Biner**.

🌐 **Live Demo (GitHub Pages — 100% Client-Side ONNX Web):**  
👉 **[https://nzxt0987.github.io/pemilah-sampah/](https://nzxt0987.github.io/pemilah-sampah/)**

---

## 👥 Tim Peneliti
* **Anggota 1:** Dea Mardiana Safira (`24121033`)
* **Anggota 2:** Eka Dhurrotul Fakhirah (`24121034`)
* **Anggota 3:** Dwi Lukman Saputro (`24121032`)
* **Program Studi:** Sistem Teknologi Informasi, Fakultas Teknologi Informasi — Mata Kuliah Pengolahan Citra Digital

---

## ✨ Fitur Utama
1. **Deteksi Kamera Real-Time & Unggah Foto:**
   * Inferensi langsung di browser menggunakan **ONNX Runtime Web (WASM SIMD)** (`ml/waste_classifier.onnx`, ~16,8 MB) tanpa memerlukan server GPU.
   * Mendukung **5-Crop Test-Time Augmentation (TTA-5)** pada tangkapan manual dan unggahan foto untuk akurasi yang lebih stabil.
2. **Visualisasi 6 Tahap Operasi Morfologi Citra Biner:**
   * *Otsu Thresholding* → *Erosion* ($A \ominus B$) → *Dilation* ($A \oplus B$) → *Opening* → *Closing* → *Ekstraksi Batas* ($\beta(A) = A - (A \ominus B)$) dengan pilihan *Structuring Element* (`MORPH_ELLIPSE`, `MORPH_RECT`, `MORPH_CROSS`) dan ukuran kernel (`3×3`, `5×5`, `7×7`).
3. **Simulasi Tempat Sampah Otomatis & Riwayat:**
   * Membuka simulasi **Tong Hijau (Organik)** atau **Tong Kuning (Anorganik)** disertai metrik evaluasi, *Confusion Matrix*, dan ekspor **CSV**.

---

## 📊 Kinerja Model (`Fine-Tuned MobileNetV3-Large`)
Dievaluasi pada **5.016 citra validasi** (*stratified split* 80:20 dari 25.077 citra dataset):

| Metrik | Organik | Anorganik | Macro / Total |
| :--- | :---: | :---: | :---: |
| **Accuracy** | — | — | **96,01%** |
| **Precision** | 96,45% | 95,46% | **95,96%** |
| **Recall** | 96,39% | 95,54% | **95,96%** |
| **F1-Score** | 96,42% | 95,50% | **95,96%** |
| **ROC-AUC** | — | — | **99,25%** |
| **MSE Probabilitas (Brier)** | — | — | **0,0314** |

---

## 📁 Struktur Repository
```text
pemilah-sampah/
├── docs/                  # Versi statis ringan untuk GitHub Pages (ONNX Web + localStorage)
├── api/                   # Endpoint PHP 8 (save_scan, history, stats, dataset, settings, predict)
├── assets/                # CSS, JS, dan runtime ONNX WebAssembly
├── config/db.php          # Koneksi & auto-migrasi schema MySQL
├── ml/                    # Skrip training/evaluasi Python, model ONNX, & model_metrics.json
├── database.sql           # Skema database db_pemilah_sampah
└── index.php              # Antarmuka utama versi XAMPP (PHP + MySQL)
```

---

## 🚀 Cara Menjalankan Lokal (XAMPP PHP + MySQL)
1. Letakkan folder ini di `C:\xampp\htdocs\pemilah-sampah`.
2. Jalankan **Apache** dan **MySQL** di XAMPP Control Panel.
3. Buka `http://localhost/pemilah-sampah/` di browser (database `db_pemilah_sampah` otomatis dibuat saat pertama kali diakses).
4. *(Opsional untuk Tab Uji Dataset lokal)*: Ekstrak dataset [Kaggle Dataset Sampah Organik & Anorganik](https://www.kaggle.com/datasets/agustian132/dataset-sampah-organik-anorganik) ke `C:\xampp\htdocs\dataset-sampah-organik-anorganik` dengan subfolder `organik/` dan `anorganik/`.
