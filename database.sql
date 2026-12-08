-- Database Aplikasi Pemilah Sampah Organik & Anorganik Otomatis
CREATE DATABASE IF NOT EXISTS `db_pemilah_sampah`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `db_pemilah_sampah`;

-- Tabel Riwayat Deteksi & Pemilahan Sampah
CREATE TABLE IF NOT EXISTS `waste_scans` (
  `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
  `image_name` VARCHAR(255) NOT NULL,
  `image_path` VARCHAR(500) DEFAULT NULL,
  `predicted_label` ENUM('organik', 'anorganik') NOT NULL,
  `confidence` DECIMAL(6,4) NOT NULL,
  `prob_organik` DECIMAL(6,4) NOT NULL,
  `prob_anorganik` DECIMAL(6,4) NOT NULL,
  `source_type` ENUM('webcam_auto', 'webcam_manual', 'upload', 'dataset_test') NOT NULL DEFAULT 'upload',
  `inference_engine` VARCHAR(50) NOT NULL DEFAULT 'onnx_web',
  `inference_ms` INT UNSIGNED NOT NULL DEFAULT 0,
  `bin_action` VARCHAR(100) NOT NULL,
  `is_verified` TINYINT(1) NOT NULL DEFAULT 0,
  `actual_label` ENUM('organik', 'anorganik') DEFAULT NULL,
  `notes` VARCHAR(255) DEFAULT NULL,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  INDEX `idx_predicted_label` (`predicted_label`),
  INDEX `idx_created_at` (`created_at`),
  INDEX `idx_source_type` (`source_type`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Tabel Metadata Model AI & Hasil Pelatihan Dataset
CREATE TABLE IF NOT EXISTS `model_info` (
  `id` INT UNSIGNED NOT NULL AUTO_INCREMENT,
  `model_name` VARCHAR(120) NOT NULL,
  `backbone` VARCHAR(120) NOT NULL,
  `dataset_path` VARCHAR(500) NOT NULL,
  `total_organik` INT UNSIGNED NOT NULL DEFAULT 0,
  `total_anorganik` INT UNSIGNED NOT NULL DEFAULT 0,
  `train_samples` INT UNSIGNED NOT NULL DEFAULT 0,
  `val_samples` INT UNSIGNED NOT NULL DEFAULT 0,
  `accuracy` DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  `precision_organik` DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  `recall_organik` DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  `precision_anorganik` DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  `recall_anorganik` DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  `f1_macro` DECIMAL(6,4) NOT NULL DEFAULT 0.0000,
  `confusion_matrix_json` TEXT DEFAULT NULL,
  `is_active` TINYINT(1) NOT NULL DEFAULT 1,
  `trained_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Tabel Pengaturan Tempat Sampah Otomatis
CREATE TABLE IF NOT EXISTS `bin_settings` (
  `id` INT UNSIGNED NOT NULL PRIMARY KEY DEFAULT 1,
  `auto_scan_interval_ms` INT UNSIGNED NOT NULL DEFAULT 1500,
  `confidence_threshold` DECIMAL(4,2) NOT NULL DEFAULT 0.65,
  `auto_save_webcam` TINYINT(1) NOT NULL DEFAULT 1,
  `sound_enabled` TINYINT(1) NOT NULL DEFAULT 1,
  `organik_capacity_max` INT UNSIGNED NOT NULL DEFAULT 100,
  `anorganik_capacity_max` INT UNSIGNED NOT NULL DEFAULT 100,
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT IGNORE INTO `bin_settings` (`id`, `auto_scan_interval_ms`, `confidence_threshold`, `auto_save_webcam`, `sound_enabled`, `organik_capacity_max`, `anorganik_capacity_max`)
VALUES (1, 1500, 0.65, 1, 1, 100, 100);
