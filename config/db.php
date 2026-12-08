<?php
declare(strict_types=1);

define('DB_HOST', '127.0.0.1');
define('DB_PORT', 3306);
define('DB_NAME', 'db_pemilah_sampah');
define('DB_USER', 'root');
define('DB_PASS', '');

define('APP_ROOT', dirname(__DIR__));
define('UPLOAD_DIR', APP_ROOT . DIRECTORY_SEPARATOR . 'uploads');
define('DATASET_DIR', dirname(APP_ROOT) . DIRECTORY_SEPARATOR . 'dataset-sampah-organik-anorganik');
define('PYTHON_EXE', 'C:\\Users\\bstar\\AppData\\Local\\Programs\\Python\\Python313\\python.exe');

function getDbConnection(): PDO
{
    static $pdo = null;
    if ($pdo instanceof PDO) {
        return $pdo;
    }

    $dsnNoDb = sprintf('mysql:host=%s;port=%d;charset=utf8mb4', DB_HOST, DB_PORT);
    $options = [
        PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION,
        PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
        PDO::ATTR_EMULATE_PREPARES => false,
    ];

    $pdo = new PDO($dsnNoDb, DB_USER, DB_PASS, $options);
    $pdo->exec('CREATE DATABASE IF NOT EXISTS `' . DB_NAME . '` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci');
    $pdo->exec('USE `' . DB_NAME . '`');

    ensureSchema($pdo);
    syncModelInfo($pdo);

    return $pdo;
}

function ensureSchema(PDO $pdo): void
{
    $pdo->exec("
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
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    ");

    $pdo->exec("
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
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    ");

    $pdo->exec("
        CREATE TABLE IF NOT EXISTS `bin_settings` (
            `id` INT UNSIGNED NOT NULL PRIMARY KEY DEFAULT 1,
            `auto_scan_interval_ms` INT UNSIGNED NOT NULL DEFAULT 1500,
            `confidence_threshold` DECIMAL(4,2) NOT NULL DEFAULT 0.65,
            `auto_save_webcam` TINYINT(1) NOT NULL DEFAULT 1,
            `sound_enabled` TINYINT(1) NOT NULL DEFAULT 1,
            `organik_capacity_max` INT UNSIGNED NOT NULL DEFAULT 100,
            `anorganik_capacity_max` INT UNSIGNED NOT NULL DEFAULT 100,
            `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    ");

    $pdo->exec("
        INSERT IGNORE INTO `bin_settings`
            (`id`, `auto_scan_interval_ms`, `confidence_threshold`, `auto_save_webcam`, `sound_enabled`, `organik_capacity_max`, `anorganik_capacity_max`)
        VALUES (1, 1500, 0.65, 1, 1, 100, 100)
    ");
}

function syncModelInfo(PDO $pdo): void
{
    $metricsFile = APP_ROOT . DIRECTORY_SEPARATOR . 'ml' . DIRECTORY_SEPARATOR . 'model_metrics.json';
    if (!is_file($metricsFile)) {
        return;
    }

    $raw = file_get_contents($metricsFile);
    $m = json_decode($raw ?: '', true);
    if (!is_array($m)) {
        return;
    }

    $existing = $pdo->query('SELECT id, model_name, accuracy, f1_macro FROM `model_info` WHERE is_active = 1 ORDER BY id DESC LIMIT 1')->fetch();
    $newName = (string) ($m['model_name'] ?? 'MobileNetV3-Large Waste Classifier');
    $newAcc = round((float) ($m['accuracy'] ?? 0), 4);
    $newF1 = round((float) ($m['f1_macro'] ?? 0), 4);

    if ($existing && $existing['model_name'] === $newName && round((float) $existing['accuracy'], 4) === $newAcc && round((float) $existing['f1_macro'], 4) === $newF1) {
        return;
    }

    if ($existing) {
        $pdo->exec('UPDATE `model_info` SET is_active = 0 WHERE is_active = 1');
    }

    $stmt = $pdo->prepare("
        INSERT INTO `model_info`
            (`model_name`, `backbone`, `dataset_path`, `total_organik`, `total_anorganik`,
             `train_samples`, `val_samples`, `accuracy`, `precision_organik`, `recall_organik`,
             `precision_anorganik`, `recall_anorganik`, `f1_macro`, `confusion_matrix_json`, `is_active`)
        VALUES
            (:model_name, :backbone, :dataset_path, :total_organik, :total_anorganik,
             :train_samples, :val_samples, :accuracy, :precision_organik, :recall_organik,
             :precision_anorganik, :recall_anorganik, :f1_macro, :confusion_matrix_json, 1)
    ");

    $stmt->execute([
        ':model_name' => $newName,
        ':backbone' => $m['backbone'] ?? 'MobileNetV3-Large (ONNX)',
        ':dataset_path' => $m['dataset_path'] ?? DATASET_DIR,
        ':total_organik' => (int) ($m['total_organik'] ?? 0),
        ':total_anorganik' => (int) ($m['total_anorganik'] ?? 0),
        ':train_samples' => (int) ($m['train_samples'] ?? 0),
        ':val_samples' => (int) ($m['val_samples'] ?? 0),
        ':accuracy' => $newAcc,
        ':precision_organik' => (float) ($m['precision_organik'] ?? 0),
        ':recall_organik' => (float) ($m['recall_organik'] ?? 0),
        ':precision_anorganik' => (float) ($m['precision_anorganik'] ?? 0),
        ':recall_anorganik' => (float) ($m['recall_anorganik'] ?? 0),
        ':f1_macro' => $newF1,
        ':confusion_matrix_json' => json_encode($m['confusion_matrix'] ?? []),
    ]);
}

function ensureUploadDir(): void
{
    if (!is_dir(UPLOAD_DIR)) {
        mkdir(UPLOAD_DIR, 0775, true);
    }
}

function jsonResponse(array $payload, int $statusCode = 200): void
{
    http_response_code($statusCode);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

function getBinAction(string $label): string
{
    return $label === 'organik'
        ? 'Tempat Sampah Hijau (Organik)'
        : 'Tempat Sampah Kuning (Anorganik)';
}
