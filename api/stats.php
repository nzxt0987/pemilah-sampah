<?php
declare(strict_types=1);
require_once dirname(__DIR__) . '/config/db.php';

try {
    $pdo = getDbConnection();

    $summary = $pdo->query("
        SELECT
            COUNT(*) AS total_scans,
            SUM(CASE WHEN predicted_label = 'organik' THEN 1 ELSE 0 END) AS total_organik,
            SUM(CASE WHEN predicted_label = 'anorganik' THEN 1 ELSE 0 END) AS total_anorganik,
            SUM(CASE WHEN DATE(created_at) = CURDATE() THEN 1 ELSE 0 END) AS today_total,
            SUM(CASE WHEN DATE(created_at) = CURDATE() AND predicted_label = 'organik' THEN 1 ELSE 0 END) AS today_organik,
            SUM(CASE WHEN DATE(created_at) = CURDATE() AND predicted_label = 'anorganik' THEN 1 ELSE 0 END) AS today_anorganik,
            ROUND(AVG(confidence) * 100, 2) AS avg_confidence_pct,
            ROUND(AVG(inference_ms), 0) AS avg_inference_ms
        FROM `waste_scans`
    ")->fetch();

    $daily = $pdo->query("
        SELECT
            DATE(created_at) AS scan_date,
            SUM(CASE WHEN predicted_label = 'organik' THEN 1 ELSE 0 END) AS organik,
            SUM(CASE WHEN predicted_label = 'anorganik' THEN 1 ELSE 0 END) AS anorganik
        FROM `waste_scans`
        WHERE created_at >= DATE_SUB(CURDATE(), INTERVAL 6 DAY)
        GROUP BY DATE(created_at)
        ORDER BY scan_date ASC
    ")->fetchAll();

    $sources = $pdo->query("
        SELECT source_type, COUNT(*) AS total
        FROM `waste_scans`
        GROUP BY source_type
    ")->fetchAll();

    $recent = $pdo->query("
        SELECT id, image_name, image_path, predicted_label, confidence, prob_organik, prob_anorganik,
               source_type, inference_engine, inference_ms, bin_action, is_verified, actual_label, created_at
        FROM `waste_scans`
        ORDER BY id DESC
        LIMIT 12
    ")->fetchAll();

    $modelInfo = $pdo->query("
        SELECT * FROM `model_info` WHERE is_active = 1 ORDER BY id DESC LIMIT 1
    ")->fetch();

    $settings = $pdo->query("SELECT * FROM `bin_settings` WHERE id = 1 LIMIT 1")->fetch();

    $metricsFile = APP_ROOT . DIRECTORY_SEPARATOR . 'ml' . DIRECTORY_SEPARATOR . 'model_metrics.json';
    $evalMetrics = is_file($metricsFile) ? (json_decode((string) file_get_contents($metricsFile), true) ?: null) : null;

    jsonResponse([
        'ok' => true,
        'summary' => [
            'total_scans' => (int) ($summary['total_scans'] ?? 0),
            'total_organik' => (int) ($summary['total_organik'] ?? 0),
            'total_anorganik' => (int) ($summary['total_anorganik'] ?? 0),
            'today_total' => (int) ($summary['today_total'] ?? 0),
            'today_organik' => (int) ($summary['today_organik'] ?? 0),
            'today_anorganik' => (int) ($summary['today_anorganik'] ?? 0),
            'avg_confidence_pct' => (float) ($summary['avg_confidence_pct'] ?? 0),
            'avg_inference_ms' => (int) ($summary['avg_inference_ms'] ?? 0),
        ],
        'daily_trend' => $daily,
        'sources' => $sources,
        'recent_scans' => $recent,
        'model_info' => $modelInfo ?: null,
        'eval_metrics' => $evalMetrics,
        'settings' => $settings ?: null,
    ]);
} catch (Throwable $e) {
    jsonResponse(['ok' => false, 'error' => $e->getMessage()], 500);
}
