<?php
declare(strict_types=1);
require_once dirname(__DIR__) . '/config/db.php';

try {
    $pdo = getDbConnection();

    if ($_SERVER['REQUEST_METHOD'] === 'GET') {
        $row = $pdo->query('SELECT * FROM `bin_settings` WHERE id = 1 LIMIT 1')->fetch();
        jsonResponse(['ok' => true, 'settings' => $row]);
    }

    if ($_SERVER['REQUEST_METHOD'] === 'POST') {
        $input = json_decode(file_get_contents('php://input') ?: '{}', true) ?: $_POST;

        $interval = max(500, min(10000, (int) ($input['auto_scan_interval_ms'] ?? 1500)));
        $threshold = max(0.50, min(0.99, (float) ($input['confidence_threshold'] ?? 0.65)));
        $autoSave = !empty($input['auto_save_webcam']) ? 1 : 0;
        $soundEnabled = !empty($input['sound_enabled']) ? 1 : 0;
        $orgCap = max(10, min(10000, (int) ($input['organik_capacity_max'] ?? 100)));
        $anorgCap = max(10, min(10000, (int) ($input['anorganik_capacity_max'] ?? 100)));

        $stmt = $pdo->prepare("
            UPDATE `bin_settings`
            SET `auto_scan_interval_ms` = :interval_ms,
                `confidence_threshold` = :threshold,
                `auto_save_webcam` = :auto_save,
                `sound_enabled` = :sound_enabled,
                `organik_capacity_max` = :org_cap,
                `anorganik_capacity_max` = :anorg_cap
            WHERE `id` = 1
        ");
        $stmt->execute([
            ':interval_ms' => $interval,
            ':threshold' => $threshold,
            ':auto_save' => $autoSave,
            ':sound_enabled' => $soundEnabled,
            ':org_cap' => $orgCap,
            ':anorg_cap' => $anorgCap,
        ]);

        $row = $pdo->query('SELECT * FROM `bin_settings` WHERE id = 1 LIMIT 1')->fetch();
        jsonResponse(['ok' => true, 'settings' => $row]);
    }

    jsonResponse(['ok' => false, 'error' => 'Method not allowed'], 405);
} catch (Throwable $e) {
    jsonResponse(['ok' => false, 'error' => $e->getMessage()], 500);
}
