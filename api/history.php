<?php
declare(strict_types=1);
require_once dirname(__DIR__) . '/config/db.php';

function safeCsvCell($value): string
{
    $str = (string) $value;
    if ($str !== '' && in_array($str[0], ['=', '+', '-', '@', "\t", "\r"], true)) {
        return "'" . $str;
    }
    return $str;
}

try {
    $pdo = getDbConnection();
    $method = $_SERVER['REQUEST_METHOD'];

    if ($method === 'GET') {
        if (isset($_GET['export']) && $_GET['export'] === 'csv') {
            header('Content-Type: text/csv; charset=utf-8');
            header('Content-Disposition: attachment; filename="riwayat_pemilah_sampah_' . date('Ymd_His') . '.csv"');
            $out = fopen('php://output', 'w');
            fputcsv($out, ['ID', 'Nama File', 'Prediksi', 'Keyakinan (%)', 'Prob Organik', 'Prob Anorganik', 'Sumber', 'Mesin AI', 'Waktu (ms)', 'Aksi Tempat Sampah', 'Label Aktual', 'Tanggal']);
            $rows = $pdo->query('SELECT * FROM `waste_scans` ORDER BY id DESC')->fetchAll();
            foreach ($rows as $r) {
                fputcsv($out, [
                    $r['id'],
                    safeCsvCell($r['image_name']),
                    $r['predicted_label'],
                    round(((float) $r['confidence']) * 100, 2),
                    $r['prob_organik'],
                    $r['prob_anorganik'],
                    $r['source_type'],
                    safeCsvCell($r['inference_engine']),
                    $r['inference_ms'],
                    safeCsvCell($r['bin_action']),
                    $r['actual_label'] ?? '-',
                    $r['created_at'],
                ]);
            }
            fclose($out);
            exit;
        }

        $page = max(1, (int) ($_GET['page'] ?? 1));
        $limit = max(5, min(100, (int) ($_GET['limit'] ?? 20)));
        $offset = ($page - 1) * $limit;

        $where = [];
        $params = [];

        if (!empty($_GET['label']) && in_array($_GET['label'], ['organik', 'anorganik'], true)) {
            $where[] = 'predicted_label = :label';
            $params[':label'] = $_GET['label'];
        }
        if (!empty($_GET['source']) && in_array($_GET['source'], ['webcam_auto', 'webcam_manual', 'upload', 'dataset_test'], true)) {
            $where[] = 'source_type = :source';
            $params[':source'] = $_GET['source'];
        }
        if (!empty($_GET['q'])) {
            $where[] = '(image_name LIKE :q OR bin_action LIKE :q OR notes LIKE :q)';
            $params[':q'] = '%' . trim((string) $_GET['q']) . '%';
        }

        $whereSql = $where ? ('WHERE ' . implode(' AND ', $where)) : '';

        $countStmt = $pdo->prepare("SELECT COUNT(*) FROM `waste_scans` $whereSql");
        $countStmt->execute($params);
        $total = (int) $countStmt->fetchColumn();

        $sql = "SELECT * FROM `waste_scans` $whereSql ORDER BY id DESC LIMIT :limit OFFSET :offset";
        $stmt = $pdo->prepare($sql);
        foreach ($params as $k => $v) {
            $stmt->bindValue($k, $v);
        }
        $stmt->bindValue(':limit', $limit, PDO::PARAM_INT);
        $stmt->bindValue(':offset', $offset, PDO::PARAM_INT);
        $stmt->execute();

        jsonResponse([
            'ok' => true,
            'total' => $total,
            'page' => $page,
            'limit' => $limit,
            'total_pages' => max(1, (int) ceil($total / $limit)),
            'items' => $stmt->fetchAll(),
        ]);
    }

    if ($method === 'POST' || $method === 'PATCH') {
        $contentType = $_SERVER['CONTENT_TYPE'] ?? '';
        if (stripos($contentType, 'application/json') === false) {
            jsonResponse(['ok' => false, 'error' => 'Content-Type harus application/json.'], 415);
        }
        $input = json_decode(file_get_contents('php://input') ?: '{}', true) ?: [];
        $action = $input['action'] ?? 'verify';
        $id = (int) ($input['id'] ?? 0);

        if ($action === 'verify' && $id > 0) {
            $actual = $input['actual_label'] ?? '';
            if (!in_array($actual, ['organik', 'anorganik'], true)) {
                jsonResponse(['ok' => false, 'error' => 'Label aktual harus organik atau anorganik.'], 400);
            }
            $stmt = $pdo->prepare('UPDATE `waste_scans` SET `actual_label` = :actual, `is_verified` = 1 WHERE `id` = :id');
            $stmt->execute([':actual' => $actual, ':id' => $id]);
            jsonResponse(['ok' => true]);
        }

        if ($action === 'delete' && $id > 0) {
            $stmt = $pdo->prepare('DELETE FROM `waste_scans` WHERE `id` = :id');
            $stmt->execute([':id' => $id]);
            jsonResponse(['ok' => true]);
        }

        if ($action === 'clear_all') {
            $pdo->exec('TRUNCATE TABLE `waste_scans`');
            jsonResponse(['ok' => true]);
        }

        jsonResponse(['ok' => false, 'error' => 'Aksi tidak dikenal.'], 400);
    }

    jsonResponse(['ok' => false, 'error' => 'Method not allowed'], 405);
} catch (Throwable $e) {
    jsonResponse(['ok' => false, 'error' => $e->getMessage()], 500);
}
