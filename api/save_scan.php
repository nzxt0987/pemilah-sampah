<?php
declare(strict_types=1);
require_once dirname(__DIR__) . '/config/db.php';

if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    jsonResponse(['ok' => false, 'error' => 'Method not allowed'], 405);
}

try {
    $pdo = getDbConnection();
    ensureUploadDir();

    $contentType = $_SERVER['CONTENT_TYPE'] ?? '';
    $input = [];
    if (stripos($contentType, 'application/json') !== false) {
        $raw = file_get_contents('php://input');
        $input = json_decode($raw ?: '{}', true) ?: [];
    } else {
        $input = $_POST;
    }

    $predictedLabel = ($input['predicted_label'] ?? '') === 'organik' ? 'organik' : 'anorganik';
    $probOrganik = max(0.0, min(1.0, (float) ($input['prob_organik'] ?? 0.5)));
    $probAnorganik = max(0.0, min(1.0, (float) ($input['prob_anorganik'] ?? 0.5)));
    $confidence = max(0.0, min(1.0, (float) ($input['confidence'] ?? max($probOrganik, $probAnorganik))));

    $allowedSources = ['webcam_auto', 'webcam_manual', 'upload', 'dataset_test'];
    $sourceType = in_array($input['source_type'] ?? '', $allowedSources, true)
        ? $input['source_type']
        : 'upload';

    $inferenceEngine = substr((string) ($input['inference_engine'] ?? 'onnx_web'), 0, 50);
    $inferenceMs = max(0, (int) ($input['inference_ms'] ?? 0));
    $imageName = substr(trim((string) ($input['image_name'] ?? 'scan_' . date('Ymd_His') . '.jpg')), 0, 255);
    $notes = isset($input['notes']) ? substr(trim((string) $input['notes']), 0, 255) : null;

    $imagePath = null;
    if (!empty($input['dataset_rel_path'])) {
        // Store safe relative reference to dataset image
        $rel = str_replace('\\', '/', (string) $input['dataset_rel_path']);
        if (preg_match('#^(organik|anorganik)/[A-Za-z0-9._-]+$#', $rel)) {
            $imagePath = '../dataset-sampah-organik-anorganik/' . $rel;
        }
    } elseif (!empty($_FILES['image']) && $_FILES['image']['error'] === UPLOAD_ERR_OK) {
        $tmpPath = $_FILES['image']['tmp_name'];
        $size = (int) ($_FILES['image']['size'] ?? 0);
        if ($size > 0 && $size <= 8 * 1024 * 1024 && @getimagesize($tmpPath) !== false) {
            $ext = strtolower(pathinfo($_FILES['image']['name'], PATHINFO_EXTENSION) ?: 'jpg');
            if (!in_array($ext, ['jpg', 'jpeg', 'png', 'webp', 'bmp'], true)) {
                $ext = 'jpg';
            }
            $safeFile = 'scan_' . date('Ymd_His') . '_' . bin2hex(random_bytes(4)) . '.' . $ext;
            $dest = UPLOAD_DIR . DIRECTORY_SEPARATOR . $safeFile;
            if (move_uploaded_file($tmpPath, $dest)) {
                $imagePath = 'uploads/' . $safeFile;
            }
        }
    } elseif (!empty($input['image_base64'])) {
        $b64 = (string) $input['image_base64'];
        if (preg_match('#^data:image/(jpeg|jpg|png|webp);base64,(.+)$#i', $b64, $m)) {
            $ext = strtolower($m[1]) === 'jpeg' ? 'jpg' : strtolower($m[1]);
            $decoded = base64_decode($m[2], true);
            if ($decoded !== false && strlen($decoded) > 0 && strlen($decoded) <= 8 * 1024 * 1024) {
                $safeFile = 'cam_' . date('Ymd_His') . '_' . bin2hex(random_bytes(4)) . '.' . $ext;
                $dest = UPLOAD_DIR . DIRECTORY_SEPARATOR . $safeFile;
                if (file_put_contents($dest, $decoded) !== false) {
                    $imagePath = 'uploads/' . $safeFile;
                }
            }
        }
    }

    $binAction = getBinAction($predictedLabel);
    $actualLabel = null;
    $isVerified = 0;
    if (isset($input['actual_label']) && in_array($input['actual_label'], ['organik', 'anorganik'], true)) {
        $actualLabel = $input['actual_label'];
        $isVerified = 1;
    }

    $stmt = $pdo->prepare("
        INSERT INTO `waste_scans`
            (`image_name`, `image_path`, `predicted_label`, `confidence`, `prob_organik`, `prob_anorganik`,
             `source_type`, `inference_engine`, `inference_ms`, `bin_action`, `is_verified`, `actual_label`, `notes`)
        VALUES
            (:image_name, :image_path, :predicted_label, :confidence, :prob_organik, :prob_anorganik,
             :source_type, :inference_engine, :inference_ms, :bin_action, :is_verified, :actual_label, :notes)
    ");

    $stmt->execute([
        ':image_name' => $imageName,
        ':image_path' => $imagePath,
        ':predicted_label' => $predictedLabel,
        ':confidence' => $confidence,
        ':prob_organik' => $probOrganik,
        ':prob_anorganik' => $probAnorganik,
        ':source_type' => $sourceType,
        ':inference_engine' => $inferenceEngine,
        ':inference_ms' => $inferenceMs,
        ':bin_action' => $binAction,
        ':is_verified' => $isVerified,
        ':actual_label' => $actualLabel,
        ':notes' => $notes,
    ]);

    $newId = (int) $pdo->lastInsertId();
    jsonResponse([
        'ok' => true,
        'id' => $newId,
        'image_path' => $imagePath,
        'predicted_label' => $predictedLabel,
        'bin_action' => $binAction,
    ]);
} catch (Throwable $e) {
    jsonResponse(['ok' => false, 'error' => $e->getMessage()], 500);
}
