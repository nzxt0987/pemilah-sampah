<?php
declare(strict_types=1);
require_once dirname(__DIR__) . '/config/db.php';

if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    jsonResponse(['ok' => false, 'error' => 'Method not allowed'], 405);
}

try {
    $pdo = getDbConnection();
    ensureUploadDir();

    $targetFile = null;
    $imageName = 'upload_' . date('Ymd_His') . '.jpg';
    $relImagePath = null;
    $sourceType = $_POST['source_type'] ?? 'upload';
    if (!in_array($sourceType, ['webcam_auto', 'webcam_manual', 'upload', 'dataset_test'], true)) {
        $sourceType = 'upload';
    }

    if (!empty($_FILES['image']) && $_FILES['image']['error'] === UPLOAD_ERR_OK) {
        $imageName = basename((string) $_FILES['image']['name']);
        $ext = strtolower(pathinfo($imageName, PATHINFO_EXTENSION) ?: 'jpg');
        if (!in_array($ext, ['jpg', 'jpeg', 'png', 'webp', 'bmp'], true)) {
            $ext = 'jpg';
        }
        $safeFile = 'srv_' . date('Ymd_His') . '_' . bin2hex(random_bytes(4)) . '.' . $ext;
        $targetFile = UPLOAD_DIR . DIRECTORY_SEPARATOR . $safeFile;
        if (!move_uploaded_file($_FILES['image']['tmp_name'], $targetFile)) {
            throw new RuntimeException('Gagal menyimpan file upload.');
        }
        $relImagePath = 'uploads/' . $safeFile;
    } elseif (!empty($_POST['dataset_rel_path'])) {
        $rel = str_replace('\\', '/', (string) $_POST['dataset_rel_path']);
        if (!preg_match('#^(organik|anorganik)/[A-Za-z0-9._-]+$#', $rel)) {
            jsonResponse(['ok' => false, 'error' => 'Path dataset tidak valid.'], 400);
        }
        $targetFile = DATASET_DIR . DIRECTORY_SEPARATOR . str_replace('/', DIRECTORY_SEPARATOR, $rel);
        if (!is_file($targetFile)) {
            jsonResponse(['ok' => false, 'error' => 'File dataset tidak ditemukan.'], 404);
        }
        $imageName = basename($targetFile);
        $relImagePath = '../dataset-sampah-organik-anorganik/' . $rel;
    } else {
        jsonResponse(['ok' => false, 'error' => 'Tidak ada gambar yang dikirim.'], 400);
    }

    $predictScript = APP_ROOT . DIRECTORY_SEPARATOR . 'ml' . DIRECTORY_SEPARATOR . 'predict.py';
    $cmd = escapeshellarg(PYTHON_EXE) . ' ' . escapeshellarg($predictScript) . ' ' . escapeshellarg($targetFile) . ' 2>&1';
    $output = shell_exec($cmd);
    $result = json_decode(trim((string) $output), true);

    if (!is_array($result) || empty($result['ok'])) {
        throw new RuntimeException('Inferensi Python gagal: ' . ($result['error'] ?? $output));
    }

    $predictedLabel = $result['predicted_label'] === 'organik' ? 'organik' : 'anorganik';
    $binAction = getBinAction($predictedLabel);
    $saveToDb = ($_POST['save'] ?? '1') === '1';
    $scanId = null;

    if ($saveToDb) {
        $stmt = $pdo->prepare("
            INSERT INTO `waste_scans`
                (`image_name`, `image_path`, `predicted_label`, `confidence`, `prob_organik`, `prob_anorganik`,
                 `source_type`, `inference_engine`, `inference_ms`, `bin_action`)
            VALUES
                (:image_name, :image_path, :predicted_label, :confidence, :prob_organik, :prob_anorganik,
                 :source_type, 'python_onnx', :inference_ms, :bin_action)
        ");
        $stmt->execute([
            ':image_name' => $imageName,
            ':image_path' => $relImagePath,
            ':predicted_label' => $predictedLabel,
            ':confidence' => (float) $result['confidence'],
            ':prob_organik' => (float) $result['prob_organik'],
            ':prob_anorganik' => (float) $result['prob_anorganik'],
            ':source_type' => $sourceType,
            ':inference_ms' => (int) ($result['inference_ms'] ?? 0),
            ':bin_action' => $binAction,
        ]);
        $scanId = (int) $pdo->lastInsertId();
    }

    jsonResponse([
        'ok' => true,
        'id' => $scanId,
        'image_name' => $imageName,
        'image_path' => $relImagePath,
        'predicted_label' => $predictedLabel,
        'confidence' => (float) $result['confidence'],
        'prob_organik' => (float) $result['prob_organik'],
        'prob_anorganik' => (float) $result['prob_anorganik'],
        'inference_ms' => (int) ($result['inference_ms'] ?? 0),
        'bin_action' => $binAction,
        'engine' => 'python_onnx',
    ]);
} catch (Throwable $e) {
    jsonResponse(['ok' => false, 'error' => $e->getMessage()], 500);
}
