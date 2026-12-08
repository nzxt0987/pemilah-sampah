<?php
declare(strict_types=1);
require_once dirname(__DIR__) . '/config/db.php';

function listCategoryFiles(string $category): array
{
    $dir = DATASET_DIR . DIRECTORY_SEPARATOR . $category;
    if (!is_dir($dir)) {
        return [];
    }
    $validExts = ['jpg' => true, 'jpeg' => true, 'png' => true, 'webp' => true, 'bmp' => true];
    $files = [];
    foreach (scandir($dir) ?: [] as $f) {
        if ($f === '.' || $f === '..') {
            continue;
        }
        $ext = strtolower(pathinfo($f, PATHINFO_EXTENSION));
        if (isset($validExts[$ext])) {
            $files[] = $f;
        }
    }
    return $files;
}

try {
    $mode = $_GET['mode'] ?? 'random';
    $category = $_GET['category'] ?? 'all';
    $limit = max(1, min(48, (int) ($_GET['limit'] ?? 12)));
    $page = max(1, (int) ($_GET['page'] ?? 1));

    $orgFiles = listCategoryFiles('organik');
    $anorgFiles = listCategoryFiles('anorganik');

    $pool = [];
    if ($category === 'organik' || $category === 'all') {
        foreach ($orgFiles as $f) {
            $pool[] = [
                'filename' => $f,
                'true_label' => 'organik',
                'rel_path' => 'organik/' . $f,
                'url' => '../dataset-sampah-organik-anorganik/organik/' . rawurlencode($f),
            ];
        }
    }
    if ($category === 'anorganik' || $category === 'all') {
        foreach ($anorgFiles as $f) {
            $pool[] = [
                'filename' => $f,
                'true_label' => 'anorganik',
                'rel_path' => 'anorganik/' . $f,
                'url' => '../dataset-sampah-organik-anorganik/anorganik/' . rawurlencode($f),
            ];
        }
    }

    $totalPool = count($pool);
    $samples = [];

    if ($totalPool > 0) {
        if ($mode === 'random') {
            $pickCount = min($limit, $totalPool);
            $keys = array_rand($pool, $pickCount);
            if (!is_array($keys)) {
                $keys = [$keys];
            }
            shuffle($keys);
            foreach ($keys as $k) {
                $samples[] = $pool[$k];
            }
        } else {
            $offset = ($page - 1) * $limit;
            $samples = array_slice($pool, $offset, $limit);
        }
    }

    jsonResponse([
        'ok' => true,
        'dataset_dir' => DATASET_DIR,
        'counts' => [
            'organik' => count($orgFiles),
            'anorganik' => count($anorgFiles),
            'total' => count($orgFiles) + count($anorgFiles),
        ],
        'total_filtered' => $totalPool,
        'page' => $page,
        'limit' => $limit,
        'samples' => $samples,
    ]);
} catch (Throwable $e) {
    jsonResponse(['ok' => false, 'error' => $e->getMessage()], 500);
}
