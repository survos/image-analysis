<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

use CV;
use CV\Mat;

final class CodeDetector
{
    public static function detect(Mat $gray): array
    {
        $markers = Straighten::detectAruco($gray);
        $ids = array_column($markers, 'id');
        $entries = [];
        foreach ($markers as $marker) {
            $points = $marker['polygon'];
            [$a, $b] = $points;
            $entries[] = self::entry('ARUCO', (string) $marker['id'], $points) + [
                'center' => ['x' => round($marker['center'][0], 1), 'y' => round($marker['center'][1], 1)],
                'side_px' => round($marker['side_px'], 1),
                'angle_deg' => round(rad2deg(atan2($b[1] - $a[1], $b[0] - $a[0])), 3),
            ];
        }

        // The two QR finders complement each other on densely printed rulers.
        $qr = [];
        foreach ([new CV\QRCodeDetector(), new CV\QRCodeDetectorAruco()] as $detector) {
            [, $texts, $corners] = $detector->detectAndDecodeMulti($gray);
            $polygons = $corners->toArray();
            foreach ($texts as $i => $text) {
                if ('' !== $text && isset($polygons[$i]) && !in_array($text, $qr, true)) {
                    $qr[] = $text;
                    $entries[] = self::entry('QRCODE', $text, $polygons[$i]);
                }
            }
        }
        [, $texts, $types, $corners] = (new CV\barcode\BarcodeDetector())->detectAndDecodeWithType($gray);
        $polygons = $corners->toArray();
        $linear = [];
        foreach ($texts as $i => $text) {
            if ('' !== $text && isset($polygons[$i]) && !in_array($text, $linear, true)) {
                $linear[] = $text;
                $entries[] = self::entry(str_replace('_', '', $types[$i]), $text, $polygons[$i]);
            }
        }
        sort($ids);
        sort($qr, SORT_STRING);
        sort($linear, SORT_STRING);

        return [
            'count' => count($entries), 'entries' => $entries,
            'qr_count' => count($qr), 'qr_codes' => $qr,
            'barcode_count' => count($linear), 'barcode_texts' => $linear,
            'aruco_count' => count($ids), 'aruco_ids' => array_values(array_unique($ids)),
            'image' => ['width' => $gray->cols(), 'height' => $gray->rows()],
            'px_per_mm' => Straighten::pxPerMm($markers),
        ];
    }

    private static function entry(string $type, string $text, array $points): array
    {
        $polygon = array_map(static fn ($p) => ['x' => (int) $p[0], 'y' => (int) $p[1]], $points);
        $x = array_column($polygon, 'x');
        $y = array_column($polygon, 'y');

        return [
            'type' => $type, 'text' => $text, 'polygon' => $polygon,
            'rect' => ['left' => min($x), 'top' => min($y), 'width' => max($x) - min($x), 'height' => max($y) - min($y)],
            'quality' => null, 'orientation' => null,
        ];
    }
}
