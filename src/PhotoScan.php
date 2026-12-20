<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

use CV;
use CV\Mat;

/** Duplex scanner geometry from ai-tools cv/photo_scan.py. */
final class PhotoScan
{
    public static function detect(Mat $frame): ?array
    {
        $gray = CV\cvtColor($frame, CV\COLOR_BGR2GRAY);
        [, $mask] = CV\threshold($gray, 15, 255, CV\THRESH_BINARY);
        [$x, $y, $w, $h] = CV\boundingRect($mask);
        if (!$w || !$h) {
            return null;
        }
        $edges = CV\Canny($gray->roi($x, $y, $w, $h), 40, 120);
        $margin = max(5, intdiv(min($w, $h), 200));
        $rows = self::extent($edges, 1, $w, $margin);
        $cols = self::extent($edges, 0, $h, $margin);
        if ($rows && $cols && $rows[1] * $cols[1] < .9 * $w * $h) {
            $x += $cols[0];
            $y += $rows[0];
            $w = $cols[1];
            $h = $rows[1];
            $edges = CV\Canny($gray->roi($x, $y, $w, $h), 40, 120);
        }
        $ratio = $w * $h / $frame->total();
        if ($ratio < .02) {
            return null;
        }

        // Only the border should vote for page tilt. Interior lines can be longer.
        $band = max(30, intdiv(min($w, $h), 15));
        if (min($w, $h) > 2 * $band) {
            CV\rectangle($edges, [$band, $band], [$w - $band - 1, $h - $band - 1], 0, -1);
        }
        $lines = CV\HoughLinesP($edges, 1, M_PI / 720, 80, intdiv(min($w, $h), 4), 15);
        $votes = [];
        foreach ($lines->toArray() as [$x1, $y1, $x2, $y2]) {
            $dx = $x2 - $x1;
            $dy = $y2 - $y1;
            if (0 !== $dx) {
                $angle = fmod(rad2deg(atan2($dy, $dx)) + 180, 90);
                $votes[] = [hypot($dx, $dy), $angle > 45 ? $angle - 90 : $angle];
            }
        }
        usort($votes, static fn ($a, $b) => $b[0] <=> $a[0]);
        $top = array_slice($votes, 0, max(3, intdiv(count($votes), 10)));
        $angle = $top ? Straighten::median(array_column($top, 1)) : 0.0;
        $c = abs(cos(deg2rad($angle)));
        $s = abs(sin(deg2rad($angle)));
        $denominator = $c ** 2 - $s ** 2;
        $size = abs($denominator) < 1e-6 ? [$w, $h] : [
            abs(($w * $c - $h * $s) / $denominator),
            abs(($h * $c - $w * $s) / $denominator),
        ];

        return ['center' => [$x + $w / 2, $y + $h / 2], 'size' => $size, 'angle' => $angle, 'area_ratio' => $ratio];
    }

    /** Start and length of rows or columns with more than 1% edge pixels. */
    private static function extent(Mat $edges, int $axis, int $length, int $margin): ?array
    {
        $sums = CV\reduce($edges, $axis, CV\REDUCE_SUM, CV\CV_32S);
        $threshold = max(1, (int) ($length * 255 * .01));
        $start = null;
        for ($i = 0; $i < $sums->total(); ++$i) {
            if ($sums->at($axis ? $i : 0, $axis ? 0 : $i) > $threshold) {
                $start ??= max(0, $i - $margin);
                $end = min($sums->total(), $i + $margin + 1);
            }
        }

        return null === $start ? null : [$start, $end - $start];
    }
}
