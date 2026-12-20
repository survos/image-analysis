<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

use CV;
use CV\Mat;

final readonly class ImageAnalyzer
{
    public function __construct(private ImageClassifier $classifier = new ImageClassifier())
    {
    }

    public function analyze(string $file, ?int $faces = null, ?array $ocr = null): array
    {
        if (!extension_loaded('opencv')) {
            throw new \RuntimeException('Install the opencv PHP extension to analyze images.');
        }
        if (!is_file($file) || !is_readable($file)) {
            throw new \InvalidArgumentException("Unreadable image: $file");
        }
        $image = CV\imread($file);
        if ($image->empty()) {
            throw new \InvalidArgumentException("Cannot decode image: $file");
        }

        return $this->measure($image, basename($file), $faces, $ocr);
    }

    public function measure(Mat $image, string $name, ?int $faces = null, ?array $ocr = null): array
    {
        $image = $this->downscale($image, 1600);
        [$width, $height] = $image->size();
        $gray = CV\cvtColor($image, CV\COLOR_BGR2GRAY);
        $edges = round(CV\countNonZero(CV\Canny($gray, 80, 180)) / $gray->total(), 4);
        $components = $this->components($gray);
        $outline = $this->outline($image);
        $rect = $outline['rect'] ?? null;
        $metrics = [
            'document_area_ratio' => $rect ? round($rect['width'] * $rect['height'] / $gray->total(), 4) : 0.0,
            'colorfulness' => $this->colorfulness($image),
            'brightness_mean' => round(CV\mean($gray)[0], 2),
            'saturation_mean' => round(CV\mean(CV\cvtColor($image, CV\COLOR_BGR2HSV))[1], 2),
            'focus_variance' => round(CV\meanStdDev(CV\Laplacian($gray, CV\CV_64F))[1]->at(0, 0) ** 2, 2),
        ];
        $visual = function_exists('CV\mserBoxes') ? $this->textRegions($this->downscale($gray, 1400)) : null;
        $people = function_exists('CV\hogPeople') ? $this->people($image) : null;
        $codes = CodeDetector::detect($gray);

        return [
            'ok' => true, 'partial' => null === $visual || null === $people, 'file' => $name, 'width' => $width, 'height' => $height,
            'metrics' => $metrics, 'document_outline' => $outline,
            'edge_density' => $edges, 'component_count' => $components,
            'visual_text' => $visual, 'codes' => $codes, 'ocr' => $ocr ?? ['performed' => false],
            'faces' => ['available' => null !== $faces, 'count' => $faces],
            'people' => ['available' => null !== $people, 'regions' => $people],
        ] + $this->classifier->classify($metrics, $edges, $components, $visual, $codes['count'],
            $faces, count($people ?? []), $ocr);
    }

    public function downscale(Mat $image, int $limit): Mat
    {
        [$w, $h] = $image->size();
        $scale = $limit / max($w, $h);

        return $scale >= 1 ? $image : CV\resize($image, [max(1, (int) ($w * $scale)), max(1, (int) ($h * $scale))], 0, 0, CV\INTER_AREA);
    }

    private function components(Mat $gray): int
    {
        [, $binary] = CV\threshold(CV\GaussianBlur($gray, [5, 5], 0), 0, 255, CV\THRESH_BINARY_INV | CV\THRESH_OTSU);
        [$count, , $stats] = CV\connectedComponentsWithStats($binary, 8);
        $significant = 0;
        for ($i = 1; $i < $count; ++$i) {
            if ($stats->at($i, CV\CC_STAT_AREA) >= 12) {
                ++$significant;
            }
        }

        return $significant;
    }

    private function colorfulness(Mat $image): float
    {
        // Keep the half-intensity steps in yellow minus blue. All reductions run in OpenCV.
        $b = CV\extractChannel($image, 0);
        $g = CV\extractChannel($image, 1);
        $r = CV\extractChannel($image, 2);
        [$rg, $rgStd] = CV\meanStdDev(CV\absdiff($r, $g));
        $yellow = CV\addWeighted($r, .5, $g, .5, 0, CV\CV_32F);
        [$yb, $ybStd] = CV\meanStdDev(CV\absdiff($yellow, $b->convertTo(CV\CV_32F)));

        return round(hypot($rgStd->at(0, 0), $ybStd->at(0, 0)) + .3 * hypot($rg->at(0, 0), $yb->at(0, 0)), 2);
    }

    public function outline(Mat $image): ?array
    {
        if (min($image->size()) < 4) {
            return null;
        }
        $small = CV\resize($image, [0, 0], .25, .25, CV\INTER_AREA);
        $gray = CV\GaussianBlur(CV\cvtColor($small, CV\COLOR_BGR2GRAY), [11, 11], 0);
        $closed = CV\morphologyEx($gray, CV\MORPH_CLOSE, CV\getStructuringElement(CV\MORPH_RECT, [9, 9]));
        $edges = CV\dilate(CV\Canny($closed, 50, 150), new Mat(), [-1, -1], 2);
        [$contours] = CV\findContours($edges, CV\RETR_EXTERNAL, CV\CHAIN_APPROX_SIMPLE);
        $best = null;
        $bestArea = 0;
        foreach ($contours as $curve) {
            $area = CV\contourArea($curve);
            if ($area < $image->total() * .05 / 16 || $area <= $bestArea) {
                continue;
            }
            $polygon = CV\approxPolyDP($curve, .02 * CV\arcLength($curve, true), true);
            if ($polygon->total() >= 4) {
                $best = $polygon;
                $bestArea = $area;
            }
        }
        if (!$best) {
            return null;
        }
        $points = [];
        for ($i = 0; $i < $best->rows(); ++$i) {
            $points[] = ['x' => 4 * $best->at($i, 0), 'y' => 4 * $best->at($i, 0, 1)];
        }
        $x = array_column($points, 'x');
        $y = array_column($points, 'y');

        return ['rect' => ['left' => min($x), 'top' => min($y), 'width' => max($x) - min($x),
            'height' => max($y) - min($y)], 'polygon' => $points];
    }

    private function textRegions(Mat $gray): array
    {
        $boxes = min($gray->size()) < 3 ? [] : CV\mserBoxes($gray, 5, 30, 2500);
        $maxArea = max(2500, intdiv($gray->total(), 40));
        $maxHeight = max(90, intdiv($gray->rows(), 5));
        $kept = [];
        $area = 0;
        foreach ($boxes as [$x, $y, $w, $h]) {
            if ($w * $h < 30 || $w * $h > $maxArea || $w < 3 || $h < 6 || $h > $maxHeight
                || $w / $h < .15 || $w / $h > 12) {
                continue;
            }
            $kept[] = [$x, $y, $h];
            $area += $w * $h;
        }
        usort($kept, static fn ($a, $b) => ($a[1] <=> $b[1]) ?: ($a[0] <=> $b[0]));
        $lines = [];
        foreach ($kept as [, $y, $h]) {
            $center = $y + $h / 2;
            foreach ($lines as $i => [$cy, $height, $count]) {
                if (abs($center - $cy) <= max(10, $height * 1.2)) {
                    $lines[$i] = [($cy * $count + $center) / ($count + 1), max($height, $h), $count + 1];
                    continue 2;
                }
            }
            $lines[] = [$center, $h, 1];
        }
        $dense = count(array_filter($lines, static fn ($line) => $line[2] >= 4));

        return ['region_count' => count($kept), 'line_count' => count($lines), 'dense_line_count' => $dense,
            'area_ratio' => round(min(1, $area / $gray->total()), 4),
            'possible' => count($kept) >= 8 && $dense > 0, 'likely' => count($kept) >= 18 && $dense > 0];
    }

    private function people(Mat $image): array
    {
        $small = $this->downscale($image, 900);
        $sx = $image->cols() / $small->cols();
        $sy = $image->rows() / $small->rows();
        [$boxes, $weights] = CV\hogPeople($small);
        $regions = [];
        foreach ($boxes as $i => [$x, $y, $w, $h]) {
            $confidence = round($weights[$i], 3);
            if ($confidence >= .45) {
                $regions[] = ['left' => (int) ($x * $sx), 'top' => (int) ($y * $sy),
                    'width' => (int) ($w * $sx), 'height' => (int) ($h * $sy), 'confidence' => $confidence];
            }
        }
        usort($regions, static fn ($a, $b) => $a <=> $b);

        return $regions;
    }
}
