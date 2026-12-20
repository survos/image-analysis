<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

use CV;
use CV\Mat;
use Psr\Log\LoggerInterface;

final readonly class ScanProcessor
{
    public function __construct(
        private ImageAnalyzer $analyzer = new ImageAnalyzer(),
        private ScanFiles $files = new ScanFiles(),
        private ?OcrReader $ocr = null,
        private ?LoggerInterface $logger = null,
    ) {
    }

    public function capture(array $data): array
    {
        $framePath = $this->files->path($data['full_frame_key'] ?? null);
        $sidecarPath = $this->files->path($data['sidecar_key'] ?? null);
        if (!str_ends_with($sidecarPath, '.json') || filesize($sidecarPath) > 2_000_000) {
            throw new \InvalidArgumentException('Expected a JSON capture sidecar up to 2 MB.');
        }
        $sidecar = json_decode(file_get_contents($sidecarPath), true, flags: JSON_THROW_ON_ERROR);
        if (!is_array($sidecar)) {
            throw new \InvalidArgumentException('Invalid capture sidecar.');
        }
        $frame = $this->read($framePath);
        [$width, $height] = $frame->size();
        $hint = $sidecar['crop_hint'] ?? [];
        [$crop, $source, $x, $y] = $this->crop($frame, is_array($hint) ? $hint : []);
        unset($frame);
        $cropKey = $data['crop_key'] ?? null;
        $thumbKey = $data['thumb_key'] ?? null;
        if (!is_string($cropKey) || !is_string($thumbKey)) {
            throw new \InvalidArgumentException('crop_key and thumb_key are required.');
        }
        $this->files->writePair([$framePath, $sidecarPath], $cropKey, $thumbKey,
            self::jpeg($crop), self::jpeg($this->analyzer->downscale($crop, 512), 85));

        $analysis = $this->analyze($crop, ($data['ocr'] ?? 'small') !== 'none');
        $markers = $codes = [];
        foreach ($analysis['codes']['entries'] as $entry) {
            if ('ARUCO' === $entry['type']) {
                $markers[] = $entry;
            } else {
                $codes[] = $entry;
            }
        }

        return [
            'ok' => true, 'crop_key' => $cropKey, 'thumb_key' => $thumbKey, 'crop_source' => $source,
            'deskew_deg' => 'quad' === $source ? (float) ($hint['deskew_deg'] ?? 0) : 0.0,
            'crop_rect' => ['x' => $x, 'y' => $y, 'w' => $crop->cols(), 'h' => $crop->rows(),
                'native_width' => $width, 'native_height' => $height],
            'type_candidates' => $analysis['type_candidates'], 'people_likely' => $analysis['people_likely'],
            'detections' => ['aruco' => $sidecar['aruco'] ?? $markers, 'barcodes' => $sidecar['barcodes'] ?? $codes,
                'orientation_codes' => $sidecar['orientation_codes'] ?? []],
            'ocr' => $analysis['ocr'],
            'ocr_text' => ($analysis['ocr']['mean_confidence'] ?? 0) >= 35 ? $analysis['ocr']['text'] : '',
        ] + self::summary($analysis);
    }

    private function crop(Mat $frame, array $hint): array
    {
        [$w, $h] = $frame->size();
        $points = [];
        if (is_array($hint['quad'] ?? null) && 4 === count($hint['quad'])) {
            foreach ($hint['quad'] as $p) {
                if (!is_numeric($p['x'] ?? null) || !is_numeric($p['y'] ?? null)
                    || $p['x'] < 0 || $p['y'] < 0 || $p['x'] > $w || $p['y'] > $h) {
                    break;
                }
                $points[] = [(float) $p['x'], (float) $p['y']];
            }
        }
        if (4 === count($points) && CV\isContourConvex(Mat::fromArray($points, CV\CV_32F))) {
            return [Straighten::warp($frame, $points), 'quad', (int) min(array_column($points, 0)), (int) min(array_column($points, 1))];
        }
        $x = max(0, min($w - 1, (int) ($hint['x'] ?? 0)));
        $y = max(0, min($h - 1, (int) ($hint['y'] ?? 0)));
        $cw = min($w - $x, (int) ($hint['w'] ?? 0));
        $ch = min($h - $y, (int) ($hint['h'] ?? 0));
        if ($cw >= 100 && $ch >= 100) {
            return [$frame->roi($x, $y, $cw, $ch), 'hint', $x, $y];
        }
        $rect = $this->analyzer->outline($frame)['rect'] ?? null;
        if ($rect && $rect['width'] && $rect['height']) {
            return [$frame->roi($rect['left'], $rect['top'], $rect['width'], $rect['height']),
                'redetected', $rect['left'], $rect['top']];
        }

        return [$frame, 'full_frame', 0, 0];
    }

    /** Uploaded pairs are returned inline. Shared scans write to explicit derivative keys. */
    public function pair(array $data, ?array $uploads = null): array
    {
        $paths = $uploads ?? [
            $this->files->path($data['front_path'] ?? null),
            $this->files->path($data['back_path'] ?? null),
        ];
        $a = $this->read($paths[0]);
        $front = PhotoScan::detect($a);
        $b = $this->read($paths[1]);
        $back = PhotoScan::detect($b);
        if (!$front && !$back) {
            return ['ok' => false, 'reason' => 'no_rect_detected'];
        }
        $front ??= $back;
        $back ??= $front;
        if ($front['area_ratio'] < $back['area_ratio'] / 2) {
            $back = $front;
        } elseif ($back['area_ratio'] < $front['area_ratio'] / 2) {
            $front = $back;
        }
        $a = Straighten::cropRect($a, [$front['center'], $front['size'], $front['angle']], 12);
        $b = Straighten::cropRect($b, [$back['center'], $back['size'], $back['angle']], 12);
        $result = ['ok' => true, 'rect' => $front, 'back_rect' => $back,
            'front_size' => ['width' => $a->cols(), 'height' => $a->rows()],
            'back_size' => ['width' => $b->cols(), 'height' => $b->rows()]];
        if (null === $uploads) {
            $out = $data['front_out'] ?? null;
            $reverse = $data['back_out'] ?? null;
            if (!is_string($out) || !is_string($reverse)) {
                throw new \InvalidArgumentException('Specify front_out and back_out JPEG keys.');
            }
            $this->files->writePair($paths, $out, $reverse, self::jpeg($a), self::jpeg($b));
            $result += ['front_path' => $out, 'back_path' => $reverse];
        } elseif (filter_var($data['include_images'] ?? true, FILTER_VALIDATE_BOOL)) {
            $result += ['front_jpeg_base64' => base64_encode(self::jpeg($a)), 'back_jpeg_base64' => base64_encode(self::jpeg($b))];
        }
        if (filter_var($data['run_analysis'] ?? true, FILTER_VALIDATE_BOOL)) {
            $read = ($data['ocr'] ?? 'small') !== 'none';
            $result['analysis'] = [
                'front' => self::summary($this->analyze($a, $read)),
                'back' => self::summary($this->analyze($b, $read)),
            ];
        }

        return $result;
    }

    private function read(string $path): Mat
    {
        ScanFiles::validateImage($path);
        $image = CV\imread($path);
        if ($image->empty()) {
            throw new \UnexpectedValueException('Cannot decode scan.');
        }

        return $image;
    }

    private static function jpeg(Mat $image, int $quality = 90): string
    {
        [$ok, $bytes] = CV\imencode('.jpg', $image, [CV\IMWRITE_JPEG_QUALITY, $quality]);
        if (!$ok) {
            throw new \RuntimeException('JPEG encoding failed.');
        }

        return $bytes;
    }

    public function analyze(Mat $crop, bool $read, string $name = 'crop.jpg', ?int $faces = null): array
    {
        $ocr = ['performed' => false, 'mean_confidence' => null, 'word_count' => null,
            'reason' => $read ? 'not_configured' : 'disabled'];
        if ($read && $this->ocr?->isConfigured()) {
            try {
                $reading = $this->ocr->read(self::jpeg($this->analyzer->downscale($crop, 2400), 92));
                $ocr = [
                    'performed' => true, 'provider' => $reading->source, 'text' => $reading->text,
                    'mean_confidence' => null === $reading->confidence ? null : round($reading->confidence * 100, 2),
                    'word_count' => count(preg_split('/\s+/u', $reading->text, flags: PREG_SPLIT_NO_EMPTY)),
                    'char_count' => mb_strlen(preg_replace('/\W+/u', '', $reading->text)),
                    'line_count' => $reading->lineCount,
                ];
            } catch (\Exception $e) {
                $ocr['reason'] = 'unavailable';
                $this->logger?->warning('Scan OCR failed during cropping.', ['exception' => $e]);
            }
        }

        return $this->analyzer->measure($crop, $name, $faces, $ocr);
    }

    private static function summary(array $analysis): array
    {
        return [
            'type' => $analysis['primary_type'], 'partial' => $analysis['partial'],
            'document_likely' => $analysis['document_likely'], 'photo_likely' => $analysis['photo_likely'],
            'photo_with_text_likely' => $analysis['photo_with_text_likely'],
            'face_count' => $analysis['faces']['count'], 'face_regions' => [],
            'ocr_text' => $analysis['ocr']['text'] ?? '', 'ocr_confidence' => $analysis['ocr']['mean_confidence'],
            'ocr_word_count' => $analysis['ocr']['word_count'],
        ];
    }
}
