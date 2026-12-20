<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

/** Scoring rules from ai-tools analysis.py. OCR confidence uses the Tesseract 0–100 scale. */
final class ImageClassifier
{
    public function classify(array $metrics, float $edges, int $components, ?array $visual, int $codes,
        ?int $faces = null, int $people = 0, ?array $ocr = null): array
    {
        $area = $metrics['document_area_ratio'];
        $color = $metrics['colorfulness'];
        $photo = $color >= 18 || $metrics['saturation_mean'] >= 45;
        $words = $ocr['word_count'] ?? 0;
        $chars = $ocr['char_count'] ?? 0;
        $confidence = $ocr['mean_confidence'] ?? 0;
        $performed = $ocr['performed'] ?? false;
        $readable = $performed && $confidence >= 35 && $words >= 3 && $chars >= 10;
        $text = $readable || (($visual['likely'] ?? false) && !$photo);
        $possible = $readable || ($visual['possible'] ?? false);
        $typed = $performed && $text && $confidence >= 55 && $words >= 4;
        $handwritten = $performed && $chars >= 6 && $chars <= 180 && $words >= 2
            && ($ocr['line_count'] ?? 0) <= 12 && $confidence > 0 && $confidence < 35 && !$photo && $area >= .2;

        $scores = [];
        $score = static function (string $label, int $points, string $reason) use (&$scores): void {
            $scores[$label] ??= ['label' => $label, 'score' => 0, 'reasons' => []];
            $scores[$label]['score'] += $points;
            $scores[$label]['reasons'][] = $reason;
        };
        if ($area >= .35) {
            $score('document', 2, sprintf('document outline covers %.0f%% of frame', $area * 100));
        }
        if ($readable) {
            $score('document', 2, 'OCR suggests readable text');
            $score('text_page', 2, 'OCR detected multi-word text');
        } elseif ($text) {
            $score('document', 1, 'visual text regions suggest document-like content');
            $score('text_page', 1, 'visual text regions suggest text blocks');
        } elseif ($possible) {
            $score('text_present', 2, 'visual regions suggest some text may be present');
        }
        if ($typed) {
            $score('text_page', 3, 'OCR confidence suggests printed text');
        }
        if ($handwritten) {
            $score('handwritten_note', 4, 'OCR found text with low confidence, which often means handwriting');
            $score('document', 1, 'handwritten text still looks document-like');
        }
        if ($codes > 0) {
            $score('tag_or_label', 4, "found $codes machine-readable code(s)");
            if ($words <= 12) {
                $score('tag_or_label', 1, 'small text footprint matches labels or tags');
            }
        }
        if ($faces > 0) {
            $score('people_photo', 5, "found $faces face(s)");
            $score('photo', 2, 'face detection usually implies a photograph');
        } elseif ($people > 0) {
            $score('people_photo', 3, "found $people person-like region(s)");
            $score('photo', 1, 'person detector suggests a photo');
        }
        if ($color >= 18) {
            $score('photo', 3, sprintf('colorfulness %.1f looks photographic', $color));
            if ($possible) {
                $score('photo_with_text', 3, 'photo-like image with probable text regions');
            }
        } elseif (!$text && $color >= 8) {
            $score('graphic_or_artwork', 2, sprintf('moderate colorfulness %.1f looks visual rather than textual', $color));
        }
        if (!$text && !$codes && $edges < .025 && $components < 25) {
            $score('blank_or_near_blank', 4, 'very low edges and components suggest a blank page or empty image');
        }
        if (!$text && !$faces && !$codes && $edges >= .02 && $edges <= .18) {
            $score('graphic_or_artwork', 1, sprintf('edge density %.3f fits graphics or artwork', $edges));
        }

        $candidates = array_values($scores);
        usort($candidates, static fn ($a, $b) => ($b['score'] <=> $a['score']) ?: strcmp($a['label'], $b['label']));

        return [
            'primary_type' => $candidates[0]['label'] ?? 'unknown',
            'type_candidates' => $candidates,
            'document_likely' => isset($scores['document']) || isset($scores['text_page']) || isset($scores['handwritten_note']),
            'photo_likely' => isset($scores['photo']),
            'photo_with_text_likely' => isset($scores['photo_with_text']),
            'people_likely' => $faces > 0 || $people > 0,
            'tag_like' => isset($scores['tag_or_label']),
            'graphic_likely' => isset($scores['graphic_or_artwork']),
            'blank_likely' => isset($scores['blank_or_near_blank']),
            'has_text_likely' => $text,
            'possible_text_likely' => $possible,
            'typed_likely' => $typed,
            'handwritten_likely' => $handwritten,
        ];
    }
}
