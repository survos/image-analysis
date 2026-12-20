<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis\Tests;

use PHPUnit\Framework\TestCase;
use Survos\ImageAnalysis\ImageAnalyzer;
use Survos\ImageAnalysis\ImageClassifier;

final class ImageAnalysisTest extends TestCase
{
    private const array PAGE = ['document_area_ratio' => .6, 'colorfulness' => 1, 'saturation_mean' => 0];

    public function testScoringAndAlphabeticalTieBreak(): void
    {
        $classifier = new ImageClassifier();
        $result = $classifier->classify(['colorfulness' => 18] + self::PAGE, .04, 100,
            ['likely' => true, 'possible' => true], 0);
        self::assertSame('photo', $result['primary_type']);
        self::assertSame(['photo', 'photo_with_text', 'document', 'text_present', 'graphic_or_artwork'],
            array_column($result['type_candidates'], 'label'));
        self::assertFalse($result['has_text_likely']);
        self::assertTrue($result['possible_text_likely']);
        self::assertSame('people_photo', $classifier->classify(self::PAGE, .04, 100, null, 0, 1)['primary_type']);
        self::assertSame('tag_or_label', $classifier->classify(self::PAGE, .04, 100, null, 1)['primary_type']);
    }

    public function testOcrConfidenceBoundaries(): void
    {
        $ocr = ['performed' => true, 'word_count' => 4, 'char_count' => 20, 'line_count' => 1];
        foreach ([34 => 'handwritten_note', 35 => 'document', 55 => 'text_page'] as $confidence => $label) {
            $result = (new ImageClassifier())->classify(self::PAGE, .1, 100, null, 0,
                ocr: $ocr + ['mean_confidence' => $confidence]);
            self::assertSame($label, $result['primary_type']);
        }
    }

    public function testBlankImage(): void
    {
        if (!extension_loaded('opencv')) {
            self::markTestSkipped('OpenCV required');
        }
        $path = tempnam(sys_get_temp_dir(), 'image-analysis');
        try {
            file_put_contents($path, "P5\n200 200\n255\n".str_repeat("\xff", 40000));
            $result = (new ImageAnalyzer(new ImageClassifier()))->analyze($path);
            self::assertSame('blank_or_near_blank', $result['primary_type']);
            self::assertSame(0, $result['component_count']);
            self::assertSame(255.0, $result['metrics']['brightness_mean']);
            self::assertSame(0.0, $result['metrics']['colorfulness']);
            self::assertSame(0.0, $result['metrics']['focus_variance']);
            self::assertNull($result['faces']['count']);
        } finally {
            unlink($path);
        }
    }
}
