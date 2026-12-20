<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

final readonly class OcrReading
{
    /** Confidence is a fraction between 0 and 1, or null when unavailable. */
    public function __construct(
        public string $source,
        public string $text,
        public ?float $confidence,
        public int $lineCount,
    ) {
    }
}
