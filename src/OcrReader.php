<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

interface OcrReader
{
    public function isConfigured(): bool;

    /** JPEG input scaled to at most 2400 px on the long edge. */
    public function read(string $jpeg): OcrReading;
}
