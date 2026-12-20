<?php

declare(strict_types=1);

namespace Survos\ImageAnalysis;

use Symfony\Component\Filesystem\Filesystem;

final readonly class ScanFiles
{
    public function __construct(
        private ?string $directory = null,
    ) {
    }

    /** Only relative keys below a dedicated scan mount. No symlink traversal or arbitrary output formats. */
    public function path(mixed $key, bool $output = false): string
    {
        if (!$this->directory || !($root = realpath($this->directory)) || '/' === $root || !is_dir($root)) {
            throw new \LogicException('Configure ScanFiles to a dedicated scan directory.');
        }
        if (!is_string($key) || preg_match('/[\\\\:\x00-\x1F]/', $key)
            || ($output && !preg_match('/\.jpe?g$/iD', $key))) {
            throw new \InvalidArgumentException('Use relative scan keys and JPEG output names.');
        }
        $path = $root;
        foreach (explode('/', $key) as $part) {
            if ('' === $part || '.' === $part || '..' === $part || is_link($path .= '/'.$part)) {
                throw new \InvalidArgumentException('Invalid scan key.');
            }
        }
        if (!$output && (!is_file($path) || !is_readable($path))) {
            throw new \OutOfBoundsException('Scan input not found.');
        }

        return $path;
    }

    public function writePair(array $inputs, string $first, string $second, string $a, string $b): void
    {
        $paths = [$this->path($first, true), $this->path($second, true)];
        if ($paths[0] === $paths[1] || array_intersect($inputs, $paths)) {
            throw new \InvalidArgumentException('Use distinct derivative keys separate from the originals.');
        }
        $fs = new Filesystem();
        $fs->dumpFile($paths[0], $a);
        $fs->dumpFile($paths[1], $b);
    }

    public static function validateImage(string $path): void
    {
        if (filesize($path) > 64 * 1024 * 1024) {
            throw new \LengthException('Image exceeds 64 MiB.');
        }
        self::validateSize(@getimagesize($path));
    }

    public static function validateSize(array|false $size): void
    {
        if (!$size || !$size[0] || !$size[1]) {
            throw new \UnexpectedValueException('Unrecognized image.');
        }
        if ($size[0] * $size[1] > 64_000_000 || max($size[0], $size[1]) > 32000) {
            throw new \LengthException('Image exceeds 64 megapixels or 32000 pixels on one side.');
        }
    }
}
