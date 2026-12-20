# survos/image-analysis

Install survos/opencv-php built against OpenCV 5.1 with ArUco. Optional HOG and MSER detectors improve classification. Missing detectors are reported in the analysis. Supply face counts from a separate detector when available.

```php
use Survos\ImageAnalysis\{ImageAnalyzer, ScanProcessor, Straighten};

$report = (new ImageAnalyzer())->analyze($file, faces: null);
$markers = Straighten::readMarkers(file_get_contents($file));
$upright = Straighten::fromBytes(file_get_contents($file));
$pair = (new ScanProcessor())->pair(['include_images' => false], [$front, $back]);
```

The path arguments above are trusted local paths. For capture and shared-file pair requests inject ScanFiles with a dedicated scan root and use relative keys. To enable OCR inject an OcrReader. No HTTP, database or message broker is required.
