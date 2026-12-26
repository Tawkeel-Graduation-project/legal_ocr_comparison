# Preprocessing before OCR (SCRUM-269, 387, 388)

Does cleaning the image before OCR (deskew, denoise, binarize) lower the error rate? Measured on the 9 benchmark images with Tesseract.

## What was built (SCRUM-387)

`preprocess.py`, with Pillow and numpy only:

- **deskew:** finds the angle (within ±5°) where the rows of text are sharpest (row-sum variance), then rotates the page level.
- **denoise:** 3×3 median filter.
- **binarize:** black and white with Otsu's threshold.

`bench_preprocess.py` runs Tesseract 5.4 (`ara`, `--psm 6`, as in `ocr_engines/tesseract_ocr.py`) on every variant. It scores with the same metrics and loop cleanup as `evaluate.py --clean`. Per-image numbers (no text): `preprocessing_results.csv`.

```
pip install pillow numpy pandas pytesseract
python bench_preprocess.py
```

## Results (SCRUM-388), 2026-12-26

CER, pooled like the README (all edits / all reference characters); lower is better.

| Variant | Handwritten | Printed | Tables | All 9 |
|---|---|---|---|---|
| none (original file) | 0.70 | 0.36 | 0.78 | 0.59 |
| grey only | 0.72 | 0.37 | 0.70 | 0.57 |
| deskew | 0.72 | **0.34** | 0.72 | **0.57** |
| denoise | 0.78 | 0.62 | 0.92 | 0.76 |
| binarize | 0.72 | 0.40 | 0.76 | 0.60 |
| all three | 0.75 | 0.58 | 0.94 | 0.75 |
| tilted 3° | 0.81 | 0.40 | 0.70 | 0.60 |
| tilted 3°, then deskew | 0.86 | 0.60 | 0.67 | 0.68 |

WER follows the same pattern (none 0.81, deskew 0.79, denoise 0.87, all three 0.90).

Our "none" (0.59) is a little better than the Sprint 0 Tesseract run (0.62), probably a different Tesseract version or Arabic data. So all variants are compared with this run's own baseline.

## What this shows

- **No step gives a clear gain.** The best, deskew, changes CER from 0.59 to 0.57: within the noise of 9 images. The benchmark pages are almost straight (detected skew at most 0.6°), so there was little to fix.
- **Denoise hurts:** CER 0.59 → 0.76. The median filter wipes out Arabic dots and thin strokes, and these are clean photos and scans with little speckle to remove.
- **Binarize does nothing:** Tesseract already binarizes with Otsu inside.
- **Tilted pages:** deskew found the right angle (−3.0°) on 7 of 9 tilted images. On the large printed page it helped (CER 0.23 → 0.19). It failed badly on the small 600×800 printed page (`printed_arabic_02`): the angle came out at −2.4°, the two rotations blurred the small text, and Tesseract read almost nothing (CER 1.00). That one image explains most of the "tilted, then deskew" row.

**Recommendation:** don't add denoise or binarize to the pipeline. Deskew only for pages that are clearly tilted (more than about 1°), and only on images that are large enough (about 1,500 px wide or more). Don't apply it to every page.

## Limits

- **Tesseract only.** The pipeline uses Chandra OCR 2, which needs a GPU, so it wasn't run here. A vision model may react differently: for example, it may gain more from deskew and less from binarize. These results don't show what preprocessing does for Chandra.
- 9 images, with one result each; a single image can move a class average a lot.
- The tilt was made by rotating the image. A real phone photo also has perspective and uneven light.
