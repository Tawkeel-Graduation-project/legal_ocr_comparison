"""Effect of preprocessing on OCR accuracy (SCRUM-388).

Runs Tesseract (ara, --psm 6, as in ocr_engines/tesseract_ocr.py) on every
benchmark image with no preprocessing, each step alone, all steps, and a 3-degree tilt with and without deskew, then
scores CER and WER against ground_truth/ with the same metrics and loop
cleanup as ``evaluate.py --clean``.

    python bench_preprocess.py

Writes preprocessing_results.csv (one row per image and variant: edit counts
and lengths, no text) and prints CER/WER per document type. The OCR text goes
to outputs_preprocessing/, which is not committed.

Set TESSERACT_CMD if tesseract.exe is not in the default place, and
TESSDATA_PREFIX to the folder holding ara.traineddata.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import pytesseract
from PIL import Image

from common import find_image, list_names
from evaluation.cleanup import collapse_repeats
from evaluation.metrics import char_errors, word_errors
from preprocess import apply, skew_angle

pytesseract.pytesseract.tesseract_cmd = os.environ.get(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

VARIANTS = {
    "none": None,  # the original file, exactly as the Sprint 0 run read it
    "grey": [],
    "deskew": ["deskew"],
    "denoise": ["denoise"],
    "binarize": ["binarize"],
    "all": ["deskew", "denoise", "binarize"],
    # The same image tilted by TILT degrees, as a phone photo might be, to see
    # whether deskew undoes it (the benchmark images are nearly straight).
    "tilted": [],
    "tilted_deskew": ["deskew"],
}
TILT = 3.0
OUT_DIR = "outputs_preprocessing"
RESULTS = "preprocessing_results.csv"


def ocr(image: Image.Image) -> str:
    return pytesseract.image_to_string(image, lang="ara", config="--psm 6")


def main() -> None:
    rows = []
    for name in list_names():
        ref_path = f"ground_truth/{name}.txt"
        if not os.path.exists(ref_path):
            continue
        ref = open(ref_path, encoding="utf-8").read()
        if not ref.strip():
            continue
        original = Image.open(find_image(name))
        angle = skew_angle(original)
        for variant, steps in VARIANTS.items():
            start = time.perf_counter()
            source = original
            if variant.startswith("tilted"):
                source = original.convert("L").rotate(
                    TILT, resample=Image.BICUBIC, expand=True, fillcolor=255
                )
            image = source if steps is None else apply(source, steps)
            hyp = ocr(image)
            seconds = time.perf_counter() - start
            os.makedirs(f"{OUT_DIR}/{variant}", exist_ok=True)
            with open(f"{OUT_DIR}/{variant}/{name}.txt", "w", encoding="utf-8") as f:
                f.write(hyp)
            clean = collapse_repeats(hyp)
            ce, cn = char_errors(ref, clean)
            we, wn = word_errors(ref, clean)
            rows.append(
                dict(
                    variant=variant,
                    image=name,
                    cls=name.rsplit("_", 1)[0],
                    skew_degrees=angle,
                    char_edits=ce,
                    ref_chars=cn,
                    word_edits=we,
                    ref_words=wn,
                    hyp_chars=len(clean),
                    seconds=round(seconds, 2),
                )
            )
            print(f"{name:<18} {variant:<9} CER {ce / cn:.3f}  WER {we / wn:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS, index=False)
    print_summary(df)


def pooled(df: pd.DataFrame, edits: str, total: str) -> pd.DataFrame:
    """Error rate per variant and type: all edits / all reference length.

    Pooled like the README's CER/WER (Tesseract 0.62 = 3838 / 6215).
    """
    sums = df.groupby(["variant", "cls"])[[edits, total]].sum()
    table = (sums[edits] / sums[total]).unstack("cls")
    overall = df.groupby("variant")[[edits, total]].sum()
    table["all_images"] = overall[edits] / overall[total]
    return table.reindex(list(VARIANTS)).round(3)


def print_summary(df: pd.DataFrame) -> None:
    print("\nCER by document type (lower is better)")
    print(pooled(df, "char_edits", "ref_chars").to_string())
    print("\nWER by document type (lower is better)")
    print(pooled(df, "word_edits", "ref_words").to_string())


if __name__ == "__main__":
    main()
