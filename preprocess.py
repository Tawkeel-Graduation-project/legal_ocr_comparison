"""Image preprocessing before OCR (SCRUM-387): deskew, denoise, binarize.

Pillow and numpy only. Each step takes and returns a greyscale PIL image, so
the steps can be tried alone or chained:

    from preprocess import apply
    image = apply(Image.open(path), ["deskew", "denoise", "binarize"])
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# Deskew searches this range of angles (degrees), first coarse then fine.
MAX_ANGLE = 5.0
COARSE_STEP = 0.5
FINE_STEP = 0.1
# Deskew measures the angle on a copy at most this wide, for speed.
DESKEW_WIDTH = 1000


def to_grey(image: Image.Image) -> Image.Image:
    return image.convert("L")


def otsu_threshold(grey: np.ndarray) -> int:
    """The grey level that best splits the pixels into ink and paper (Otsu)."""
    hist = np.bincount(grey.ravel(), minlength=256).astype(float)
    total = hist.sum()
    levels = np.arange(256)
    weight_dark = np.cumsum(hist)
    weight_light = total - weight_dark
    sum_dark = np.cumsum(hist * levels)
    mean_dark = np.divide(sum_dark, weight_dark, out=np.zeros(256), where=weight_dark > 0)
    mean_light = np.divide(
        sum_dark[-1] - sum_dark, weight_light, out=np.zeros(256), where=weight_light > 0
    )
    between = weight_dark * weight_light * (mean_dark - mean_light) ** 2
    return int(np.argmax(between))


def binarize(image: Image.Image) -> Image.Image:
    """Black ink on white paper, with Otsu's global threshold."""
    grey = np.asarray(to_grey(image))
    level = otsu_threshold(grey)
    return Image.fromarray(np.where(grey > level, 255, 0).astype(np.uint8))


def denoise(image: Image.Image) -> Image.Image:
    """A 3x3 median filter: removes speckles, keeps stroke edges."""
    return to_grey(image).filter(ImageFilter.MedianFilter(3))


def _profile_score(ink: Image.Image, angle: float) -> float:
    """How sharp the text lines are after rotating by ``angle``.

    Rows of text and the gaps between them give very uneven row sums when the
    lines are level; the variance of the row sums is highest there.
    """
    rotated = ink.rotate(angle, resample=Image.NEAREST, expand=True, fillcolor=0)
    rows = np.asarray(rotated, dtype=np.float32).sum(axis=1)
    return float(np.var(rows))


def skew_angle(image: Image.Image) -> float:
    """The rotation (degrees, counter-clockwise) that levels the text lines."""
    grey = to_grey(image)
    if grey.width > DESKEW_WIDTH:
        height = round(grey.height * DESKEW_WIDTH / grey.width)
        grey = grey.resize((DESKEW_WIDTH, height))
    # Ink as white on black, so rotation fills with "no ink".
    ink = Image.fromarray(
        np.where(np.asarray(grey) > otsu_threshold(np.asarray(grey)), 0, 255).astype(
            np.uint8
        )
    )
    coarse = np.arange(-MAX_ANGLE, MAX_ANGLE + COARSE_STEP / 2, COARSE_STEP)
    best = max(coarse, key=lambda a: _profile_score(ink, a))
    fine = np.arange(best - COARSE_STEP, best + COARSE_STEP + FINE_STEP / 2, FINE_STEP)
    fine = fine[np.abs(fine) <= MAX_ANGLE + 1e-9]
    return round(float(max(fine, key=lambda a: _profile_score(ink, a))), 2)


def deskew(image: Image.Image) -> Image.Image:
    """Rotate so the text lines are level; the new corners are white."""
    angle = skew_angle(image)
    grey = to_grey(image)
    if abs(angle) < FINE_STEP / 2:
        return grey
    return grey.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)


STEPS = {"deskew": deskew, "denoise": denoise, "binarize": binarize}


def apply(image: Image.Image, steps: list[str]) -> Image.Image:
    """Run the named steps in order; no steps gives the greyscale image."""
    out = to_grey(image)
    for step in steps:
        out = STEPS[step](out)
    return out
