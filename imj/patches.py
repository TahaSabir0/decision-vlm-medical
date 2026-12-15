"""Runtime patches on top of OneJev + serve.patch, applied before any model loads. Nothing here edits
OneJev's files; every patch is a wrapper installed by `install()`.

1. Image budget = arm A's. The baseline pre-resizes each image with PIL to at most 589,824 pixels (768²,
   int rounding; its cap_pixels, mirroring LLaMA-Factory's mm_plugin), then the
   processor applies its own smart_resize. We do the same: train.mm.load_media caps the images and
   TokenCounter.image_tokens counts the capped size, so planned lengths stay exact.
2. Blank-image control (probe only): every image is replaced by a mid-gray image of the same
   capped size, so the token layout is identical and only the pixels are gone.
"""
from __future__ import annotations

import math
import os

IMAGE_MAX_PIXELS = 589824
_INSTALLED = False


def capped_size(w: int, h: int, max_pixels: int = IMAGE_MAX_PIXELS) -> tuple[int, int]:
    """(w, h) after the baseline's cap_pixels (same float math and int truncation)."""
    if max_pixels and w * h > max_pixels:
        f = math.sqrt(max_pixels / (w * h))
        return max(1, int(w * f)), max(1, int(h * f))
    return w, h


def install(blank_images: bool = False) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from PIL import Image

    from train import mm

    def load_media(media):
        if any(m["type"] != "image" for m in media):
            raise ValueError("ImageMedJev rows carry images only")
        images = []
        for m in media:
            with Image.open(mm.MM_ROOT / m["path"]) as im:
                im = im.convert("RGB")
                w, h = capped_size(*im.size)
                if (w, h) != im.size:
                    im = im.resize((w, h))  # PIL default resample, as the baseline's cap_pixels
                if blank_images:
                    im = Image.new("RGB", (w, h), (128, 128, 128))
                images.append(im)
        return images, [], []

    orig_tokens = mm.TokenCounter.image_tokens

    def image_tokens(self, h: int, w: int) -> int:
        cw, ch = capped_size(int(w), int(h))
        return orig_tokens(self, ch, cw)

    mm.load_media = load_media
    mm.TokenCounter.image_tokens = image_tokens
    os.environ.setdefault("QEV_MM_ROOT", "/")
    mm.set_root("/")  # deck media paths are absolute
    _INSTALLED = True
