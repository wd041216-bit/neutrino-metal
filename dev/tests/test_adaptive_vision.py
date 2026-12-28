#!/usr/bin/env python3
"""Unit tests for adaptive Inkling-2-Mini visual token budget in server/images.py."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server import images  # noqa: E402
from server.chat_messages import media_details, media_part, media_urls  # noqa: E402


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_smooth_gradient(w: int = 2000, h: int = 2000) -> Image.Image:
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    r = np.broadcast_to(x, (h, w))
    g = np.broadcast_to(y, (h, w))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), "RGB")


def make_dense_ocr_page(w: int = 2000, h: int = 2000) -> Image.Image:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(20, h - 20, 24):
        for x in range(20, w - 40, 14):
            draw.rectangle([x, y, x + 7, y + 12], fill=(0, 0, 0))
    return img


def main() -> int:
    smooth = make_smooth_gradient()
    dense = make_dense_ocr_page()
    s_score = images.image_complexity_score(smooth)
    d_score = images.image_complexity_score(dense)
    assert s_score < 0.08, f"smooth image score too high: {s_score}"
    assert d_score >= 0.18, f"dense OCR score too low: {d_score}"

    smooth_b = png_bytes(smooth)
    dense_b = png_bytes(dense)

    p_auto_smooth = images.prepare_inkling(smooth_b, detail="auto", image_count=1, budget_mode="auto")
    p_auto_dense = images.prepare_inkling(dense_b, detail="auto", image_count=1, budget_mode="auto")
    p_low = images.prepare_inkling(dense_b, detail="low", image_count=1, budget_mode="auto")
    p_high = images.prepare_inkling(smooth_b, detail="high", image_count=1, budget_mode="auto")
    p_fixed = images.prepare_inkling(smooth_b, detail="auto", image_count=1, budget_mode="fixed")
    p_multi = images.prepare_inkling(dense_b, detail="auto", image_count=4, budget_mode="auto")

    assert p_auto_smooth.tokens <= 576, f"smooth auto tokens={p_auto_smooth.tokens} > 576"
    assert p_auto_dense.tokens >= 1024, f"dense auto tokens={p_auto_dense.tokens} < 1024"
    assert p_auto_dense.tokens > p_auto_smooth.tokens, "dense image should receive more tokens than smooth"
    assert p_low.tokens <= 256, f"detail=low tokens={p_low.tokens} > 256"
    assert p_high.tokens > 2048, f"detail=high tokens={p_high.tokens} expected full budget"
    assert p_fixed.tokens == p_high.tokens, "budget_mode=fixed must match detail=high"
    assert p_multi.tokens <= images.max_patches(images.MAX_PIXELS) // 16, (
        f"4-image shared cap failed: {p_multi.tokens}"
    )
    assert p_multi.tokens >= 256, f"multi-image floor violated: {p_multi.tokens}"

    # Cache keys must separate detail, image_count, and budget_mode.
    url = "data:image/png;base64," + base64.b64encode(dense_b).decode("ascii")
    cache = images.ImageCache(images.prepare_inkling, images.MAX_PIXELS, budget_mode="auto")
    d_low = cache.describe(url, detail="low", image_count=1)
    d_auto = cache.describe(url, detail="auto", image_count=1)
    assert d_low.tokens <= 256 and d_auto.tokens >= 1024 and d_low.tokens != d_auto.tokens

    # chat_messages detail plumbing.
    msgs = [
        {"role": "user", "content": [media_part(url, "image_url", "low"), media_part(url, "image_url", "auto")]}
    ]
    assert len(media_urls(msgs, "image_url")) == 2
    assert media_details(msgs, "image_url") == ["low", "auto"]

    print(
        f"adaptive vision PASS: smooth={p_auto_smooth.tokens} tok (score={s_score:.3f}), "
        f"dense={p_auto_dense.tokens} tok (score={d_score:.3f}), low={p_low.tokens}, "
        f"high={p_high.tokens}, multi4={p_multi.tokens}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
