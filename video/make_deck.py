#!/usr/bin/env python3
"""Build the complete 22-slide VirtualTripod_IJCV.pptx with 9 embedded dynamic videos."""
from __future__ import annotations

from pptx import Presentation
import deck_helpers as H
from deck_slides_a import build_part_a
from deck_slides_b import build_part_b


def main():
    prs = Presentation()
    prs.slide_width = H.W
    prs.slide_height = H.H
    total = 22
    build_part_a(prs, total=total)
    build_part_b(prs, total=total)
    out = H.HERE / "VirtualTripod_IJCV.pptx"
    prs.save(out)
    H.save_video_rects()
    print(f"WROTE {out} ({len(prs.slides)} slides, {len(H.VIDEO_SLIDE_RECTS)} embedded dynamic videos)")


if __name__ == "__main__":
    main()
