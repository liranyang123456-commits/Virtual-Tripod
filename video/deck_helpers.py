#!/usr/bin/env python3
"""Layout, table, KPI card, and embedded-video helpers for VirtualTripod_IJCV.pptx."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from PIL import Image
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
CLIPS = HERE / "clips"
POSTERS = HERE / "posters"
FF = imageio_ffmpeg.get_ffmpeg_exe()

# Restrained light academic pearl & ice-blue palette (non-intrusive chrome)
NAVY = RGBColor(0x16, 0x2B, 0x49)
BLUE = RGBColor(0x2B, 0x5D, 0x93)
HEADER_BG = RGBColor(0xEA, 0xF2, 0xFA)
TH_BG = RGBColor(0xDC, 0xEA, 0xF7)
ICE = RGBColor(0xEE, 0xF5, 0xFC)
ICE_DARK = RGBColor(0xD8, 0xE6, 0xF5)
BORDER = RGBColor(0xC6, 0xD8, 0xEB)
BEZEL_BORDER = RGBColor(0x8E, 0xB3, 0xD8)
INK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW_ALT = RGBColor(0xF6, 0xF9, 0xFD)
BG_SOFT = RGBColor(0xFA, 0xFC, 0xFE)

W = Inches(13.333)
H = Inches(7.5)

# Track exact video viewport coordinates (in 1920x1080 pixels) per 1-based slide index
VIDEO_SLIDE_RECTS: dict[int, dict] = {}


def to_px_rect(x, y, w, h) -> tuple[int, int, int, int]:
    sx = 1920.0 / float(W)
    sy = 1080.0 / float(H)
    rx = int(round(float(x) * sx)) // 2 * 2
    ry = int(round(float(y) * sy)) // 2 * 2
    rw = int(round(float(w) * sx)) // 2 * 2
    rh = int(round(float(h) * sy)) // 2 * 2
    return rx, ry, rw, rh


def extract_poster(mp4: Path, t_sec: float = 2.0) -> Path:
    POSTERS.mkdir(exist_ok=True)
    png = POSTERS / (mp4.stem + ".png")
    if mp4.exists():
        subprocess.run(
            [FF, "-y", "-ss", f"{t_sec:.2f}", "-i", str(mp4), "-frames:v", "1", str(png)],
            check=True, capture_output=True,
        )
    return png


def add_rect(slide, x, y, w, h, fill=ICE, border=BORDER, lw=1.0):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = border
        sh.line.width = Pt(lw)
    return sh


def add_text(slide, x, y, w, h, text: str, size=14.0, color=INK, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ln
        p.alignment = align
        p.font.name = "Calibri"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
    return tb


def add_header(slide, section_tag: str, title: str, idx: int, total: int = 22):
    add_rect(slide, 0, 0, W, H, fill=BG_SOFT, border=None)
    add_rect(slide, 0, 0, W, Inches(0.84), fill=HEADER_BG, border=None)
    add_rect(slide, 0, Inches(0.84), W, Inches(0.04), fill=BLUE, border=None)
    add_text(slide, Inches(0.42), Inches(0.06), Inches(9.5), Inches(0.24),
             section_tag.upper(), size=10.8, color=BLUE, bold=True)
    add_text(slide, Inches(0.42), Inches(0.29), Inches(12.4), Inches(0.50),
             title, size=22.5, color=NAVY, bold=True)
    add_rect(slide, 0, Inches(7.10), W, Inches(0.40), fill=ICE, border=None)
    add_rect(slide, 0, Inches(7.10), W, Inches(0.015), fill=BORDER, border=None)
    add_text(slide, Inches(0.42), Inches(7.15), Inches(10.8), Inches(0.28),
             "Virtual Tripod  |  Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation for Aerial MOT",
             size=10.6, color=MUTED)
    add_text(slide, Inches(11.7), Inches(7.15), Inches(1.2), Inches(0.28),
             f"{idx} / {total}", size=11.0, color=NAVY, bold=True, align=PP_ALIGN.RIGHT)


def add_kpis(slide, items: list[tuple[str, str]], y=Inches(1.02), h=Inches(0.80)):
    n = len(items)
    gap = Inches(0.16)
    cw = (W - Inches(0.84) - gap * (n - 1)) / n
    for i, (val, desc) in enumerate(items):
        x = Inches(0.42) + i * (cw + gap)
        add_rect(slide, x, y, cw, h, fill=ICE, border=BORDER, lw=1.0)
        add_rect(slide, x, y, Inches(0.06), h, fill=BLUE, border=None)
        add_text(slide, x + Inches(0.14), y + Inches(0.04), cw - Inches(0.18), Inches(0.38),
                 val, size=19.5, color=NAVY, bold=True)
        add_text(slide, x + Inches(0.14), y + Inches(0.43), cw - Inches(0.18), Inches(0.34),
                 desc, size=11.5, color=INK)


def add_card(slide, x, y, w, h, heading: str, bullets: list[str], bsize=13.2):
    add_rect(slide, x, y, w, h, fill=WHITE, border=BORDER, lw=1.0)
    add_rect(slide, x, y, w, Inches(0.40), fill=HEADER_BG, border=BORDER, lw=0.8)
    add_text(slide, x + Inches(0.12), y + Inches(0.06), w - Inches(0.24), Inches(0.30),
             heading, size=14.2, color=NAVY, bold=True)
    tb = slide.shapes.add_textbox(x + Inches(0.12), y + Inches(0.46), w - Inches(0.24), h - Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "▪  " + b
        p.font.name = "Calibri"
        p.font.size = Pt(bsize)
        p.font.color.rgb = INK
        p.space_after = Pt(4.5)


def add_fig(slide, fname: str, x, y, w, h, frame=True):
    if frame:
        add_rect(slide, x, y, w, h, fill=WHITE, border=BORDER, lw=0.9)
    pad = Inches(0.06) if frame else 0
    p = FIGS / fname
    iw, ih = Image.open(p).size
    aw, ah = w - 2 * pad, h - 2 * pad
    s = min(aw / iw, ah / ih)
    pw, ph = int(iw * s), int(ih * s)
    slide.shapes.add_picture(str(p), int(x + pad + (aw - pw) / 2), int(y + pad + (ah - ph) / 2), pw, ph)


def add_embedded_video(slide, slide_idx: int, clip_name: str, fallback_fig: str, x, y, w, h,
                       caption_title: str = "", caption_bullets: list[str] | None = None):
    pad = Inches(0.03)
    aw = w - 2 * pad
    vid_h = min(h - 2 * pad, aw * 9.0 / 16.0, h - Inches(1.25))
    vw = min(aw, vid_h * 16.0 / 9.0)
    box_w = vw + 2 * pad
    box_x = x + (w - box_w) * 0.5
    box_h = vid_h + 2 * pad
    add_rect(slide, box_x, y, box_w, box_h, fill=TH_BG, border=BEZEL_BORDER, lw=1.0)
    mp4 = CLIPS / clip_name
    pw, ph = int(vw), int(vid_h)
    vx, vy = int(box_x + pad), int(y + pad)
    if mp4.exists():
        poster = extract_poster(mp4)
        slide.shapes.add_movie(
            str(mp4), vx, vy, pw, ph,
            poster_frame_image=str(poster) if poster.exists() else None,
            mime_type="video/mp4",
        )
        rx, ry, rw, rh = to_px_rect(vx, vy, pw, ph)
        VIDEO_SLIDE_RECTS[slide_idx] = {"clip": clip_name, "rect": [rx, ry, rw, rh]}
    else:
        add_fig(slide, fallback_fig, box_x, y, box_w, box_h, frame=False)
    rem_h = h - box_h - Inches(0.10)
    if rem_h >= Inches(0.95):
        cy = y + box_h + Inches(0.10)
        ct = caption_title or "Live Sequence Reading Guide & Protocol"
        cb = caption_bullets or [
            "Top view shows full UAV field of view; bottom shows 2.4x target close-up, live IDSW, and frame dose d_t.",
            "All compared columns use frozen YOLO11l caches, OSNet-x0.25 embeddings, and official TrackEval rules.",
        ]
        add_card(slide, x, cy, w, rem_h, ct, cb, bsize=11.4)


def add_table(slide, x, y, w, h, rows: list[list[str]], font_size=10.6, col_Ratios=None):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, int(x), int(y), int(w), int(h))
    tb = shape.table
    if col_Ratios is not None:
        tot = sum(col_Ratios)
        for ci, r in enumerate(col_Ratios):
            tb.columns[ci].width = int(w * r / tot)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tb.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            cell.fill.fore_color.rgb = TH_BG if ri == 0 else (ROW_ALT if ri % 2 == 1 else WHITE)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.bold = (ri == 0 or ci == 0)
            p.font.color.rgb = NAVY if (ri == 0 or ci == 0) else INK
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
    return tb


def save_video_rects():
    (HERE / "slide_video_rects.json").write_text(
        json.dumps(VIDEO_SLIDE_RECTS, indent=2), encoding="utf-8"
    )
