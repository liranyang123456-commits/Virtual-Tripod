"""Build the submission slide deck (16:9) and per-slide PNG renders.

Every number on the slides is copied from the compiled manuscript tables.
Run:  python make_deck.py
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from PIL import Image

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
INK = RGBColor(0x1F, 0x2A, 0x37)
GREY = RGBColor(0x5B, 0x67, 0x75)
ACCENT = RGBColor(0x2B, 0x6C, 0xB0)
BAND = RGBColor(0xEA, 0xF2, 0xFA)

W, H = Inches(13.333), Inches(7.5)

SLIDES = [
    dict(kind="title",
         title="Virtual Tripod",
         sub="Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation\nfor Aerial Multi-Object Tracking",
         authors="Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, Chao Fan",
         affil="Henan University of Technology · Henan Provincial People's Hospital · Beihang University"),
    dict(title="A moving camera breaks tracking by detection",
         fig="fig_teaser_unified.png",
         bullets=["One 15.8 px camera shift: 17 identity switches in a single frame",
                  "Global compensation on the same frame: 0 switches"]),
    dict(title="Compensation helps on VisDrone, not on UAVDT. Why?",
         bullets=["Benchmarks record no camera motion",
                  "Published scores mix trackers, detectors and evaluation code\n(ByteTrack alone: 25.1–52.3 MOTA across six papers)",
                  "Compensators assume every warp is exact and ignore how it enters the box state"]),
    dict(title="Virtual Tripod: measure, isolate, calibrate",
         fig="fig_framework.png",
         bullets=["Pose-free relative dose  ·  paired 10-tracker benchmark  ·  UC-CMC"]),
    dict(title="Ten trackers, one detection cache, official HOTA",
         fig="fig_sota.png", side=True,
         bullets=["VisDrone test-dev: +2.2 to +4.7 HOTA for all 9 compensable trackers",
                  "Gain is in association: AssA +5.1 to +9.2, DetA ≤ +1.9",
                  "Every tracker significant after Holm correction (p ≤ 0.003)",
                  "UAVDT-M: equivalent to zero for 4 of 6 trackers (TOST ±0.5)"]),
    dict(title="Relative dose explains both benchmarks",
         fig="fig_cmc_dose.png",
         bullets=["Switches rise 30× (VisDrone) and 38× (UAVDT) from calm to high relative dose",
                  "Boxes at relative dose ≥ 0.1: 20.4 % on VisDrone, 2.3 % on UAVDT"]),
    dict(title="Causal test: inject camera motion into real footage",
         fig="fig_canvas_oracle.png",
         bullets=["No CMC collapses: ByteTrack 44.6 → 8.1 HOTA, IDSW 24 → 3,343",
                  "Similarity warp and UC-CMC stay within 0.27 / 0.13 HOTA of the exact warp"]),
    dict(title="How the warp enters the state matters",
         fig="fig_noise.png", side=True,
         bullets=["Resize rounding sends BoxMOT warps to a four-corner box update",
                  "Up to −22.9 HOTA (Hybrid-SORT 46.4 → 23.5)",
                  "Exact-similarity projection restores the shape-preserving path",
                  "Rotation error must stay below a few tenths of a degree per frame"]),
    dict(title="UC-CMC: training-free, < 0.45 ms per frame",
         fig="fig_uccmc.png",
         bullets=["Lossless at full frame rate; +0.80 to +1.50 HOTA at k = 8 on all 8 IoU trackers",
                  "Under rotation noise: up to +8.9 HOTA, better than an equal-median constant gate"]),
    dict(title="Fair comparison with published aerial trackers",
         fig="fig_sota_literature.png",
         bullets=["Validation-calibrated: TrackTrack+UC-CMC 51.4 HOTA, 65.3 IDF1",
                  "Above every published VisDrone HOTA baseline (best: RAMOTS 48.1)"]),
    dict(title="Qualitative results across three regimes",
         fig="fig_qual_results.png", side=True,
         bullets=["Fast turn: uncompensated priors swap neighbours",
                  "Registration failure at k = 8: UC-CMC falls back and keeps 6 identities",
                  "Injected roll: UC-CMC matches the exact warp"]),
    dict(title="Takeaways",
         bullets=["Report camera motion as relative dose; it predicts where compensation pays off",
                  "Use shape-preserving similarity updates; avoid four-corner box updates",
                  "Skip foreground masking on typical aerial video",
                  "Wrap the estimator in UC-CMC for low frame rates and noisy warps",
                  "Code, results and 80-sequence VisDrone-VID poses:\ngithub.com/liranyang123456-commits/Virtual-Tripod"]),
]


def add_text(slide, x, y, w, h, text, size, color=INK, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for k, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = "Calibri"
    return tb


def add_bullets(slide, x, y, w, h, items, size):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for k, it in enumerate(items):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.text = "▪  " + it
        p.font.size = Pt(size)
        p.font.color.rgb = INK
        p.font.name = "Calibri"
        p.space_after = Pt(10)


def fit_picture(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = int(iw * s), int(ih * s)
    slide.shapes.add_picture(str(path), x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    blank = prs.slide_layouts[6]
    for n, s in enumerate(SLIDES, 1):
        sl = prs.slides.add_slide(blank)
        if s.get("kind") == "title":
            band = sl.shapes.add_shape(1, 0, Inches(2.0), W, Inches(3.2))
            band.fill.solid(); band.fill.fore_color.rgb = BAND; band.line.fill.background()
            add_text(sl, Inches(0.8), Inches(2.25), Inches(11.7), Inches(1), s["title"], 48, ACCENT, True, PP_ALIGN.CENTER)
            add_text(sl, Inches(0.8), Inches(3.25), Inches(11.7), Inches(1.3), s["sub"], 24, INK, False, PP_ALIGN.CENTER)
            add_text(sl, Inches(0.8), Inches(5.6), Inches(11.7), Inches(0.5), s["authors"], 18, INK, False, PP_ALIGN.CENTER)
            add_text(sl, Inches(0.8), Inches(6.1), Inches(11.7), Inches(0.5), s["affil"], 14, GREY, False, PP_ALIGN.CENTER)
            continue
        bar = sl.shapes.add_shape(1, 0, 0, W, Inches(0.95))
        bar.fill.solid(); bar.fill.fore_color.rgb = BAND; bar.line.fill.background()
        add_text(sl, Inches(0.5), Inches(0.15), Inches(12.3), Inches(0.7), s["title"], 30, INK, True)
        add_text(sl, Inches(12.2), Inches(7.05), Inches(1), Inches(0.4), str(n), 12, GREY, False, PP_ALIGN.RIGHT)
        fig = s.get("fig")
        if fig and s.get("side"):
            fit_picture(sl, FIGS / fig, Inches(0.4), Inches(1.1), Inches(7.4), Inches(6.2))
            add_bullets(sl, Inches(8.0), Inches(1.5), Inches(5.0), Inches(5.5), s["bullets"], 18)
        elif fig:
            fit_picture(sl, FIGS / fig, Inches(0.5), Inches(1.1), Inches(12.3), Inches(4.75))
            add_bullets(sl, Inches(0.7), Inches(5.95), Inches(12.0), Inches(1.4), s["bullets"], 18)
        else:
            add_bullets(sl, Inches(1.0), Inches(1.6), Inches(11.3), Inches(5.5), s["bullets"], 24)
    out = HERE / "VirtualTripod_IJCV.pptx"
    prs.save(out)
    print("wrote", out, len(SLIDES), "slides")


if __name__ == "__main__":
    build()
