#!/usr/bin/env python3
"""Slides 1-11 of the 22-slide Virtual Tripod IJCV presentation."""
from __future__ import annotations

from pptx.util import Inches
import deck_helpers as H


def build_part_a(prs, total: int = 22):
    blank = prs.slide_layouts[6]

    # Slide 1: Title & Executive KPI Summary
    s = prs.slides.add_slide(blank)
    H.add_rect(s, 0, 0, H.W, H.H, fill=H.BG_SOFT, border=None)
    H.add_rect(s, 0, 0, H.W, Inches(2.34), fill=H.HEADER_BG, border=None)
    H.add_rect(s, 0, Inches(2.34), H.W, Inches(0.05), fill=H.BLUE, border=None)
    H.add_text(s, Inches(0.65), Inches(0.28), Inches(12.0), Inches(0.32),
               "INTERNATIONAL JOURNAL OF COMPUTER VISION  ·  VIDEO & EXPERIMENTAL PRESENTATION",
               size=11.6, color=H.BLUE, bold=True)
    H.add_text(s, Inches(0.65), Inches(0.62), Inches(12.0), Inches(0.72),
               "Virtual Tripod", size=42.0, color=H.NAVY, bold=True)
    H.add_text(s, Inches(0.65), Inches(1.40), Inches(12.0), Inches(0.84),
               "Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation\n"
               "for Aerial Multi-Object Tracking", size=19.5, color=H.INK)
    H.add_kpis(s, [
        ("10 Trackers / 4 Datasets", "Zero-leakage paired HOTA matrix"),
        ("9x Exposure Disparity", "20.4% VisDrone vs. 2.3% UAVDT"),
        ("51.4 HOTA / 65.3 IDF1", "Val-calibrated VisDrone test-dev"),
        ("< 0.45 ms / frame CPU", "Training-free closed-form UC-CMC"),
    ], y=Inches(2.60), h=Inches(0.84))
    H.add_card(s, Inches(0.42), Inches(3.64), Inches(12.49), Inches(2.26),
               "Core Scientific Contributions & Open Reproducible Resources", [
                   "Pose-free ego-motion measurement (d_t, a_t) and object-normalized relative dose (d_tilde_t) reconciling VisDrone2019-MOT and UAVDT-M.",
                   "Closed-form derivations of static inlier support [Eq. (7)], match contamination [Eq. (8)], box-state coupling [Eq. (10)], and lever-arm variance [Eq. (12)].",
                   "Three causal interventions (frame subsampling, real-footage virtual-camera injection with exact Oracle ceiling, rotation noise) + 5 non-CMC controls.",
                   "Open codebase, cached TrackEval harness, and validated VGGT-1B 3D poses for all 80 VisDrone-VID sequences (5,038 views): github.com/liranyang123456-commits/Virtual-Tripod",
               ], bsize=12.8)
    H.add_text(s, Inches(0.65), Inches(6.08), Inches(12.0), Inches(0.42),
               "Ranyang Li* (Corresponding Author: lry@haut.edu.cn), Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan",
               size=15.5, color=H.NAVY, bold=True)
    H.add_text(s, Inches(0.65), Inches(6.50), Inches(12.0), Inches(0.50),
               "Henan University of Technology  ·  Henan Provincial People's Hospital  ·  Beihang University",
               size=13.2, color=H.MUTED)

    # Slide 2: Live Dynamic Sequence 1 (Full-rate rapid camera turns)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "1. Live Problem Demonstration", "Rapid UAV Maneuvers Shift Every Prior Onto Neighboring Targets", 2, total)
    H.add_embedded_video(s, 2, "clip1_k1_turn.mp4", "fig_teaser_unified.png",
                         Inches(0.42), Inches(1.02), Inches(7.75), Inches(5.92))
    H.add_card(s, Inches(8.32), Inches(1.02), Inches(4.59), Inches(5.92),
               "Live Multi-Sequence Observations (k = 1)", [
                   "uav0000009_03358_v: rapid camera pan/turn (peak 54.5 px/f; 15.8 px at f138) causes 17 switches in a single frame and 264 total switches without CMC.",
                   "Exact-similarity SOF & UC-CMC raise ByteTrack HOTA from 39.8% to 56.2% (+16.4 pts) and cut IDSW to 41 (-84%).",
                   "uav0000297_00000_v: intersection turn (27.5 px/f peak) improves from 45.9% to 54.2% HOTA (+8.3 pts), cutting IDSW from 106 to 16 (-85%).",
                   "Bottom live waveform tracks pose-free phase-correlation dose d_t synchronized frame-by-frame with identity switches.",
               ], bsize=12.8)

    # Slide 3: Three Scientific Obstacles & Teaser Summary
    s = prs.slides.add_slide(blank)
    H.add_header(s, "1. Motivation & Benchmark Paradox", "Why Compensation Helps on VisDrone Yet Appears Neutral on UAVDT-M", 3, total)
    H.add_fig(s, "fig_teaser_unified.png", Inches(0.42), Inches(1.02), Inches(7.75), Inches(5.92))
    H.add_card(s, Inches(8.32), Inches(1.02), Inches(4.59), Inches(5.92),
               "Three Unresolved Research Gaps", [
                   "Gap 1 — Missing motion measurement: Neither VisDrone nor UAVDT records camera poses; without an external coordinate, ego-motion failure is confounded with small-object occlusion.",
                   "Gap 2 — Unpaired cross-paper tables: Across 6 papers, ByteTrack alone spans 25.1-52.3 MOTA on VisDrone test-dev due to detector, resolution, and toolkit drift.",
                   "Gap 3 — Naive state coupling & exact-warp assumption: Existing libraries silently trigger 4-corner AABB covariance corruption (-22.9 HOTA) and return identity I when RANSAC fails.",
                   "Key resolution (d-e): Both benchmarks suffer a 30x-38x switching surge at high relative dose, but high relative dose (>=0.1) is 9x more frequent on VisDrone (20.4% vs. 2.3%).",
               ], bsize=12.4)

    # Slide 4: Architecture & 4-Dataset Inventory (Fig. 2 & Table 2)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "3–4. Framework & Datasets", "Virtual Tripod Architecture and Four-Dataset Ego-Motion Inventory", 4, total)
    H.add_fig(s, "fig_framework.png", Inches(0.42), Inches(1.02), Inches(7.45), Inches(5.92))
    H.add_table(s, Inches(8.02), Inches(1.02), Inches(4.89), Inches(5.92), [
        ["Dataset / Split", "Seq / Frames", "Boxes (Med. px)", "Rel.>=0.1 / Role"],
        ["VisDrone train", "56 / 24,201", "826,697 (48.8)", "Detector training"],
        ["VisDrone val", "7 / 2,846", "72,690 (56.4)", "Zero-leakage calib."],
        ["VisDrone test-dev", "17 / 6,635", "232,378 (39.7)", "20.4% (10.4% area)"],
        ["UAVDT-M train", "30 / 24,143", "422,911 (31.9)", "26 train / 4 sel."],
        ["UAVDT-M test", "20 / 16,592", "340,906 (22.4)", "2.3% (5.2% area)"],
        ["VisDrone-VID 3D", "80 / 5,038 v.", "VGGT-1B poses", "0.16-0.43 deg err."],
        ["Mid-Air 6-DOF", "59 clips + 2.1k", "Exact pose+depth", "3D GT mechanism"],
    ], font_size=10.2, col_Ratios=[1.35, 1.05, 1.25, 1.25])

    # Slide 5: Analytical Results & UC-CMC Formulation (Eqs. 7, 8, 10, 12)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "3. Methodology & Derivations", "Four Closed-Form Geometric Results Governing Aerial State Compensation", 5, total)
    H.add_card(s, Inches(0.42), Inches(1.02), Inches(6.12), Inches(2.86),
               "1. Static Inlier Support & Precision  [Eq. (7)]", [
                   "Least-squares similarity parameter variance: Var(mu) = Var(nu) = sigma_eps^2 / (N * D^2); angular std sigma_theta ~ sigma_eps / (sqrt(N) * D).",
                   "Removing static background features or narrowing spatial spread D^2 via aggressive masks strictly inflates rotational error.",
               ], bsize=12.4)
    H.add_card(s, Inches(6.79), Inches(1.02), Inches(6.12), Inches(2.86),
               "2. Match-Level Dynamic Contamination  [Eq. (8)]", [
                   "Outlying object motion (||delta|| > tau) is rejected by RANSAC regardless of foreground area (verified up to 50% image coverage).",
                   "Only sub-threshold matches bias translation by [m / (N + m)] * delta; on aerial video static background covers 90%-95% of pixels.",
               ], bsize=12.4)
    H.add_card(s, Inches(0.42), Inches(4.04), Inches(6.12), Inches(2.90),
               "3. Four-Corner Box Coupling & Projection  [Eqs. (10)-(11)]", [
                   "Enclosing AABB inflates rotated area by s' = s[1 + (r + 1/r)|sin(theta)cos(theta)|], injecting aspect variance into area variance.",
                   "Unequal integer resize factors break similarity by 4e-5; Frobenius projection mu=(A11+A22)/2, nu=(A21-A12)/2 restores exact similarity (<0.04 px corner shift).",
               ], bsize=12.4)
    H.add_card(s, Inches(6.79), Inches(4.04), Inches(6.12), Inches(2.90),
               "4. Lever-Arm Covariance & UC-CMC  [Eq. (12)]", [
                   "Mapped center variance: v(c) = (sigma_eps^2 / N) * (1 + ||c - p_bar||^2 / D^2) I_2 (4,000-trial MC std ratio [0.987, 1.016]).",
                   "UC-CMC (<0.45 ms/frame CPU): (F) 2-DOF PC fallback on RANSAC failure, (C) Kalman P_{1:2,1:2} injection, (B) +gamma*sqrt(v(c)) radial IoU gate (gamma=2; gamma=0 for DIoU).",
               ], bsize=12.2)

    # Slide 6: Live Dynamic Sequence 2 (Multi-Tracker Generalization)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.5 Multi-Tracker Dynamic Verification", "Synchronized 2x2 Tracking Across Motion and Appearance Paradigms", 6, total)
    H.add_embedded_video(s, 6, "clip2_multitracker.mp4", "fig_sota.png",
                         Inches(0.42), Inches(1.02), Inches(7.75), Inches(5.92))
    H.add_table(s, Inches(8.32), Inches(1.02), Inches(4.59), Inches(5.92), [
        ["Tracker (Table 3)", "Venue", "Size State", "ReID / CMC"],
        ["ByteTrack", "ECCV'22", "r, h", "No / Yes"],
        ["OC-SORT", "CVPR'23", "s, r", "No / Yes"],
        ["BoT-SORT", "arXiv'22", "w, h", "Yes / Yes"],
        ["Deep OC-SORT", "ICIP'23", "s, r", "Yes / Yes"],
        ["Hybrid-SORT", "AAAI'24", "s, c, r", "Yes / Yes"],
        ["BoostTrack", "MVA'24", "h, r", "Yes / Yes"],
        ["SFSORT", "arXiv'24", "No KF", "No / No"],
        ["StrongSORT+R", "TMM'23", "r, h", "OSNet / Yes"],
        ["OccluBoost+R", "BoxMOT", "h, r", "OSNet / Yes"],
        ["TrackTrack+R", "CVPR'25", "w, h", "OSNet / Yes"],
    ], font_size=10.4, col_Ratios=[1.35, 0.85, 0.85, 1.0])

    # Slide 7: Panoramic 10-Tracker Benchmark Table (Tables 4, 7, 8 & Fig. 3)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.5 Panoramic Multi-Tracker Benchmark", "Consistent Association Gains on VisDrone vs. Near-Zero Shift on UAVDT-M", 7, total)
    H.add_fig(s, "fig_sota.png", Inches(0.42), Inches(1.02), Inches(5.40), Inches(5.92))
    H.add_table(s, Inches(5.96), Inches(1.02), Inches(6.95), Inches(5.92), [
        ["Tracker (Shared YOLO11l)", "VD Off->SOF/UC", "VD AssA / IDF1", "VD IDSW Off->SOF", "UAVDT Off->SOF (p)"],
        ["ByteTrack", "43.5 -> 47.4 / 47.3", "60.7 / 59.9", "1,018 -> 346 (-66%)", "50.7 -> 50.8 (0.956)"],
        ["OC-SORT", "38.4 -> 41.7 / 41.7", "58.4 / 50.8", "887 -> 355 (-60%)", "49.0 -> 49.1 (0.165)"],
        ["BoT-SORT", "41.1 -> 45.8 / 45.9", "62.1 / 56.1", "816 -> 246 (-70%)", "50.7 -> 51.1 (0.021)"],
        ["Deep OC-SORT", "41.4 -> 45.0 / 45.0", "58.8 / 56.7", "1,147 -> 504 (-56%)", "49.5 -> 49.6 (0.841)"],
        ["Hybrid-SORT", "43.6 -> 46.4 / 46.4", "54.8 / 58.2", "2,358 -> 1,374 (-42%)", "48.2 -> 48.5 (0.294)"],
        ["BoostTrack", "36.1 -> 39.7 / 39.7", "57.1 / 48.7", "788 -> 294 (-63%)", "42.6 -> 42.7 (0.475)"],
        ["SFSORT (no CMC)", "40.5 (uncomp.)", "53.3 / 46.1", "1,159 (--)", "49.2 (746 IDSW)"],
        ["StrongSORT+R", "39.7 -> 42.9 / 42.9", "58.4 / 52.8", "1,048 -> 445 (-58%)", "--"],
        ["OccluBoost+R", "35.1 -> 37.6 / 37.7", "60.8 / 43.5", "443 -> 112 (-75%)", "--"],
        ["TrackTrack+R", "43.9 -> 46.1 / 46.3", "64.5 / 56.2", "530 -> 151 (-72%)", "--"],
    ], font_size=9.8, col_Ratios=[1.35, 1.35, 1.05, 1.35, 1.3])

    # Slide 8: Non-Parametric Effect Sizes & TOST Equivalence (Table 5)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.5 Non-Parametric Statistical Inference", "Hodges-Lehmann Shifts, Holm Step-Down p-Values, and TOST Equivalence (Table 5)", 8, total)
    H.add_table(s, Inches(0.42), Inches(1.02), Inches(8.15), Inches(5.92), [
        ["Tracker", "VisDrone HL [Exact 95% CI]", "VD r_rb / p_Holm", "UAVDT HL [Exact 90% CI]", "UAVDT TOST (+-0.5)"],
        ["ByteTrack", "+4.11 [+1.33, +6.87]", "0.97 / <0.001", "+0.00 [-0.06, +0.07]", "Equivalent to 0"],
        ["OC-SORT", "+2.40 [+0.61, +5.96]", "0.93 / 0.001", "+0.07 [-0.01, +0.20]", "Equivalent to 0"],
        ["BoT-SORT", "+4.75 [+1.72, +8.56]", "0.93 / 0.001", "+0.58 [+0.04, +1.21]", "Non-equiv. (+)"],
        ["Deep OC-SORT", "+3.40 [+0.99, +6.18]", "0.93 / 0.001", "-0.01 [-0.21, +0.13]", "Equivalent to 0"],
        ["Hybrid-SORT", "+2.47 [+0.57, +4.52]", "0.91 / 0.001", "+0.32 [-0.12, +0.96]", "Inconclusive"],
        ["BoostTrack", "+3.90 [+1.93, +6.40]", "0.92 / 0.001", "+0.05 [-0.19, +0.15]", "Equivalent to 0"],
        ["StrongSORT+R", "+2.51 [+0.56, +5.45]", "0.99 / <0.001", "--", "--"],
        ["OccluBoost+R", "+2.26 [+0.73, +5.23]", "0.86 / 0.002", "--", "--"],
        ["TrackTrack+R", "+1.35 [+0.03, +4.24]", "0.78 / 0.003", "--", "--"],
    ], font_size=10.2, col_Ratios=[1.15, 1.55, 1.1, 1.45, 1.15])
    H.add_card(s, Inches(8.72), Inches(1.02), Inches(4.19), Inches(5.92),
               "Cross-Benchmark Statistical Verdict", [
                   "Every VisDrone tracker clears Holm-adjusted p <= 0.003 with large rank-biserial effect sizes (r_rb = 0.78-0.99) and exact 95% CIs strictly above zero.",
                   "On UAVDT-M, 4 of 6 core trackers are formally equivalent to zero within +-0.5 HOTA (and even +-0.25 HOTA).",
                   "Only M0601 & M0602 (12-16 px targets + 18-19 px/f jerks) gain consistently (+1.3 to +5.0 HOTA).",
                   "Pooled 37-sequence regression: +5.32 HOTA [3.03, 8.89] per 10% share of frames at rel. dose >=0.25, shrinking the 3.76-pt benchmark gap to 1.22 pts [0.19, 2.51].",
               ], bsize=12.4)

    # Slide 9: Live Dynamic Sequence 3 (Val-Calibrated SOTA, Table 6 & Fig. 4)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.5 Zero-Leakage Validation Calibration", "Recovering Small Aerial Targets Reaches 51.4 HOTA on VisDrone test-dev", 9, total)
    H.add_embedded_video(s, 9, "clip3_valcal_dense.mp4", "fig_valcal_sota.png",
                         Inches(0.42), Inches(1.02), Inches(7.45), Inches(5.92))
    H.add_table(s, Inches(8.02), Inches(1.02), Inches(4.89), Inches(5.92), [
        ["Tracker (tau_val)", "Off -> UC (k=1)", "MOTA / IDF1", "UC-SOF k=4 / k=8"],
        ["TrackTrack+R (0.40)", "48.5 -> 51.4", "46.9 / 65.3", "+0.81* / +0.94*"],
        ["BoT-SORT+R (0.40)", "46.1 -> 51.0", "47.5 / 64.4", "+1.13* / +1.47*"],
        ["ByteTrack (0.50)", "45.4 -> 49.7", "46.7 / 63.4", "+0.84 / +1.12*"],
        ["StrongSORT+R (0.30)", "46.6 -> 49.7", "45.7 / 63.1", "+0.77* / +1.30*"],
        ["Deep OC-SORT+R (0.30)", "45.4 -> 48.9", "45.6 / 61.7", "+1.01* / +1.65*"],
        ["OC-SORT (0.30)", "45.2 -> 48.7", "45.6 / 61.3", "+0.90* / +1.54*"],
        ["Hybrid-SORT+R+ (0.35)", "47.8 -> 48.7", "44.9 / 61.7", "+0.18 / +0.49*"],
        ["BoostTrack+R (0.40)", "41.5 -> 44.6", "37.9 / 56.3", "+1.24* / +1.66*"],
        ["OccluBoost+R (0.40)", "41.1 -> 44.4", "36.6 / 55.7", "+1.08* / +1.68*"],
    ], font_size=9.9, col_Ratios=[1.45, 1.05, 1.0, 1.15])

    # Slide 10: Literature Protocol Audit (Table 9 & Fig. 5)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.6 Published Literature Audit", "Fair Protocol-Annotated Comparison With 2022-2026 Aerial Trackers (Table 9)", 10, total)
    H.add_fig(s, "fig_sota_literature.png", Inches(0.42), Inches(1.02), Inches(7.70), Inches(3.40))
    H.add_card(s, Inches(0.42), Inches(4.52), Inches(7.70), Inches(2.42),
               "Protocol Audit Findings Across 2022-2026 UAV Literature", [
                   "Detector & toolkit choices shift ByteTrack alone from 25.1 to 52.3 MOTA (an order of magnitude larger than tracker differences).",
                   "Hidden confounders audited: U2MOT loads precomputed CMC under py-motmetrics; FOLT & MM-Tracker score UAVDT with a 3-class VisDrone script.",
                   "Under strict official rules at 1280 px, our calibrated UC-CMC trackers (49.7-51.4 HOTA) surpass every published VisDrone HOTA baseline (best: RAMOTS 48.1).",
               ], bsize=11.6)
    H.add_table(s, Inches(8.26), Inches(1.02), Inches(4.65), Inches(5.92), [
        ["Method (Year)", "Detector, Size", "VD HOTA", "VD MOTA / IDF1"],
        ["UAVMOT (CVPR'22)", "DLA-34, n/s", "n/r", "36.1 / 51.0"],
        ["FOLT (MM'23)", "YOLOX-S, 1088", "n/r", "42.1 / 56.9"],
        ["U2MOT (ICCV'23) [py-mm]", "YOLOX-X, 1600", "n/r", "52.3 / 69.0"],
        ["DroneMOT (ICRA'24)", "DLA-34, n/s", "n/r", "43.7 / 58.6"],
        ["OMCTrack (Drones'24)", "YOLOv8s, n/s", "43.3", "34.5 / 50.6"],
        ["MM-Tracker (AAAI'25)", "YOLOX-S, 1088", "n/r", "44.7 / 58.3"],
        ["RAMOTS (arXiv'25)", "YOLOv8l, n/s", "48.1", "43.5 / 61.5"],
        ["AMOT (AAAI'26)", "DLA-34, 1088", "n/r", "46.0 / 61.4"],
        ["JitTrack (arXiv'26)", "Query, n/s", "n/r", "38.4 / 53.1"],
        ["ByteTrack (6 papers)", "Varied", "n/r", "25.1-52.3 / 37-68.3"],
        ["ByteTrack+UC (Ours)", "YOLO11l*, 1280", "49.7", "46.7 / 63.4"],
        ["BoT-SORT+R+UC (Ours)", "YOLO11l*, 1280", "51.0", "47.5 / 64.4"],
        ["TrackTrack+R+UC (Ours)", "YOLO11l*, 1280", "51.4", "46.9 / 65.3"],
    ], font_size=9.2, col_Ratios=[1.45, 1.15, 0.7, 1.15])

    # Slide 11: Live Dynamic Sequence 4 (Cross-Benchmark Exposure & Per-Class, Tables 10-11 & Fig. 6)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.7 Cross-Benchmark Dose-Response", "Relative Ego-Motion Dose Unifies VisDrone, UAVDT-M, and Object Categories", 11, total)
    H.add_embedded_video(s, 11, "clip4_cross_benchmark.mp4", "fig_cmc_dose.png",
                         Inches(0.42), Inches(1.02), Inches(7.55), Inches(5.92))
    H.add_table(s, Inches(8.12), Inches(1.02), Inches(4.79), Inches(2.90), [
        ["VisDrone Class", "Boxes (px)", "Rel.>=0.1", "DetA_0", "dHOTA / dIDSW"],
        ["Pedestrian", "104k (31.4)", "21.0%", "19.7", "+1.54 / -37%"],
        ["Car", "99k (43.5)", "20.8%", "48.5", "+5.21 / -74%"],
        ["Van", "11k (42.6)", "21.0%", "21.2", "+2.31 / -62%"],
        ["Truck", "14k (91.2)", "11.3%", "24.3", "+2.51 / -38%"],
        ["Bus", "1.5k (67.4)", "8.6%", "32.7", "+1.89 / -96%"],
    ], font_size=9.8, col_Ratios=[1.05, 1.05, 0.8, 0.7, 1.15])
    H.add_fig(s, "fig_cmc_dose.png", Inches(8.12), Inches(4.02), Inches(4.79), Inches(2.92))
