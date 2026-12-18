#!/usr/bin/env python3
"""Slides 12-22 of the 22-slide Virtual Tripod IJCV presentation."""
from __future__ import annotations

from pptx.util import Inches
import deck_helpers as H


def build_part_b(prs, total: int = 22):
    blank = prs.slide_layouts[6]

    # Slide 12: Causal Frame Subsampling & 10 Warp Estimators (Tables 12, 13, 14)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.7–4.8 Causal Subsampling & Warp Estimators",
                 "Monotonic Gain Expansion Under Subsampling and 2/4-DOF Estimator Invariance", 12, total)
    H.add_table(s, Inches(0.42), Inches(1.02), Inches(6.00), Inches(3.75), [
        ["Tracker (Table 12)", "k=1 (1.2px)", "k=2 (2.5px)", "k=4 (4.0px)", "k=4 vs k=1 (p)"],
        ["ByteTrack", "43.5/47.4 (+3.9)", "40.5/46.1 (+5.6)", "35.7/42.5 (+6.8)", "13/17, 0.003"],
        ["OC-SORT", "38.4/41.7 (+3.3)", "35.8/40.7 (+4.9)", "31.9/38.0 (+6.1)", "15/17, <0.001"],
        ["BoT-SORT", "41.1/45.8 (+4.7)", "36.6/43.0 (+6.4)", "31.6/38.5 (+6.9)", "14/17, 0.003"],
        ["Deep OC-SORT", "41.4/45.0 (+3.6)", "38.5/44.2 (+5.7)", "34.6/41.3 (+6.6)", "14/17, <0.001"],
        ["Hybrid-SORT", "43.6/46.4 (+2.8)", "41.4/46.2 (+4.8)", "39.5/45.2 (+5.7)", "14/17, 0.003"],
        ["BoostTrack", "36.1/39.7 (+3.5)", "33.0/37.3 (+4.2)", "29.5/33.5 (+4.0)", "14/17, 0.011"],
    ], font_size=9.5, col_Ratios=[1.15, 1.25, 1.25, 1.25, 1.1])
    H.add_table(s, Inches(6.58), Inches(1.02), Inches(6.33), Inches(4.55), [
        ["Warp Estimator (Tables 13-14)", "DOF", "ByteTrack (11l/8n)", "Hybrid-SORT", "CPU Time"],
        ["No CMC (off)", "0", "43.5 / 35.5", "43.6 / 32.5", "0.00 ms"],
        ["Phase Correlation (PC)", "2", "47.4 / 38.7", "46.2 / 34.4", "2.62 ms"],
        ["BoxMOT SOF (exact sim.)", "4", "47.4 / 38.8", "46.4 / 34.6", "1.01 ms"],
        ["ECC Alignment", "4", "47.2 / 38.3", "46.4 / 34.7", "1.04 ms"],
        ["ORB (0.15x exact sim.)", "4", "46.8 / 37.9", "46.3 / 34.3", "1.42 ms"],
        ["BoxMOT SIFT (thr=0.5 bug)", "4", "43.5 / 35.5 (I)", "43.6 / 32.5", "4.36 ms"],
        ["640 px SIFT + 4-DOF RANSAC", "4", "47.4 / 38.7", "46.5 / 34.5", "166.1 ms"],
        ["640 px SIFT + 6-DOF Affine", "6", "47.0 / 38.5", "24.2 / 16.9", "166.1 ms"],
        ["640 px SIFT + 8-DOF Homog.", "8", "47.1 / 38.7", "16.4 / 11.9", "166.1 ms"],
    ], font_size=9.4, col_Ratios=[1.75, 0.45, 1.25, 1.05, 0.8])
    H.add_card(s, Inches(0.42), Inches(4.92), Inches(6.00), Inches(2.02),
               "Key Causal & Estimator Findings", [
                   "Dropping frames multiplies inter-step ego-motion by k; paired CMC gain expands monotonically from +2.8..+4.7 (k=1) to +4.0..+6.9 (k=4).",
                   "All working <=4-DOF estimators agree within 0.6 HOTA despite 160x CPU latency gap (1.01 ms SOF vs. 166.1 ms SIFT).",
               ], bsize=11.8)
    H.add_card(s, Inches(6.58), Inches(5.68), Inches(6.33), Inches(1.26),
               "Two Library Pitfalls Exposed", [
                   "BoxMOT SIFT hard-codes contrastThreshold=0.5, yielding 0 keypoints (100% identity) on 0.15x aerial frames; 6/8-DOF warps crash area-aspect trackers.",
               ], bsize=11.8)

    # Slide 13: Live Dynamic Sequence 5 (State-Update Coupling & Masking, Tables 15-16)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.8 State-Update Coupling & Masking",
                 "Four-Corner Box Updates Cost 22.9 HOTA; Foreground Masking Is Redundant", 13, total)
    H.add_embedded_video(s, 13, "clip5_state_coupling.mp4", "fig_noise.png",
                         Inches(0.42), Inches(1.02), Inches(7.45), Inches(5.92))
    H.add_table(s, Inches(8.02), Inches(1.02), Inches(4.89), Inches(3.45), [
        ["Tracker (Table 16)", "VD Def / Sim / Gen", "UA Def / Sim / Gen"],
        ["ByteTrack (r, h)", "47.4 / 47.4 / 47.4", "50.8 / 50.8 / 50.8"],
        ["BoT-SORT (w, h)", "45.8 / 45.8 / 45.8", "51.1 / 51.1 / 51.1"],
        ["OC-SORT (s, r)", "41.7 / 41.7 / 40.0", "48.4 / 49.1 / 48.4"],
        ["Deep OC-SORT (s, r)", "45.0 / 45.0 / 42.7", "48.7 / 49.6 / 48.8"],
        ["Hybrid-SORT (s,c,r)", "46.0 / 46.4 / 23.5", "30.7 / 48.5 / 30.1"],
        ["BoostTrack (h, r)", "39.7 / 39.7 / 39.0", "42.6 / 42.7 / 42.6"],
    ], font_size=9.5, col_Ratios=[1.3, 1.35, 1.35])
    H.add_table(s, Inches(8.02), Inches(4.60), Inches(4.89), Inches(2.34), [
        ["SOF Mask Policy (Table 15)", "ByteTrack (11l/8n)", "OC-SORT (11l/8n)"],
        ["Blind (no mask)", "47.5 / 38.7", "41.7 / 37.2"],
        ["Default (detected boxes)", "47.4 / 38.8", "41.7 / 37.1"],
        ["Oracle (GT object mask)", "47.5 / 38.6", "41.7 / 37.3"],
    ], font_size=9.7, col_Ratios=[1.5, 1.15, 1.15])

    # Slide 14: Rotation Accuracy Window & Five Non-CMC Controls (Tables 17, 20, 21, 22 & Fig. 7)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.8 & 4.10 Rotation Window & Non-CMC Controls",
                 "Sub-Degree Precision Requirement and Five Ruled-Out Alternative Explanations", 14, total)
    H.add_fig(s, "fig_noise.png", Inches(0.42), Inches(1.02), Inches(4.85), Inches(3.25))
    H.add_card(s, Inches(0.42), Inches(4.38), Inches(4.85), Inches(2.56),
               "Rotation Precision Window (Table 17)", [
                   "<= 0.1 deg/frame: zero loss (47.4 / 47.3 HOTA, p=0.431).",
                   "0.25-0.5 deg/frame: onset of loss (-0.4 to -1.8 HOTA on ByteTrack).",
                   "1.0 deg/frame: erases all CMC gain (41.1 vs. 43.5 uncompensated).",
                   "2.0-4.0 deg/frame: collapse (32.0 -> 21.5 HOTA, 11,567 IDSW).",
               ], bsize=11.7)
    H.add_table(s, Inches(5.42), Inches(1.02), Inches(7.49), Inches(5.92), [
        ["Non-CMC Alternative", "Paired VisDrone test-dev Control", "Quantitative Verdict (Tables 20-22)"],
        ["1. Weak Detector", "Full matrix on 1024 px YOLOv8n", "All 6 trackers gain +2.1..+4.2 HOTA (AssA +4.9..+7.9)"],
        ["2. OSNet ReID (Tab. 20)", "Add MSMT17 OSNet-x0.25 to 4 trackers", "CMC gain unchanged: BoT-SORT +4.6 vs +4.7; DeepOC +3.6"],
        ["3. Wider Buffers (Tab. 21)", "Fixed 2-8px, C-BIoU rel, dose/accel", "Recovers <=+0.9 on val (43.9 vs 47.4 CMC td); +0.0 on CMC"],
        ["4. Kalman Q-Scale (Tab. 22a)", "2Q-16Q & causal dose-adaptive Q_t", "ByteTrack max 44.86 (931 IDSW) vs 47.35 CMC (346 IDSW)"],
        ["5. Separate Tuning (Tab. 22b)", "Tune Off & CMC grids separately on val", "Increases CMC gain: ByteTrack +4.05; OC-SORT +3.52"],
    ], font_size=9.9, col_Ratios=[1.35, 1.55, 2.0])

    # Slide 15: Live Dynamic Sequence 6 (Virtual-Camera Causal Injection & Oracle, Table 19 & Fig. 9)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.9 Virtual-Camera Causal Intervention",
                 "Pure Ego-Motion Injection Proves 4-DOF Similarity & UC-CMC Saturate Exact Oracle (Table 19)", 15, total)
    H.add_embedded_video(s, 15, "clip6_virtual_cam_L4.mp4", "fig_canvas_oracle.png",
                         Inches(0.42), Inches(1.02), Inches(7.45), Inches(5.92))
    H.add_table(s, Inches(8.02), Inches(1.02), Inches(4.89), Inches(3.45), [
        ["Injected Level (Tab. 19)", "Off (IDSW)", "2-DOF PC", "SOF / UC", "Oracle (IDSW)"],
        ["L0 (0.4px, 0.01d)", "44.6 (24)", "44.8", "44.8 / 44.8", "44.9 (22)"],
        ["L1 (2.6px, 0.07d)", "41.2 (75)", "44.9", "44.9 / 44.8", "44.8 (24)"],
        ["L2 (8.2px, 0.21d)", "26.0 (609)", "44.0", "44.5 / 44.4", "44.5 (23)"],
        ["L3 (18.8px, 0.54d)", "13.5 (2,155)", "41.5", "43.7 / 43.6", "43.7 (32)"],
        ["L4 (34.8px, 1.05d)", "8.1 (3,343)", "33.7", "40.7 / 40.6", "40.7 (39)"],
    ], font_size=9.4, col_Ratios=[1.30, 0.92, 0.72, 0.95, 0.95])
    H.add_fig(s, "fig_canvas_oracle.png", Inches(8.02), Inches(4.58), Inches(4.89), Inches(2.36))

    # Slide 16: Live Dynamic Sequence 7 (Low-FPS Stride k=8 UC-CMC, Table 18a)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.9 UC-CMC at Low Frame Rates",
                 "Automatic Phase-Correlation Fallback and Radial Gating Across All 9 Trackers (Table 18a)", 16, total)
    H.add_embedded_video(s, 16, "clip7_k8_lowfps.mp4", "fig_uccmc.png",
                         Inches(0.42), Inches(1.02), Inches(7.35), Inches(5.92))
    H.add_table(s, Inches(7.92), Inches(1.02), Inches(4.99), Inches(5.92), [
        ["Tracker (SOF / UC)", "k=1 (1.2px)", "k=4 (dHOTA)", "k=8 (dHOTA, p)"],
        ["ByteTrack", "47.4 / 47.3", "42.5/43.0 (+0.58*)", "36.6/37.2 (+0.92*, <0.001)"],
        ["OC-SORT", "41.7 / 41.7", "38.0/38.6 (+0.77*)", "32.0/32.8 (+1.41*, <0.001)"],
        ["BoT-SORT", "45.8 / 45.9", "38.5/39.0 (+0.77*)", "31.9/32.9 (+1.31*, <0.001)"],
        ["Deep OC-SORT", "45.0 / 45.0", "41.3/41.8 (+0.89*)", "34.8/35.8 (+1.50*, <0.001)"],
        ["Hybrid-SORT (DIoU)", "46.4 / 46.4", "45.2/45.3 (+0.20)", "42.4/42.5 (+0.37, 0.524)"],
        ["BoostTrack", "39.7 / 39.7", "33.5/34.3 (+1.04*)", "28.0/28.9 (+1.13*, <0.001)"],
        ["StrongSORT+R", "42.9 / 42.9", "39.2/39.6 (+0.58*)", "32.9/33.4 (+0.92*, 0.001)"],
        ["OccluBoost+R", "37.6 / 37.7", "33.2/33.9 (+0.78*)", "29.3/30.0 (+0.83*, <0.001)"],
        ["TrackTrack+R", "46.1 / 46.3", "42.0/42.3 (+0.42*)", "36.5/37.0 (+0.80*, <0.001)"],
    ], font_size=9.3, col_Ratios=[1.25, 0.9, 1.25, 1.55])

    # Slide 17: Live Dynamic Sequence 8 (Rotation Noise & Spatial Lever-Arm Gate, Table 18b & Fig. 8)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.9 UC-CMC Spatial Calibration Under Noise",
                 "Quadratic Lever-Arm Gate Outperforms Equal-Median Constant Gate (Table 18b)", 17, total)
    H.add_embedded_video(s, 17, "clip8_noise_leverarm.mp4", "fig_uccmc.png",
                         Inches(0.42), Inches(1.02), Inches(7.35), Inches(5.92))
    H.add_table(s, Inches(7.92), Inches(1.02), Inches(4.99), Inches(3.20), [
        ["Tracker (Noisy/Const/UC)", "sigma = 1 deg", "sigma = 2 deg (24.4px)", "UC vs Const (2d)"],
        ["ByteTrack", "41.1 / 42.0 / 43.3*", "32.0 / 34.3 / 36.5*", "17/17, <0.001"],
        ["OC-SORT", "38.5 / 39.9 / 40.1", "30.2 / 36.0 / 36.4", "10/17, 0.225"],
        ["BoT-SORT", "38.8 / 41.5 / 42.4*", "30.1 / 35.9 / 38.0*", "14/17, 0.005"],
        ["Deep OC-SORT", "40.8 / 42.6 / 42.8", "31.6 / 37.6 / 38.0", "10/17, 0.487"],
        ["BoostTrack", "33.2 / 35.0 / 37.6*", "25.0 / 30.5 / 34.0*", "17/17, <0.001"],
        ["Hybrid-SORT (DIoU)", "43.6 / 43.0 / 42.4", "39.3 / 37.6 / 37.5", "gamma=0 boundary"],
    ], font_size=9.3, col_Ratios=[1.35, 1.15, 1.3, 1.05])
    H.add_fig(s, "fig_uccmc.png", Inches(7.92), Inches(4.32), Inches(4.99), Inches(2.62))

    # Slide 18: Three-Regime Qualitative Plate & CPU Overhead Breakdown (Fig. 10)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.9 Qualitative Plate & Runtime Overhead",
                 "Three-Regime Visual Verification and Sub-Millisecond Single-Thread CPU Cost", 18, total)
    H.add_fig(s, "fig_qual_results.png", Inches(0.42), Inches(1.02), Inches(7.45), Inches(5.92))
    H.add_table(s, Inches(8.02), Inches(1.02), Inches(4.89), Inches(2.75), [
        ["Pipeline Component (1 CPU Thread)", "Baseline", "With UC-CMC", "Overhead"],
        ["SOF + Eq. (11)-(12) Inlier Stats", "0.98 ms", "1.04 ms", "+0.13 ms med."],
        ["2-DOF PC Fallback (<=4% frames @ k=8)", "--", "2.64 ms", "<=0.11 ms amort."],
        ["OC-SORT Step (cov + radial gate)", "16.45 ms", "16.46 ms", "+0.01 ms"],
        ["ByteTrack Step (cov + radial gate)", "6.03 ms", "6.32 ms", "+0.29 ms"],
        ["BoT-SORT Step (cov + radial gate)", "5.52 ms", "5.82 ms", "+0.30 ms"],
    ], font_size=9.5, col_Ratios=[1.85, 0.85, 0.9, 1.0])
    H.add_card(s, Inches(8.02), Inches(3.92), Inches(4.89), Inches(3.02),
               "Visual Evidence Across Regimes (Fig. 10)", [
                   "(a) Full-rate turn (27.5 px/f): 5 switches in 1 frame without CMC vs. 0 switches under SOF & UC-CMC.",
                   "(b) k=8 RANSAC failure: SOF defaults to I and breaks 6 tracks; UC-CMC fallback + radial gate (+2*sqrt(v)) keeps all 6/6 (+4.3 seq HOTA).",
                   "(c) L4 virtual roll (2.4 deg): 2-DOF PC drifts at periphery (75 IDSW); UC-CMC (29.2 HOTA, 17 IDSW) matches Oracle (29.5 HOTA, 18 IDSW).",
               ], bsize=11.8)

    # Slide 19: Mid-Air 3D Ground-Truth Mechanism Studies (Figs. 11-12 & Table 23)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.11 3D Ground-Truth Mid-Air Studies",
                 "Exact 6-DOF Pose & Depth Tests Verify State-Space Compensation and Support Theory", 19, total)
    H.add_fig(s, "expA_fig1_v3.png", Inches(0.42), Inches(1.02), Inches(5.85), Inches(2.88))
    H.add_fig(s, "expC_fig.png", Inches(0.42), Inches(4.04), Inches(5.85), Inches(2.90))
    H.add_card(s, Inches(6.42), Inches(1.02), Inches(6.49), Inches(5.92),
               "Controlled 3D Mechanism Verdicts (Mid-Air & VisDrone Table 23)", [
                   "Native & re-flown flights (Fig. 11, 59 clips): across clips, scene difficulty masks ego-motion (r = +0.01); on matched re-flown flights (0.089 vs 0.458 rad/s), SAM2 IoU drops 0.92+-0.02 to 0.76+-0.02.",
                   "Pixel-space GT-depth stabilization (Fig. 12): warping pixels with exact GT depth & pose degrades SAM2 IoU because resampling shifts pixel statistics (zero-motion re-render drops IoU 0.90 -> 0.22).",
                   "Static-support masking (2,100 static pairs): restricting SIFT to rigid semantic classes removes 1/3 of inliers and raises median rotation error from 0.76 to 1.09-1.23 deg, verifying Eq. (7).",
                   "Dynamic patch bias: stationary object patches up to 50% area are rejected by RANSAC (0.58-1.16 deg), whereas sub-threshold [-3,+3] px shifts are 96-98% absorbed (-2.2 to +3.9 px flow bias), mitigated by 64 px cell adjudication.",
                   "Real VisDrone-VID vs VGGT (Table 23): detector masking helps 5/7 val clips (-22%..-51%) but only 6/17 test-dev clips (median +10% error, p=0.06), uncorrelated with object area.",
               ], bsize=11.6)

    # Slide 20: Live Dynamic Sequence 9 (80-Sequence VGGT-1B 3D Pose Corpus)
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4.11 Open 3D Camera-Pose Corpus",
                 "Metric-Validated VGGT-1B 3D Poses for All 80 VisDrone-VID Sequences (5,038 Views)", 20, total)
    H.add_embedded_video(s, 20, "clip9_vggt_midair.mp4", "expC_fig.png",
                         Inches(0.42), Inches(1.02), Inches(7.75), Inches(5.92))
    H.add_card(s, Inches(8.32), Inches(1.02), Inches(4.59), Inches(5.92),
               "Corpus Specification & Validation", [
                   "Covers all 80 VisDrone-VID sequences (train, val, test-dev; every 2nd frame up to frame 127, 5,038 views, 1.9 MB bundle with SHA-256 checksums).",
                   "Validated on Mid-Air GT attitude (Kittyhawk 0000/0020 & Pleasant 4023) with a single aligned camera-to-body extrinsic (119.9 vs 120.0 deg theoretical).",
                   "Median pairwise relative-rotation errors: 0.24, 0.16, and 0.43 deg (0.04-0.05 deg consecutive views).",
                   "Critical preprocessing finding: external ImageNet normalization before VGGT's internal normalization inflates errors to 12.8, 3.8, and 38.0 deg while point clouds still look plausible.",
               ], bsize=12.2)

    # Slide 21: Master Synthesis of All 23 Tables & 12 Figures
    s = prs.slides.add_slide(blank)
    H.add_header(s, "4–5. Complete Experimental Synthesis",
                 "End-to-End Evidence Chain Across All 23 Tables, 12 Figures, and 9 Live Sequences", 21, total)
    H.add_table(s, Inches(0.42), Inches(1.02), Inches(12.49), Inches(5.92), [
        ["Experimental Block", "Manuscript Tables / Figures", "Design & Control", "Quantitative Conclusion"],
        ["Datasets & Exposure", "Tables 1-3, Figs. 1-2", "4 datasets, 256px even-DFT PC dose", "VisDrone has 9x more boxes at rel. dose >=0.1 than UAVDT (20.4% vs 2.3%)"],
        ["10-Tracker Paired Matrix", "Tables 4-5, 7-8, Fig. 3", "Shared YOLO11l + OSNet, TrackEval HOTA", "All 9 VD trackers +2.2..+4.7 HOTA (Holm p<=0.003); 4/6 UA TOST equiv. to 0"],
        ["Val-Calibrated SOTA & Lit.", "Tables 6, 9, Figs. 4-5", "Zero-leakage val grid -> frozen test-dev", "51.4 HOTA / 65.3 IDF1 (TrackTrack+R+UC), beating all published VD HOTA SOTA"],
        ["Dose & Frame Subsampling", "Tables 10-12, Fig. 6", "Within-seq quintiles, per-class, k=1..4", "30x-38x uncomp. IDSW surge flattened; paired gain grows monotonically with k"],
        ["Estimators, Mask & Path", "Tables 13-17, Fig. 7", "10 warps, 3 masks, 3 update paths, noise", "2/4-DOF agree within 0.6 HOTA; 4-corner AABB costs -22.9 HOTA; <0.25 deg window"],
        ["Virtual Cam & UC-CMC", "Tables 18-19, Figs. 8-10", "0.72x viewport L0-L4 + Oracle, k=8, noise", "UC-CMC within 0.13 of Oracle; +0.80..+1.68 @ k=8; up to +8.9 under noise (<0.45ms)"],
        ["Non-CMC Alternatives", "Tables 20-22", "YOLOv8n, OSNet, buffers, Q-scale, tuning", "None replaces state warp (max +1.37 Q-scale vs +3.86 CMC; tuning widens gain)"],
        ["Mid-Air 3D & VGGT Poses", "Table 23, Figs. 11-12", "6-DOF GT depth/pose + 80-seq VGGT-1B", "Pixel warp shifts distribution (0.90->0.22 IoU); VGGT validated at 0.16-0.43 deg"],
    ], font_size=9.7, col_Ratios=[1.3, 1.25, 1.55, 2.5])

    # Slide 22: Practical Guidelines & Open-Source Release
    s = prs.slides.add_slide(blank)
    H.add_header(s, "5–6. Practical Guidelines & Conclusion",
                 "Actionable Deployment Recipe for Aerial MOT and Reproducible Open-Source Release", 22, total)
    H.add_kpis(s, [
        ("1. 4-DOF Similarity", "Saturates Oracle within 0.27 HOTA"),
        ("2. Frobenius Proj.", "Eliminates -22.9 HOTA AABB bug"),
        ("3. Full-Frame Support", "Skip masking on 90-95% static views"),
        ("4. Plug-In UC-CMC", "Lossless k=1; +1.7 low-FPS; +8.9 noise"),
    ], y=Inches(1.04), h=Inches(0.84))
    H.add_card(s, Inches(0.42), Inches(2.04), Inches(6.12), Inches(4.90),
               "For Aerial Tracker Practitioners", [
                   "Always project working-resolution similarity matrices onto exact similarities [Eq. (11)] and scale width-height states isotropically (varsigma * I_2).",
                   "Keep full-frame static keypoints (no foreground detection mask) on standard UAV altitudes to maximize inlier count N and spatial spread D^2.",
                   "Wrap similarity estimators in UC-CMC (<0.45 ms/frame CPU): use full UC-CMC (gamma=2) for IoU matchers and covariance-only (gamma=0) for DIoU matchers.",
                   "Calibrate confidence thresholds on aerial validation data rather than inheriting ground-level MOT17 defaults (0.60-0.70).",
               ], bsize=12.4)
    H.add_card(s, Inches(6.79), Inches(2.04), Inches(6.12), Inches(4.90),
               "For Aerial Benchmark Authors & Open Science", [
                   "Publish pose-free pixel dose (d_t, a_t) and object-normalized relative dose (d_tilde_t) profiles alongside dataset splits.",
                   "Enforce shared detection/embedding caches, official TrackEval HOTA (DetA / AssA), and formal TOST equivalence testing.",
                   "Verify feed-forward 3D pose pipelines against metric aerial GT before release to avoid double-normalization errors.",
                   "Full code, TrackEval harness, summary JSONs & 80-sequence VGGT poses: https://github.com/liranyang123456-commits/Virtual-Tripod",
               ], bsize=12.4)
