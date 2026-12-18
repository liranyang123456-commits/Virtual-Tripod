# Virtual Tripod — IJCV Submission Deck & Video

Complete presentation package for **"Virtual Tripod: Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation for Aerial Multi-Object Tracking"** (*International Journal of Computer Vision*).

## Deliverables

- **`VirtualTripod_IJCV.pptx`** (22 slides, 16:9, 243.5 MB): Publication-grade academic slide deck covering all 23 manuscript tables and 12 figures with cohesive light pearl & pale ice-blue styling (`#FAFCFE` / `#EAF2FA` / `#2B5D93`), native vector tables, KPI cards, and 9 directly embedded 1080p dynamic tracking comparison MP4s.
- **`VirtualTripod_IJCV.mp4`** (6 min 25 s, 1920×1080 @ 30 fps, H.264/AAC, 208.2 MB): Synchronized English-narrated submission video (`en-US-AndrewNeural`, natural `+16%` rate). Dynamic tracking sequences occupy **57.7% (222.3 s)** of total runtime, combining live-in-slide playback alongside quantitative benchmark tables with seamless full-screen 1080p dual-tier tracking cuts.
- **`clips/clip1_k1_turn.mp4` – `clips/clip9_vggt_midair.mp4`** (9 standalone 1920×1080 @ 30 fps clips): Zero-letterbox dual-tier dynamic comparisons rendered directly from original VisDrone2019-MOT, UAVDT-M, Mid-Air, and VGGT-1B 3D pose sequences:
  1. `clip1_k1_turn.mp4` — VisDrone full-rate turns (`uav0000009_03358_v`, `uav0000297_00000_v`): ByteTrack Off vs. SOF vs. UC-CMC (full FOV + 2.35× ROI close-up + live pose-free dose $d_t$ & cumulative IDSW).
  2. `clip2_multitracker.mp4` — 2×2 multi-tracker comparison (`uav0000249_02688_v`, `uav0000249_00001_v`): BoT-SORT & CVPR'25 TrackTrack+R under identical YOLO11l detections and OSNet embeddings.
  3. `clip3_valcal_dense.mp4` — Zero-leakage validation-calibrated operating point (`uav0000088_00290_v`, `uav0000077_00720_v`): Default MOT17 threshold vs. Val-Calibrated Off vs. Val-Calibrated + UC-CMC (51.4 HOTA / 65.3 IDF1).
  4. `clip4_cross_benchmark.mp4` — Cross-benchmark exposure contrast: VisDrone `uav0000120_04775_v` vs. calm UAVDT `M0203` vs. high-jerk UAVDT `M0602` (f255–390, 19.2 px/f peak).
  5. `clip5_state_coupling.mp4` — State-update coupling (`uav0000009_03358_v`, `uav0000249_02688_v`): Hybrid-SORT Off vs. Generic 4-corner AABB collapse (−22.9 HOTA) vs. Frobenius Exact-Similarity projection.
  6. `clip6_virtual_cam_L4.mp4` — 2×2 Virtual-Camera causal injection at Level L4 (`uav0000073_04464_v`, `uav0000161_00000_v`): No CMC vs. 2-DOF Phase Corr. vs. Frozen UC-CMC vs. Exact Oracle ceiling.
  7. `clip7_k8_lowfps.mp4` — Low-FPS stride $k=8$ (`uav0000249_00001_v`, `uav0000077_00720_v`): RANSAC fallback + live Eq. (12) cyan radial gates and static inlier centroid `+`.
  8. `clip8_noise_leverarm.mp4` — Controlled warp rotation noise $\sigma=2^\circ$/frame (`uav0000355_00001_v`, `uav0000161_00000_v`): Noisy SOF vs. Equal-Median Constant Gate (+24.4 px) vs. UC-CMC Lever-Arm Gate.
  9. `clip9_vggt_midair.mp4` — Animated VGGT-1B 3D camera trajectories (80 VisDrone-VID sequences, 5,038 views) paired with Mid-Air 6-DOF flights (L0 vs. L3) and DIBR pixel-vs.-state-space comparisons.

## Reproduction

```powershell
# 1. (Optional) Re-render dynamic clips 1-8 on remote GPU host & clip 9 locally
python run_render_all_clips.py

# 2. Rebuild 22-slide PPTX and slide_video_rects.json
python make_deck.py

# 3. Export slides/s01.png .. s22.png via PowerPoint (1920x1080), then synthesize MP4
python make_video.py
```

All numerical entries in `deck_slides_a.py`, `deck_slides_b.py`, and `narration_v2.txt` are synchronized 1-to-1 with the final IJCV manuscript tables (`paper/tables/`).
