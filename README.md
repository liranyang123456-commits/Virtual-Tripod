# Virtual Tripod: Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation for Aerial Multi-Object Tracking

Official code, evaluation harness, experimental JSON results, figure/table generators, and validated 3D camera poses for the IJCV manuscript:

> R. Li, N. Wei, Z. Lin, X. Guo, W. Liu, and C. Fan. *Virtual Tripod: Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation for Aerial Multi-Object Tracking.* Submitted to the *International Journal of Computer Vision* (IJCV).

Repository: <https://github.com/liranyang123456-commits/Virtual-Tripod>

## Overview

This repository provides:

1. **Pose-free ego-motion measurement (`src/bench_prep.py`, `src/rel_dose.py`, `src/dose_*.py`)**: Tracker-independent per-frame ego-motion dose $d_t$, transient $a_t$, and target-scale-normalized relative dose $\tilde{d}_t$ with even-DFT replicate-border + Hanning-window phase correlation.
2. **Uncertainty-Calibrated CMC (`src/uccmc.py`, `src/uccmc_prep.py`, `src/uccmc_sim.py`, `src/bench_project_sim.py`)**: Training-free, sub-millisecond ($<0.45$ ms/frame CPU) plug-in compensator combining Frobenius exact-similarity projection, 2-DOF phase-correlation failure fallback, closed-form lever-arm position covariance propagation (Proposition 4), and spatially varying IoU gating.
3. **Zero-leakage paired multi-tracker & causal intervention suite (`src/bench_*.py`)**: Official VisDrone2019-MOT and UAVDT-M evaluation rules re-implemented on TrackEval with HOTA (`src/bench_eval.py`) across ten trackers (ByteTrack, OC-SORT, BoT-SORT, Deep OC-SORT, Hybrid-SORT, BoostTrack, StrongSORT, OccluBoost, CVPR 2025 TrackTrack, plus SFSORT), ten warp arms, five alternative-explanation controls, and three causal interventions (frame subsampling, real-footage virtual-camera injection with an exact Oracle CMC ceiling, and warp rotation noise).
4. **Validated 80-sequence VisDrone-VID 3D camera poses (`pseudogt/`)**: 5,038 calibrated views reconstructed with VGGT-1B (validated against Mid-Air ground truth at $0.16^\circ$–$0.43^\circ$ median relative-rotation error), with SHA-256 checksums.
5. **Reproducible results and publication scripts (`results/`, `paper_tables/`, `src/figs_*.py`, `src/fig_*.py`)**: All per-experiment JSON outputs, generated LaTeX tables, and unified Nature/IJCV 600-DPI figure generators.

## Setup

```bash
pip install -r requirements.txt
git clone [https://github.com/JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval)   # point $TRACKEVAL here
cp env.example.sh env.sh &&$EDITOR env.sh && source ./env.sh
python src/bench_eval.py       # self-test of official rules (prints "selftest OK")
python src/uccmc_sim.py        # Monte Carlo verification of Proposition 4
```

Datasets are not redistributed. Download VisDrone2019-MOT/VID, UAVDT-M (with official `UAV-benchmark-MOTD_v1.0` ground truth and `gt_ignore` masks), and Mid-Air from their official releases, and convert UAVDT with `src/uavdt_to_mot.py`.

## Official Evaluation Protocol (`src/bench_eval.py`)

* **Metrics**: TrackEval HOTA / DetA / AssA / CLEAR MOT / Identity (IoU 0.5), detection-averaged over evaluated classes and sequences.
* **VisDrone2019-MOT**: Five categories (`pedestrian`, `car`, `van`, `truck`, `bus`), matched strictly per class; categories `0` (ignored regions) and `11` (others) build an ignore mask, and any GT or predicted box with $\ge 50\%$ overlap inside the mask is discarded (matching official `dropObjects.m`).
* **UAVDT-M**: Class-agnostic over vehicles; predicted boxes strictly inside `gt_ignore` boxes are discarded for the 18 test sequences carrying ignore masks.
* **Exact-similarity projection**: Similarity-class warps are orthogonally projected onto exact similarities (`src/bench_project_sim.py`, Eq. (11)) before BoxMOT state updates to avoid aspect-ratio rounding into four-corner AABB covariance inflation.

## Reproducing Main Results

```bash
# 1. Build shared detection, warp, and ego-motion dose caches
python src/bench_prep.py --dataset visdrone --split test-dev --det-tag v11l_1280 \
    --weights <yolo11l_visdrone.pt> --imgsz 1280 --workers 8
python src/bench_prep.py --dataset uavdt --split test --det-tag v11l_1024 \
    --weights <yolo11l_uavdt.pt> --imgsz 1024 --cls-offset 1 --workers 12
python src/bench_noise.py --dataset visdrone --split test-dev --det-tag v11l_1280 --base sof

# 2. Paired tracking across baseline and extended trackers
T6=bytetrack,ocsort,botsort,deepocsort,hybridsort,boosttrack
CMC=sof,sof_blind,sof_oracle,ecc,orb,sift,pc,sift_pa4,sift_aff6,sift_h8
python src/bench_track.py --dataset visdrone --split test-dev --det-tag v11l_1280 \
    --trackers $T6 --cmc off,$CMC --out runs/visdrone_test-dev_v11l
python src/bench_project_sim.py --dataset visdrone --split test-dev \
    --det-tag v11l_1280 --runs runs/visdrone_test-dev_v11l

# 3. UC-CMC, zero-leakage validation-calibrated SOTA, controls, and virtual-camera Oracle
python src/uccmc_prep.py --dataset visdrone --det-tag v11l_1280
python src/bench_ext_sota.py --det-tag v11l_1280 --out results/ext_sota_report.json
python src/bench_val_calibrated_sota.py --det-tag v11l_1280 --out results/val_calibrated_sota_report.json
python src/bench_qscale.py --det-tag v11l_1280 --out results/qscale_tuning_report.json
python src/bench_canvas_oracle.py --weights <yolo11l_visdrone.pt> --out results/canvas_oracle_report.json
python src/bench_uccmc_timing.py --det-tag v11l_1280 --out results/uccmc_timing.json

# 4. Regenerate statistical tests, LaTeX tables, and 600-DPI figures
python src/stats_equiv.py
python src/figs_panorama_v7.py
python src/fig_teaser_grand.py
python src/fig_framework_hybrid.py
python src/fig_sota_fair.py
python src/figs_ijcv_part1.py
python src/figs_ijcv_part2.py
python src/fig_qual_results.py
python src/figs_publication.py
```

## Paper Figure & Table Provenance

| Paper item | Generator script | Source data / table |
|---|---|---|
| Fig. 1 (3D frustum, failure/recovery & relative dose) | `src/fig_teaser_grand.py`, `src/rel_dose.py` | `results/rel_dose.json` |
| Fig. 2 (Virtual Tripod architecture) | `src/fig_framework_hybrid.py` | Real VisDrone visual assets |
| Table 2 (4-dataset inventory & ego-motion profile) | `src/dataset_stats.py`, `src/dose_check.py`, `src/object_area.py` | `results/*_dose_stats.json` |
| Table 3, Fig. 3, Table S5 (panoramic 10-tracker matrix) | `src/make_sota.py`, `src/bench_ext_sota.py`, `src/figs_panorama_v7.py`, `src/figs_ijcv_part2.py` | `results/sota.json`, `results/ext_sota_report.json`, `paper_tables/tab_panorama_sota.tex` |
| Table 4, Table S4 (HL effect sizes, Holm $p$, TOST, regression) | `src/stats_equiv.py` | `results/stats_equiv.json`, `paper_tables/tab_effect.tex` |
| Table 5, Fig. 4 (zero-leakage val-calibrated 9-tracker SOTA) | `src/bench_val_calibrated_sota.py`, `src/figs_panorama_v7.py`, `src/figs_ijcv_part2.py` | `results/val_calibrated_sota_report.json`, `paper_tables/tab_val_calibrated.tex` |
| Table 6, Fig. 5 (fair protocol-annotated literature SOTA audit) | `src/fig_sota_fair.py` + verified original papers | `paper_tables/tab_literature.tex` |
| Fig. 6, Table 7, Table S15 (dose quintiles & per-class) | `src/bench_analyze.py`, `src/figs_ijcv_part1.py`, `src/figs_uccmc_v6.py` | `results/an_*_cmc.json`, `paper_tables/tab_reldose.tex`, `paper_tables/tab_perclass.tex` |
| Table 8 (frame subsampling causal intervention) | `src/bench_subsample.py`, `src/make_tables.py` | `paper_tables/tab_subsample.tex` |
| Tables 9–10, S7–S10 (warp estimators, masking, state path) | `src/bench_warp_variants.py`, `src/bench_project_sim.py`, `src/make_tables.py` | `paper_tables/tab_ladder_*.tex`, `paper_tables/tab_path.tex` |
| Fig. 7, Tables S11–S12 (warp rotation noise) | `src/bench_noise.py`, `src/figs_ijcv_part1.py` | `results/an_td_v11l_*_noise.json` |
| Table 11, Fig. 8, Prop. 4 MC & timing (UC-CMC) | `src/uccmc*.py`, `src/bench_uccmc_timing.py`, `src/figs_ijcv_part2.py` | `results/uccmc_td/*.json`, `results/uccmc_timing.json`, `paper_tables/tab_uccmc_td.tex` |
| Tables S13–S14, S16 (ReID, buffers, Q-scaling, tuning) | `src/bench_reid.py`, `src/buffer_table.py`, `src/bench_qscale.py` | `paper_tables/tab_reid.tex`, `tab_buffer.tex`, `tab_qscale_tune.tex` |
| Fig. 9, Table S17 (virtual-camera & Oracle CMC) | `src/bench_canvas_oracle.py`, `src/figs_ijcv_part2.py` | `results/canvas_oracle_report.json`, `paper_tables/tab_canvas_oracle.tex` |
| Fig. 10 (3-regime qualitative comparison) | `src/fig_qual_results.py` | Frozen `test-dev` ByteTrack runs |
| Figs. S1–S2, Mid-Air Exps A/C/D/E1/E3/E7 & VisDrone E2 | `src/exp_*.py`, `src/figs_publication.py` | `paper_tables/tab_e2_*.tex` |
| VisDrone-VID 80-sequence 3D poses | `src/vggt_*.py`, `src/package_pseudogt.py` | `pseudogt/` (`SHA256SUMS`) |

## Camera-Pose Corpus (`pseudogt/`)

`pseudogt/poses/` provides one JSON file per VisDrone-VID sequence (80 sequences, 5,038 views; every second frame up to frame 127, max 64 views/sequence) containing world-to-camera rotations and translations in OpenCV axes estimated with VGGT-1B, accompanied by `manifest.json` and `SHA256SUMS` (`sha256sum -c SHA256SUMS`).

## Citation

```bibtex
@article{li2026virtualtripod,
  title   = {Virtual Tripod: Causal Measurement and Uncertainty-Calibrated Ego-Motion Compensation for Aerial Multi-Object Tracking},
  author  = {Li, Ranyang and Wei, Nan and Lin, Zhipeng and Guo, Xiaodong and Liu, Wufeng and Fan, Chao},
  journal = {International Journal of Computer Vision (submitted)},
  year    = {2026},
  url     = {[https://github.com/liranyang123456-commits/Virtual-Tripod](https://github.com/liranyang123456-commits/Virtual-Tripod)}
}
```

## License

Released under the MIT License (see [LICENSE](LICENSE)).
