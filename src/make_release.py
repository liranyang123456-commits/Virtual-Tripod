#!/usr/bin/env python3
"""Build the public code release (../release/virtual-tripod) from this tree.

Copies the scripts that produce the paper's numbers, the result JSON files,
the generated LaTeX tables and the VisDrone pseudo-GT camera poses, and
writes README.md, requirements.txt, env.example.sh and .gitignore. Machine
names in docstrings are replaced by neutral wording; launcher shell scripts
(host paths, GPU ids) are not copied. The working tree is not changed.

  python make_release.py            # -> ../release/virtual-tripod
"""
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "release" / "virtual-tripod"
POSES_V2 = ROOT / "_dl" / "pose_v2" / "release_v2"

BENCH = """bench_data.py bench_prep.py bench_track.py bench_eval.py bench_analyze.py
bench_reid.py bench_subsample.py bench_noise.py bench_warp_variants.py
bench_project_sim.py bench_cmc_timing.py bench_uccmc_timing.py
bench_ext_sota.py bench_val_calibrated_sota.py bench_qscale.py bench_canvas_oracle.py
uccmc.py uccmc_prep.py uccmc_sim.py uccmc_diag_oracle.py uccmc_breakdown.py uccmc_report.py
rebuild_summary.py rel_dose.py dose_check.py dose_validity.py dose_recall.py
dump_dose.py dataset_stats.py object_area.py check_ignore.py uavdt_attr.py
uavdt_to_mot.py visdrone2yolo.py uavdt_yolo.py make_tables.py make_sota.py
make_reldose_table.py buffer_table.py figs_v3.py figs_sota.py qual_example.py
fig_teaser.py figs_uccmc_v6.py figs_tables_b1.py figs_panorama_v7.py stats_equiv.py
train_v11l_visdrone.sh train_v11l_uavdt.sh""".split()
MIDAIR = """exp_a_sam2_dose.py exp_a_within.py exp_a_plot.py exp_c_probe.py
exp_c_sam2_comp.py exp_c_plot.py exp_d_transport.py exp_e_static_ego.py
exp_e3_contamination.py exp_e7_soft.py exp_e2_v3.py exp_e2_gate.py
make_e2_tables.py mask2former_static.py midair_inject.py midair_intrinsics.py
midair_time_align.py midair_class_stats.py midair_class_probe.py
midair_depth_check.py midair_inspect.py midair_selftest_viz.py
figs_publication.py""".split()
POSES = """vggt_dump.py vggt_poses.py merge_poses.py slim_poses.py
vggt_midair_validate.py vggt_midair_val2.py package_pseudogt.py""".split()

SCRUB = [
    ("Run on 30599 after `. ./env_30599.sh`:", "Run after `. ./env.sh`:"),
    ("copied from the 30599 run directories", "copied from the run directories"),
    (" (run on 30599 venv)", ""),
    ("(`infer`, 30599, VGGT venv)", "(`infer`, VGGT environment)"),
]
FORBIDDEN = re.compile(r"30599|30623|funhpc|/root/\.ssh|passw", re.I)


def copy_scripts():
    dst = OUT / "src"
    dst.mkdir(parents=True)
    for f in BENCH + MIDAIR + POSES:
        text = (HERE / f).read_text(encoding="utf-8")
        for a, b in SCRUB:
            text = text.replace(a, b)
        if FORBIDDEN.search(text):
            raise SystemExit(f"host-specific string left in {f}")
        (dst / f).write_text(text, encoding="utf-8", newline="\n")
    return len(BENCH + MIDAIR + POSES)


def copy_data():
    res = OUT / "results"
    shutil.copytree(ROOT / "figdata" / "v3", res)
    shutil.copytree(ROOT / "paper" / "tables", OUT / "paper_tables")
    # v2 pose package (vggt-pseudogt-v2, 80 sequences, SHA256SUMS), fetched
    # from the benchmark machine's release_v2; ../pseudogt_release is v1.
    shutil.copytree(POSES_V2, OUT / "pseudogt")
    man = json.loads((OUT / "pseudogt" / "manifest.json").read_text())
    if man["format"] != "vggt-pseudogt-v2":
        raise SystemExit("pose package is not v2")
    return (sum(1 for _ in res.rglob("*") if _.is_file()),
            len(list((OUT / "paper_tables").glob("*.tex"))),
            len(list((OUT / "pseudogt" / "poses").glob("*.json"))))


ENV = """# Paths used by the benchmark scripts; copy to env.sh and edit.
export TRACKEVAL=/path/to/TrackEval            # github.com/JonathonLuiten/TrackEval
export VISDRONE_ROOT=/path/to/visdrone-vid     # VisDrone2019-VID / -MOT folders
export UAVDT_ROOT=/path/to/uavdt_mot           # output of src/uavdt_to_mot.py
export UAVDT_OFFICIAL=/path/to/UAV-benchmark-MOTD_v1.0   # official GT + ignore files
export BENCH_CACHE=/path/to/bench_cache        # detections, warps, dose (bench_prep.py)
cd "$(dirname "${BASH_SOURCE[0]}")/src"
"""

REQ = """# Versions used for the paper (Python 3.10.12, Ubuntu 22.04).
torch==2.14.1          # CUDA 13.0 build
ultralytics>=8.4,<8.5
boxmot==26.0.0
opencv-python>=4.11,<4.12
numpy==2.2.6
scipy==1.15.3
matplotlib
# TrackEval is used from a source checkout ($TRACKEVAL), patched only for
# NumPy 2 compatibility (np.float / np.int aliases).
"""

GITIGNORE = """__pycache__/
*.pyc
env.sh
bench_cache/
bench_runs/
*.pt
"""

README = r"""# Virtual Tripod: camera ego-motion in aerial multi-object tracking

Code, results and camera-pose data for the paper

> R. Li, N. Wei, X. Guo, W. Liu, C. Fan, J. Pan. *Virtual Tripod: Measuring and Compensating
> Camera Ego-Motion in Aerial Multi-Object Tracking.* Submitted to the
> International Journal of Computer Vision.

The repository contains

* a paired benchmark of camera-motion compensation (CMC) and UC-CMC for
  nine trackers (six core BoxMOT trackers plus StrongSORT, OccluBoost
  and external TrackTrack, alongside SFSORT) on VisDrone2019-MOT
  test-dev and UAVDT-M test, evaluated with TrackEval under the official
  rules (`src/bench_*.py`, `src/uccmc*.py`);
* the pose-free ego-motion dose (phase correlation, in full-resolution
  pixels per frame) and the analyses built on it (`src/rel_dose.py`,
  `src/dose_*.py`);
* the controlled Mid-Air experiments (Exp A, C, D, E1, E3, E7) and the
  VisDrone gating study (Exp E2);
* per-view camera poses for 5,038 VisDrone-VID views estimated with VGGT
  (`pseudogt/`), with the validation on Mid-Air ground truth;
* every number of the paper as JSON (`results/`) and the generated LaTeX
  tables (`paper_tables/`).

## Setup

```bash
pip install -r requirements.txt
git clone https://github.com/JonathonLuiten/TrackEval   # then point $TRACKEVAL at it
cp env.example.sh env.sh && $EDITOR env.sh && . ./env.sh
python bench_eval.py        # self-test of the evaluation (prints "selftest OK")
```

Datasets are not redistributed. Obtain VisDrone2019-MOT/VID, UAVDT-M and
Mid-Air from their official pages and convert UAVDT with
`src/uavdt_to_mot.py`. The UAVDT ground truth and ignore files must be the
official `UAV-benchmark-MOTD_v1.0` release (`$UAVDT_OFFICIAL`).

## Evaluation protocol (`src/bench_eval.py`)

* TrackEval HOTA / CLEAR / Identity, IoU 0.5, detection-averaged over all
  classes and sequences.
* VisDrone2019-MOT: pedestrian, car, van, truck and bus, matched class by
  class; boxes of categories 0 and 11 form an ignore mask, and any ground
  truth or result box with at least half of its area inside the mask is
  removed (as in the official toolkit).
* UAVDT-M: class-agnostic; result boxes strictly inside a `gt_ignore` box
  are removed, for the 18 test sequences that have ignore files.
* CMC estimates of the similarity class are projected to exact
  similarities before BoxMOT applies them (`src/bench_project_sim.py`,
  Sec. 3.4 of the paper); otherwise BoxMOT falls back to its generic
  box-transform path.

## Reproducing the tracking results

```bash
# A. caches: detections, CMC warps of all estimators, dose
python bench_prep.py --dataset visdrone --split test-dev --det-tag v11l_1280 \
    --weights <yolo11l_visdrone.pt> --imgsz 1280 --workers 8
python bench_prep.py --dataset uavdt --split test --det-tag v11l_1024 \
    --weights <yolo11l_uavdt.pt> --imgsz 1024 --cls-offset 1 --workers 12
python bench_noise.py --dataset visdrone --split test-dev --det-tag v11l_1280 --base sof

# B. tracking + evaluation (one run directory per benchmark)
T6=bytetrack,ocsort,botsort,deepocsort,hybridsort,boosttrack
CMC=sof,sof_blind,sof_oracle,ecc,orb,sift,pc,sift_pa4,sift_aff6,sift_h8
python bench_track.py --dataset visdrone --split test-dev --det-tag v11l_1280 \
    --trackers $T6 --cmc off,$CMC --out runs/visdrone_test-dev_v11l
python bench_track.py --dataset visdrone --split test-dev --det-tag v11l_1280 \
    --trackers sfsort --cmc off --out runs/visdrone_test-dev_v11l
python bench_project_sim.py --dataset visdrone --split test-dev \
    --det-tag v11l_1280 --runs runs/visdrone_test-dev_v11l
# same for --dataset uavdt --split test --det-tag v11l_1024

# C. UC-CMC, external SOTA, val calibration, Q-scaling and virtual-camera Oracle suite
python uccmc_sim.py
python uccmc_prep.py --dataset visdrone --det-tag v11l_1280
python bench_ext_sota.py --det-tag v11l_1280 --out ../results/ext_sota_report.json
python bench_val_calibrated_sota.py --det-tag v11l_1280 --out ../results/val_calibrated_sota_report.json
python bench_qscale.py --det-tag v11l_1280 --out ../results/qscale_tuning_report.json
python bench_canvas_oracle.py --weights <yolo11l_visdrone.pt> --out ../results/canvas_oracle_report.json
python bench_uccmc_timing.py --det-tag v11l_1280 --out ../results/uccmc_timing.json

# D. tables and figures
python make_sota.py --out runs/sota            # Table S5
python make_tables.py --out ../paper_tables --vd-runs runs/visdrone_test-dev_v11l \
    --ua-runs runs/uavdt_test_v11l
python rel_dose.py --runs runs --out ../results/rel_dose.json
python figs_uccmc_v6.py                        # Table S15
python figs_tables_b1.py                       # Tables S6, S16-S17, Fig. 7
python figs_panorama_v7.py                     # Tables 3-4, 10, Figs. 3, 6
```

The detector weights (YOLO11l fine-tuned on each benchmark, YOLOv8n on
VisDrone-VID) are trained with `src/train_v11l_visdrone.sh`,
`src/train_v11l_uavdt.sh` and the Ultralytics defaults described in the
paper.

## Where each result comes from

| Paper item | Script | Data |
|---|---|---|
| Fig. 1a (qualitative example) | `qual_example.py` | |
| Fig. 1b,c (relative dose, both benchmarks) | `rel_dose.py`, `fig_teaser.py` | `results/rel_dose.json` |
| Table 2 (test splits, dose profile) | `dataset_stats.py`, `dose_check.py`, `dump_dose.py`, `object_area.py` | `results/dataset_stats.json`, `results/dose_check.json`, `results/*_dose_stats.json`, `results/object_area.json` |
| Table 3, Fig. 3, Table S5 (panoramic 10-tracker comparison) | `make_sota.py`, `bench_ext_sota.py`, `figs_panorama_v7.py` | `results/sota.json`, `results/ext_sota_report.json`, `paper_tables/tab_panorama_sota.tex` |
| Table 4 (zero-leakage val-calibrated 9-tracker SOTA) | `bench_val_calibrated_sota.py`, `figs_panorama_v7.py` | `results/val_calibrated_sota_report.json`, `paper_tables/tab_val_calibrated.tex` |
| Table S6 (StrongSORT, OccluBoost, TrackTrack ablations) | `bench_ext_sota.py`, `figs_tables_b1.py` | `results/ext_sota_report.json`, `paper_tables/tab_ext_sota.tex` |
| Fig. 4 (dose quintiles, transients) | `bench_analyze.py`, `dose_recall.py`, `figs_v3.py` | `results/an_*_cmc.json`, `results/td_v11l_recall_dose.json` |
| Table 6, Table S15 (relative dose, per-class stratification) | `rel_dose.py`, `make_reldose_table.py`, `figs_uccmc_v6.py` | `results/rel_dose.json`, `results/per_class_stratification_td.json`, `paper_tables/tab_perclass.tex` |
| Effect sizes, equivalence tests, pooled regression (Sec. 5.1, 5.3; Table S4) | `stats_equiv.py` | `results/stats_equiv.json`, `paper_tables/tab_effect.tex` |
| Table 7 (frame subsampling) | `bench_subsample.py`, `make_tables.py` | `paper_tables/tab_subsample.tex` |
| Tables 8-9, S7-S8 (estimators, state-update path) | `bench_warp_variants.py`, `bench_project_sim.py`, `make_tables.py` | `paper_tables/tab_ladder_*.tex`, `paper_tables/tab_path.tex` |
| Tables S9-S10 (masking moving objects) | `make_tables.py` | `paper_tables/tab_gating_*.tex` |
| Fig. 5, Tables S11-S12 (warp noise) | `bench_noise.py`, `figs_v3.py`, `make_tables.py` | `results/an_td_v11l_*_noise.json`, `paper_tables/tab_noise_*.tex` |
| Table 10, Fig. 6, Prop. 4 MC & timing (UC-CMC) | `uccmc*.py`, `bench_uccmc_timing.py`, `figs_panorama_v7.py` | `results/uccmc_td/*.json`, `results/uccmc_timing.json`, `paper_tables/tab_uccmc_td.tex` |
| Tables S13-S14 (appearance, wider gates) | `bench_reid.py`, `buffer_table.py`, `make_tables.py` | `paper_tables/tab_reid.tex`, `paper_tables/tab_buffer.tex` |
| Table S16 (Kalman Q-scaling, separate val tuning) | `bench_qscale.py`, `figs_tables_b1.py` | `results/qscale_tuning_report.json`, `paper_tables/tab_qscale_tune.tex` |
| Fig. 7, Table S17 (virtual-camera causal injection & Oracle CMC) | `bench_canvas_oracle.py`, `figs_tables_b1.py` | `results/canvas_oracle_report.json`, `paper_tables/tab_canvas_oracle.tex` |
| Figs. S1-S2, Mid-Air Exp A, C, D | `exp_a_*.py`, `exp_c_*.py`, `exp_d_transport.py`, `figs_publication.py` | |
| Mid-Air Exp E1, E3, E7 | `exp_e_static_ego.py`, `exp_e3_contamination.py`, `exp_e7_soft.py` | |
| Tables S18-S19 (VisDrone Exp E2) | `exp_e2_v3.py`, `make_e2_tables.py` | `paper_tables/tab_e2_*.tex` |
| Camera poses and their validation | `vggt_dump.py`, `vggt_poses.py`, `slim_poses.py`, `package_pseudogt.py`, `vggt_midair_val2.py` | `pseudogt/` |

Table 1 summarizes mathematical notation and Table 5 lists published results (no script). Fig. 2 (design
diagram) is drawn in TikZ in the paper source. `figs_publication.py`
also contains a figure of an earlier draft (`expE5_dose`) that the paper
no longer uses. Tables and figures numbered S1, S2, ... are in the
Supplementary Material.

Table and figure numbers refer to the submitted version.

## Camera poses (`pseudogt/`)

`pseudogt/poses/` holds one JSON file per VisDrone-VID sequence (80
sequences, 5,038 views; every second frame, at most 64 views per
sequence) with world-to-camera rotations and translations in OpenCV axes,
estimated by VGGT-1B. Each sequence has its own world frame and scale.
`manifest.json` describes the format and lists the frames covered by each
file, and `SHA256SUMS` the checksums (`sha256sum -c SHA256SUMS`). VGGT
normalises its input internally, so `vggt_dump.py` passes images scaled to
[0, 1] without further normalisation. On native Mid-Air trajectories the
same pipeline has a median relative-rotation error of 0.16-0.43 degrees
over all view pairs and 0.04-0.05 degrees between consecutive views.

## Citation

Please cite the paper once it is published; a BibTeX entry will be added
here.

## License

To be added by the authors before the repository is made public.
"""


def main():
    # empty OUT but keep the folder itself (it may be open elsewhere);
    # a .git directory inside it is preserved
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.iterdir():
        if p.name == ".git":
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    n = copy_scripts()
    nres, ntab, npose = copy_data()
    (OUT / "env.example.sh").write_text(ENV, encoding="utf-8", newline="\n")
    (OUT / "requirements.txt").write_text(REQ, encoding="utf-8", newline="\n")
    (OUT / ".gitignore").write_text(GITIGNORE, encoding="utf-8", newline="\n")
    (OUT / "README.md").write_text(README, encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(OUT), "scripts": n, "result_files": nres,
                      "tables": ntab, "pose_files": npose}))


if __name__ == "__main__":
    main()
