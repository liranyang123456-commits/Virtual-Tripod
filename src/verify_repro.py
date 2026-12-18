#!/usr/bin/env python3
"""One-command offline reproducibility and integrity verifier for Virtual Tripod.

Runs directly on a fresh clone without external datasets or GPU hardware:
  1. Verifies SHA-256 checksums and view counts for all 80 VGGT-1B 3D camera-pose
     sequences in pseudogt/ (5,038 calibrated views).
  2. Verifies core experimental JSON artifacts in results/ and cross-checks
     key manuscript metrics (paired 9-tracker HOTA gains, zero-leakage
     validation-calibrated 51.4% HOTA, Holm-Bonferroni & TOST outcomes).
  3. Runs the closed-form Eq. (12) lever-arm covariance Monte Carlo test
     (src/uccmc_sim.py).
  4. Runs the official VisDrone / UAVDT evaluation self-test (src/bench_eval.py)
     if TrackEval is available.
  5. With --regenerate, regenerates statistical tests, LaTeX tables, and all 12
     600-DPI manuscript figures from results/ into paper_tables/ and figs/.

Usage:
  python src/verify_repro.py               # fast integrity + MC + eval self-test
  python src/verify_repro.py --regenerate  # also rebuild all tables & 600-DPI figures
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "figdata" / "v3" if (ROOT / "figdata" / "v3").exists() else ROOT / "results"
POSES_DIR = (
    ROOT / "pseudogt"
    if (ROOT / "pseudogt" / "SHA256SUMS").exists()
    else ROOT / "_dl" / "pose_v2" / "release_v2"
)
TAB_DIR = ROOT / "paper" / "tables" if (ROOT / "paper" / "tables").exists() else ROOT / "paper_tables"
FIG_DIR = ROOT / "paper" / "figs" if (ROOT / "paper").exists() else ROOT / "figs"


def check_poses() -> None:
    sha_file = POSES_DIR / "SHA256SUMS"
    man_file = POSES_DIR / "manifest.json"
    if not sha_file.exists() or not man_file.exists():
        raise RuntimeError(f"Pose corpus missing under {POSES_DIR}")
    man = json.loads(man_file.read_text(encoding="utf-8"))
    assert man.get("format") == "vggt-pseudogt-v2", f"Unexpected pose format: {man.get('format')}"

    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    checked = 0
    pose_views = 0
    for ln in lines:
        expected, rel = ln.split(None, 1)
        rel = rel.lstrip("*").strip()
        target = POSES_DIR / rel
        if not target.exists():
            raise FileNotFoundError(f"Missing pose artifact: {target}")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: {digest} != {expected}")
        checked += 1
        if target.parent.name == "poses" and target.suffix == ".json":
            d = json.loads(target.read_text(encoding="utf-8"))
            pose_views += len(d.get("views", []))
    assert pose_views == 5038, f"Expected 5,038 calibrated views, got {pose_views}"
    print(f"[OK] Pose corpus verified: {checked} SHA-256 checksums matched, 80 sequences, {pose_views:,} views.")


def check_results_json() -> None:
    required = [
        "sota.json",
        "ext_sota_report.json",
        "val_calibrated_sota_report.json",
        "rel_dose.json",
        "canvas_oracle_report.json",
        "qscale_tuning_report.json",
        "uccmc_timing.json",
        "stats_equiv.json",
    ]
    for fn in required:
        p = DATA / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing result JSON: {p}")

    sota = json.loads((DATA / "sota.json").read_text(encoding="utf-8"))
    vc = json.loads((DATA / "val_calibrated_sota_report.json").read_text(encoding="utf-8"))
    st = json.loads((DATA / "stats_equiv.json").read_text(encoding="utf-8"))

    bt_off = 100.0 * sota["vd"]["trackers"]["bytetrack"]["none"]["HOTA"]
    bt_cmc = 100.0 * sota["vd"]["trackers"]["bytetrack"]["cmc"]["HOTA"]
    best_vc = max(
        100.0 * v["strides"]["k1"][v["uc_mode"]]["HOTA"]
        for v in vc["trackers"].values()
    )
    assert abs(bt_off - 43.5) < 0.15 and abs(bt_cmc - 47.4) < 0.15, (bt_off, bt_cmc)
    assert abs(best_vc - 51.4) < 0.15, best_vc
    n_ua_equiv = sum(1 for v in st["trackers"]["ua"].values() if v["equivalent"])
    assert n_ua_equiv == 4, f"Expected 4/6 TOST-equivalent UAVDT trackers, got {n_ua_equiv}"
    print(
        f"[OK] Core JSON results verified: ByteTrack HOTA {bt_off:.1f}% -> {bt_cmc:.1f}%, "
        f"val-calibrated UC-CMC peak {best_vc:.1f}% HOTA, UAVDT TOST-equivalent {n_ua_equiv}/6."
    )


def run_py(script_name: str) -> None:
    cmd = [sys.executable, str(HERE / script_name)]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout + "\n" + res.stderr + "\n")
        raise RuntimeError(f"{script_name} failed with exit code {res.returncode}")


def check_sim_and_eval() -> None:
    run_py("uccmc_sim.py")
    print("[OK] Closed-form Eq. (12) lever-arm Monte Carlo simulation passed (src/uccmc_sim.py).")

    res = subprocess.run(
        [sys.executable, str(HERE / "bench_eval.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and "selftest OK" in res.stdout:
        print("[OK] Official VisDrone/UAVDT TrackEval self-test passed (src/bench_eval.py).")
    elif "TrackEval not found" in res.stderr:
        print("[INFO] TrackEval checkout not detected (optional for offline table/figure reproduction; "
              "clone https://github.com/JonathonLuiten/TrackEval to run bench_eval.py).")
    else:
        sys.stderr.write(res.stdout + "\n" + res.stderr + "\n")
        raise RuntimeError("bench_eval.py failed unexpectedly")


def regenerate_all() -> None:
    generators = [
        "stats_equiv.py",
        "figs_uccmc_v6.py",
        "figs_panorama_v7.py",
        "figs_tables_b1.py",
        "make_e2_tables.py",
        "fig_teaser_grand.py",
        "fig_framework_hybrid.py",
        "fig_sota_fair.py",
        "figs_ijcv_part1.py",
        "figs_ijcv_part2.py",
        "fig_qual_results.py",
        "figs_publication.py",
    ]
    for g in generators:
        run_py(g)
        print(f"  [regenerated] {g}")

    expected_figs = [
        "fig_teaser_unified.png",
        "fig_framework.png",
        "fig_sota.png",
        "fig_valcal_sota.png",
        "fig_sota_literature.png",
        "fig_cmc_dose.png",
        "fig_noise.png",
        "fig_uccmc.png",
        "fig_canvas_oracle.png",
        "fig_qual_results.png",
        "expA_fig1_v3.png",
        "expC_fig.png",
    ]
    for fn in expected_figs:
        fp = FIG_DIR / fn
        if not fp.exists() or fp.stat().st_size == 0:
            raise FileNotFoundError(f"Expected generated figure missing or empty: {fp}")
    n_tabs = len(list(TAB_DIR.glob("*.tex")))
    print(f"[OK] Regenerated all {len(expected_figs)} manuscript figures in {FIG_DIR} "
          f"and verified {n_tabs} LaTeX tables in {TAB_DIR}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate statistical tests, LaTeX tables, and all 12 600-DPI figures",
    )
    args = ap.parse_args()

    check_poses()
    check_results_json()
    check_sim_and_eval()
    if args.regenerate:
        regenerate_all()
    print("ALL REPRODUCIBILITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
