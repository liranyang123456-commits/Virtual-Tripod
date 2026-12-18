#!/usr/bin/env python3
"""Upload remote_render_clips.py to A100, render clips 1-8, download them, and render local clip 9."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CLIPS = HERE / "clips"
REPO = HERE.parent
FF = imageio_ffmpeg.get_ffmpeg_exe()

REMOTE_FILES = [
    "clip1_k1_turn.mp4",
    "clip2_multitracker.mp4",
    "clip3_valcal_dense.mp4",
    "clip4_cross_benchmark.mp4",
    "clip5_state_coupling.mp4",
    "clip6_virtual_cam_L4.mp4",
    "clip7_k8_lowfps.mp4",
    "clip8_noise_leverarm.mp4",
]


def run_remote(only: str = ""):
    import paramiko

    host = os.environ.get("REMOTE_SSH_HOST", "")
    port = int(os.environ.get("REMOTE_SSH_PORT", "22"))
    user = os.environ.get("REMOTE_SSH_USER", "")
    pw = os.environ.get("REMOTE_SSH_PASS", "")
    if not host or not user:
        raise RuntimeError(
            "Set REMOTE_SSH_HOST / REMOTE_SSH_USER (and REMOTE_SSH_PASS or SSH key) "
            "to render clips 1-8 remotely, or run video/remote_render_clips.py directly "
            "on a local GPU machine with datasets configured."
        )
    CLIPS.mkdir(parents=True, exist_ok=True)
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, port=port, username=user, password=pw or None, timeout=25)
    sftp = ssh.open_sftp()
    sftp.put(str(HERE / "remote_render_clips.py"), "/tmp/remote_render_clips.py")
    only_env = f"ONLY_CLIPS={only} " if only else ""
    cmd = (
        f"{only_env}"
        "PYTHONPATH=/data/envs/bench310:/data/envs/ultra310:/data/work "
        "BENCH_CACHE=/data/work/bench_cache "
        "VISDRONE_ROOT=/data/datasets/visdrone-vid "
        "UAVDT_ROOT=/data/datasets/uavdt_mot "
        "UAVDT_OFFICIAL=/data/datasets/uavdt_official/UAV-benchmark-MOTD_v1.0 "
        "/usr/bin/python3 -u /tmp/remote_render_clips.py"
    )
    _, out, err = ssh.exec_command(cmd)
    for line in out:
        print("[remote]", line.rstrip(), flush=True)
    err_txt = err.read().decode("utf-8", errors="replace")
    rc = out.channel.recv_exit_status()
    if rc != 0:
        print("[remote-err]", err_txt[-2000:], flush=True)
        raise SystemExit(rc)
    want_set = {s.strip() for s in only.split(",") if s.strip()}
    for idx, fn in enumerate(REMOTE_FILES, 1):
        if want_set and str(idx) not in want_set:
            continue
        dst = CLIPS / fn
        sftp.get(f"/tmp/vt_video_clips/{fn}", str(dst))
        print(f"[downloaded] {fn} ({dst.stat().st_size // 1024} KB)", flush=True)
    sftp.close()
    ssh.close()


def render_clip9_local():
    """Local Clip 9: Animated 3D VGGT-1B camera trajectories + Mid-Air & DIBR dynamic sequences (light theme)."""
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib.font_manager as fm

    f_bold = fm.findfont("DejaVu Sans:weight=bold")
    f_reg = fm.findfont("DejaVu Sans:weight=normal")
    pil_h1 = ImageFont.truetype(f_bold, 28)
    pil_sm = ImageFont.truetype(f_bold, 16)
    pil_pt = ImageFont.truetype(f_bold, 20)
    pil_ps = ImageFont.truetype(f_reg, 17)

    pose_dir = (REPO / "pseudogt" / "poses"
                if (REPO / "pseudogt" / "poses").exists()
                else REPO.parent / "pseudogt_release")
    seq_specs = [
        ("uav0000009_03358_v", "Rapid Turn (64 views)"),
        ("uav0000249_02688_v", "High-Alt Sweep (64 views)"),
        ("uav0000297_00000_v", "Intersection Maneuver (64 views)"),
        ("uav0000077_00720_v", "Roundabout Flight (64 views)"),
    ]
    trajs = []
    for sname, lbl in seq_specs:
        d = json.loads((pose_dir / f"{sname}_pseudogt.json").read_text(encoding="utf-8"))
        cs = []
        for v in d["views"]:
            R = np.asarray(v["R"], float)
            t = np.asarray(v["t"], float).reshape(3)
            cs.append(-R.T @ t)
        c = np.stack(cs)
        c = (c - c.mean(0)) / max(float(np.linalg.norm(c - c.mean(0), axis=1).max()), 1e-6)
        trajs.append((sname, lbl, c))

    def read_vid(p):
        cap = cv2.VideoCapture(str(p))
        frs = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frs.append(f)
        cap.release()
        return frs

    demo_dir = REPO / "demo_injected" if (REPO / "demo_injected").exists() else REPO.parent / "demo_injected"
    ma_frs = read_vid(demo_dir / "ma_L0_vs_L3.mp4") if (demo_dir / "ma_L0_vs_L3.mp4").exists() else []
    db_frs = read_vid(demo_dir / "dibr_L0_vs_L2.mp4") if (demo_dir / "dibr_L0_vs_L2.mp4").exists() else []

    out_p = CLIPS / "clip9_vggt_midair.mp4"
    cmd = [
        FF, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1920x1080", "-r", "15", "-i", "-",
        "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
        str(out_p),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n_frames = 180
    for k in range(n_frames):
        fig = plt.figure(figsize=(9.2, 8.9), dpi=100, facecolor="#FFFFFF")
        for idx, (sname, lbl, c) in enumerate(trajs, 1):
            ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#FAFCFE")
            upto = max(2, int(round((k + 1) / n_frames * len(c))))
            ax.plot(c[:, 0], c[:, 1], c[:, 2], color="#CBD5E1", lw=1.3, ls="--")
            ax.plot(c[:upto, 0], c[:upto, 1], c[:upto, 2], color="#2B5D93", lw=2.6)
            ax.scatter(c[upto - 1, 0], c[upto - 1, 1], c[upto - 1, 2], color="#0F8A78", s=48)
            ax.view_init(elev=25, azim=30 + k * 1.3)
            ax.set_title(f"{sname}\n{lbl}", fontsize=10.5, fontweight="bold", color="#162B49", pad=3)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        fig.suptitle("80-Sequence VisDrone-VID 3D Camera Poses (VGGT-1B, 5,038 Views)",
                     fontsize=13.5, fontweight="bold", color="#162B49", y=0.975)
        fig.canvas.draw()
        left = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)
        plt.close(fig)

        canvas = np.full((1080, 1920, 3), 252, dtype=np.uint8)
        canvas[:, :, 0] = 254; canvas[:, :, 1] = 252; canvas[:, :, 2] = 250  # #FAFCFE
        cv2.rectangle(canvas, (0, 0), (1920, 82), (250, 242, 234), -1)       # #EAF2FA
        cv2.rectangle(canvas, (0, 82), (1920, 86), (147, 93, 43), -1)        # #2B5D93

        # Left 3D panel with pastel steel-blue header bar
        cv2.rectangle(canvas, (22, 96), (942, 146), (252, 243, 234), -1)     # #EAF3FC
        cv2.rectangle(canvas, (22, 96), (28, 146), (147, 93, 43), -1)
        canvas[146:968, 22:942] = cv2.resize(left, (920, 822))
        cv2.rectangle(canvas, (22, 96), (942, 968), (225, 206, 186), 2)
        cv2.line(canvas, (22, 146), (942, 146), (225, 206, 186), 1)

        if ma_frs:
            mf = ma_frs[k % len(ma_frs)]
            s = min(928 / mf.shape[1], 396 / mf.shape[0])
            rm = cv2.resize(mf, (int(mf.shape[1] * s), int(mf.shape[0] * s)))
            cv2.rectangle(canvas, (964, 96), (1898, 146), (249, 245, 241), -1)  # #F1F5F9
            cv2.rectangle(canvas, (964, 96), (970, 146), (125, 105, 88), -1)
            y0 = 148 + (404 - rm.shape[0]) // 2
            x0 = 966 + (930 - rm.shape[1]) // 2
            canvas[y0:y0 + rm.shape[0], x0:x0 + rm.shape[1]] = rm
            cv2.rectangle(canvas, (964, 96), (1898, 554), (225, 213, 203), 2)
            cv2.line(canvas, (964, 146), (1898, 146), (225, 213, 203), 1)

        if db_frs:
            df = db_frs[k % len(db_frs)]
            s = min(928 / df.shape[1], 346 / df.shape[0])
            rd = cv2.resize(df, (int(df.shape[1] * s), int(df.shape[0] * s)))
            cv2.rectangle(canvas, (964, 570), (1898, 620), (242, 246, 230), -1)  # #E6F6F2
            cv2.rectangle(canvas, (964, 570), (970, 620), (120, 138, 15), -1)
            y0 = 622 + (344 - rd.shape[0]) // 2
            x0 = 966 + (930 - rd.shape[1]) // 2
            canvas[y0:y0 + rd.shape[0], x0:x0 + rd.shape[1]] = rd
            cv2.rectangle(canvas, (964, 570), (1898, 968), (210, 222, 174), 2)
            cv2.line(canvas, (964, 620), (1898, 620), (210, 222, 174), 1)

        cv2.rectangle(canvas, (22, 984), (1898, 1060), (251, 246, 241), -1)  # #F1F6FB
        cv2.rectangle(canvas, (22, 984), (1898, 1060), (232, 217, 201), 2)

        # Crisp PIL typography overlay
        im_pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im_pil)
        dr.text((26, 10), "DYNAMIC SEQUENCE 9  |  3D GROUND-TRUTH MID-AIR VALIDATION & 80-SEQUENCE VGGT-1B POSE CORPUS",
                font=pil_sm, fill=(43, 93, 147))
        dr.text((26, 36), "Mid-Air 6-DOF Flights & Metric Validation of Released Aerial 3D Camera Poses",
                font=pil_h1, fill=(22, 43, 73))
        dr.text((38, 108), "Reconstructed 3D Flight Trajectories (VisDrone-VID)",
                font=pil_pt, fill=(22, 43, 73))
        dr.text((980, 108), "Mid-Air 6-DOF Synthetic Flights: L0 Calm vs. L3 Agile",
                font=pil_pt, fill=(22, 43, 73))
        dr.text((980, 582), "Pixel-Space Depth Warp vs. State-Space Compensation (Fig. 12)",
                font=pil_pt, fill=(22, 43, 73))
        dr.text((38, 1011),
                "Validated on Mid-Air GT: median pairwise rotation error 0.16 - 0.43 deg (0.04 - 0.05 deg consecutive)  |  zero-motion pixel re-render drops SAM2 IoU 0.90 -> 0.22",
                font=pil_ps, fill=(22, 43, 73))
        canvas = cv2.cvtColor(np.asarray(im_pil), cv2.COLOR_RGB2BGR)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(err[-600:])
    print(f"WROTE {out_p.name} ({out_p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated clip indices 1-9 to render")
    args = ap.parse_args()
    want_set = {s.strip() for s in args.only.split(",") if s.strip()}
    if not want_set or (want_set - {"9"}):
        run_remote(",".join(sorted(want_set - {"9"})) if want_set else "")
    if not want_set or "9" in want_set:
        render_clip9_local()
    print("ALL_9_DYNAMIC_CLIPS_READY")
