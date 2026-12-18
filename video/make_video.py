#!/usr/bin/env python3
"""Assemble the 6-minute dynamic-sequence + full-experiment IJCV submission video.

For each of the 22 segments:
  - Static experiment slides render at crisp 1920x1080.
  - Dynamic sequence slides (9 slides covering 16 multi-regime clips + 3D poses)
    start with LIVE video composited directly inside the slide's exact 16:9 viewport
    alongside the quantitative benchmark table, then seamlessly cut to FULL-SCREEN
    1920x1080 dual-tier dynamic playback so reviewers see every box, trail, ROI zoom,
    and live dose waveform at full HD clarity.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
SLIDES_DIR = HERE / "slides"
CLIPS_DIR = HERE / "clips"
WORK = HERE / "build_v2"
FF = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "en-US-AndrewNeural"
RATE = "+10%"
PAD = 0.28

# Split ratio for dynamic slides: (seconds of live-in-slide view before full-screen cut)
# 0.0 means full-screen immediately; e.g. 4.5 means 4.5s live-in-slide + rest full-screen.
DYNAMIC_LEAD_IN = {
    2: 2.2,   # Opening live problem demo: brief context then immediate full-screen dual-tier
    6: 4.0,   # 2x2 multi-tracker + tracker taxonomy table
    9: 4.5,   # Val-calibrated SOTA table + dense small-target video
    11: 4.5,  # Cross-benchmark exposure + per-class table
    13: 4.5,  # State coupling + masking tables + Hybrid-SORT collapse video
    15: 4.5,  # Virtual-camera Oracle table + 2x2 L4 video
    16: 4.5,  # Low-FPS k=8 9-tracker table + fallback & radial gate video
    17: 4.5,  # Rotation noise table + lever-arm vs constant gate video
    20: 4.0,  # 80-seq VGGT 3D poses + Mid-Air flights
}


def media_duration(path: Path) -> float:
    r = subprocess.run([FF, "-i", str(path)], capture_output=True, text=True)
    for ln in r.stderr.splitlines():
        if "Duration:" in ln:
            h, m, s = ln.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(f"Could not read duration for {path}")


async def synth_all(blocks: list[str], rate: str) -> list[Path]:
    WORK.mkdir(exist_ok=True)
    mp3s = []
    for idx, txt in enumerate(blocks, 1):
        mp3 = WORK / f"a{idx:02d}.mp3"
        await edge_tts.Communicate(txt, VOICE, rate=rate).save(str(mp3))
        mp3s.append(mp3)
    return mp3s


def render_static_segment(slide_png: Path, mp3: Path, dur: float, out_seg: Path):
    subprocess.run([
        FF, "-y", "-loop", "1", "-i", str(slide_png), "-i", str(mp3),
        "-af", f"apad=pad_dur={PAD}", "-t", f"{dur:.3f}",
        "-vf", "scale=1920:1080,format=yuv420p", "-r", "30",
        "-c:v", "libx264", "-tune", "stillimage", "-crf", "21", "-preset", "fast",
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
        str(out_seg),
    ], check=True, capture_output=True)


def render_dynamic_segment(slide_png: Path, clip_mp4: Path, rect: list[int],
                           lead_s: float, mp3: Path, dur: float, out_seg: Path):
    rx, ry, rw, rh = rect
    clip_dur = media_duration(clip_mp4)
    # Slow down slightly (up to 1.45x) or loop seamlessly if narration exceeds clip_dur
    pts_scale = min(1.42, max(1.0, dur / max(clip_dur, 1.0)))
    eff_clip_dur = clip_dur * pts_scale
    lead_s = min(lead_s, max(0.0, dur - 6.0))

    if lead_s <= 0.5:
        flt = (
            f"[0:v]setpts={pts_scale:.4f}*PTS,scale=1920:1080,fps=30,format=yuv420p[vout]"
        )
        cmd = [
            FF, "-y", "-stream_loop", "-1", "-i", str(clip_mp4), "-i", str(mp3),
            "-filter_complex", flt, "-map", "[vout]", "-map", "1:a",
            "-af", f"apad=pad_dur={PAD}", "-t", f"{dur:.3f}",
            "-c:v", "libx264", "-crf", "21", "-preset", "fast",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            str(out_seg),
        ]
    else:
        # Stream 0: static slide PNG, Stream 1: looped clip MP4, Stream 2: audio MP3
        # Part A [0..lead_s]: live clip scaled into (rx,ry,rw,rh) on top of slide PNG
        # Part B [lead_s..dur]: full-screen 1920x1080 live clip continuing seamlessly from lead_s
        flt = (
            f"[1:v]setpts={pts_scale:.4f}*PTS,fps=30,split=2[c1][c2];"
            f"[c1]trim=0:{lead_s:.3f},setpts=PTS-STARTPTS,scale={rw}:{rh}[pip];"
            f"[0:v]scale=1920:1080,fps=30,trim=0:{lead_s:.3f},setpts=PTS-STARTPTS[bg];"
            f"[bg][pip]overlay={rx}:{ry}:shortest=1[partA];"
            f"[c2]trim={lead_s:.3f}:{dur:.3f},setpts=PTS-STARTPTS,scale=1920:1080[partB];"
            f"[partA][partB]concat=n=2:v=1:a=0,format=yuv420p[vout]"
        )
        cmd = [
            FF, "-y", "-loop", "1", "-i", str(slide_png),
            "-stream_loop", "-1", "-i", str(clip_mp4),
            "-i", str(mp3),
            "-filter_complex", flt, "-map", "[vout]", "-map", "2:a",
            "-af", f"apad=pad_dur={PAD}", "-t", f"{dur:.3f}",
            "-c:v", "libx264", "-crf", "21", "-preset", "fast",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            str(out_seg),
        ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {out_seg}: {r.stderr[-800:]}")


def main():
    blocks = [b.strip() for b in (HERE / "narration_v2.txt").read_text(encoding="utf-8").split("===") if b.strip()]
    slides = sorted(SLIDES_DIR.glob("s*.png"))
    rects = {int(k): v for k, v in json.loads((HERE / "slide_video_rects.json").read_text(encoding="utf-8")).items()}
    assert len(blocks) == len(slides) == 22, (len(blocks), len(slides))

    print(f"Synthesizing 22 narration tracks ({VOICE}, rate={RATE})...", flush=True)
    mp3s = asyncio.run(synth_all(blocks, RATE))
    durs = [media_duration(m) + PAD for m in mp3s]
    tot = sum(durs)
    print(f"Initial audio duration: {tot:.1f}s ({tot/60:.2f} min)", flush=True)

    # Auto-calibrate speaking rate once if outside [348s, 372s] (5:48 - 6:12)
    if tot < 348.0 or tot > 372.0:
        cur_mult = 1.0 + int(RATE.replace("+", "").replace("%", "")) / 100.0
        new_mult = cur_mult * (tot / 360.0)
        new_pct = max(-4, min(16, int(round((new_mult - 1.0) * 100))))
        new_rate = f"{new_pct:+d}%"
        print(f"Auto-tuning speech rate {RATE} -> {new_rate} to hit 6.00 min target...", flush=True)
        mp3s = asyncio.run(synth_all(blocks, new_rate))
        durs = [media_duration(m) + PAD for m in mp3s]
        tot = sum(durs)
        print(f"Calibrated total duration: {tot:.1f}s ({tot/60:.2f} min)", flush=True)

    parts = []
    dyn_sec = 0.0
    for idx, (spng, mp3, dur) in enumerate(zip(slides, mp3s, durs), 1):
        seg = WORK / f"seg_{idx:02d}.mp4"
        if idx in rects:
            info = rects[idx]
            clip_p = CLIPS_DIR / info["clip"]
            lead = DYNAMIC_LEAD_IN.get(idx, 5.0)
            render_dynamic_segment(spng, clip_p, info["rect"], lead, mp3, dur, seg)
            dyn_sec += dur
            kind = f"DYNAMIC ({info['clip']}, lead={lead:.1f}s)"
        else:
            render_static_segment(spng, mp3, dur, seg)
            kind = "SLIDE"
        parts.append(seg)
        print(f"  [{idx:02d}/22] {dur:5.1f}s  {kind}", flush=True)

    lst = WORK / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    out_mp4 = HERE / "VirtualTripod_IJCV.mp4"
    subprocess.run([
        FF, "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c", "copy", "-movflags", "+faststart", str(out_mp4),
    ], check=True, capture_output=True)
    final_dur = media_duration(out_mp4)
    print(f"\nWROTE {out_mp4} | {final_dur:.1f}s ({final_dur/60:.2f} min) | "
          f"dynamic={dyn_sec:.1f}s ({100*dyn_sec/tot:.1f}%) | size={out_mp4.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
